// Code-mode sandbox: runs model-written JavaScript in a fresh QuickJS context (vercel-labs `run`)
// with synchronous host functions and captured console output.
import { createRunner, getHostFunctionContext } from 'run';
import { mkdir, readdir, readFile, realpath, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';

// `run` strips TypeScript types with an experimental Node API; keep its warning out of the logs.
process.removeAllListeners('warning');

/** A host function receives the call's abort signal first, then the guest's arguments. */
export type HostFn = (call: { signal: AbortSignal }, ...args: any[]) => unknown;
export type HostFns = Record<string, Record<string, HostFn>>;

export interface JsResult {
  ok: boolean;
  value?: unknown;
  error?: string;
  logs: string[];
}

// `run` hides host-function error messages from the guest ("Host function failed."). Host functions
// therefore return this sentinel on failure, and the guest-side wrappers rethrow it with the message.
const HOST_ERROR = '__hostError';

// The prelude:
// - redirects console methods into a buffer that is returned with the value, so the model sees its prints
//   (`console` itself is a non-writable guest global, but its methods are writable);
// - shadows each (frozen, non-enumerable) host group with a lexical wrapper that rethrows host errors.
const wrap = (code: string, groups: Record<string, string[]>) => {
  const shadows = Object.entries(groups)
    .map(([g, fns]) => `const ${g} = __wrapGroup(globalThis.${g}, ${JSON.stringify(fns)});`)
    .join(' ');
  const prelude = [
    '',
    'const __out = [];',
    "const __fmt = (v) => typeof v === 'string' ? v : (() => { try { return JSON.stringify(v); } catch { return String(v); } })();",
    "const __push = (...a) => { __out.push(a.map(__fmt).join(' ')); };",
    "for (const k of ['log', 'info', 'warn', 'error', 'debug', 'table']) console[k] = __push;",
    `const __wrapGroup = (g, names) => Object.fromEntries(names.map((k) => [k, (...a) => { const r = g[k](...a); if (r && typeof r === 'object' && typeof r.${HOST_ERROR} === 'string') throw new Error(r.${HOST_ERROR}); return r; }]));`,
    shadows,
    'try {',
    '  const __value = await (async () => {',
  ];
  const epilogue = [
    '  })();',
    '  return { ok: true, value: __value, logs: __out };',
    '} catch (e) {',
    "  return { ok: false, error: __where(e), logs: __out };",
    '}',
  ];
  // `run` reports guest frames as run.js:<line>; map the first one back to the model's own line numbers.
  const offset = prelude.length + 3; // user line 1 = source line prelude+2 (incl. __where), and run prepends 2 lines
  const where = `const __where = (e) => { if (!e || !e.message) return String(e); const m = /run\\.js:(\\d+):(\\d+)/.exec(e.stack || ''); const ln = m ? Number(m[1]) - ${offset} : 0; return e.name + ': ' + e.message + (ln > 0 ? ' (at line ' + ln + ')' : ''); };`;
  return [...prelude.slice(0, 1), where, ...prelude.slice(1), code, ...epilogue].join('\n');
};

export interface Sandbox {
  /** Runs one tool call; `signal` aborts it and its host calls, `timeoutMs` caps its wall-clock time. */
  run(code: string, opts?: { signal?: AbortSignal; timeoutMs?: number }): Promise<JsResult>;
}

const LIMITS = {
  timeoutMs: 120_000,
  cpuTimeoutMs: 60_000,
  memoryLimitBytes: 512 * 1024 * 1024,
  maxResultBytes: 4 * 1024 * 1024,
  maxBridgeRequests: 4096,
  maxHostFunctionOutputBytes: 32 * 1024 * 1024,
};

export function createSandbox(hostFunctions: HostFns): Sandbox {
  // Host failures become a sentinel value (see HOST_ERROR) so the guest sees the real message.
  const guarded: Record<string, Record<string, (...args: unknown[]) => Promise<unknown>>> = {};
  const groups: Record<string, string[]> = {};
  for (const [g, fns] of Object.entries(hostFunctions)) {
    guarded[g] = {};
    groups[g] = Object.keys(fns);
    for (const [k, f] of Object.entries(fns)) {
      guarded[g][k] = async (...args: unknown[]) => {
        try {
          return await f({ signal: getHostFunctionContext().abortSignal }, ...args);
        } catch (e: any) {
          return { [HOST_ERROR]: `${g}.${k}: ${e?.message ?? String(e)}` };
        }
      };
    }
  }
  const runner = createRunner({ syncHostFunctions: guarded, limits: LIMITS });
  return {
    async run(code, opts = {}) {
      const timeoutMs = Math.max(1, Math.ceil(Math.min(LIMITS.timeoutMs, opts.timeoutMs ?? LIMITS.timeoutMs)));
      try {
        const res = await runner.run<JsResult>({ source: wrap(code, groups), abortSignal: opts.signal, limits: { ...LIMITS, timeoutMs } });
        if (res.status !== 'completed') return { ok: false, error: `unexpected run status: ${res.status}`, logs: [] };
        return res.value;
      } catch (e: any) {
        // syntax errors, timeouts, aborts, memory limits, host function failures
        return { ok: false, error: `${e?.code ?? e?.name ?? 'Error'}: ${e?.message ?? String(e)}`, logs: [] };
      }
    },
  };
}

const isInside = (dir: string, p: string) => p === dir || p.startsWith(dir + path.sep);

/** Canonical path of `abs`, or of its nearest existing ancestor joined with the missing rest. */
async function canonical(abs: string): Promise<string> {
  try {
    return await realpath(abs);
  } catch (e: any) {
    if (e?.code !== 'ENOENT' || path.dirname(abs) === abs) throw e;
    return path.join(await canonical(path.dirname(abs)), path.basename(abs));
  }
}

/**
 * Workspace-confined file access: fs.read / fs.write / fs.list / fs.exists, paths relative to the workspace.
 * Confinement is checked on canonical paths, so symlinks (e.g. a shared node_modules) cannot lead outside.
 */
export function fsHost(root: string): Record<string, HostFn> {
  const base = path.resolve(root);
  const resolve = async (p: unknown) => {
    const abs = path.resolve(base, String(p ?? '.'));
    if (!isInside(base, abs) || !isInside(await canonical(base), await canonical(abs))) throw new Error(`path outside workspace: ${p}`);
    return abs;
  };
  const list = async (_: unknown, dir = '.'): Promise<string[]> => {
    const out: string[] = [];
    const walk = async (abs: string) => {
      for (const e of await readdir(abs, { withFileTypes: true })) {
        if (out.length >= 1000) return;
        if (e.name === 'node_modules' || e.name.startsWith('.') || e.isSymbolicLink()) continue;
        const full = path.join(abs, e.name);
        if (e.isDirectory()) await walk(full);
        else out.push(path.relative(base, full));
      }
    };
    await walk(await resolve(dir));
    return out.sort();
  };
  return {
    read: async (_, p: string) => readFile(await resolve(p), 'utf8'),
    write: async (_, p: string, text: unknown) => {
      const abs = await resolve(p);
      await mkdir(path.dirname(abs), { recursive: true });
      const s = typeof text === 'string' ? text : JSON.stringify(text, null, 2);
      await writeFile(abs, s);
      return `wrote ${Buffer.byteLength(s)} bytes to ${path.relative(base, abs)}`;
    },
    list,
    exists: async (_, p: string) => stat(await resolve(p)).then(() => true, () => false),
  };
}

export const FS_DOC = [
  '- fs.read(path) -> string',
  '- fs.write(path, text) -> string   (creates directories)',
  '- fs.list(dir = ".") -> string[]   (recursive, relative paths)',
  '- fs.exists(path) -> boolean',
  'Paths are relative to the task workspace.',
].join('\n');
