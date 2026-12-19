// Server lifecycle and memory accounting shared by bench/run.ts and bench/probe.ts.
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import { readFile } from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');

export function readArgsFile(file: string): Promise<string[]> {
  return readFile(file, 'utf8').then((s) => s.split('\n').map((l) => l.replace(/#.*/, '').trim()).filter(Boolean).flatMap((l) => l.split(/\s+/)));
}

export const configArgs = (config: string) => readArgsFile(path.join(ROOT, 'configs', `${config}.args`));

/** Server launchers by engine; a config picks one with `--engine <name>` (default llama.cpp). */
const ENGINES: Record<string, (args: string[]) => { bin: string; args: string[] }> = {
  'llama.cpp': (args) => ({ bin: process.env.LLAMA_SERVER ?? 'llama-server', args }),
  'llama.cpp-b13504': (args) => ({ bin: path.join(ROOT, 'scripts/glimmer/llama.sh'), args }),
  'muse-inference': (args) => ({ bin: path.join(ROOT, 'scripts/glimmer/muse.sh'), args }),
  // Python standard library only; the engine itself is build/libinkling_metal4.dylib (make in the submodule).
  'inkling-metal4': (args) => ({
    bin: process.env.PYTHON ?? path.join(ROOT, '.venv/bin/python'),
    args: [path.join(ROOT, 'engines/inkling-metal4/scripts/metal4_server.py'), ...args],
  }),
};

/** The command for a config's server args: `--engine` is consumed here, the rest goes to the server. */
export function serverCommand(args: string[]) {
  const at = args.lastIndexOf('--engine');
  const engine = at >= 0 ? args[at + 1] : 'llama.cpp';
  const launch = ENGINES[engine];
  if (!launch) throw new Error(`unknown --engine ${engine}; known: ${Object.keys(ENGINES).join(', ')}`);
  return { engine, ...launch(args.filter((_, i) => at < 0 || (i !== at && i !== at + 1))) };
}

const accepts = (port: number) => new Promise<boolean>((resolve) => {
  const s = net.connect(port, '127.0.0.1');
  s.once('connect', () => { s.destroy(); resolve(true); });
  s.once('error', () => resolve(false));
});

export interface ManagedServer { proc: ChildProcess; memoryPid: number; url: string; loadMs: number }

function modelPid(engine: string, pid: number) {
  if (engine !== 'muse-inference') return pid;
  const worker = Number(execFileSync('pgrep', ['-P', String(pid), '-f', '/muse_glimmer_batching_worker'], { encoding: 'utf8' }));
  if (!Number.isInteger(worker) || worker <= 0) throw new Error(`expected one Glimmer worker under pid ${pid}`);
  return worker;
}

/**
 * Starts the server of configs/<config>.args plus `extraArgs` (later flags win) and waits for /health.
 * The port must be free beforehand and the process alive afterwards, so the healthy server is this one.
 */
export async function startServer(config: string, port: number, logFile: string, extraArgs: string[] = []): Promise<ManagedServer> {
  if (await accepts(port)) throw new Error(`port ${port} is already in use; stop that server or pick another --port`);
  const { engine, bin, args } = serverCommand([...(await configArgs(config)), ...extraArgs, '--port', String(port)]);
  const log = createWriteStream(logFile);
  log.write(`# ${bin} ${args.join(' ')}\n`);
  const proc = spawn(bin, args, { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
  proc.stdout!.pipe(log, { end: false });
  proc.stderr!.pipe(log, { end: false });
  const exited = () => proc.exitCode !== null || proc.signalCode !== null;
  const url = `http://127.0.0.1:${port}`;
  const t0 = Date.now();
  while (Date.now() - t0 < 10 * 60_000) {
    if (exited()) throw new Error(`${bin} exited (${proc.exitCode ?? proc.signalCode}); see ${logFile}`);
    const healthy = await fetch(`${url}/health`, { signal: AbortSignal.timeout(5000) }).then((r) => r.ok, () => false);
    if (healthy && !exited()) {
      try {
        return { proc, memoryPid: modelPid(engine, proc.pid!), url, loadMs: Date.now() - t0 };
      } catch (error) {
        await stopServer(proc);
        throw error;
      }
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  await stopServer(proc);
  throw new Error(`${bin} did not become healthy within 10 min; see ${logFile}`);
}

export async function stopServer(proc: ChildProcess) {
  if (proc.exitCode !== null || proc.signalCode !== null) return;
  const done = new Promise((r) => proc.once('exit', r));
  proc.kill('SIGINT');
  await Promise.race([done, new Promise((r) => setTimeout(r, 15_000).unref())]);
  if (proc.exitCode === null && proc.signalCode === null) proc.kill('SIGKILL');
}

/**
 * Process memory from `footprint`, in GiB: the peak dirty footprint (KV, compute buffers, heap) and the
 * resident mapped files (the model) at the time of the call. Their sum estimates the process total;
 * the two need not peak together.
 */
export function processMemory(pid: number) {
  try {
    const out = execFileSync('footprint', ['-p', String(pid), '-f', 'bytes'], { encoding: 'utf8' });
    const peak = Number(/phys_footprint_peak:\s*(\d+)/.exec(out)?.[1] ?? 0);
    const mapped = Number(/^\s*\d+ B\s+(\d+) B\s+\d+ B\s+\d+\s+mapped file$/m.exec(out)?.[1] ?? 0);
    return { dirtyPeakGiB: peak / 2 ** 30, mappedGiB: mapped / 2 ** 30, estimateGiB: (peak + mapped) / 2 ** 30 };
  } catch { return undefined; }
}

/**
 * Metal memory from the breakdown llama-server prints on exit (needs `-lv 4`), in MiB.
 * model/context/compute are the target model's; `other` (llama.cpp's "unaccounted") holds the drafter
 * and the mmproj. `used` = device total - free, i.e. everything this process allocated on MTL0.
 */
export async function bufferSummary(logFile: string) {
  const log = await readFile(logFile, 'utf8');
  const rows = [...log.matchAll(/- MTL0 \(.*?\)\s*\|\s*(\d+) = (\d+) \+ \((\d+) = (\d+) \+\s*(\d+) \+\s*(\d+)\) \+\s*(-?\d+)/g)];
  const m = rows.at(-1)?.slice(1).map(Number);
  return {
    usedMiB: m ? m[0] - m[1] : undefined,
    modelMiB: m?.[3], contextMiB: m?.[4], computeMiB: m?.[5], otherMiB: m?.[6],
    splits: Math.max(0, ...[...log.matchAll(/splits = (\d+)/g)].map((x) => Number(x[1]))),
  };
}

/** The memory columns of results/*.csv. */
export function memoryColumns(mem: ReturnType<typeof processMemory>, bufs: Awaited<ReturnType<typeof bufferSummary>> | undefined) {
  return {
    footprint_est_gib: mem ? +mem.estimateGiB.toFixed(2) : '', dirty_peak_gib: mem ? +mem.dirtyPeakGiB.toFixed(2) : '',
    mtl_used_mib: bufs?.usedMiB ?? '', model_mib: bufs?.modelMiB ?? '', context_mib: bufs?.contextMiB ?? '',
    compute_mib: bufs?.computeMiB ?? '', other_mib: bufs?.otherMiB ?? '',
  };
}
