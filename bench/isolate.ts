// Runs untrusted commands (model-written code under jest, model-written SQL) in a macOS sandbox:
// no network, writes only inside `writable` plus a private TMPDIR, no reads of `hidden` paths.
// The child gets its own process group, so a timeout or abort also kills anything it spawned.
import { spawn } from 'node:child_process';
import { mkdtemp, realpath, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

export interface IsolatedRun {
  /** Exit code, or null when killed. */
  code: number | null;
  stdout: string;
  stderr: string;
  ended: 'exited' | 'timeout' | 'aborted';
}

export interface IsolateOptions {
  cwd?: string;
  input?: string;
  /** Directories the command may write to (besides its TMPDIR). */
  writable?: string[];
  /** Paths the command may not read, e.g. reference solutions. */
  hidden?: string[];
  timeoutMs: number;
  signal?: AbortSignal;
}

const SANDBOX_EXEC = '/usr/bin/sandbox-exec';
const MAX_OUTPUT = 64 << 20;

// Paths go in as -D parameters, so they need no quoting inside the profile.
const profile = (writable: number, hidden: number) => [
  '(version 1)',
  '(allow default)',
  '(deny network*)',
  '(deny file-write*)',
  `(allow file-write* (subpath "/dev")${Array.from({ length: writable }, (_, i) => ` (subpath (param "W${i}"))`).join('')})`,
  ...Array.from({ length: hidden }, (_, i) => `(deny file-read* (subpath (param "H${i}")))`),
].join('');

export async function runIsolated(cmd: string, args: string[], o: IsolateOptions): Promise<IsolatedRun> {
  const tmp = await mkdtemp(path.join(os.tmpdir(), 'wrinkling-'));
  try {
    // The sandbox matches canonical paths (e.g. /private/var for /var).
    const writable = await Promise.all([tmp, ...(o.writable ?? [])].map((p) => realpath(p)));
    const hidden = await Promise.all((o.hidden ?? []).map((p) => realpath(p)));
    const params = [...writable.flatMap((p, i) => ['-D', `W${i}=${p}`]), ...hidden.flatMap((p, i) => ['-D', `H${i}=${p}`])];
    const child = spawn(SANDBOX_EXEC, [...params, '-p', profile(writable.length, hidden.length), cmd, ...args], {
      cwd: o.cwd,
      env: { ...process.env, TMPDIR: writable[0] },
      stdio: ['pipe', 'pipe', 'pipe'],
      detached: true,
    });
    let ended: IsolatedRun['ended'] = 'exited';
    const kill = (why: IsolatedRun['ended']) => {
      if (child.exitCode !== null || child.signalCode !== null) return;
      ended = why;
      try { process.kill(-child.pid!, 'SIGKILL'); } catch { child.kill('SIGKILL'); }
    };
    const timer = setTimeout(() => kill('timeout'), o.timeoutMs);
    const onAbort = () => kill('aborted');
    if (o.signal?.aborted) onAbort();
    o.signal?.addEventListener('abort', onAbort, { once: true });
    const collect = (s: NodeJS.ReadableStream) => {
      let out = '';
      s.setEncoding('utf8');
      s.on('data', (d: string) => { if (out.length < MAX_OUTPUT) out += d; });
      return () => out;
    };
    const stdout = collect(child.stdout!), stderr = collect(child.stderr!);
    child.stdin!.on('error', () => {}); // the child may exit before reading its input
    child.stdin!.end(o.input ?? '');
    const code = await new Promise<number | null>((resolve, reject) => {
      child.once('error', reject);
      child.once('close', (c) => resolve(c));
    }).finally(() => {
      clearTimeout(timer);
      o.signal?.removeEventListener('abort', onAbort);
    });
    // Reap anything the command left running in its group.
    try { process.kill(-child.pid!, 'SIGKILL'); } catch { /* group already gone */ }
    return { code, stdout: stdout(), stderr: stderr(), ended };
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}
