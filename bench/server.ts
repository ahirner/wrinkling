// llama-server lifecycle and memory accounting shared by bench/run.ts and bench/probe.ts.
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');

export function readArgsFile(file: string): Promise<string[]> {
  return readFile(file, 'utf8').then((s) => s.split('\n').map((l) => l.replace(/#.*/, '').trim()).filter(Boolean).flatMap((l) => l.split(/\s+/)));
}

export async function startServer(config: string, port: number, logFile: string, extraArgs: string[] = []) {
  const args = [...(await readArgsFile(path.join(ROOT, 'configs', `${config}.args`))), ...extraArgs, '--port', String(port)];
  const bin = process.env.LLAMA_SERVER ?? 'llama-server';
  const log = createWriteStream(logFile);
  log.write(`# ${bin} ${args.join(' ')}\n`);
  const proc = spawn(bin, args, { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
  proc.stdout!.pipe(log, { end: false });
  proc.stderr!.pipe(log, { end: false });
  const url = `http://127.0.0.1:${port}`;
  const t0 = Date.now();
  while (Date.now() - t0 < 10 * 60_000) {
    if (proc.exitCode !== null) throw new Error(`llama-server exited with ${proc.exitCode}; see ${logFile}`);
    try { if ((await fetch(`${url}/health`)).ok) return { proc, url, loadMs: Date.now() - t0 }; } catch { /* not up yet */ }
    await new Promise((r) => setTimeout(r, 1000));
  }
  proc.kill('SIGKILL');
  throw new Error('llama-server did not become healthy within 10 min');
}

export async function stopServer(proc: ChildProcess) {
  if (proc.exitCode !== null) return;
  const done = new Promise((r) => proc.once('exit', r));
  proc.kill('SIGINT');
  await Promise.race([done, new Promise((r) => setTimeout(r, 15_000))]);
  if (proc.exitCode === null) proc.kill('SIGKILL');
}

/** Peak dirty footprint (KV, compute buffers, heap) plus resident mmapped files (the model). */
export function footprintGB(pid: number) {
  try {
    const out = execFileSync('footprint', ['-p', String(pid), '-f', 'bytes'], { encoding: 'utf8' });
    const peak = Number(/phys_footprint_peak:\s*(\d+)/.exec(out)?.[1] ?? 0);
    const mapped = Number(/^\s*\d+\s+(\d+)\s+\d+\s+\d+\s+mapped file$/m.exec(out)?.[1] ?? 0);
    return { peakGB: peak / 2 ** 30, mappedGB: mapped / 2 ** 30, totalGB: (peak + mapped) / 2 ** 30 };
  } catch { return undefined; }
}

/** Buffer sizes from the llama.cpp log (MiB): model weights, KV/recurrent state, compute. */
export async function bufferSummary(logFile: string) {
  const log = await readFile(logFile, 'utf8');
  const sum = (re: RegExp) => [...log.matchAll(re)].reduce((a, m) => a + Number(m[1]), 0);
  return {
    modelMiB: sum(/MTL0(?:_Mapped)? model buffer size =\s*([\d.]+) MiB/g),
    kvMiB: sum(/MTL0 (?:KV|RS) buffer size =\s*([\d.]+) MiB/g),
    computeMiB: sum(/sched_reserve:\s+MTL0 compute buffer size =\s*([\d.]+) MiB/g),
    cpuComputeMiB: sum(/sched_reserve:\s+CPU compute buffer size =\s*([\d.]+) MiB/g),
    splits: Math.max(0, ...[...log.matchAll(/splits = (\d+)/g)].map((m) => Number(m[1]))),
  };
}
