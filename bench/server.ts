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
    const mapped = Number(/^\s*\d+ B\s+(\d+) B\s+\d+ B\s+\d+\s+mapped file$/m.exec(out)?.[1] ?? 0);
    return { peakGB: peak / 2 ** 30, mappedGB: mapped / 2 ** 30, totalGB: (peak + mapped) / 2 ** 30 };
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
