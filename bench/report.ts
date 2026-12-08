// Prints results/*.csv as compact markdown tables.
//   node bench/report.ts probe [--note substring]     decode probe: mean tok/s and acceptance per config+args, by depth
//   node bench/report.ts smoke|full [--note substring]
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

const ROOT = path.resolve(import.meta.dirname, '..');
const { values, positionals } = parseArgs({ allowPositionals: true, options: { note: { type: 'string', default: '' } } });
const which = positionals[0] ?? 'probe';

function parseCsv(text: string) {
  const [head, ...lines] = text.trim().split('\n');
  const keys = head.split(',');
  return lines.map((l) => {
    const vals = [...l.matchAll(/("(?:[^"]|"")*"|[^,]*)(,|$)/g)].map((m) => m[1].replace(/^"|"$/g, '').replace(/""/g, '"'));
    return Object.fromEntries(keys.map((k, i) => [k, vals[i] ?? '']));
  });
}
const rows = parseCsv(await readFile(path.join(ROOT, 'results', `${which}.csv`), 'utf8')).filter((r) => (r.note ?? '').includes(values.note!));
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '');
const label = (r: Record<string, string>) => `${r.config}${r.args ? ` \`${r.args}\`` : ''}`;

if (which === 'probe') {
  const groups = new Map<string, Record<string, string>[]>();
  for (const r of rows.filter((r) => r.mode === 'decode')) groups.set(label(r), [...(groups.get(label(r)) ?? []), r]);
  const depths = [...new Set(rows.filter((r) => r.mode === 'decode').map((r) => Number(r.depth)))].sort((a, b) => a - b);
  if (depths.length) console.log(`| config | ${depths.map((d) => `tok/s @${d / 1024}K | acc @${d / 1024}K`).join(' | ')} | effort |`);
  if (depths.length) console.log(`|---|${depths.map(() => '---:|---:').join('|')}|---|`);
  for (const [k, rs] of groups) {
    const cells = depths.flatMap((d) => {
      const at = rs.filter((r) => Number(r.depth) === d);
      return [fmt(mean(at.map((r) => Number(r.tg_tps)))), fmt(mean(at.filter((r) => r.draft_acc !== '').map((r) => Number(r.draft_acc))), 2)];
    });
    console.log(`| ${k} | ${cells.join(' | ')} | ${[...new Set(rs.map((r) => r.kind.split('/')[1] ?? 'none'))].join(',')} |`);
  }
  for (const r of rows.filter((r) => r.mode === 'fit')) {
    console.log(`fit ${label(r)} ctx ${r.ctx}: filled ${r.depth}, needle ${r.needle}, prefill ${r.pp_tps} tok/s, Metal ${r.mtl_used_mib} MiB, footprint ${r.mem_gb} GB`);
  }
} else {
  console.log('| date | config | pass | ChartQA | BIRD | Aider | total s | median s | gen tok | tok/s | acc | Metal MiB | note |');
  console.log('|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|');
  for (const r of rows) {
    console.log(`| ${r.date.slice(0, 16)} | ${label(r)} | ${r.correct}/${r.tasks} | ${r.chartqa} | ${r.bird} | ${r.aider} | ${r.total_s} | ${r.median_s} | ${r.gen_tok} | ${r.gen_tps} | ${r.draft_acc} | ${r.mtl_used_mib} | ${r.note} |`);
  }
}
