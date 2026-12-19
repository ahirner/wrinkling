// Prints results/*.csv as compact markdown tables.
//   node bench/report.ts probe [--note substring]     decode probe: mean tok/s and acceptance per config, args and effort, by depth
//   node bench/report.ts smoke|full [--note substring]    runs ranked by total time plus 10 min per task short of the top score
import path from 'node:path';
import { parseArgs } from 'node:util';
import { readCsv } from './csv.ts';
import { KINDS } from './suite.ts';
import { penalizedSeconds } from './summary.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const { values, positionals } = parseArgs({ allowPositionals: true, options: { note: { type: 'string', default: '' } } });
const which = positionals[0] ?? 'probe';
if (!['probe', 'smoke', 'full'].includes(which)) { console.error('usage: node bench/report.ts probe|smoke|full [--note substring]'); process.exit(2); }

const rows = (await readCsv(path.join(ROOT, 'results', `${which}.csv`))).filter((r) => r.note.includes(values.note!));
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '');
const label = (r: Record<string, string>) => `${r.config}${r.args ? ` \`${r.args}\`` : ''}`;
const table = (head: string[], align: string[], body: string[][]) =>
  [head, align, ...body].map((cells) => `| ${cells.join(' | ')} |`).join('\n');

if (which === 'probe') {
  const decode = rows.filter((r) => r.mode === 'decode');
  const groups = Map.groupBy(decode, (r) => `${label(r)}\u0000${r.effort}`);
  const depths = [...new Set(decode.map((r) => Number(r.depth)))].sort((a, b) => a - b);
  if (depths.length) {
    console.log(table(
      ['config', 'effort', ...depths.flatMap((d) => [`tok/s @${d / 1024}K`, `acc @${d / 1024}K`])],
      ['---', '---', ...depths.flatMap(() => ['---:', '---:'])],
      [...groups.values()].map((rs) => [label(rs[0]), rs[0].effort, ...depths.flatMap((d) => {
        const at = rs.filter((r) => Number(r.depth) === d);
        return [fmt(mean(at.map((r) => Number(r.tg_tps)))), fmt(mean(at.filter((r) => r.draft_acc !== '').map((r) => Number(r.draft_acc))), 2)];
      })]),
    ));
  }
  for (const r of rows.filter((r) => r.mode === 'fit')) {
    console.log(`fit ${label(r)} ctx ${r.ctx}: filled ${r.depth}, needle ${r.needle}, prefill ${r.pp_tps} tok/s, decode ${r.tg_tps} tok/s, ${r.mtl_used_mib ? `Metal ${r.mtl_used_mib} MiB, ` : ''}process est. ${r.footprint_est_gib} GiB`);
  }
} else {
  const kinds = KINDS.filter((k) => rows.some((r) => r[k]));
  const topCorrect = Math.max(...rows.map((r) => Number(r.correct)));
  const ranked = rows
    .map((r) => ({ r, rankS: penalizedSeconds(Number(r.total_s), Number(r.correct), topCorrect) }))
    .sort((a, b) => a.rankS - b.rankS);
  console.log(table(
    ['date', 'config', 'effort', 'status', 'pass', 'ranked min', ...kinds, 'vision', 'timeouts', 'total s', 'median s', 'gen tok', 'tok/s', 'acc', 'process GiB (est.)', 'Metal MiB', 'note'],
    ['---', '---', '---', '---', '---:', '---:', ...kinds.map(() => '---'), '---', ...Array(8).fill('---:'), '---'],
    ranked.map(({ r, rankS }) => [
      r.date.slice(0, 16), label(r), r.effort, r.status, `${r.correct}/${r.tasks}`, fmt(rankS / 60), ...kinds.map((k) => r[k]), r.vision,
      r.timeouts, r.total_s, r.median_s, r.gen_tok, r.gen_tps, r.draft_acc, r.footprint_est_gib, r.mtl_used_mib, r.note,
    ]),
  ));
}
