// Rebuilds results/<suite>.csv from the run directories of its rows (runs/<config>/<suite>-<date>/),
// e.g. after a grader or summary fix. --regrade re-grades every task from its saved workspace and answer
// and rewrites the run's results.jsonl; otherwise only the summary columns are recomputed.
//   node bench/summarize.ts --suite full [--regrade]
import { existsSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { readCsv, writeCsv } from './csv.ts';
import { SUITES, gradeRun, loadSuite, type Suite, type TaskRow } from './suite.ts';
import { SUMMARY_KEYS, pickSummary, taskColumns, type Summary } from './summary.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const { values } = parseArgs({ options: { suite: { type: 'string' }, regrade: { type: 'boolean', default: false } } });
if (!(SUITES as readonly string[]).includes(values.suite ?? '')) { console.error(`--suite must be one of ${SUITES.join(', ')}`); process.exit(2); }
const suite = values.suite as Suite;
const csv = path.join(ROOT, 'results', `${suite}.csv`);
const tasks = values.regrade ? await loadSuite(suite) : [];

const out: Summary[] = [];
for (const entry of await readCsv(csv)) {
  const dir = path.join(ROOT, 'runs', entry.config, `${suite}-${entry.date}`);
  if (!existsSync(path.join(dir, 'summary.json'))) throw new Error(`no summary.json in ${path.relative(ROOT, dir)}`);
  const recorded: Summary = JSON.parse(await readFile(path.join(dir, 'summary.json'), 'utf8'));
  let rows: TaskRow[] = (await readFile(path.join(dir, 'results.jsonl'), 'utf8')).trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
  if (values.regrade) {
    const regraded: TaskRow[] = [];
    for (const row of rows) { // sequential: graders share databases and CPU
      if (row.outcome === 'setup_failed') { regraded.push(row); continue; }
      const t = tasks.find((x) => x.id === row.id);
      if (!t) throw new Error(`${row.id} (${path.relative(ROOT, dir)}) is not in the current ${suite} suite`);
      const { id: _id, kind: _kind, outcome: _outcome, correct: _correct, detail: _detail, ...agent } = row;
      const g = await gradeRun(t, path.join(dir, row.id, 'ws'), agent);
      if (g.correct !== row.correct) console.error(`${path.relative(ROOT, dir)} ${row.id}: ${row.correct ? 'PASS' : 'FAIL'} -> ${g.correct ? 'PASS' : 'FAIL'} (${g.detail})`);
      regraded.push(g);
    }
    rows = regraded;
    await writeFile(path.join(dir, 'results.jsonl'), rows.map((r) => JSON.stringify(r) + '\n').join(''));
  }
  const summary = pickSummary({ ...recorded, ...taskColumns(rows, Number(recorded.tasks)) });
  await writeFile(path.join(dir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  out.push(summary);
}
await writeCsv(csv, SUMMARY_KEYS, out);
console.error(`rebuilt ${path.relative(ROOT, csv)} from ${out.length} run(s)`);
