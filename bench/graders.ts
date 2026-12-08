// Task workspaces, host functions and graders for the three bench sources.
// Model-written code (jest) and SQL run OS-isolated (see isolate.ts).
// Self-check against known-good answers: node bench/graders.ts
import { cp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type { HostFn } from '../harness/sandbox.ts';
import { runIsolated } from './isolate.ts';
import { AIDER_DIR, BIRD_DB_DIR, DATA, TASKS, type AiderTask, type BirdTask, type ChartTask } from './prepare.ts';

const SQL_EXEC = path.join(import.meta.dirname, 'sql-exec.ts');

// ---------------------------------------------------------------- answers
/** The text after the last `Answer:` marker (ChartQA asks for a final `Answer: …` line). */
export function extractAnswer(text: string): string | undefined {
  const m = [...text.matchAll(/answer\s*[:：]\s*(.+)/gi)].pop();
  return m?.[1].replace(/\*+/g, '').replace(/^["'`]+|["'`.]+$/g, '').trim();
}

const toNumber = (s: string): number | undefined => {
  const t = s.replace(/[,$€£%\s]/g, '').replace(/[a-z]+$/i, '');
  const frac = /^([-+]?\d*\.?\d+)\/(\d*\.?\d+)$/.exec(t); // "29/12"
  if (frac) return Number(frac[1]) / Number(frac[2]);
  return /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(t) ? Number(t) : undefined;
};
const norm = (s: string) => s.toLowerCase().replace(/[\s.]+$/g, '').replace(/\s+/g, ' ').trim();

/** ChartQA relaxed accuracy: numbers within 5% relative error, everything else exact after normalization. */
export function chartqaCorrect(pred: string | undefined, golds: string[]): boolean {
  if (pred === undefined) return false;
  return golds.some((g) => {
    const p = toNumber(pred), q = toNumber(g);
    if (p !== undefined && q !== undefined) return q === 0 ? p === 0 : Math.abs(p - q) / Math.abs(q) <= 0.05;
    return norm(pred) === norm(g);
  });
}

// ---------------------------------------------------------------- Aider polyglot JS
const practiceDir = (id: string) => path.join(AIDER_DIR, 'practice', id);
const enableAllTests = (spec: string) => spec.replace(/\bxtest\(/g, 'test(').replace(/\bxit\(/g, 'it(');

/** Copies an exercise into a fresh workspace, without .meta (reference solution) and .docs (goes into the prompt). */
export async function aiderWorkspace(t: AiderTask, ws: string) {
  await rm(ws, { recursive: true, force: true });
  await mkdir(ws, { recursive: true });
  const src = practiceDir(t.id);
  const hidden = ['.meta', '.docs'].map((d) => path.join(src, d));
  await cp(src, ws, { recursive: true, filter: (f) => !hidden.some((h) => f === h || f.startsWith(h + path.sep)) });
  await restoreSpecs(t, ws);
  await symlink(path.join(AIDER_DIR, 'node_modules'), path.join(ws, 'node_modules'));
  const docs = path.join(src, '.docs');
  const parts = [await readFile(path.join(docs, 'instructions.md'), 'utf8')];
  try { parts.push(await readFile(path.join(docs, 'instructions.append.md'), 'utf8')); } catch { /* optional */ }
  return parts.join('\n\n');
}

async function restoreSpecs(t: AiderTask, ws: string) {
  for (const f of t.test) await writeFile(path.join(ws, f), enableAllTests(await readFile(path.join(practiceDir(t.id), f), 'utf8')));
}

/** Runs the workspace's specs with model-written code confined to the workspace (no network, no reference solutions). */
export async function runJest(ws: string, o: { timeoutMs?: number; signal?: AbortSignal } = {}) {
  const jest = path.join(AIDER_DIR, 'node_modules/jest/bin/jest.js');
  const r = await runIsolated(process.execPath, [jest, '--rootDir', ws, '--ci', '--colors=false', '--watchman=false', '--runInBand', '--no-cache'], {
    cwd: ws, writable: [ws], hidden: [path.join(AIDER_DIR, 'practice')], timeoutMs: o.timeoutMs ?? 90_000, signal: o.signal,
  });
  // jest reports on stderr; console output of the code under test goes to stdout.
  const summary = r.ended !== 'exited' ? r.ended : /Tests:\s+(.*)/.exec(r.stderr)?.[1]?.trim() ?? 'no summary';
  return { pass: r.ended === 'exited' && r.code === 0, summary, out: r.stderr + r.stdout };
}

/** Host `jest.test()` for the agent: runs the (pristine) specs and reports the summary plus the failing details. */
export const aiderTestHost = (t: AiderTask, ws: string): HostFn => async ({ signal }) => {
  await restoreSpecs(t, ws);
  const r = await runJest(ws, { signal });
  if (r.pass) return `PASS (${r.summary})`;
  const body = r.out.replace(/\n\s*at .*(?=\n)/g, '').replace(/\n{3,}/g, '\n\n');
  return `FAIL (${r.summary})\n${body.length > 6000 ? body.slice(0, 6000) + '\n…' : body}`;
};

export async function gradeAider(t: AiderTask, ws: string) {
  await restoreSpecs(t, ws);
  const r = await runJest(ws);
  return { correct: r.pass, detail: r.summary };
}

// ---------------------------------------------------------------- BIRD (SQLite)
export const birdDb = (t: BirdTask) => path.join(BIRD_DB_DIR, `${t.db}.sqlite`);

export type SqlResult = { columns: string[]; rows: unknown[][]; truncated: boolean } | { error: string };

/** Runs one query against a read-only database in an isolated worker process. */
export async function sqlExec(db: string, query: string, o: { maxRows?: number; timeoutMs?: number; signal?: AbortSignal } = {}): Promise<SqlResult> {
  const timeoutMs = o.timeoutMs ?? 30_000;
  const r = await runIsolated(process.execPath, [SQL_EXEC, db, String(o.maxRows ?? 50)], { input: query, timeoutMs, signal: o.signal });
  if (r.ended === 'timeout') return { error: `query timed out after ${timeoutMs / 1000} s` };
  if (r.ended === 'aborted') return { error: 'query aborted' };
  try { return JSON.parse(r.stdout); } catch { return { error: (r.stderr || r.stdout).slice(0, 2000) || `sql worker exited with ${r.code}` }; }
}

/** Host `db.sql(query)` for the agent, on one task's database. */
export const birdSqlHost = (t: BirdTask): HostFn => ({ signal }, query) => sqlExec(birdDb(t), String(query), { signal });

/** The last ```sql fenced block (or, failing that, the last fenced block) in the final answer. */
export function extractSql(text: string): string | undefined {
  const blocks = [...text.matchAll(/```(\w*)\s*\n([\s\S]*?)```/g)];
  const sql = blocks.filter((b) => b[1].toLowerCase() === 'sql').pop() ?? blocks.pop();
  return sql?.[2].trim() || undefined;
}

/**
 * BIRD execution accuracy: result rows equal as sets, or as sequences when the question asks for an order.
 * Returns both comparisons so the detail can tell a wrong order from wrong rows.
 */
export function compareRows(pred: unknown[][], gold: unknown[][]) {
  const key = (rows: unknown[][]) => rows.map((r) => JSON.stringify(r));
  const p = key(pred), g = key(gold);
  const ps = new Set(p), gs = new Set(g);
  return {
    sameSet: ps.size === gs.size && [...gs].every((r) => ps.has(r)),
    sameSequence: p.length === g.length && p.every((r, i) => r === g[i]),
  };
}

export async function gradeBird(t: BirdTask, answer: string) {
  const pred = extractSql(answer);
  if (!pred) return { correct: false, detail: 'no sql block' };
  // Sequential: two concurrent readers on the same file can hit "database is locked".
  const g = await sqlExec(birdDb(t), t.sql, { maxRows: 1e6, timeoutMs: 60_000 });
  const p = await sqlExec(birdDb(t), pred, { maxRows: 1e6, timeoutMs: 60_000 });
  if ('error' in g) throw new Error(`gold SQL failed for ${t.id}: ${g.error}`);
  if ('error' in p) return { correct: false, detail: `pred error: ${p.error.slice(0, 200)}` };
  const m = compareRows(p.rows, g.rows);
  const correct = t.ordered ? m.sameSequence : m.sameSet;
  const order = t.ordered && m.sameSet && !m.sameSequence ? ', same rows in the wrong order' : '';
  return { correct, detail: `${p.rows.length} rows vs gold ${g.rows.length}${order}` };
}

// ---------------------------------------------------------------- self-check
if (import.meta.main) {
  const load = async (f: string) => JSON.parse(await readFile(path.join(TASKS, f), 'utf8'));
  const ok = (cond: boolean, msg: string) => { console.log(`${cond ? 'ok  ' : 'FAIL'} ${msg}`); if (!cond) process.exitCode = 1; };

  ok(chartqaCorrect('13%', ['12']) === false && chartqaCorrect('12.3%', ['12']) && chartqaCorrect('12.5', ['12.0']) && chartqaCorrect('Yes', ['yes']) && chartqaCorrect('73/60', ['1.216666667']), 'chartqa relaxed match');
  ok(extractAnswer('blah\n**Answer:** 42.') === '42', 'chartqa answer extraction');
  const chart = await load('chartqa.json').catch(() => undefined);
  for (const t of (chart?.tasks ?? []) as ChartTask[]) ok(chartqaCorrect(extractAnswer(`Answer: ${t.answers[0]}`), t.answers), `chartqa gold ${t.id}`);

  const aider = await load('aider.json').catch(() => undefined);
  for (const t of (aider ? [aider.smoke, ...aider.tasks] : []) as AiderTask[]) {
    const ws = path.join(DATA, 'selfcheck', t.id);
    await aiderWorkspace(t, ws);
    const stub = await gradeAider(t, ws);
    await cp(path.join(practiceDir(t.id), t.example[0]), path.join(ws, t.solution[0]));
    const gold = await gradeAider(t, ws);
    ok(!stub.correct && gold.correct, `aider ${t.id}: stub ${stub.detail} / proof ${gold.detail}`);
  }

  const bird = await load('bird.json').catch(() => undefined);
  for (const t of (bird?.tasks ?? []) as BirdTask[]) {
    const gold = await gradeBird(t, '```sql\n' + t.sql + '\n```');
    const wrong = await gradeBird(t, '```sql\nSELECT 1 WHERE 0\n```');
    ok(gold.correct && !wrong.correct, `bird ${t.id} (${t.db}, ${t.difficulty}${t.ordered ? ', ordered' : ''}): ${gold.detail}`);
  }
  await rm(path.join(DATA, 'selfcheck'), { recursive: true, force: true });
}
