// Task workspaces, host functions and graders for the three bench sources.
// Self-check against known-good answers: node bench/graders.ts
import { execFile } from 'node:child_process';
import { cp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { AIDER_DIR, BIRD_DB_DIR, DATA, TASKS, type AiderTask, type BirdTask, type ChartTask } from './prepare.ts';

const SQL_EXEC = path.join(import.meta.dirname, 'sql-exec.ts');

function run(cmd: string, args: string[], opts: { cwd?: string; input?: string; timeoutMs: number }) {
  return new Promise<{ code: number | null; out: string; timedOut: boolean }>((resolve) => {
    const child = execFile(cmd, args, { cwd: opts.cwd, timeout: opts.timeoutMs, maxBuffer: 256 << 20, killSignal: 'SIGKILL' }, (err: any, stdout, stderr) => {
      resolve({ code: err ? (typeof err.code === 'number' ? err.code : null) : 0, out: stdout + stderr, timedOut: !!err?.killed });
    });
    if (opts.input !== undefined) child.stdin!.end(opts.input);
  });
}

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

export async function runJest(ws: string, timeoutMs = 90_000) {
  const r = await run(process.execPath, [path.join(AIDER_DIR, 'node_modules/jest/bin/jest.js'), '--rootDir', ws, '--ci', '--colors=false', '--watchman=false'], { cwd: ws, timeoutMs });
  const summary = /Tests:\s+(.*)/.exec(r.out)?.[1]?.trim() ?? (r.timedOut ? 'timed out' : 'no summary');
  return { pass: r.code === 0, summary, out: r.out };
}

/** Host `test()` for the agent: runs the (pristine) specs and reports the summary plus the failing details. */
export const aiderTestHost = (t: AiderTask, ws: string) => async () => {
  await restoreSpecs(t, ws);
  const r = await runJest(ws);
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

export async function sqlExec(db: string, query: string, maxRows = 50, timeoutMs = 30_000): Promise<{ columns?: string[]; rows?: unknown[][]; truncated?: boolean; error?: string }> {
  const r = await run(process.execPath, [SQL_EXEC, db, String(maxRows)], { input: String(query), timeoutMs });
  if (r.timedOut) return { error: `query timed out after ${timeoutMs / 1000} s` };
  try { return JSON.parse(r.out); } catch { return { error: r.out.slice(0, 2000) }; }
}

/** The last ```sql fenced block (or, failing that, the last fenced block) in the final answer. */
export function extractSql(text: string): string | undefined {
  const blocks = [...text.matchAll(/```(\w*)\s*\n([\s\S]*?)```/g)];
  const sql = blocks.filter((b) => b[1].toLowerCase() === 'sql').pop() ?? blocks.pop();
  return sql?.[2].trim() || undefined;
}

/** BIRD execution accuracy: the predicted and gold result rows are equal as sets. */
export async function gradeBird(t: BirdTask, answer: string) {
  const pred = extractSql(answer);
  if (!pred) return { correct: false, detail: 'no sql block' };
  // Sequential: two concurrent readers on the same file can hit "database is locked".
  const g = await sqlExec(birdDb(t), t.sql, 1e6, 60_000);
  const p = await sqlExec(birdDb(t), pred, 1e6, 60_000);
  if (g.error) throw new Error(`gold SQL failed for ${t.id}: ${g.error}`);
  if (p.error) return { correct: false, detail: `pred error: ${p.error.slice(0, 200)}` };
  const set = (rows: unknown[][]) => new Set(rows.map((r) => JSON.stringify(r)));
  const ps = set(p.rows!), gs = set(g.rows!);
  const correct = ps.size === gs.size && [...gs].every((r) => ps.has(r));
  return { correct, detail: `${p.rows!.length} rows vs gold ${g.rows!.length}` };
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
    ok(gold.correct && !wrong.correct, `bird ${t.id} (${t.db}, ${t.difficulty}): ${gold.detail}`);
  }
  await rm(path.join(DATA, 'selfcheck'), { recursive: true, force: true });
}
