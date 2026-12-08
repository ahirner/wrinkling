// Bench task definitions: prompt, host APIs, time cap and grader per source, and suite selection.
// A new source needs a manifest (prepare.ts), a grader (graders.ts), a task factory here and an entry in KINDS.
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import type { AgentResult } from '../harness/agent.ts';
import { FS_DOC, fsHost, type HostFns } from '../harness/sandbox.ts';
import { aiderTestHost, aiderWorkspace, birdSqlHost, chartqaCorrect, extractAnswer, gradeAider, gradeBird } from './graders.ts';
import { DATA, TASKS, type AiderTask, type BirdTask, type ChartTask } from './prepare.ts';

export const KINDS = ['chartqa', 'bird', 'aider'] as const;
export type Kind = (typeof KINDS)[number];
export const SUITES = ['smoke', 'full'] as const;
export type Suite = (typeof SUITES)[number];

export interface Grade { correct: boolean; detail: string }

export interface BenchTask {
  id: string;
  kind: Kind;
  capMs: number;
  setup(ws: string): Promise<{ prompt: string; images?: string[]; host: HostFns; apiDoc: string }>;
  grade(ws: string, answer: string): Promise<Grade>;
}

/** One task's record in results.jsonl. `outcome` tells model failures from harness failures. */
export type TaskRow = SetupFailedRow | RanRow;
type SetupFailedRow = { id: string; kind: Kind; outcome: 'setup_failed' } & Grade;
type RanRow = { id: string; kind: Kind; outcome: 'graded' | 'grader_failed' } & Grade & AgentResult;

export const chartTask = (t: ChartTask, capMs = 3 * 60_000): BenchTask => ({
  id: t.id, kind: 'chartqa', capMs,
  async setup(ws) {
    return {
      prompt: `${t.question}\n\nAnswer from the chart image. Use the js tool for any arithmetic. End your reply with a line \`Answer: <answer>\`, where <answer> is a single number (no units, no % sign) or a short phrase.`,
      images: [path.join(DATA, t.image)],
      host: { fs: fsHost(ws) }, apiDoc: FS_DOC,
    };
  },
  async grade(_ws, answer) {
    const a = extractAnswer(answer);
    return { correct: chartqaCorrect(a, t.answers), detail: `${JSON.stringify(a)} vs ${JSON.stringify(t.answers)}` };
  },
});

const aiderTask = (t: AiderTask, capMs = 10 * 60_000): BenchTask => ({
  id: `aider-${t.id}`, kind: 'aider', capMs,
  async setup(ws) {
    const instructions = await aiderWorkspace(t, ws);
    return {
      prompt: [
        instructions,
        `Use the above instructions to modify the supplied files: ${t.solution.join(', ')}`,
        "Don't change the names of existing functions or classes, as they may be referenced from other code like unit tests, etc.",
        "Only use standard libraries, don't suggest installing any packages.",
        `The unit tests are in ${t.test.join(', ')}; call jest.test() to run them. Reply with a one-line summary when you are done.`,
      ].join('\n\n'),
      host: { fs: fsHost(ws), jest: { test: aiderTestHost(t, ws) } },
      apiDoc: `${FS_DOC}\n- jest.test() -> string   (runs the unit tests: "PASS (...)" or "FAIL (...)" plus failure details)`,
    };
  },
  grade: (ws) => gradeAider(t, ws),
});

const birdTask = (t: BirdTask, capMs = 6 * 60_000): BenchTask => ({
  id: t.id, kind: 'bird', capMs,
  async setup(ws) {
    return {
      prompt: [
        `SQLite database \`${t.db}\`.`,
        `Question: ${t.question}`,
        t.evidence ? `Evidence: ${t.evidence}` : '',
        'Explore the schema and data with db.sql(), and check that your query returns what the question asks for (only the requested columns).',
        'Reply with the final SQL query in a ```sql code block; it is graded by comparing its result rows with those of a reference query.',
      ].filter(Boolean).join('\n'),
      host: { fs: fsHost(ws), db: { sql: birdSqlHost(t) } },
      apiDoc: `${FS_DOC}\n- db.sql(query) -> {columns, rows, truncated} | {error}   (read-only SQLite, first 50 rows)`,
    };
  },
  grade: (_ws, answer) => gradeBird(t, answer),
});

const loadManifest = async (file: string) => JSON.parse(await readFile(path.join(TASKS, file), 'utf8'));

/** ChartQA question for the smoke suite's vision preflight. */
export const VISION_PREFLIGHT_ID = 'chartqa-584';
export async function visionPreflightTask(): Promise<BenchTask> {
  const t = ((await loadManifest('chartqa.json')).tasks as ChartTask[]).find((x) => x.id === VISION_PREFLIGHT_ID);
  if (!t) throw new Error(`${VISION_PREFLIGHT_ID} missing from bench/tasks/chartqa.json`);
  return chartTask(t);
}

/** Tasks of a suite in run order; `full` is filtered to `kinds`. */
export async function loadSuite(suite: Suite, kinds: readonly Kind[] = KINDS): Promise<BenchTask[]> {
  const aider = await loadManifest('aider.json');
  if (suite === 'smoke') return [aiderTask(aider.smoke, 5 * 60_000)];
  const out: BenchTask[] = [];
  if (kinds.includes('chartqa')) out.push(...(await loadManifest('chartqa.json')).tasks.map((t: ChartTask) => chartTask(t)));
  if (kinds.includes('bird')) out.push(...(await loadManifest('bird.json')).tasks.map((t: BirdTask) => birdTask(t)));
  if (kinds.includes('aider')) out.push(...aider.tasks.map((t: AiderTask) => aiderTask(t)));
  return out;
}

/** Grades a finished agent run. A timeout counts as a failure regardless of workspace state, and as the full cap. */
export async function gradeRun(t: BenchTask, ws: string, r: AgentResult): Promise<RanRow> {
  const base = { ...r, id: t.id, kind: t.kind, wallMs: r.finish === 'timeout' ? t.capMs : r.wallMs };
  if (r.finish === 'error') return { ...base, outcome: 'graded', correct: false, detail: `agent error: ${r.error}` };
  if (r.finish === 'timeout') return { ...base, outcome: 'graded', correct: false, detail: 'timeout' };
  try {
    return { ...base, outcome: 'graded', ...(await t.grade(ws, r.answer)) };
  } catch (e: any) {
    return { ...base, outcome: 'grader_failed', correct: false, detail: `grader error: ${e?.message ?? e}` };
  }
}
