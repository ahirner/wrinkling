// Bench runner: starts llama-server for a config, runs the suite through the code-mode harness,
// grades, and appends a summary row to results/<suite>.csv.
//   node bench/run.ts --config <name> --suite smoke|full [--args="-ctk f16 -ctv f16"] [--only chartqa,aider,bird] [--tasks id,...]
//   node bench/run.ts --url http://127.0.0.1:8080 --suite smoke     (use an already running server)
// Env: LLAMA_SERVER (binary, default llama-server on PATH)
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { runAgent, type AgentResult } from '../harness/agent.ts';
import { FS_DOC, fsHost } from '../harness/sandbox.ts';
import {
  aiderTestHost, aiderWorkspace, birdDb, chartqaCorrect, extractAnswer, gradeAider, gradeBird, sqlExec,
} from './graders.ts';
import { DATA, TASKS, type AiderTask, type BirdTask, type ChartTask } from './prepare.ts';
import { bufferSummary, footprintGB, startServer, stopServer } from './server.ts';

const ROOT = path.resolve(import.meta.dirname, '..');

interface BenchTask {
  id: string;
  kind: 'chartqa' | 'aider' | 'bird';
  capMs: number;
  setup(ws: string): Promise<{ prompt: string; images?: string[]; host: Record<string, Record<string, (...a: any[]) => unknown>>; apiDoc: string }>;
  grade(ws: string, answer: string): Promise<{ correct: boolean; detail: string }>;
}

const chartTask = (t: ChartTask, capMs = 3 * 60_000): BenchTask => ({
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
        `The unit tests are in ${t.test.join(', ')}; call test() to run them. Reply with a one-line summary when you are done.`,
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
      host: { fs: fsHost(ws), db: { sql: (q: string) => sqlExec(birdDb(t), q) } },
      apiDoc: `${FS_DOC}\n- db.sql(query) -> {columns, rows, truncated} | {error}   (read-only SQLite, first 50 rows)`,
    };
  },
  grade: (_ws, answer) => gradeBird(t, answer),
});

async function loadTasks(suite: string, only: string[]): Promise<BenchTask[]> {
  const load = async (f: string) => JSON.parse(await readFile(path.join(TASKS, f), 'utf8'));
  const aider = await load('aider.json');
  if (suite === 'smoke') return [aiderTask(aider.smoke, 5 * 60_000)];
  const out: BenchTask[] = [];
  if (only.includes('chartqa')) out.push(...(await load('chartqa.json')).tasks.map((t: ChartTask) => chartTask(t)));
  if (only.includes('bird')) out.push(...(await load('bird.json')).tasks.map((t: BirdTask) => birdTask(t)));
  if (only.includes('aider')) out.push(...aider.tasks.map((t: AiderTask) => aiderTask(t)));
  return out;
}

// ---------------------------------------------------------------- main
const { values } = parseArgs({
  options: {
    config: { type: 'string' },
    url: { type: 'string' },
    suite: { type: 'string', default: 'smoke' },
    only: { type: 'string', default: 'chartqa,bird,aider' },
    tasks: { type: 'string' },
    effort: { type: 'string', default: 'high' },
    port: { type: 'string', default: '8090' },
    note: { type: 'string', default: '' },
    args: { type: 'string', default: '' }, // extra llama-server args, appended after the config's (later flags win)
  },
});
if (!values.config && !values.url) { console.error('need --config <name> or --url'); process.exit(2); }
const config = values.config ?? 'external';
const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const runDir = path.join(ROOT, 'runs', config, `${values.suite}-${stamp}`);
await mkdir(runDir, { recursive: true });
const log = (s: string) => { console.error(s); void appendFile(path.join(runDir, 'run.log'), s + '\n'); };

let tasks = await loadTasks(values.suite!, values.only!.split(','));
if (values.tasks) { const ids = values.tasks.split(','); tasks = tasks.filter((t) => ids.includes(t.id)); }

const serverLog = path.join(runDir, 'server.log');
const server = values.url ? undefined : await startServer(config, Number(values.port), serverLog, values.args!.split(/\s+/).filter(Boolean));
const url = values.url ?? server!.url;
if (server) log(`server up in ${(server.loadMs / 1000).toFixed(1)} s (pid ${server.proc.pid}), log ${path.relative(ROOT, serverLog)}`);

const rows: (AgentResult & { id: string; kind: string; correct: boolean; detail: string })[] = [];
let vision: { ok: boolean; ms: number; detail: string } | undefined;
try {
  if (values.suite === 'smoke') {
    // Preflight: one image question without tools at low effort (checks the mmproj path end to end).
    const t = (JSON.parse(await readFile(path.join(TASKS, 'chartqa.json'), 'utf8')).tasks as ChartTask[]).find((x) => x.id === 'chartqa-584')!;
    const ws = path.join(runDir, 'vision');
    const s = await chartTask(t).setup(ws);
    const r = await runAgent({ baseUrl: url, prompt: s.prompt, images: s.images, hostFunctions: s.host, apiDoc: s.apiDoc, effort: 'low', maxTurns: 3, timeMs: 60_000, transcriptPath: path.join(ws, 'transcript.jsonl') });
    const g = await chartTask(t).grade(ws, r.answer);
    vision = { ok: g.correct, ms: r.wallMs, detail: g.detail };
    log(`vision preflight: ${g.correct ? 'ok' : 'WRONG'} in ${(r.wallMs / 1000).toFixed(1)} s (${g.detail})`);
  }
  for (const [i, t] of tasks.entries()) {
    const ws = path.join(runDir, t.id, 'ws');
    await mkdir(ws, { recursive: true });
    let s: Awaited<ReturnType<BenchTask['setup']>>;
    try { s = await t.setup(ws); } catch (e: any) { log(`[${i + 1}/${tasks.length}] ${t.id}: setup failed: ${e?.message ?? e}`); continue; }
    log(`[${i + 1}/${tasks.length}] ${t.id} (cap ${t.capMs / 60_000} min)`);
    const r = await runAgent({
      baseUrl: url, prompt: s.prompt, images: s.images, hostFunctions: s.host, apiDoc: s.apiDoc, effort: values.effort,
      maxTurns: 25, timeMs: t.capMs, transcriptPath: path.join(runDir, t.id, 'transcript.jsonl'), log: (l) => log(`  ${l}`),
    });
    // A timeout is a fail (the plan's rule), whatever the workspace holds by then.
    const g = r.finish === 'error' ? { correct: false, detail: `agent error: ${r.error}` }
      : r.finish === 'timeout' ? { correct: false, detail: 'timeout' }
      : await t.grade(ws, r.answer).catch((e) => ({ correct: false, detail: `grader error: ${e?.message ?? e}` }));
    // A timeout counts as the full cap.
    const wallMs = r.finish === 'timeout' ? t.capMs : r.wallMs;
    rows.push({ ...r, wallMs, id: t.id, kind: t.kind, ...g });
    log(`  => ${g.correct ? 'PASS' : 'FAIL'} ${r.finish} ${(wallMs / 1000).toFixed(1)} s, ${r.turns} turns, gen ${r.totals.predictedN} tok; ${g.detail}`);
    await appendFile(path.join(runDir, 'results.jsonl'), JSON.stringify(rows.at(-1)) + '\n');
  }
} finally {
  const mem = server ? footprintGB(server.proc.pid!) : undefined;
  if (server) await stopServer(server.proc);
  const bufs = server ? await bufferSummary(serverLog) : undefined;

  const sum = (f: (r: (typeof rows)[number]) => number) => rows.reduce((a, r) => a + f(r), 0);
  const genN = sum((r) => r.totals.predictedN), genMs = sum((r) => r.totals.predictedMs);
  const draftN = sum((r) => r.totals.draftN), draftAcc = sum((r) => r.totals.draftAccepted);
  const ttfa = rows.map((r) => r.wallMs).sort((a, b) => a - b);
  const byKind = (k: string) => { const rs = rows.filter((r) => r.kind === k); return rs.length ? `${rs.filter((r) => r.correct).length}/${rs.length}` : ''; };
  const commit = (() => { try { return execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim(); } catch { return ''; } })();
  const summary: Record<string, string | number> = {
    date: stamp, config, args: values.args!, commit, suite: values.suite!, effort: values.effort!, tasks: rows.length,
    correct: rows.filter((r) => r.correct).length, chartqa: byKind('chartqa'), bird: byKind('bird'), aider: byKind('aider'),
    total_s: +(sum((r) => r.wallMs) / 1000).toFixed(1), median_s: ttfa.length ? +(ttfa[ttfa.length >> 1] / 1000).toFixed(1) : '',
    turns: sum((r) => r.turns), prompt_tok: sum((r) => r.totals.promptN), cached_tok: sum((r) => r.totals.cacheN), gen_tok: genN,
    gen_tps: genMs ? +((genN / genMs) * 1000).toFixed(1) : '', draft_acc: draftN ? +(draftAcc / draftN).toFixed(3) : '',
    timeouts: rows.filter((r) => r.finish === 'timeout').length,
    vision: vision ? (vision.ok ? 'ok' : 'wrong') : '',
    mem_gb: mem ? +mem.totalGB.toFixed(2) : '', footprint_peak_gb: mem ? +mem.peakGB.toFixed(2) : '',
    mtl_used_mib: bufs?.usedMiB ?? '', model_mib: bufs?.modelMiB ?? '', context_mib: bufs?.contextMiB ?? '', compute_mib: bufs?.computeMiB ?? '', other_mib: bufs?.otherMiB ?? '', splits: bufs?.splits ?? '',
    note: values.note!,
  };
  await writeFile(path.join(runDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  const csv = path.join(ROOT, 'results', `${values.suite}.csv`);
  await mkdir(path.dirname(csv), { recursive: true });
  const esc = (v: string | number) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  if (!existsSync(csv)) await writeFile(csv, Object.keys(summary).join(',') + '\n');
  await appendFile(csv, Object.values(summary).map(esc).join(',') + '\n');
  log(`summary: ${JSON.stringify(summary)}`);
}
