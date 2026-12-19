// Bench runner: runs a suite through the code-mode harness against a server, grades each task,
// and appends a summary row to results/<suite>.csv. Per-task transcripts and workspaces go to runs/.
//   node bench/run.ts --config <name> --suite smoke|full [--args="-ctk f16 -ctv f16"] [--port 8090] [--only chartqa,bird,aider] [--tasks id,...]
//   node bench/run.ts --url http://127.0.0.1:8080 [--label name] --suite smoke     (already running server; no memory columns)
// Env: LLAMA_SERVER (binary, default llama-server on PATH), PYTHON (for --engine inkling-metal4 configs)
import { appendFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { runAgent } from '../harness/agent.ts';
import { chatDefaults } from '../harness/llm.ts';
import { codeCommit } from './commit.ts';
import { appendCsv } from './csv.ts';
import { bufferSummary, memoryColumns, processMemory, startServer, stopServer, type ManagedServer } from './server.ts';
import { KINDS, SUITES, gradeRun, loadSuite, visionPreflightTask, type BenchTask, type Kind, type Suite, type TaskRow } from './suite.ts';
import { SUMMARY_KEYS, pickSummary, taskColumns } from './summary.ts';

const ROOT = path.resolve(import.meta.dirname, '..');

type Target =
  | { kind: 'managed'; config: string; args: string; port: number }
  | { kind: 'external'; url: string; label: string };

const { values } = parseArgs({
  options: {
    config: { type: 'string' },
    args: { type: 'string' }, // extra server args, appended after the config's (later flags win)
    port: { type: 'string' },
    url: { type: 'string' },
    label: { type: 'string' },
    suite: { type: 'string', default: 'smoke' },
    only: { type: 'string', default: KINDS.join(',') },
    tasks: { type: 'string' },
    effort: { type: 'string' },
    note: { type: 'string', default: '' },
  },
});
const usage = (msg: string): never => { console.error(msg); process.exit(2); };

const target: Target = values.url
  ? (values.config || values.args || values.port ? usage('--url uses a running server: --config, --args and --port do not apply')
    : { kind: 'external', url: values.url, label: values.label ?? 'external' })
  : values.config
    ? (values.label ? usage('--label names an external server (--url); a managed run is named by --config')
      : { kind: 'managed', config: values.config, args: values.args ?? '', port: Number(values.port ?? 8090) })
    : usage('need --config <name> or --url <server>');
const suite = (SUITES as readonly string[]).includes(values.suite!) ? (values.suite as Suite) : usage(`--suite must be one of ${SUITES.join(', ')}`);
const kinds = values.only!.split(',') as Kind[];
const unknownKinds = kinds.filter((k) => !KINDS.includes(k));
if (unknownKinds.length) usage(`unknown --only kind(s): ${unknownKinds.join(', ')}; known: ${KINDS.join(', ')}`);

let tasks = await loadSuite(suite, kinds);
if (values.tasks) {
  const ids = values.tasks.split(',');
  const unknown = ids.filter((id) => !tasks.some((t) => t.id === id));
  if (unknown.length) usage(`--tasks not in this selection: ${unknown.join(', ')}`);
  tasks = tasks.filter((t) => ids.includes(t.id));
}
if (!tasks.length) usage('the selection is empty');

const config = target.kind === 'managed' ? target.config : target.label;
const commit = codeCommit();
const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const runDir = path.join(ROOT, 'runs', config, `${suite}-${stamp}`);
await mkdir(runDir, { recursive: true });
const log = (s: string) => { console.error(s); void appendFile(path.join(runDir, 'run.log'), s + '\n'); };

const serverLog = path.join(runDir, 'server.log');
let server: ManagedServer | undefined;
if (target.kind === 'managed') {
  server = await startServer(target.config, target.port, serverLog, target.args.split(/\s+/).filter(Boolean));
  log(`server up in ${(server.loadMs / 1000).toFixed(1)} s (pid ${server.proc.pid}), log ${path.relative(ROOT, serverLog)}`);
}
const url = target.kind === 'managed' ? server!.url : target.url;
const serverGone = () => server !== undefined && (server.proc.exitCode !== null || server.proc.signalCode !== null);

const rows: TaskRow[] = [];
const record = async (row: TaskRow) => {
  rows.push(row);
  await appendFile(path.join(runDir, 'results.jsonl'), JSON.stringify(row) + '\n');
};
let vision: 'ok' | 'wrong' | undefined;
let effort = values.effort;
try {
  const defaults = await chatDefaults(url);
  effort ??= defaults.effort;
  const { sampling } = defaults;
  log(`effort ${effort}, sampling ${JSON.stringify(sampling)}`);
  if (suite === 'smoke') {
    // Preflight: one image question at low effort (checks the mmproj path end to end).
    const t = await visionPreflightTask();
    const ws = path.join(runDir, 'vision');
    const s = await t.setup(ws);
    const r = await runAgent({ baseUrl: url, prompt: s.prompt, images: s.images, hostFunctions: s.host, apiDoc: s.apiDoc, effort: 'low', sampling, maxTurns: 3, timeMs: 60_000, transcriptPath: path.join(ws, 'transcript.jsonl') });
    const g = await t.grade(ws, r.answer);
    vision = g.correct ? 'ok' : 'wrong';
    log(`vision preflight: ${vision} in ${(r.wallMs / 1000).toFixed(1)} s (${r.finish}; ${g.detail})`);
  }
  for (const [i, t] of tasks.entries()) {
    if (serverGone()) { log(`server exited; stopping before ${t.id}`); break; }
    const ws = path.join(runDir, t.id, 'ws');
    await mkdir(ws, { recursive: true });
    let s: Awaited<ReturnType<BenchTask['setup']>>;
    try {
      s = await t.setup(ws);
    } catch (e: any) {
      await record({ id: t.id, kind: t.kind, outcome: 'setup_failed', correct: false, detail: `setup failed: ${e?.message ?? e}` });
      log(`[${i + 1}/${tasks.length}] ${t.id}: ${rows.at(-1)!.detail}`);
      continue;
    }
    log(`[${i + 1}/${tasks.length}] ${t.id} (cap ${t.capMs / 60_000} min)`);
    const r = await runAgent({
      baseUrl: url, prompt: s.prompt, images: s.images, hostFunctions: s.host, apiDoc: s.apiDoc, effort, sampling,
      maxTurns: 25, timeMs: t.capMs, transcriptPath: path.join(runDir, t.id, 'transcript.jsonl'), log: (l) => log(`  ${l}`),
    });
    const row = await gradeRun(t, ws, r);
    await record(row);
    log(`  => ${row.correct ? 'PASS' : 'FAIL'} ${r.finish} ${(row.wallMs / 1000).toFixed(1)} s, ${r.turns} turns, gen ${r.totals.predictedN} tok; ${row.detail}`);
  }
} finally {
  const mem = server ? processMemory(server.memoryPid) : undefined;
  if (server) await stopServer(server.proc);
  const bufs = server ? await bufferSummary(serverLog) : undefined;
  const summary = pickSummary({
    date: stamp, config, args: target.kind === 'managed' ? target.args : '', commit, suite, effort,
    ...taskColumns(rows, tasks.length), vision, ...(server ? { ...memoryColumns(mem, bufs), splits: bufs?.splits } : {}), note: values.note!,
  });
  await writeFile(path.join(runDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  await appendCsv(path.join(ROOT, 'results', `${suite}.csv`), SUMMARY_KEYS, [summary]);
  log(`summary: ${JSON.stringify(summary)}`);
}
