// Teacher-forced replay of a recorded bench run: re-scores the tokens the model sampled in each task's transcript
// under other weights or engines, and reports how often each scorer's greedy prediction matches the reference
// model's (top-1 agreement) plus, for llama.cpp scorers, the mean log-likelihood loss against the reference.
//   node bench/replay.ts --run runs/<config>/<suite-date> --ref <model.gguf> [--tasks id,...] \
//     [--llama <name>=<model.gguf>]... [--metal4 <name>=<config>[,<extra server args>]]...
// Scores are cached in runs/.../<task>/replay/<name>.json (delete to rescore). Text-only tasks; image tasks are skipped.
// Needs build/llama-score (scripts/build-llama-score.sh) and, for --metal4, the engine (make in engines/inkling-metal4).
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { mkdir, readFile, readdir } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { jsTools } from '../harness/agent.ts';
import { configArgs } from './server.ts';
import { SUITES, loadSuite, type Suite } from './suite.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const PYTHON = process.env.PYTHON ?? path.join(ROOT, '.venv/bin/python');
const { values } = parseArgs({
  options: {
    run: { type: 'string' }, ref: { type: 'string' }, tasks: { type: 'string' },
    llama: { type: 'string', multiple: true, default: [] }, metal4: { type: 'string', multiple: true, default: [] },
  },
});
const usage = (msg: string): never => { console.error(msg); process.exit(2); };
const runDir = path.resolve(values.run ?? usage('need --run runs/<config>/<suite-date>'));
const ref = values.ref ?? usage('need --ref <model.gguf> (reference scorer, also the tokenizer)');
const suite = path.basename(runDir).split('-')[0] as Suite;
if (!(SUITES as readonly string[]).includes(suite)) usage(`cannot tell the suite of ${runDir}`);

type Scorer = { name: string; run: (replay: string, out: string) => void };
const llamaScorer = (name: string, model: string): Scorer => ({
  name, run: (replay, out) => { execFileSync(path.join(ROOT, 'build/llama-score'), [model, replay, out], { stdio: ['ignore', 'ignore', 'inherit'] }); },
});
// The engine's server args minus what replay does not use (engine choice, drafter, vision, context size).
const metal4Scorer = async (name: string, spec: string): Promise<Scorer> => {
  const [config, ...extra] = spec.split(',');
  const dropped = new Set(['--engine', '--dspark', '--mmproj', '--ctx', '--port', '--host']);
  const args = (await configArgs(config)).flatMap((a, i, all) => (dropped.has(a) || dropped.has(all[i - 1]) ? [] : [a]));
  return {
    name, run: (replay, out) => {
      execFileSync(PYTHON, ['-I', 'scripts/score_replay.py', ...args.map((a) => (a.startsWith('models/') ? path.join(ROOT, a) : a)),
        ...extra.join(',').split(/\s+/).filter(Boolean), '--replay', replay, '--out', out],
      { cwd: path.join(ROOT, 'engines/inkling-metal4'), stdio: ['ignore', 'ignore', 'inherit'] });
    },
  };
};
const split = (s: string) => { const i = s.indexOf('='); return i > 0 ? [s.slice(0, i), s.slice(i + 1)] : usage(`expected <name>=<value>: ${s}`); };
const scorers: Scorer[] = [
  ...values.llama!.map((s) => llamaScorer(...(split(s) as [string, string]))),
  ...(await Promise.all(values.metal4!.map((s) => metal4Scorer(...(split(s) as [string, string]))))),
];

/** The chat a transcript recorded, as sent: system, user, then each turn's assistant message and tool results. */
async function recordedChat(taskId: string, events: any[]) {
  const start = events.find((e) => e.type === 'start');
  const messages: any[] = [{ role: 'system', content: start.system }, { role: 'user', content: start.prompt }];
  for (const e of events) {
    if (e.type === 'turn') {
      messages.push({
        role: 'assistant', content: e.content ?? '',
        ...(e.reasoning ? { reasoning_content: e.reasoning } : {}), ...(e.tool_calls?.length ? { tool_calls: e.tool_calls } : {}),
      });
    } else if (e.type === 'tool') messages.push({ role: 'tool', tool_call_id: e.id, content: e.out });
  }
  return { messages, tools: start.tools ?? (await rebuiltTools(taskId)), effort: start.effort, images: start.images?.length > 0 };
}

/** Transcripts before the harness recorded `tools`: the task's setup yields its API doc again. */
async function rebuiltTools(taskId: string) {
  const task = (await loadSuite(suite)).find((t) => t.id === taskId) ?? usage(`${taskId} is not in the ${suite} suite`);
  const ws = mkdtempSync(path.join(os.tmpdir(), 'replay-ws-'));
  try { return jsTools((await task.setup(ws)).apiDoc); } finally { rmSync(ws, { recursive: true, force: true }); }
}

const ids = values.tasks?.split(',') ?? (await readdir(runDir, { withFileTypes: true }))
  .filter((d) => d.isDirectory() && existsSync(path.join(runDir, d.name, 'transcript.jsonl'))).map((d) => d.name);
const load = async (f: string) => JSON.parse(await readFile(f, 'utf8'));
const rows: { id: string; n: number; agree: Record<string, number>; dnll: Record<string, number> }[] = [];
for (const id of ids) {
  const events = (await readFile(path.join(runDir, id, 'transcript.jsonl'), 'utf8')).trim().split('\n').map((l) => JSON.parse(l));
  const chat = await recordedChat(id, events);
  if (chat.images) { console.error(`${id}: skipped (images)`); continue; }
  const dir = path.join(runDir, id, 'replay');
  await mkdir(dir, { recursive: true });
  const replayFile = path.join(dir, 'tokens.json');
  if (!existsSync(replayFile)) {
    execFileSync(PYTHON, ['-I', path.join(ROOT, 'scripts/replay-tokens.py'), ref, replayFile], { input: JSON.stringify(chat), stdio: ['pipe', 'ignore', 'inherit'] });
  }
  for (const s of [llamaScorer('ref', ref), ...scorers]) {
    const out = path.join(dir, `${s.name}.json`);
    if (!existsSync(out)) { console.error(`${id}: scoring ${s.name}`); s.run(replayFile, out); }
  }
  const { tokens, sampled } = await load(replayFile);
  const refScores = await load(path.join(dir, 'ref.json'));
  const pos = [...Array(tokens.length - 1).keys()].filter((i) => sampled[i + 1]);
  const row = { id, n: pos.length, agree: {} as Record<string, number>, dnll: {} as Record<string, number> };
  for (const s of scorers) {
    const sc = await load(path.join(dir, `${s.name}.json`));
    const scored = pos.filter((i) => sc.argmax[i] >= 0);
    row.agree[s.name] = scored.filter((i) => sc.argmax[i] === refScores.argmax[i]).length / scored.length;
    if (sc.logprob) row.dnll[s.name] = pos.reduce((a, i) => a + refScores.logprob[i] - sc.logprob[i], 0) / pos.length;
  }
  rows.push(row);
}

const total = rows.reduce((a, r) => a + r.n, 0);
const weighted = (f: (r: (typeof rows)[number]) => number | undefined) =>
  rows.every((r) => f(r) !== undefined) ? rows.reduce((a, r) => a + f(r)! * r.n, 0) / total : undefined;
const cell = (agree: number | undefined, dnll: number | undefined) =>
  agree === undefined ? '' : `${(100 * agree).toFixed(2)}%${dnll === undefined ? '' : ` (Δnll ${dnll.toFixed(3)})`}`;
const names = scorers.map((s) => s.name);
console.log(`Top-1 agreement with the reference on model-sampled tokens (${path.relative(ROOT, runDir)}, reference ${path.basename(ref)}):\n`);
console.log(`| task | sampled tokens | ${names.join(' | ')} |\n| --- | ---: |${names.map(() => ' ---: |').join('')}`);
for (const r of rows) console.log(`| ${r.id} | ${r.n} | ${names.map((n) => cell(r.agree[n], r.dnll[n])).join(' | ')} |`);
console.log(`| all | ${total} | ${names.map((n) => cell(weighted((r) => r.agree[n]), weighted((r) => r.dnll[n]))).join(' | ')} |`);
