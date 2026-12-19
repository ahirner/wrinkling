// Probes for a server config; appends rows to results/probe.csv.
//   fit:    fill the context to about ctx-4K tokens with a needle in the middle; records memory,
//           prefill speed and whether the needle is found (proves >100K fits under the memory limit).
//   decode: code / SQL / prose prompts behind 0, 32K and 96K tokens of shared filler; records decode
//           speed and draft acceptance (the filler prefix is cached across the three prompts).
// Usage: node bench/probe.ts --config <name> [--mode fit,decode] [--args="..."] [--depths 0,32768,98304] [--effort high]
import { existsSync } from 'node:fs';
import { appendFile, mkdir, readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { chatDefaults, streamChat } from '../harness/llm.ts';
import { codeCommit } from './commit.ts';
import { appendCsv } from './csv.ts';
import { AIDER_DIR } from './prepare.ts';
import { bufferSummary, configArgs, memoryColumns, processMemory, startServer, stopServer } from './server.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const MODES = ['fit', 'decode'];
const KEYS = [
  'date', 'config', 'args', 'commit', 'ctx', 'mode', 'depth', 'kind', 'effort', 'prompt_n', 'cached_n', 'pp_tps', 'gen_n', 'tg_tps', 'draft_acc', 'needle',
  'footprint_est_gib', 'dirty_peak_gib', 'mtl_used_mib', 'model_mib', 'context_mib', 'compute_mib', 'other_mib', 'note',
] as const;
type Row = Partial<Record<(typeof KEYS)[number], string | number>>;

const { values } = parseArgs({
  options: {
    config: { type: 'string' },
    mode: { type: 'string', default: MODES.join(',') },
    args: { type: 'string', default: '' },
    depths: { type: 'string', default: '0,32768,98304' },
    port: { type: 'string', default: '8091' },
    note: { type: 'string', default: '' },
    effort: { type: 'string' }, // decode prompts; fit always uses low effort
  },
});
const usage = (msg: string): never => { console.error(msg); process.exit(2); };
const config = values.config ?? usage('need --config <name>');
const modes = values.mode!.split(',');
if (modes.some((m) => !MODES.includes(m))) usage(`--mode takes ${MODES.join(',')}`);
const depths = values.depths!.split(',').map(Number);
if (depths.some((d) => !Number.isInteger(d) || d < 0)) usage('--depths takes non-negative integers');
const extra = values.args!.split(/\s+/).filter(Boolean);

// The last context size in config + extra args wins.
const allArgs = [...(await configArgs(config)), ...extra];
const ctxAt = allArgs.findLastIndex((a) => ['-c', '--ctx-size', '--ctx', '--context'].includes(a));
const ctx = ctxAt >= 0 ? Number(allArgs[ctxAt + 1]) : usage(`${config} sets no context size`);

// Deterministic filler: Exercism instructions (prose) and reference solutions (code), repeated.
async function fillerCorpus() {
  const practice = path.join(AIDER_DIR, 'practice');
  if (!existsSync(practice)) usage('no Aider exercises for the filler; run node bench/prepare.ts --only aider');
  const parts: string[] = [];
  for (const d of (await readdir(practice)).sort()) {
    const ins = path.join(practice, d, '.docs/instructions.md'), proof = path.join(practice, d, '.meta/proof.ci.js');
    if (existsSync(ins)) parts.push(await readFile(ins, 'utf8'));
    if (existsSync(proof)) parts.push('```js\n' + (await readFile(proof, 'utf8')) + '\n```');
  }
  return parts.join('\n\n');
}
const corpus = await fillerCorpus();
const commit = codeCommit();

const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const runDir = path.join(ROOT, 'runs', config, `probe-${stamp}`);
await mkdir(runDir, { recursive: true });
const log = (s: string) => { console.error(s); void appendFile(path.join(runDir, 'probe.log'), s + '\n'); };
const serverLog = path.join(runDir, 'server.log');

const rows: Row[] = [];
const record = (r: Row) => {
  const full = { date: stamp, config, args: values.args!, commit, ctx, ...r, note: values.note! };
  rows.push(full);
  log(JSON.stringify(full));
};
const tps = (n: number, ms: number) => (ms ? +((n / ms) * 1000).toFixed(1) : 0);

const server = await startServer(config, Number(values.port), serverLog, extra);
const url = server.url;
try {
  log(`server up in ${(server.loadMs / 1000).toFixed(1)} s, ctx ${ctx}`);
  const defaults = await chatDefaults(url);
  const effort = values.effort ?? defaults.effort;
  const chat = async (content: string, maxTokens: number, reasoning_effort: string) => {
    const r = await streamChat(url, { messages: [{ role: 'user', content }], max_tokens: maxTokens, reasoning_effort, ...defaults.sampling });
    if (!r.timings) throw new Error('server sent no timings');
    return { text: r.content, reasoning: r.reasoning, finish: r.finishReason, t: r.timings };
  };
  const tokenize = await fetch(`${url}/tokenize`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ content: corpus }) });
  if (!tokenize.ok) throw new Error(`tokenize: HTTP ${tokenize.status}: ${(await tokenize.text()).slice(0, 500)}`);
  const corpusTokens = ((await tokenize.json()) as { tokens: unknown[] }).tokens.length;
  /** About `n` tokens of filler (whole corpus repeats plus a prefix cut by character ratio). */
  const filler = (n: number) => {
    if (n <= 0) return '';
    const reps = Math.floor(n / corpusTokens), rest = n - reps * corpusTokens;
    return corpus.repeat(reps) + corpus.slice(0, Math.floor((rest / corpusTokens) * corpus.length));
  };

  if (modes.includes('decode')) {
    const prompts = {
      code: 'Write a JavaScript function `parseDuration(s)` that parses strings like "1h30m", "45s", "2d4h" into seconds, with input validation, and a few example calls. Reply with code only.',
      sql: 'A SQLite table `orders(id, customer_id, placed_at, total)` and `customers(id, name, country)`. Write a query for the top 5 countries by average order total in 2025 (countries with at least 20 orders), and explain each clause briefly.',
      prose: 'Explain, in about 300 words, why speculative decoding speeds up autoregressive generation and when it does not help.',
    };
    for (const depth of depths) {
      const pre = filler(depth);
      for (const [kind, p] of Object.entries(prompts)) {
        const content = depth ? `${pre}\n\n---\n\nIgnore the text above.\n\n${p}` : p;
        const { t } = await chat(content, 512, effort);
        record({
          mode: 'decode', depth, kind, effort, prompt_n: t.prompt_n, cached_n: t.cache_n, pp_tps: tps(t.prompt_n, t.prompt_ms),
          gen_n: t.predicted_n, tg_tps: tps(t.predicted_n, t.predicted_ms),
          draft_acc: t.draft_n ? +(t.draft_n_accepted / t.draft_n).toFixed(3) : '',
        });
      }
    }
  }
  if (modes.includes('fit')) {
    // Needle in the middle of ~ctx-4K tokens; the model must retrieve it.
    const half = filler(Math.floor((ctx - 4096) / 2));
    const needle = 'The secret passphrase for the vault is "amber-kestrel-42".';
    const content = `${half}\n\n${needle}\n\n${half}\n\n---\n\nWhat is the secret passphrase for the vault mentioned in the text above? Reply with the passphrase only.`;
    const { text, reasoning, finish, t } = await chat(content, 1024, 'low');
    const fitMem = processMemory(server.memoryPid);
    record({
      mode: 'fit', depth: t.prompt_n + (t.cache_n ?? 0), kind: 'needle', effort: 'low', prompt_n: t.prompt_n, cached_n: t.cache_n,
      pp_tps: tps(t.prompt_n, t.prompt_ms), gen_n: t.predicted_n, tg_tps: tps(t.predicted_n, t.predicted_ms),
      needle: text.includes('amber-kestrel-42') ? 'ok'
        : finish === 'length' ? `truncated${reasoning.includes('amber-kestrel-42') ? ', found in reasoning' : ''}`
        : `wrong: ${text.slice(0, 80)}`,
      ...memoryColumns(fitMem, undefined),
    });
  }
} finally {
  const mem = processMemory(server.memoryPid);
  await stopServer(server.proc);
  const bufs = await bufferSummary(serverLog);
  log(`memory: ${JSON.stringify({ ...mem, ...bufs })}`);
  // Metal columns come from the exit breakdown; decode rows also get the run's peak dirty footprint.
  const atExit = memoryColumns(mem, bufs);
  await appendCsv(path.join(ROOT, 'results/probe.csv'), KEYS, rows.map((r) => ({
    ...r,
    ...(r.mode === 'decode' ? { dirty_peak_gib: atExit.dirty_peak_gib } : {}),
    mtl_used_mib: atExit.mtl_used_mib, model_mib: atExit.model_mib, context_mib: atExit.context_mib, compute_mib: atExit.compute_mib, other_mib: atExit.other_mib,
  })));
}
