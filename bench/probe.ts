// Probes for a server config; appends rows to results/probe.csv.
//   fit:    fill the context to about ctx-4K tokens with a needle in the middle; records memory,
//           prefill speed and whether the needle is found (proves >100K fits under the memory limit).
//   decode: code / SQL / prose prompts behind 0, 32K and 96K tokens of shared filler; records decode
//           speed and draft acceptance (the filler prefix is cached across the three prompts).
// Usage: node bench/probe.ts --config <name> [--mode fit,decode] [--args="..."] [--depths 0,32768,98304] [--effort high]
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { appendFile, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { AIDER_DIR } from './prepare.ts';
import { bufferSummary, footprintGB, readArgsFile, startServer, stopServer } from './server.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    config: { type: 'string' },
    mode: { type: 'string', default: 'fit,decode' },
    args: { type: 'string', default: '' },
    depths: { type: 'string', default: '0,32768,98304' },
    port: { type: 'string', default: '8091' },
    note: { type: 'string', default: '' },
    effort: { type: 'string', default: 'high' }, // decode prompts; the agent workload is mostly reasoning tokens
  },
});
if (!values.config) { console.error('need --config <name>'); process.exit(2); }
const config = values.config;
const extra = values.args!.split(/\s+/).filter(Boolean);
const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const runDir = path.join(ROOT, 'runs', config, `probe-${stamp}`);
await mkdir(runDir, { recursive: true });
const log = (s: string) => { console.error(s); void appendFile(path.join(runDir, 'probe.log'), s + '\n'); };

// Configured context size: the last -c/--ctx-size in config + extra args.
const allArgs = [...(await readArgsFile(path.join(ROOT, 'configs', `${config}.args`))), ...extra];
const ctx = Number(allArgs[allArgs.findLastIndex((a) => a === '-c' || a === '--ctx-size') + 1] ?? 4096);

// Deterministic filler: Exercism instructions (prose) and reference solutions (code), repeated.
async function fillerCorpus() {
  const practice = path.join(AIDER_DIR, 'practice');
  const parts: string[] = [];
  for (const d of (await readdir(practice)).sort()) {
    const ins = path.join(practice, d, '.docs/instructions.md'), proof = path.join(practice, d, '.meta/proof.ci.js');
    if (existsSync(ins)) parts.push(await readFile(ins, 'utf8'));
    if (existsSync(proof)) parts.push('```js\n' + (await readFile(proof, 'utf8')) + '\n```');
  }
  return parts.join('\n\n');
}

const server = await startServer(config, Number(values.port), path.join(runDir, 'server.log'), extra);
const url = server.url;
log(`server up in ${(server.loadMs / 1000).toFixed(1)} s, ctx ${ctx}`);

const tokenCount = async (text: string) => (await (await fetch(`${url}/tokenize`, { method: 'POST', body: JSON.stringify({ content: text }) })).json() as any).tokens.length as number;
const corpus = await fillerCorpus();
const corpusTokens = await tokenCount(corpus);
/** About `n` tokens of filler (whole corpus repeats plus a prefix cut by character ratio). */
const filler = (n: number) => {
  if (n <= 0) return '';
  const reps = Math.floor(n / corpusTokens), rest = n - reps * corpusTokens;
  return corpus.repeat(reps) + corpus.slice(0, Math.floor((rest / corpusTokens) * corpus.length));
};

// Streams the response: llama-server sends headers at once and keepalives during long prefills,
// whereas a non-streaming request trips fetch's 300 s headers timeout on ~100K-token prompts.
async function chat(content: string, maxTokens: number, effort = 'none') {
  const t0 = performance.now();
  const res = await fetch(`${url}/v1/chat/completions`, {
    method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ messages: [{ role: 'user', content }], max_tokens: maxTokens, reasoning_effort: effort, temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, stream: true }),
  });
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 500)}`);
  let text = '', t: any = {}, buf = '';
  const dec = new TextDecoder();
  for await (const chunk of res.body as any as AsyncIterable<Uint8Array>) {
    buf += dec.decode(chunk, { stream: true });
    let i: number;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line.startsWith('data:') || line === 'data: [DONE]') continue;
      const ev = JSON.parse(line.slice(5));
      if (ev.error) throw new Error(`server error: ${JSON.stringify(ev.error)}`);
      if (ev.timings) t = ev.timings;
      text += ev.choices?.[0]?.delta?.content ?? '';
    }
  }
  return { text, t, ms: performance.now() - t0 };
}

const rows: Record<string, string | number>[] = [];
const commit = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: ROOT, encoding: 'utf8' }).trim();
const row = (r: Record<string, string | number>) => {
  const full = { date: stamp, config, args: values.args!, commit, ctx, ...r, note: values.note! };
  rows.push(full);
  log(JSON.stringify(full));
};
const tps = (n: number, ms: number) => (ms ? +((n / ms) * 1000).toFixed(1) : 0);

try {
  const modes = values.mode!.split(',');
  if (modes.includes('decode')) {
    const prompts = {
      code: 'Write a JavaScript function `parseDuration(s)` that parses strings like "1h30m", "45s", "2d4h" into seconds, with input validation, and a few example calls. Reply with code only.',
      sql: 'A SQLite table `orders(id, customer_id, placed_at, total)` and `customers(id, name, country)`. Write a query for the top 5 countries by average order total in 2025 (countries with at least 20 orders), and explain each clause briefly.',
      prose: 'Explain, in about 300 words, why speculative decoding speeds up autoregressive generation and when it does not help.',
    };
    for (const depth of values.depths!.split(',').map(Number)) {
      const pre = filler(depth);
      for (const [kind, p] of Object.entries(prompts)) {
        const content = depth ? `${pre}\n\n---\n\nIgnore the text above.\n\n${p}` : p;
        const r = await chat(content, 512, values.effort);
        row({
          mode: 'decode', depth, kind: `${kind}/${values.effort}`, prompt_n: r.t.prompt_n, cached_n: r.t.cache_n, pp_tps: tps(r.t.prompt_n, r.t.prompt_ms),
          gen_n: r.t.predicted_n, tg_tps: tps(r.t.predicted_n, r.t.predicted_ms),
          draft_acc: r.t.draft_n ? +(r.t.draft_n_accepted / r.t.draft_n).toFixed(3) : '',
        });
      }
    }
  }
  if (modes.includes('fit')) {
    // Needle in the middle of ~ctx-4K tokens; the model must retrieve it.
    const target = ctx - 4096;
    const half = filler(Math.floor(target / 2));
    const needle = 'The secret passphrase for the vault is "amber-kestrel-42".';
    const content = `${half}\n\n${needle}\n\n${half}\n\n---\n\nWhat is the secret passphrase for the vault mentioned in the text above? Reply with the passphrase only.`;
    const r = await chat(content, 256, 'low');
    const mem = footprintGB(server.proc.pid!);
    row({
      mode: 'fit', depth: r.t.prompt_n + (r.t.cache_n ?? 0), kind: 'needle', prompt_n: r.t.prompt_n, cached_n: r.t.cache_n,
      pp_tps: tps(r.t.prompt_n, r.t.prompt_ms), gen_n: r.t.predicted_n, tg_tps: tps(r.t.predicted_n, r.t.predicted_ms),
      needle: r.text.includes('amber-kestrel-42') ? 'ok' : `wrong: ${r.text.slice(0, 80)}`,
      mem_gb: mem ? +mem.totalGB.toFixed(2) : '', footprint_peak_gb: mem ? +mem.peakGB.toFixed(2) : '',
    });
  }
} finally {
  const mem = footprintGB(server.proc.pid!);
  await stopServer(server.proc);
  const bufs = await bufferSummary(path.join(runDir, 'server.log'));
  log(`memory: ${JSON.stringify({ ...mem, ...bufs })}`);
  const keys = ['date', 'config', 'args', 'commit', 'ctx', 'mode', 'depth', 'kind', 'prompt_n', 'cached_n', 'pp_tps', 'gen_n', 'tg_tps', 'draft_acc', 'needle', 'mem_gb', 'footprint_peak_gb', 'mtl_used_mib', 'model_mib', 'context_mib', 'compute_mib', 'other_mib', 'note'];
  const csv = path.join(ROOT, 'results/probe.csv');
  await mkdir(path.dirname(csv), { recursive: true });
  if (!existsSync(csv)) await writeFile(csv, keys.join(',') + '\n');
  const esc = (v: unknown) => (v === undefined ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  for (const r of rows) {
    const full: Record<string, unknown> = { ...r, mtl_used_mib: bufs.usedMiB, model_mib: bufs.modelMiB, context_mib: bufs.contextMiB, compute_mib: bufs.computeMiB, other_mib: bufs.otherMiB };
    if (r.mode === 'decode' && mem) full.footprint_peak_gb = +mem.peakGB.toFixed(2);
    await appendFile(csv, keys.map((k) => esc(full[k])).join(',') + '\n');
  }
}
