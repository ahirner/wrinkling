// Minimal code-mode agent for llama-server's OpenAI-compatible API.
// The model gets exactly one tool, `js`, which runs JavaScript in a QuickJS sandbox
// with task-specific synchronous host functions (fs, jest, db, ...).
import { appendFile, mkdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { chatDefaults, INKLING, InterruptedStream, streamChat } from './llm.ts';
import { createSandbox, FS_DOC, fsHost, type HostFns } from './sandbox.ts';

export const SYSTEM_PROMPT = [
  'You are a careful coding and data-analysis agent.',
  'You act only by calling the `js` tool, which runs JavaScript in a sandbox; its description lists the host APIs you can use.',
  'Inspect before you change anything, check your results by running code, and keep each call focused.',
  'When you are done, reply without a tool call and give the final answer in exactly the format the task asks for.',
].join(' ');

/** The agent's only tool, as sent in `tools`: a `js` sandbox whose description lists the host APIs. */
export const jsTools = (apiDoc: string) => [{
  type: 'function',
  function: {
    name: 'js',
    description: [
      'Run JavaScript (ES2023) in a QuickJS sandbox: no Node APIs, no network, no imports.',
      'Top-level `await` and `return` work. Each call starts a fresh context, so persist state with `fs`.',
      'You get back the console output and the JSON of the returned value (both truncated if long).',
      'Host APIs (synchronous):',
      apiDoc,
    ].join('\n'),
    parameters: { type: 'object', properties: { code: { type: 'string', description: 'JavaScript function body' } }, required: ['code'] },
  },
}];

export interface TurnStat {
  turn: number;
  ms: number;
  promptN?: number;
  promptMs?: number;
  cacheN?: number;
  predictedN?: number;
  predictedMs?: number;
  draftN?: number;
  draftAccepted?: number;
  finishReason?: string;
  reasoningChars: number;
  contentChars: number;
  toolCalls: number;
  /** Set when the turn's stream was cut off: no server timings, only the number of streamed deltas. */
  interrupted?: { deltas: number };
}

export type AgentFinish = 'answer' | 'length' | 'max_turns' | 'timeout' | 'error';

export interface AgentResult {
  answer: string;
  finish: AgentFinish;
  error?: string;
  turns: number;
  wallMs: number;
  /** Token counts cover completed turns; `interruptedDeltas` counts streamed deltas of a cut-off turn. */
  totals: { promptN: number; cacheN: number; predictedN: number; predictedMs: number; promptMs: number; draftN: number; draftAccepted: number; toolCalls: number; interruptedDeltas: number };
  perTurn: TurnStat[];
}

export interface AgentOptions {
  baseUrl?: string;
  prompt: string;
  images?: string[];
  hostFunctions: HostFns;
  apiDoc: string;
  system?: string;
  effort?: string;
  sampling?: typeof INKLING.sampling;
  maxTurns?: number;
  timeMs?: number;
  maxTokensPerTurn?: number;
  toolResultChars?: number;
  transcriptPath?: string;
  log?: (line: string) => void;
}

type Msg = Record<string, any>;

const truncate = (s: string, n: number) => (s.length <= n ? s : `${s.slice(0, n * 0.7)}\n…[${s.length - n} chars truncated]…\n${s.slice(-n * 0.3)}`);

function mime(file: string, bytes: Buffer) {
  // ChartQA includes JPEGs named *.png. Muse checks the signature against the data URL.
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return 'image/jpeg';
  if (bytes.subarray(0, 8).equals(Buffer.from('89504e470d0a1a0a', 'hex'))) return 'image/png';
  return ({ '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif' })[path.extname(file).toLowerCase()] ?? 'application/octet-stream';
}

async function userMessage(prompt: string, images: string[] = []): Promise<Msg> {
  if (!images.length) return { role: 'user', content: prompt };
  const parts: any[] = [];
  for (const f of images) {
    const bytes = await readFile(f);
    parts.push({ type: 'image_url', image_url: { url: `data:${mime(f, bytes)};base64,${bytes.toString('base64')}` } });
  }
  parts.push({ type: 'text', text: prompt });
  return { role: 'user', content: parts };
}

class DeadlineExceeded extends Error {}

export async function runAgent(o: AgentOptions): Promise<AgentResult> {
  const baseUrl = o.baseUrl ?? 'http://127.0.0.1:8080';
  const { effort = INKLING.effort, sampling = INKLING.sampling } = o;
  const maxTurns = o.maxTurns ?? 25;
  const timeMs = o.timeMs ?? 10 * 60_000;
  const resultChars = o.toolResultChars ?? 8000;
  const log = o.log ?? (() => {});
  const sandbox = createSandbox(o.hostFunctions);
  const tools = jsTools(o.apiDoc);
  const messages: Msg[] = [{ role: 'system', content: o.system ?? SYSTEM_PROMPT }, await userMessage(o.prompt, o.images)];
  const t0 = performance.now();
  const deadline = t0 + timeMs;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeMs);
  const checkDeadline = () => { if (ctrl.signal.aborted || performance.now() >= deadline) throw new DeadlineExceeded(); };
  const perTurn: TurnStat[] = [];
  const record = async (ev: Msg) => {
    if (o.transcriptPath) await appendFile(o.transcriptPath, JSON.stringify({ t: Math.round(performance.now() - t0), ...ev }) + '\n');
  };
  if (o.transcriptPath) {
    await mkdir(path.dirname(o.transcriptPath), { recursive: true });
    await record({ type: 'start', system: messages[0].content, prompt: o.prompt, images: o.images ?? [], effort, sampling, tools });
  }
  let answer = '';
  let finish: AgentFinish = 'max_turns';
  let error: string | undefined;
  try {
    for (let turn = 1; turn <= maxTurns; turn++) {
      const ts = performance.now();
      let r;
      try {
        r = await streamChat(baseUrl, {
          messages,
          tools,
          tool_choice: 'auto', // "required" loops forever on Inkling 2 (llama.cpp #33667)
          reasoning_effort: effort,
          ...sampling,
          max_tokens: o.maxTokensPerTurn ?? 32768,
        }, ctrl.signal);
      } catch (e) {
        if (e instanceof InterruptedStream) {
          const p = e.partial;
          perTurn.push({ turn, ms: Math.round(performance.now() - ts), reasoningChars: p.reasoning.length, contentChars: p.content.length, toolCalls: 0, interrupted: { deltas: p.deltas } });
          await record({ type: 'interrupted', turn, reason: e.message, reasoning: p.reasoning, content: p.content });
          if (e.aborted) throw new DeadlineExceeded();
        }
        throw e;
      }
      const tm = r.timings ?? {};
      const stat: TurnStat = {
        turn, ms: Math.round(performance.now() - ts),
        promptN: tm.prompt_n, promptMs: tm.prompt_ms, cacheN: tm.cache_n,
        predictedN: tm.predicted_n, predictedMs: tm.predicted_ms,
        draftN: tm.draft_n, draftAccepted: tm.draft_n_accepted,
        finishReason: r.finishReason, reasoningChars: r.reasoning.length, contentChars: r.content.length, toolCalls: r.calls.length,
      };
      perTurn.push(stat);
      // Round-trip reasoning so the re-rendered prompt stays a byte-identical prefix (KV cache reuse).
      const assistant: Msg = { role: 'assistant', content: r.content };
      if (r.reasoning) assistant.reasoning_content = r.reasoning;
      if (r.calls.length) {
        assistant.tool_calls = r.calls.map((c, i) => ({ id: c.id ?? `call_${turn}_${i}`, type: 'function', function: { name: c.name, arguments: c.args } }));
      }
      messages.push(assistant);
      await record({ type: 'turn', stat, reasoning: r.reasoning, content: r.content, tool_calls: assistant.tool_calls });
      const tps = tm.predicted_ms ? (tm.predicted_n / tm.predicted_ms) * 1000 : 0;
      log(`[turn ${turn}] ${stat.ms} ms, prompt ${tm.prompt_n ?? '?'} (cached ${tm.cache_n ?? '?'}), gen ${tm.predicted_n ?? '?'} @ ${tps.toFixed(1)} tok/s` +
        (tm.draft_n ? `, draft ${tm.draft_n_accepted}/${tm.draft_n}` : '') + `, ${r.calls.length} tool call(s)`);
      if (!r.calls.length) {
        answer = r.content;
        finish = r.finishReason === 'length' ? 'length' : 'answer';
        break;
      }
      for (const c of assistant.tool_calls) {
        checkDeadline();
        let out: string;
        if (c.function.name !== 'js') {
          out = `error: unknown tool "${c.function.name}"; the only tool is js`;
        } else {
          let code: string | undefined;
          try { code = JSON.parse(c.function.arguments || '{}').code; } catch { /* fall through */ }
          if (typeof code !== 'string') {
            out = 'error: arguments must be JSON {"code": "<javascript>"}';
          } else {
            log(`  js> ${code.split('\n').find((l) => l.trim())?.slice(0, 100) ?? ''}${code.includes('\n') ? ' …' : ''}`);
            const res = await sandbox.run(code, { signal: ctrl.signal, timeoutMs: deadline - performance.now() });
            checkDeadline();
            const parts = [];
            if (res.logs.length) parts.push(res.logs.join('\n'));
            if (res.ok) parts.push(`return: ${res.value === undefined ? 'undefined' : JSON.stringify(res.value, null, 1)}`);
            else parts.push(`error: ${res.error}`);
            out = truncate(parts.join('\n'), resultChars);
            log(`  <- ${out.split('\n')[0].slice(0, 100)}`);
          }
        }
        messages.push({ role: 'tool', tool_call_id: c.id, content: out });
        await record({ type: 'tool', id: c.id, out });
      }
    }
  } catch (e: any) {
    if (e instanceof DeadlineExceeded || ctrl.signal.aborted) finish = 'timeout';
    else { finish = 'error'; error = e?.message ?? String(e); }
  } finally {
    clearTimeout(timer);
  }
  const sum = (k: keyof TurnStat) => perTurn.reduce((a, s) => a + ((s[k] as number) ?? 0), 0);
  const result: AgentResult = {
    answer, finish, error, turns: perTurn.length, wallMs: Math.round(performance.now() - t0),
    totals: {
      promptN: sum('promptN'), cacheN: sum('cacheN'), predictedN: sum('predictedN'), predictedMs: Math.round(sum('predictedMs')),
      promptMs: Math.round(sum('promptMs')), draftN: sum('draftN'), draftAccepted: sum('draftAccepted'), toolCalls: sum('toolCalls'),
      interruptedDeltas: perTurn.reduce((a, s) => a + (s.interrupted?.deltas ?? 0), 0),
    },
    perTurn,
  };
  await record({ type: 'end', ...result, perTurn: undefined });
  return result;
}

// CLI: node harness/agent.ts --workspace dir [--image f.png]... [--effort high] "prompt"
if (import.meta.main) {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      workspace: { type: 'string', short: 'w', default: '.' },
      image: { type: 'string', short: 'i', multiple: true },
      effort: { type: 'string', short: 'e' },
      url: { type: 'string', default: process.env.LLAMA_URL ?? 'http://127.0.0.1:8080' },
      'max-turns': { type: 'string', default: '25' },
      'timeout-s': { type: 'string', default: '1800' },
      transcript: { type: 'string' },
    },
  });
  const prompt = positionals.join(' ') || (await new Response(process.stdin as any).text());
  if (!prompt.trim()) { console.error('usage: node harness/agent.ts [-w dir] [-i image]... [-e effort] "prompt"'); process.exit(2); }
  const transcript = values.transcript ?? `runs/agent/${new Date().toISOString().replace(/[:.]/g, '-')}.jsonl`;
  const { effort, sampling } = await chatDefaults(values.url!);
  const res = await runAgent({
    baseUrl: values.url, prompt, images: values.image, effort: values.effort ?? effort, sampling,
    hostFunctions: { fs: fsHost(values.workspace!) }, apiDoc: FS_DOC,
    maxTurns: Number(values['max-turns']), timeMs: Number(values['timeout-s']) * 1000,
    transcriptPath: transcript, log: (l) => console.error(l),
  });
  console.error(`[${res.finish}] ${res.turns} turn(s), ${(res.wallMs / 1000).toFixed(1)} s, gen ${res.totals.predictedN} tok` +
    (res.totals.draftN ? `, draft acc ${(100 * res.totals.draftAccepted / res.totals.draftN).toFixed(0)}%` : '') + `, transcript ${transcript}`);
  if (res.error) console.error(res.error);
  console.log(res.answer);
}
