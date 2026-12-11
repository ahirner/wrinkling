// Streaming client for an OpenAI-compatible chat endpoint.
// Streaming also avoids fetch's 300 s headers timeout: llama-server sends headers at once and
// SSE keepalives during long prefills.

export interface ToolCall { id?: string; name: string; args: string }

export interface ChatOutput {
  content: string;
  reasoning: string;
  calls: ToolCall[];
  finishReason: string;
  /** llama.cpp's per-request timings (prompt_n, cache_n, predicted_n, draft_n, ...), if sent. */
  timings: Record<string, number> | undefined;
}

/** Thrown when a stream ends or aborts before its terminal event; carries what arrived so far. */
export class InterruptedStream extends Error {
  readonly partial: { content: string; reasoning: string; deltas: number };
  readonly aborted: boolean;
  constructor(message: string, partial: InterruptedStream['partial'], aborted: boolean) {
    super(message);
    this.partial = partial;
    this.aborted = aborted;
  }
}

/**
 * Posts a streaming chat completion and accumulates content, reasoning, tool calls and timings.
 * A response counts as complete only after a finish reason or `[DONE]` arrives.
 */
export async function streamChat(baseUrl: string, body: Record<string, unknown>, signal?: AbortSignal): Promise<ChatOutput> {
  let content = '', reasoning = '', deltas = 0, finishReason: string | undefined, timings: ChatOutput['timings'], done = false;
  const calls: ToolCall[] = [];
  try {
    const res = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: process.env.OPENAI_MODEL ?? 'local-model', ...body, stream: true }),
      signal,
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 2000)}`);
    const decoder = new TextDecoder();
    let buf = '';
    for await (const chunk of res.body as unknown as AsyncIterable<Uint8Array>) {
      buf += decoder.decode(chunk, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') { done = true; continue; }
        const ev = JSON.parse(data);
        if (ev.error) throw new Error(`server error: ${JSON.stringify(ev.error)}`);
        if (ev.timings) timings = ev.timings;
        const choice = ev.choices?.[0];
        if (!choice) continue;
        const delta = choice.delta ?? {};
        if (delta.content) { content += delta.content; deltas++; }
        if (delta.reasoning_content) { reasoning += delta.reasoning_content; deltas++; }
        for (const tc of delta.tool_calls ?? []) {
          const call = (calls[tc.index ?? calls.length] ??= { name: '', args: '' });
          if (tc.id) call.id = tc.id;
          if (tc.function?.name) call.name += tc.function.name;
          if (tc.function?.arguments) { call.args += tc.function.arguments; deltas++; }
        }
        if (choice.finish_reason) finishReason = choice.finish_reason;
      }
    }
  } catch (e: any) {
    if (signal?.aborted) throw new InterruptedStream('aborted', { content, reasoning, deltas }, true);
    throw e;
  }
  if (!finishReason && !done) throw new InterruptedStream('stream ended before a finish reason', { content, reasoning, deltas }, false);
  return { content, reasoning, calls: calls.filter(Boolean), finishReason: finishReason ?? 'stop', timings };
}
