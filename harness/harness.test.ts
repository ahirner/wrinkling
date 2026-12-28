import assert from 'node:assert/strict';
import { createServer, type ServerResponse } from 'node:http';
import { mkdtemp, mkdir, symlink, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { after, test } from 'node:test';
import { runAgent } from './agent.ts';
import { chatDefaults, InterruptedStream, streamChat } from './llm.ts';
import { createSandbox, fsHost } from './sandbox.ts';

/** A chat endpoint stub; `respond` writes the SSE body of each request. */
async function stubServer(respond: (res: ServerResponse, n: number, body: any) => void, model = 'inkling') {
  let n = 0;
  const server = createServer(async (req, res) => {
    if (req.url === '/v1/models') return res.end(JSON.stringify({ data: [{ id: model }] }));
    let body = '';
    for await (const chunk of req) body += chunk;
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    respond(res, n++, JSON.parse(body));
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  after(() => { server.closeAllConnections(); server.close(); });
  return `http://127.0.0.1:${(server.address() as { port: number }).port}`;
}
const sse = (res: ServerResponse, ev: unknown) => res.write(`data: ${JSON.stringify(ev)}\n\n`);
const delta = (d: Record<string, unknown>, finish: string | null = null) => ({ choices: [{ delta: d, finish_reason: finish }] });

test('fs host functions stay inside the workspace, also through symlinks', async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'fs-host-'));
  const ws = path.join(root, 'ws'), outside = path.join(root, 'outside');
  await mkdir(ws); await mkdir(outside);
  await writeFile(path.join(outside, 'secret.txt'), 'secret');
  await symlink(outside, path.join(ws, 'link'));
  const call = { signal: new AbortController().signal };
  const fs = fsHost(ws);
  assert.equal(await fs.write(call, 'a/b.txt', 'ok'), 'wrote 2 bytes to a/b.txt');
  assert.equal(await fs.read(call, 'a/b.txt'), 'ok');
  for (const p of ['../outside/secret.txt', 'link/secret.txt', 'link/new.txt', path.join(outside, 'secret.txt')]) {
    await assert.rejects(async () => fs.read(call, p), /outside workspace/, p);
    await assert.rejects(async () => fs.write(call, p, 'x'), /outside workspace/, p);
  }
  assert.deepEqual(await fs.list(call), ['a/b.txt']);
});

test('a stream counts as complete only with a terminal event', async () => {
  const url = await stubServer((res, n) => {
    sse(res, delta({ content: 'partial' }));
    if (n === 1) { sse(res, delta({}, 'stop')); res.write('data: [DONE]\n\n'); }
    res.end();
  });
  await assert.rejects(streamChat(url, {}), (e) => e instanceof InterruptedStream && !e.aborted && e.partial.content === 'partial');
  assert.equal((await streamChat(url, {})).content, 'partial');
});

test('Glimmer receives its sampling settings, the effort override and the image signature despite a misleading extension', async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'chart-'));
  const chart = path.join(root, 'chart.png');
  await writeFile(chart, Buffer.from('ffd8ffe0', 'hex'));
  const url = await stubServer((res, _, body) => {
    assert.equal(body.messages[1].content[0].image_url.url, 'data:image/jpeg;base64,/9j/4A==');
    assert.equal(body.reasoning_effort, 'low');
    assert.equal(body.temperature, 0);
    assert.equal(body.top_p, 0.95);
    assert.equal(body.top_k, 64);
    assert.ok(!('min_p' in body));
    sse(res, delta({ content: 'ok' }, 'stop'));
    res.end();
  }, 'glimmer_1_5');
  const defaults = await chatDefaults(url);
  assert.equal(defaults.effort, 'medium');
  const result = await runAgent({ baseUrl: url, prompt: 'read', images: [chart], hostFunctions: {}, apiDoc: '', ...defaults, effort: 'low' });
  assert.equal(result.answer, 'ok');
});

test('the task deadline bounds tool calls and cut-off turns', async () => {
  // Every turn asks for one js call into a host function that only returns when aborted.
  const toolCall = delta({ tool_calls: [{ index: 0, id: 'c1', function: { name: 'js', arguments: JSON.stringify({ code: 'return slow.wait()' }) } }] });
  const toolUrl = await stubServer((res) => { sse(res, toolCall); sse(res, delta({}, 'tool_calls')); res.end(); });
  const hostFunctions = { slow: { wait: ({ signal }: { signal: AbortSignal }) => new Promise((r) => signal.addEventListener('abort', () => r('aborted'))) } };
  const t0 = performance.now();
  const blocked = await runAgent({ baseUrl: toolUrl, prompt: 'go', hostFunctions, apiDoc: '', timeMs: 500 });
  assert.equal(blocked.finish, 'timeout');
  assert.ok(performance.now() - t0 < 3000, `took ${performance.now() - t0} ms`);

  // A turn that streams forever is cut at the deadline and still accounted for.
  const streamUrl = await stubServer((res) => {
    const timer = setInterval(() => sse(res, delta({ reasoning_content: 'hmm ' })), 20);
    res.on('close', () => clearInterval(timer));
  });
  const cut = await runAgent({ baseUrl: streamUrl, prompt: 'go', hostFunctions: {}, apiDoc: '', timeMs: 300 });
  assert.equal(cut.finish, 'timeout');
  assert.equal(cut.turns, 1);
  assert.ok(cut.perTurn[0].interrupted!.deltas > 0 && cut.totals.interruptedDeltas === cut.perTurn[0].interrupted!.deltas);
});

test('sandbox host errors reach the guest with their message', async () => {
  const sandbox = createSandbox({ h: { fail: () => { throw new Error('boom'); } } });
  const r = await sandbox.run('h.fail()');
  assert.equal(r.ok, false);
  assert.match(r.error!, /h\.fail: boom/);
});
