import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { compareRows } from './graders.ts';
import { runIsolated } from './isolate.ts';
import type { TaskRow } from './suite.ts';
import { median, taskColumns } from './summary.ts';

test('isolated commands write only to their workspace, reach no network, read no hidden paths', async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'isolate-'));
  const ws = path.join(root, 'ws'), hidden = path.join(root, 'hidden');
  await mkdir(ws); await mkdir(hidden);
  await writeFile(path.join(hidden, 'proof.js'), 'answer');
  const node = (code: string) => runIsolated(process.execPath, ['-e', code], { writable: [ws], hidden: [hidden], timeoutMs: 20_000 });

  assert.equal((await node(`require('fs').writeFileSync(${JSON.stringify(path.join(ws, 'a'))}, 'x')`)).code, 0);
  assert.equal((await node(`require('fs').writeFileSync(require('os').tmpdir() + '/t', 'x')`)).code, 0);
  assert.match((await node(`require('fs').writeFileSync(${JSON.stringify(path.join(root, 'b'))}, 'x')`)).stderr, /EPERM/);
  assert.equal(existsSync(path.join(root, 'b')), false);
  assert.match((await node(`require('fs').readFileSync(${JSON.stringify(path.join(hidden, 'proof.js'))})`)).stderr, /EPERM/);
  const net = await node(`require('net').connect(443, '1.1.1.1').on('connect', () => console.log('connected')).on('error', (e) => console.log(e.code))`);
  assert.notEqual(net.stdout.trim(), 'connected');
});

test('isolated commands die with their children on timeout', async () => {
  const t0 = performance.now();
  const r = await runIsolated(process.execPath, ['-e', `require('child_process').spawn('sleep', ['30'], { stdio: 'ignore' }); setInterval(() => {}, 1000)`], { timeoutMs: 500 });
  assert.equal(r.ended, 'timeout');
  assert.ok(performance.now() - t0 < 5000);
});

test('BIRD rows compare as sets, and as sequences for ordered questions', () => {
  const gold = [[1, 'a'], [2, 'b']];
  assert.deepEqual(compareRows([[2, 'b'], [1, 'a']], gold), { sameSet: true, sameSequence: false });
  assert.deepEqual(compareRows([[1, 'a'], [2, 'b']], gold), { sameSet: true, sameSequence: true });
  assert.deepEqual(compareRows([[1, 'a']], gold), { sameSet: false, sameSequence: false });
});

test('run summaries keep failed setups in the denominator and use the true median', () => {
  assert.equal(median([4, 1, 3, 2]), 2.5);
  assert.equal(median([3, 1, 2]), 2);
  const ran = (id: string, wallMs: number, correct: boolean): TaskRow => ({
    id, kind: 'bird', outcome: 'graded', correct, detail: '', answer: '', finish: 'answer', turns: 1, wallMs, perTurn: [],
    totals: { promptN: 0, cacheN: 0, predictedN: 0, predictedMs: 0, promptMs: 0, draftN: 0, draftAccepted: 0, toolCalls: 0, interruptedDeltas: 0 },
  });
  const rows: TaskRow[] = [ran('a', 10_000, true), ran('b', 30_000, false), { id: 'c', kind: 'bird', outcome: 'setup_failed', correct: false, detail: 'setup failed' }];
  const s = taskColumns(rows, 4);
  assert.deepEqual({ status: s.status, tasks: s.tasks, correct: s.correct, bird: s.bird, errors: s.errors, median_s: s.median_s },
    { status: 'incomplete', tasks: 4, correct: 1, bird: '1/3', errors: 1, median_s: 20 });
});
