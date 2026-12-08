// Builds the bench: seeded task selections (committed manifests in bench/tasks/) and their data
// (gitignored, in bench/data/). With an existing manifest, only the data is (re)fetched, so the
// selection stays fixed; pass --reselect to draw a new one.
// Usage: node bench/prepare.ts [--only chartqa,aider,bird] [--reselect]
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from 'node:util';

const ROOT = path.resolve(import.meta.dirname, '..');
export const DATA = path.join(ROOT, 'bench/data');
export const TASKS = path.join(ROOT, 'bench/tasks');
const SEED = 20261208;
const N = 12;

// Pinned sources.
const CHARTQA = { dataset: 'HuggingFaceM4/ChartQA', revision: 'b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5', split: 'test', humanRows: 1250 };
const POLYGLOT = { repo: 'Aider-AI/polyglot-benchmark', commit: '7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f' };
const BIRD = {
  dataset: 'birdsql/bird_mini_dev', split: 'mini_dev_sqlite',
  dbRepo: 'egtimer/bird-minidev-databases', dbRevision: '10464f6b00d2e46d742d3318509bf9330a44a6b9',
  dbSha256: 'cc48ba16838204e4e214512030cb572eeb5f7bcdd999bae4b9b6ff12ec13b92f',
};
// Aider JS exercise used by the smoke suite (kept out of the full selection).
export const SMOKE_EXERCISE = 'list-ops';

function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const shuffled = <T>(xs: T[], seed = SEED) => {
  const r = mulberry32(seed), a = [...xs];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
};
const sha256 = (b: Buffer) => createHash('sha256').update(b).digest('hex');
const getJson = async (url: string) => {
  for (let attempt = 1; ; attempt++) {
    const res = await fetch(url);
    if (res.ok) return res.json() as Promise<any>;
    if (attempt >= 4) throw new Error(`GET ${url}: HTTP ${res.status} ${await res.text()}`);
    await new Promise((r) => setTimeout(r, 2000 * attempt));
  }
};
const readManifest = async <T>(name: string): Promise<T | undefined> =>
  existsSync(path.join(TASKS, name)) ? JSON.parse(await readFile(path.join(TASKS, name), 'utf8')) : undefined;
const writeManifest = (name: string, v: unknown) => writeFile(path.join(TASKS, name), JSON.stringify(v, null, 2) + '\n');

// ---------------------------------------------------------------- ChartQA (human-written questions)
export interface ChartTask { id: string; row: number; question: string; answers: string[]; image: string; imageSha256: string }

async function prepareChartQA(reselect: boolean) {
  const dir = path.join(DATA, 'chartqa');
  await mkdir(dir, { recursive: true });
  const old = reselect ? undefined : await readManifest<{ tasks: ChartTask[] }>('chartqa.json');
  const rows = old ? old.tasks.map((t) => t.row) : shuffled([...Array(CHARTQA.humanRows).keys()]).slice(0, N);
  const tasks: ChartTask[] = [];
  for (const row of rows) {
    // Row offsets index the human-only subset as served by the datasets-server filter endpoint.
    const q = new URLSearchParams({ dataset: CHARTQA.dataset, config: 'default', split: CHARTQA.split, where: '"human_or_machine"=0', offset: String(row), length: '1' });
    const d = await getJson(`https://datasets-server.huggingface.co/filter?${q}`);
    const r = d.rows[0].row;
    if (!String(r.image.src).includes(CHARTQA.revision)) throw new Error(`ChartQA revision changed: ${r.image.src}`);
    const img = Buffer.from(await (await fetch(r.image.src)).arrayBuffer());
    const file = `chartqa/${row}.png`;
    await writeFile(path.join(DATA, file), img);
    const t: ChartTask = { id: `chartqa-${row}`, row, question: r.query, answers: r.label, image: file, imageSha256: sha256(img) };
    const was = old?.tasks.find((x) => x.row === row);
    if (was && was.imageSha256 !== t.imageSha256) throw new Error(`ChartQA image changed for row ${row}`);
    tasks.push(t);
    console.log(`chartqa ${row}: ${t.question} -> ${JSON.stringify(t.answers)}`);
  }
  await writeManifest('chartqa.json', { source: CHARTQA, tasks });
}

// ---------------------------------------------------------------- Aider polyglot, JavaScript
export interface AiderTask { id: string; solution: string[]; test: string[]; example: string[] }
export const AIDER_DIR = path.join(DATA, 'aider-js');

async function prepareAider(reselect: boolean) {
  const practice = path.join(AIDER_DIR, 'practice');
  if (!existsSync(practice)) {
    const tmp = path.join(AIDER_DIR, 'extract');
    await rm(tmp, { recursive: true, force: true });
    await mkdir(tmp, { recursive: true });
    const tgz = path.join(AIDER_DIR, 'polyglot.tar.gz');
    const buf = Buffer.from(await (await fetch(`https://codeload.github.com/${POLYGLOT.repo}/tar.gz/${POLYGLOT.commit}`)).arrayBuffer());
    await writeFile(tgz, buf);
    const prefix = `polyglot-benchmark-${POLYGLOT.commit}/javascript/exercises/practice`;
    execFileSync('tar', ['-xzf', tgz, '-C', tmp, prefix]);
    await rename(path.join(tmp, prefix), practice);
    await rm(tmp, { recursive: true, force: true });
    await rm(tgz);
  }
  // Shared test toolchain (the devDependencies the exercises need to run jest), installed once.
  if (!existsSync(path.join(AIDER_DIR, 'node_modules/jest'))) {
    await writeFile(path.join(AIDER_DIR, 'package.json'), JSON.stringify({
      name: 'aider-js-toolchain', private: true,
      devDependencies: { '@babel/core': '^7.25.2', '@exercism/babel-preset-javascript': '^0.2.1', 'babel-jest': '^29.6.4', 'core-js': '~3.37.1', jest: '^29.7.0' },
    }, null, 2));
    execFileSync('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund'], { cwd: AIDER_DIR, stdio: 'inherit' });
  }
  const all = (await readdir(practice)).filter((n) => existsSync(path.join(practice, n, '.meta/config.json'))).sort();
  const old = reselect ? undefined : await readManifest<{ tasks: AiderTask[] }>('aider.json');
  const ids = old ? old.tasks.map((t) => t.id) : shuffled(all.filter((n) => n !== SMOKE_EXERCISE)).slice(0, N);
  const task = async (id: string): Promise<AiderTask> => {
    const cfg = JSON.parse(await readFile(path.join(practice, id, '.meta/config.json'), 'utf8'));
    return { id, solution: cfg.files.solution, test: cfg.files.test, example: cfg.files.example };
  };
  const tasks = await Promise.all(ids.map(task));
  await writeManifest('aider.json', { source: POLYGLOT, exercises: all.length, smoke: await task(SMOKE_EXERCISE), tasks });
  console.log(`aider: ${all.length} exercises; smoke ${SMOKE_EXERCISE}; full ${ids.join(', ')}`);
}

// ---------------------------------------------------------------- BIRD mini-dev (SQLite)
/** `ordered`: the question asks for a row order, so results are compared as sequences rather than sets. */
export interface BirdTask { id: string; questionId: number; db: string; question: string; evidence: string; sql: string; difficulty: string; ordered?: true }
export const BIRD_DB_DIR = path.join(DATA, 'bird/db');
// Selected questions whose wording asks for a row order (e.g. "newest comment first").
const BIRD_ORDERED = new Set([124]);

async function prepareBird(reselect: boolean) {
  const dir = path.join(DATA, 'bird');
  const zip = path.join(dir, 'minidev.zip');
  if (!existsSync(BIRD_DB_DIR)) {
    if (!existsSync(zip)) {
      await mkdir(dir, { recursive: true });
      execFileSync(path.join(ROOT, '.venv/bin/hf'), ['download', BIRD.dbRepo, 'minidev.zip', '--repo-type', 'dataset', '--revision', BIRD.dbRevision, '--local-dir', dir], { stdio: 'inherit' });
    }
    const digest = execFileSync('shasum', ['-a', '256', zip], { encoding: 'utf8' }).split(' ')[0];
    if (digest !== BIRD.dbSha256) throw new Error(`minidev.zip sha256 mismatch: ${digest}`);
    const entries = execFileSync('unzip', ['-Z1', zip], { encoding: 'utf8', maxBuffer: 64 << 20 }).split('\n').filter((e) => e.endsWith('.sqlite') && !path.basename(e).startsWith('._'));
    await mkdir(BIRD_DB_DIR, { recursive: true });
    execFileSync('unzip', ['-o', '-j', zip, ...entries, '-d', BIRD_DB_DIR], { stdio: 'ignore' });
  }
  const rows: any[] = [];
  for (let offset = 0; ; offset += 100) {
    const q = new URLSearchParams({ dataset: BIRD.dataset, config: 'default', split: BIRD.split, offset: String(offset), length: '100' });
    const d = await getJson(`https://datasets-server.huggingface.co/rows?${q}`);
    rows.push(...d.rows.map((r: any) => r.row));
    if (rows.length >= d.num_rows_total) break;
  }
  const toTask = (r: any): BirdTask => ({
    id: `bird-${r.question_id}`, questionId: r.question_id, db: r.db_id, question: r.question, evidence: r.evidence, sql: r.SQL, difficulty: r.difficulty,
    ...(BIRD_ORDERED.has(r.question_id) ? { ordered: true as const } : {}),
  });
  const old = reselect ? undefined : await readManifest<{ tasks: BirdTask[] }>('bird.json');
  let tasks: BirdTask[];
  if (old) {
    tasks = old.tasks.map((t) => {
      const r = rows.find((x) => x.question_id === t.questionId);
      if (!r || r.SQL !== t.sql || r.question !== t.question) throw new Error(`BIRD question ${t.questionId} changed upstream`);
      return toTask(r);
    });
  } else {
    // 4 per difficulty, spreading over databases (at most one question per db and difficulty, at most 2 per db).
    tasks = [];
    const perDb = new Map<string, number>();
    for (const diff of ['simple', 'moderate', 'challenging']) {
      const used = new Set<string>();
      for (const r of shuffled(rows.filter((x) => x.difficulty === diff))) {
        if (used.size === N / 3) break;
        if (used.has(r.db_id) || (perDb.get(r.db_id) ?? 0) >= 2) continue;
        used.add(r.db_id); perDb.set(r.db_id, (perDb.get(r.db_id) ?? 0) + 1);
        tasks.push(toTask(r));
      }
    }
  }
  for (const t of tasks) if (!existsSync(path.join(BIRD_DB_DIR, `${t.db}.sqlite`))) throw new Error(`missing database ${t.db}.sqlite`);
  await writeManifest('bird.json', { source: { ...BIRD, rows: rows.length }, tasks });
  console.log(`bird: ${tasks.map((t) => `${t.questionId}/${t.db}/${t.difficulty}`).join(', ')}`);
}

if (import.meta.main) {
  const { values } = parseArgs({ options: { only: { type: 'string', default: 'chartqa,aider,bird' }, reselect: { type: 'boolean', default: false } } });
  await mkdir(TASKS, { recursive: true });
  const only = values.only!.split(',');
  if (only.includes('chartqa')) await prepareChartQA(values.reselect!);
  if (only.includes('aider')) await prepareAider(values.reselect!);
  if (only.includes('bird')) await prepareBird(values.reselect!);
}
