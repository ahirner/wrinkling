// The results/*.csv files: one header line, then one row per run (or per probe measurement).
import { existsSync } from 'node:fs';
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';

type Cell = string | number | undefined;

export function parseCsv(text: string): Record<string, string>[] {
  const [head, ...lines] = text.trim().split('\n');
  const keys = head.split(',');
  return lines.map((l) => {
    const vals = [...l.matchAll(/("(?:[^"]|"")*"|[^,]*)(,|$)/g)].map((m) => m[1].replace(/^"|"$/g, '').replace(/""/g, '"'));
    return Object.fromEntries(keys.map((k, i) => [k, vals[i] ?? '']));
  });
}

const cell = (v: Cell) => (v === undefined ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
const line = (keys: readonly string[], row: Record<string, Cell>) => keys.map((k) => cell(row[k])).join(',') + '\n';

export async function readCsv(file: string) {
  return parseCsv(await readFile(file, 'utf8'));
}

export async function writeCsv(file: string, keys: readonly string[], rows: Record<string, Cell>[]) {
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, keys.join(',') + '\n' + rows.map((r) => line(keys, r)).join(''));
}

/** Appends rows; refuses to mix column layouts in one file. */
export async function appendCsv(file: string, keys: readonly string[], rows: Record<string, Cell>[]) {
  if (!existsSync(file)) return writeCsv(file, keys, rows);
  const head = (await readFile(file, 'utf8')).split('\n', 1)[0];
  if (head !== keys.join(',')) throw new Error(`${file} has other columns than this version writes; rebuild or move it aside`);
  await appendFile(file, rows.map((r) => line(keys, r)).join(''));
}
