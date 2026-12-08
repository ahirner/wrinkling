// Executes one read-only SQLite query and prints {columns, rows, truncated} as JSON.
// Runs in a child process so a runaway query can be killed (node:sqlite is synchronous).
// Usage: node bench/sql-exec.ts <db-path> <max-rows> <<< "SELECT ..."
import { DatabaseSync } from 'node:sqlite';

const [dbPath, maxRowsArg] = process.argv.slice(2);
const maxRows = Number(maxRowsArg ?? 200);
const query = (await new Response(process.stdin as any).text()).trim();
try {
  const db = new DatabaseSync(dbPath, { readOnly: true });
  const stmt = db.prepare(query);
  stmt.setReturnArrays?.(true);
  const columns = stmt.columns().map((c: any) => c.name);
  const rows: unknown[][] = [];
  let truncated = false;
  for (const r of stmt.iterate() as Iterable<any>) {
    if (rows.length >= maxRows) { truncated = true; break; }
    rows.push(Array.isArray(r) ? r : Object.values(r));
  }
  process.stdout.write(JSON.stringify({ columns, rows, truncated }, (_k, v) => (typeof v === 'bigint' ? Number(v) : v)));
} catch (e: any) {
  process.stdout.write(JSON.stringify({ error: e?.message ?? String(e) }));
}
