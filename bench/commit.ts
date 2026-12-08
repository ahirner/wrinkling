// The code a result row was measured with: short HEAD hash, suffixed -dirty when tracked files outside
// results/ (the appended CSVs) differ from HEAD. A modified submodule counts as dirty.
import { execFileSync } from 'node:child_process';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');

export function codeCommit(): string {
  const git = (...args: string[]) => execFileSync('git', args, { cwd: ROOT, encoding: 'utf8' }).trim();
  try {
    const dirty = git('status', '--porcelain', '--untracked-files=no', '--', '.', ':!results') !== '';
    return git('rev-parse', '--short=7', 'HEAD') + (dirty ? '-dirty' : '');
  } catch { return ''; }
}
