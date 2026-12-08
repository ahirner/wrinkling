// Run summaries: the row a bench run contributes to results/<suite>.csv, derived from its task rows.
import { KINDS, type TaskRow } from './suite.ts';

export function median(xs: number[]): number | undefined {
  if (!xs.length) return undefined;
  const s = [...xs].sort((a, b) => a - b), mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export const SUMMARY_KEYS = [
  'date', 'config', 'args', 'commit', 'suite', 'effort', 'status', 'tasks', 'correct', ...KINDS, 'errors', 'timeouts',
  'total_s', 'median_s', 'turns', 'prompt_tok', 'cached_tok', 'gen_tok', 'gen_tps', 'draft_acc', 'vision',
  // Memory: `footprint_est_gib` adds the peak dirty footprint to the mapped model files at exit, which need not
  // coincide, so it estimates the process total; the *_mib columns are llama.cpp's Metal breakdown at exit.
  'footprint_est_gib', 'dirty_peak_gib', 'mtl_used_mib', 'model_mib', 'context_mib', 'compute_mib', 'other_mib', 'splits',
  'note',
] as const;

export type Summary = Partial<Record<(typeof SUMMARY_KEYS)[number], string | number>>;

/**
 * Columns derived from the task rows. `planned` tasks stay in the denominator even when they failed
 * to set up or never ran; such runs, and runs with harness errors, are marked incomplete.
 */
export function taskColumns(rows: TaskRow[], planned: number): Summary {
  const ran = rows.flatMap((r) => (r.outcome === 'setup_failed' ? [] : [r]));
  const sum = (f: (r: (typeof ran)[number]) => number) => ran.reduce((a, r) => a + f(r), 0);
  const errors = rows.filter((r) => r.outcome !== 'graded' || r.finish === 'error').length;
  const genN = sum((r) => r.totals.predictedN), genMs = sum((r) => r.totals.predictedMs);
  const draftN = sum((r) => r.totals.draftN), draftAcc = sum((r) => r.totals.draftAccepted);
  const mid = median(ran.map((r) => r.wallMs));
  const byKind = Object.fromEntries(KINDS.map((k) => {
    const rs = rows.filter((r) => r.kind === k);
    return [k, rs.length ? `${rs.filter((r) => r.correct).length}/${rs.length}` : ''];
  }));
  return {
    status: rows.length === planned && errors === 0 ? 'complete' : 'incomplete',
    tasks: planned, correct: rows.filter((r) => r.correct).length, ...byKind, errors,
    timeouts: ran.filter((r) => r.finish === 'timeout').length,
    total_s: +(sum((r) => r.wallMs) / 1000).toFixed(1), median_s: mid === undefined ? '' : +(mid / 1000).toFixed(1),
    turns: sum((r) => r.turns), prompt_tok: sum((r) => r.totals.promptN), cached_tok: sum((r) => r.totals.cacheN), gen_tok: genN,
    gen_tps: genMs ? +((genN / genMs) * 1000).toFixed(1) : '', draft_acc: draftN ? +(draftAcc / draftN).toFixed(3) : '',
  };
}

/** Ranking charge per task solved fewer than the top run: the longest per-task cap (Aider, 10 min). */
export const SHORTFALL_PENALTY_S = 600;

/** Total time plus the shortfall penalty; lower ranks better. */
export const penalizedSeconds = (totalS: number, correct: number, topCorrect: number) =>
  totalS + SHORTFALL_PENALTY_S * (topCorrect - correct);

export const pickSummary =(s: Summary): Summary => Object.fromEntries(SUMMARY_KEYS.map((k) => [k, s[k] ?? '']));
