/**
 * Ordered levels for a trend (composition and pseudobulk DE over, e.g., severity): the order
 * the user sets, and how a step's effect reads. The backend tests the levels in the order
 * sent, the first as the start (core/trend.py).
 */
import type { CompositionGroup, CompositionResult } from "@/api/composition";

/** Fewest levels a trend takes; with two, compare them directly. */
export const MIN_TREND_LEVELS = 3;

/** The levels kept, in the order chosen: `order` first (those still offered), then any
 *  offered value it does not name, in the column's own (saved) order. */
export function orderedLevels(
  values: readonly string[],
  order: readonly string[],
  left: readonly string[],
): string[] {
  const offered = new Set(values);
  const head = order.filter((v) => offered.has(v));
  const rest = values.filter((v) => !head.includes(v));
  return [...head, ...rest].filter((v) => !left.includes(v));
}

/** `levels` with the one at `i` moved one place earlier (-1) or later (+1); unchanged at an end. */
export function moveLevel(
  levels: readonly string[],
  i: number,
  by: -1 | 1,
): string[] {
  const j = i + by;
  if (i < 0 || i >= levels.length || j < 0 || j >= levels.length)
    return [...levels];
  const out = [...levels];
  [out[i], out[j]] = [out[j]!, out[i]!];
  return out;
}

/** "Healthy < Mild < Severe". */
export function orderText(levels: readonly string[]): string {
  return levels.join(" < ");
}

/** A trend row's change per level step: "×1.32 odds, +0.8 points" (logit), "+0.8 points" (arcsin). */
export function stepText(
  g: Pick<CompositionGroup, "ratio_per_step" | "points_per_step">,
): string {
  const parts: string[] = [];
  if (g.ratio_per_step != null && Number.isFinite(g.ratio_per_step)) {
    const r = g.ratio_per_step;
    parts.push(`×${r > 0 && r < 0.1 ? r.toPrecision(2) : r.toFixed(2)} odds`);
  }
  if (g.points_per_step != null && Number.isFinite(g.points_per_step)) {
    const p = g.points_per_step;
    parts.push(
      `${p >= 0 ? "+" : "−"}${Math.abs(p) < 0.1 ? Math.abs(p).toPrecision(1) : Math.abs(p).toFixed(1)} points`,
    );
  }
  return parts.join(", ") || "–";
}

/** Whether a composition result is a trend over ordered conditions. */
export function isTrend(
  r: Pick<CompositionResult, "trend"> | null | undefined,
): boolean {
  return Boolean(r?.trend);
}

/** Does this group rise or fall along the order, at the result's FDR threshold? */
export function trendDirection(
  g: CompositionGroup,
  r: CompositionResult,
): "rises" | "falls" | null {
  if (!r.tested || g.fdr == null || g.fdr >= r.fdr_threshold || g.stat == null)
    return null;
  return g.stat > 0 ? "rises" : "falls";
}
