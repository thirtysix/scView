import { apiFetch } from "./client";
import type { PairedDesign, PairedTest } from "@/lib/donorPlot";

export interface CompositionRequest {
  condition_key: string;
  group_key: string;
  /** Donor / sample column; left out, the backend picks the most donor-like one. */
  sample_key?: string;
  /** Values of the condition column to compare (default: all). */
  conditions?: string[];
  /** The baseline condition (default: the first). */
  reference?: string;
  transform?: "logit" | "asin";
  /** Left out: paired when every donor is in every condition. */
  paired?: boolean;
  /** limma's robust empirical Bayes (propeller's default); false: the plain fit. */
  robust?: boolean;
  /** Values of the sample column to leave out. */
  exclude_samples?: string[];
  /** Shares among these cells only: the column and its value(s). */
  within_column?: string;
  within_value?: string | string[];
  /** Person column the samples nest in, for the repeated-donor warning (default: detected). */
  donor_key?: string;
  /** Per-sample columns in the design before the condition (sex, batch, the animal). */
  covariates?: string[];
  /** Ordered conditions: each group's linear trend over `conditions` in the order given
   *  (the first as the start; leave `reference` out); "linear+quadratic" also tests a bend. */
  trend?: "linear" | "linear+quadratic";
  /** With a trend: one increasing number per condition (default 1, 2, 3 ...). */
  scores?: number[];
}

export interface CompositionGroup {
  group: string;
  /** Condition -> mean share of the cells over its samples (0-1); null without samples. */
  props: Record<string, number | null>;
  n_cells: Record<string, number>;
  /** Mean share in the other condition / the reference (two conditions only). */
  fold_change: number | null;
  /** Moderated t (two conditions) or F (more). */
  stat: number | null;
  pval: number | null;
  fdr: number | null;
  /** This group's prior df; smaller for an outlying variance (robust). null: infinite. */
  df_prior: number | null;
  /** Wilcoxon signed-rank + paired t on the raw shares (%) of the donors in both conditions; null unless paired with two. */
  paired_test: PairedTest | null;
  /** Trend only (absent otherwise and from older servers): the odds ratio per level step
   *  (logit; null on arcsin), the slope of the level means in percentage points per step,
   *  and the quadratic term's t, p and FDR when asked. */
  ratio_per_step?: number | null;
  points_per_step?: number | null;
  quad_stat?: number | null;
  quad_pval?: number | null;
  quad_fdr?: number | null;
}

export interface CompositionSample {
  sample: string;
  condition: string;
  n_cells: number;
  /** Share of each group, in `groups` order. */
  props: number[];
}

export interface CompositionResult {
  condition_key: string;
  sample_key: string | null;
  sample_key_detected: boolean;
  group_key: string;
  /** Reference first. */
  conditions: string[];
  reference: string;
  transform: "logit" | "asin";
  robust: boolean;
  /** Robust: groups whose variance is an outlier, given a smaller prior df. */
  n_outliers: number;
  tested: boolean;
  /** "blocked on <column>": the person column as a covariate, its samples spanning the conditions
   *  (the model pairing by that column fits). */
  design: "paired" | "unpaired" | `blocked on ${string}` | null;
  test: "moderated t" | "moderated F" | "moderated t (linear trend)" | null;
  df_residual: number | null;
  /** Empirical-Bayes prior df (robust: the non-outliers'); null when tested means infinite. */
  df_prior: number | null;
  n_samples: Record<string, number>;
  n_cells: Record<string, number>;
  n_significant: number;
  fdr_threshold: number;
  /** How many groups a chi-square on the pooled cells would call significant. */
  n_significant_cell_level: number | null;
  groups: CompositionGroup[];
  samples: CompositionSample[];
  warnings: string[];
  notes: string[];
  dropped_samples: string[];
  /** Whether any donor occurs in more than one condition, and how many are in all; `blocked_on`:
   *  the person column blocked on as a covariate (absent from older servers). */
  pairing: PairedDesign & { blocked_on?: string };
  /** The rest are absent from older servers. */
  within?: { column: string; values: string[]; n_cells: number } | null;
  excluded_samples?: string[] | null;
  /** Samples nested in people with several per person (the warning names them). */
  repeated_donors?: { donor_key: string; n_samples: number; n_donors: number; donors: Record<string, number> } | null;
  /** e.g. "'cell_type' by 'disease' (MS vs normal); within class = OL". */
  comparison?: string;
  /** The covariates in the design, and those left out (and why). Absent from older servers. */
  covariates?: string[];
  covariate_notes?: string[];
  /** The stored result's id (Results). */
  result_id?: string | null;
  /** Set for a trend over ordered conditions (absent from older servers). */
  trend?: "linear" | "linear+quadratic" | null;
  scores?: number[] | null;
  n_significant_quadratic?: number | null;
}

/**
 * Replicate-aware composition test (propeller-style): per-sample shares of each
 * group, logit (or arcsin-sqrt), a moderated t / F test with the samples as
 * replicates, Benjamini-Hochberg across groups.
 */
export async function testComposition(
  datasetId: string,
  body: CompositionRequest,
): Promise<CompositionResult> {
  return apiFetch<CompositionResult>(`/datasets/${datasetId}/composition/test`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}
