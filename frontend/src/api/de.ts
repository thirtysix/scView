import type { PseudobulkGeneFilter } from "@/lib/deDetection";
import { apiFetch } from "./client";
import type { CellMethod } from "@/lib/deMethods";

export interface DEGene {
  gene: string;
  logfoldchange: number;
  /** null for logistic regression, which gives no p-values. */
  pval: number | null;
  pval_adj: number | null;
  /** Test statistic (Wilcoxon z, Welch t, logistic regression coefficient, DESeq2
   *  Wald): TF / pathway activity is scored on it, and GSEA ranks a cell-level
   *  result by it. */
  stat?: number | null;
}

/** The DE test: cell-level (wilcoxon, Welch "t-test", "logreg") or pseudobulk. */
export type DEMethod = CellMethod | "pseudobulk";

export interface DEResponse {
  n_selected: number;
  n_rest: number;
  label: string;
  genes: DEGene[];
  /** Replicate guard (/de/compare only). */
  replicate_key?: string | null;
  n_donors_a?: number | null;
  n_donors_b?: number | null;
  top_donor_share_a?: number | null;
  top_donor_share_b?: number | null;
  underreplicated?: boolean;
  /** The test that ran (absent from older servers: Wilcoxon). */
  method?: DEMethod;
  /** Pseudobulk (method "pseudobulk") only. */
  n_samples_a?: number | null;
  n_samples_b?: number | null;
  n_genes_tested?: number | null;
  design?: string | null;
  counts_source?: string | null;
  dropped_samples?: string[];
  /** Pseudobulk: the model, RUV factors used, each group's voom trend and
   *  variance, and the RUV factors against the samples (absent from older servers). */
  pb_method?: PseudobulkMethod | null;
  ruv_k?: number | null;
  heteroscedasticity?: PseudobulkHetero | null;
  ruv?: PseudobulkRuv | null;
  /** Pseudobulk: the covariates in the design, those left out (and why), and design
   *  cautions: replicates nested in donors, a side with under 3 donors. Absent from older servers. */
  covariates?: string[];
  covariate_notes?: string[];
  /** Pseudobulk: each numeric covariate read from text, with the number each value was read
   *  as (absent from older servers). */
  numeric_readings?: Record<string, NumericReading>;
  replicate_warnings?: string[];
  /** /de/compare: the two sides are also different batches (datasets, runs). */
  confounding?: DEConfounding | null;
  /** Cell-level: genes whose |log2FC| of 20+ comes from scanpy's 1e-9 pseudocount (absent from older servers). */
  fold_change_note?: string | null;
  /** Pseudobulk: how far the run got; `note` only when no gene is significant (absent from older servers). */
  significance?: {
    n_tested: number;
    n_significant: number;
    min_padj: number | null;
    min_padj_gene: string | null;
    n_nominal: number;
    n_nominal_expected: number;
    note: string | null;
  } | null;
  /** Pseudobulk: the genes each filter left out, and the rule (absent from older servers). */
  gene_filter?: PseudobulkGeneFilter | null;
  /** /de/compare, cell-level: a technology or batch value on one side only (absent from older servers). */
  technology_warnings?: string[];
  /** /de/compare: the sides' samples differ in sex (absent from older servers). */
  sex?: DESexDifference | null;
  /** Genes of `genes` that follow sex itself: XIST, TSIX, Y-chromosome genes
   *  (core/sex_check.py SEX_LINKED_GENES). Absent from older servers. */
  sex_linked?: string[];
  /** /de/compare: each side's share of every cluster/state (absent from older servers). */
  composition?: DEComposition | null;
  /** Names this result for GSEA, which could not send every gene back. */
  result_id?: string | null;
  /** Wilcoxon: the detection cut-off applied (null: none, as for pseudobulk or
   *  scaled expression) and the genes it left out; `n_genes_tested` counts the rest. */
  min_pct?: number | null;
  n_genes_skipped?: number | null;
  /** Every gene's larger detection fraction of the two sides, binned at 0.01 %:
   *  `detection[k]` genes were detected in [k, k + 1) / 10,000 of the cells. */
  detection?: number[] | null;
  /** The two sides' RNA content; null when the dataset holds no raw counts. */
  transcriptome_size?: TranscriptomeSize | null;
  /** Set by POST /de/trend: the levels in order, their scores, donor samples and cells per
   *  level; logfoldchange is then the log2 change per level step (per unit of score). */
  trend?: DETrend | null;
  /** POST /de/trend with trend "linear+quadratic": each tested gene's bend, in the order of
   *  `genes` (absent otherwise, and from older servers). */
  bend?: DEBendGene[] | null;
}

/** A gene's bend over ordered levels: `bend` is the log2 height of the middle of the range
 *  over the straight line joining the end levels (+ = a peak, - = a dip); `stat` has its sign;
 *  `pval_adj` is the FDR over the bend tests alone. */
export interface DEBendGene {
  gene: string;
  bend: number;
  stat: number | null;
  pval: number;
  pval_adj: number;
}

/** The pseudobulk model (backend core/pseudobulk.py): DESeq2, limma-voom,
 *  voomByGroup (a mean-variance trend per group) or edgeR QL (quasi-likelihood F). */
export type PseudobulkMethod = "deseq2" | "voom" | "voombygroup" | "edger_ql";

/** How a numeric covariate held as text was read ("54-year-old stage" -> 54): its unit
 *  (null: no unit word) and the first rows by number, of `n_values`. */
export interface NumericReading {
  unit: string | null;
  n_values: number;
  rows: { value: string; number: number; n_samples: number }[];
}

/** One group's voom trend (sqrt SD against mean log2 count) and variance. */
export interface PseudobulkHeteroGroup {
  group: string;
  n_samples: number;
  /** Median residual variance of log2 CPM, better-expressed half of the genes. */
  median_variance: number;
  /** [mean log2 count, sqrt SD] points along the trend. */
  trend: [number, number][];
}

/** Do the two groups' samples vary alike? `flag`: one varies `threshold`-fold more. */
export interface PseudobulkHetero {
  groups: PseudobulkHeteroGroup[];
  ratio: number | null;
  higher: string;
  flag: boolean;
  threshold: number;
  message: string;
}

export interface PseudobulkRuvFactor {
  name: string;
  r_condition: number | null;
  r_log_depth: number | null;
  r_n_cells: number | null;
  /** Share of the factor's variance between donors (paired designs only). */
  r2_donor: number | null;
}

/** The RUV factors added to the design and how they line up with the samples. */
export interface PseudobulkRuv {
  k: number;
  n_controls: number;
  control_source: string;
  factors: PseudobulkRuvFactor[];
  samples: { donor: string; group: string; n_cells: number; log10_depth: number; W: number[] }[];
  warning: string | null;
}

/** Median raw total counts per cell of the two sides (backend core/transcriptome_size.py). */
export interface TranscriptomeSize {
  /** The obs column, or where the counts were summed from. */
  source: string;
  median_a: number;
  median_b: number;
  /** Larger median over smaller; null when one is 0. */
  ratio: number | null;
  /** The ratio is `threshold` or more: fold changes of broadly expressed genes shift. */
  caution: boolean;
  threshold: number;
  /** A sample of each side's per-cell totals, for a violin. */
  values_a: number[];
  values_b: number[];
}

/** One group of a composition check: each side's share of it among the compared cells. */
export interface DECompositionGroup {
  group: string;
  n_a: number;
  n_b: number;
  /** Of side A's labelled compared cells (0-1). */
  share_a: number;
  share_b: number;
  /** (share_a - share_b) x 100. */
  diff_points: number;
  p?: number | null; // Fisher's exact test, computed for the candidates only
  /** Past `threshold_points`, with `min_cells` cells on a side. */
  flagged: boolean;
  /** Nearly absent from one side: maybe a state the comparison itself creates. */
  one_sided: boolean;
}

/** The two sides' composition by a label column (backend core/de_composition.py). */
export interface DEComposition {
  /** null: not checked; `note` says why. */
  column: string | null;
  label_a: string;
  label_b: string;
  /** The column was the active clustering (none asked for). */
  auto: boolean;
  n_a: number;
  n_b: number;
  /** Largest difference first; at most 50 (`n_groups` counts all). */
  groups: DECompositionGroup[];
  n_groups: number;
  warn: boolean;
  message: string | null;
  note: string | null;
  threshold_points: number;
  min_cells: number;
  max_p?: number; // Fisher's exact p a flagged group must be under
  n_missing?: number;
  /** The sides are different groups of `column`: composition is the comparison. */
  nested?: boolean;
}

/** /de/compare: the two sides' samples differ in sex (core/sex_check.py compare_sides), or,
 *  for a cell-level test, the share of their CELLS from female samples does ("cells"). */
export interface DESexDifference {
  kind: "confounded" | "imbalanced" | "unequal" | "cells";
  message: string;
  sample_key: string;
  /** Where each sample's sex came from: the metadata column, or a sex check already run. */
  source: string;
  /** Pseudobulk with the sex column as a covariate: sex is estimated apart from the condition. */
  adjusted?: boolean;
  /** Samples of each sex; "cells": cells of each sex and the female share. */
  a: { female?: number; male?: number; female_cells?: number; male_cells?: number; share_female?: number };
  b: { female?: number; male?: number; female_cells?: number; male_cells?: number; share_female?: number };
}

export interface DEConfounding {
  batch: string;
  condition: string;
  kind: "confounded" | "nested";
  message: string;
}

/**
 * One-vs-rest Wilcoxon differential expression for an arbitrary set of selected
 * cell indices (a lasso or a clicked cluster), over all genes — for a volcano plot.
 */
export async function computeDE(
  datasetId: string,
  indices: number[],
  label = "selection",
  minPct?: number,
  method?: CellMethod,
): Promise<DEResponse> {
  return apiFetch<DEResponse>(`/datasets/${datasetId}/de`, {
    method: "POST",
    body: JSON.stringify({
      indices,
      label,
      ...(minPct != null ? { min_pct: minPct } : {}),
      ...(method && method !== "wilcoxon" ? { method } : {}),
    }),
  });
}

export interface DECompareRequest {
  split_by: string;
  group_a: string;
  group_b: string;
  within_column?: string;
  within_value?: string;
  replicate_key?: string;
  /** "pseudobulk": per-donor count sums tested with limma-voom (default), edgeR QL or DESeq2 (needs replicate_key);
   *  the others are cell-level tests (Wilcoxon when absent). */
  method?: DEMethod;
  /** Pseudobulk only: the model (limma-voom when absent; servers before 0.61 used DESeq2) and RUV factors (0-3). */
  pb_method?: PseudobulkMethod;
  ruv_k?: number;
  /** Pseudobulk only: per-sample obs columns in the design (sex, batch, age; up to 4). */
  covariates?: string[];
  /** Cell-level: test only genes detected in this fraction of either group's cells. */
  min_pct?: number;
  /** The label column the composition check uses (the active clustering when absent). */
  composition_by?: string;
}

/**
 * DE between two groups of one obs column (A vs B), optionally within one
 * subgroup — e.g. dataset STIM vs CTRL within one cell type: cell-level Wilcoxon,
 * or donor-aware pseudobulk limma-voom or DESeq2. In the response, `n_selected` / `n_rest` are
 * the A / B cell counts.
 */
export async function computeDECompare(
  datasetId: string,
  body: DECompareRequest,
): Promise<DEResponse> {
  return apiFetch<DEResponse>(`/datasets/${datasetId}/de/compare`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export interface DETrend {
  levels: string[];
  scores: number[] | null;
  n_samples: Record<string, number>;
  n_cells: Record<string, number>;
  n_donors: number;
  paired: boolean;
  /** The person column blocked on as a covariate (its samples on several levels); absent from older servers. */
  blocked_on?: string | null;
  effect: string;
  /** With a bend tested: "linear+quadratic", the bend's unit and the genes that peak or dip
   *  at bend FDR < 0.05. */
  test?: "linear+quadratic";
  bend_effect?: string;
  n_bend_peak?: number;
  n_bend_dip?: number;
}

/** A linear trend over ordered values of one column, on donor pseudobulk sums. */
export interface DETrendRequest {
  split_by: string;
  /** In order, the first the start (3 to 12). */
  levels: string[];
  scores?: number[];
  within_column?: string;
  within_value?: string;
  replicate_key?: string;
  /** voom (default) or edger_ql; DESeq2 and voomByGroup do not take a trend. */
  pb_method?: "voom" | "edger_ql";
  covariates?: string[];
  genes?: string[];
  /** "linear+quadratic" also tests a bend (the quadratic term); the linear results do not change. */
  trend?: "linear" | "linear+quadratic";
}

/** Pseudobulk trend (POST /de/trend): stored like other DE results (result_id). */
export async function computeDETrend(datasetId: string, body: DETrendRequest): Promise<DEResponse> {
  return apiFetch<DEResponse>(`/datasets/${datasetId}/de/trend`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** One cell-level test of a methods comparison (backend core/de_methods.py). */
export interface DEMethodSummary {
  method: CellMethod;
  label: string;
  stat_label: string;
  has_pvalues: boolean;
  /** Genes with adjusted p <= 0.05; null without p-values (logistic regression). */
  n_significant: number | null;
  seconds: number;
}

/** Two tests' agreement: Jaccard of their top-N genes on each side and the
 *  Spearman correlation of their statistics. */
export interface DEMethodPair {
  a: CellMethod;
  b: CellMethod;
  jaccard_up: number | null;
  shared_up: number;
  jaccard_down: number | null;
  shared_down: number;
  spearman: number | null;
}

/** A gene in one test's top N on a side and no other test's: each test's rank. */
export interface DEMethodUnique {
  gene: string;
  method: CellMethod;
  side: "up" | "down";
  ranks: Record<string, number | null>;
}

export interface DEMethodsResponse {
  n_selected: number;
  n_rest: number;
  label: string;
  top_n: number;
  methods: DEMethodSummary[];
  pairs: DEMethodPair[];
  unique: DEMethodUnique[];
  /** Tests that cannot run here, with the reason (MAST). */
  unavailable: Record<string, string>;
  min_pct?: number | null;
  n_genes_tested: number;
  n_genes_skipped?: number | null;
}

/** The selection vs the rest under every cell-level test, and their agreement. */
export async function computeDEMethods(
  datasetId: string,
  body: { indices: number[]; label?: string; min_pct?: number; top_n?: number },
): Promise<DEMethodsResponse> {
  return apiFetch<DEMethodsResponse>(`/datasets/${datasetId}/de/methods`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** A vs B (as computeDECompare) under every cell-level test, and their agreement. */
export async function computeDECompareMethods(
  datasetId: string,
  body: Omit<DECompareRequest, "method"> & { top_n?: number },
): Promise<DEMethodsResponse> {
  return apiFetch<DEMethodsResponse>(`/datasets/${datasetId}/de/compare/methods`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}

/** What a composition check is asked about: the /de/compare scope, and the label column. */
export interface DECompositionParams {
  split_by: string;
  group_a: string;
  group_b: string;
  within_column?: string;
  within_value?: string;
  /** The label column; the active clustering when absent. */
  column?: string;
}

/**
 * Each side's share of every cluster/state among the cells a /de/compare of
 * these groups would test, before it is run (obs only, fast).
 */
export async function fetchDEComposition(
  datasetId: string,
  params: DECompositionParams,
  signal?: AbortSignal,
): Promise<DEComposition> {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v) q.set(k, v);
  return apiFetch<DEComposition>(`/datasets/${datasetId}/de/composition?${q}`, { signal });
}
