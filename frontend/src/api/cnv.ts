import { apiFetch } from "./client";
import { streamEvents } from "./clustering";
import type { WatchdogEvent } from "./pipelineRun";

/** Whether a copy-number run can start (backend core/cnv.runnable). */
export interface CnvRunnable {
  ok: boolean;
  reason: string | null;
  genome: "human" | "mouse" | null;
  assembly: string | null;
  genome_why: string | null;
  source: string | null;
  /** Genes of the matrix with a position on the genome (before the detection filter). */
  n_placed: number | null;
  match: { n_genes: number; by_id: number; by_symbol: number; unplaced: number; excluded: number } | null;
}

export interface CnvDefaults {
  window: number;
  step: number;
  exclude: string[];
  min_frac: number;
  threshold: number;
  min_window: number;
  max_window: number;
  max_step: number;
  min_ref_cells: number;
  high_ratio: number;
}

/** One group's CNV score box (quartiles, Tukey whiskers). */
export interface CnvGroupScore {
  group: string;
  n: number;
  mean: number;
  q1: number;
  median: number;
  q3: number;
  lo: number;
  hi: number;
  reference: boolean;
  /** Mean score / the reference cells' mean score. */
  ratio: number | null;
}

/** One CNV cluster (obs cnv_leiden). */
export interface CnvCluster {
  cluster: string;
  n: number;
  mean: number;
  ratio: number | null;
  reference_share: number;
  gains: string[];
  losses: string[];
  /** The cluster's one standing (v0.99): `called` CNV-high; `candidate`: passes the rule, but
   * nothing is called without tumour context; `none`: does not pass. */
  status: "called" | "candidate" | "none";
  /** The part of the rule it passes: `ratio` (score >= high_ratio x the reference cells'),
   * `floor` (above the reference's own clusters, with a chromosome change); null for `none`. */
  rule: "ratio" | "floor" | null;
}

/** Whether the CNV-high call applies: the user's word, else the dataset's metadata (v0.94). */
export interface CnvTumourContext {
  tumour: boolean;
  /** true / false: the user said so; null: read from the metadata. */
  said: boolean | null;
  /** Why, as a phrase ("the dataset's metadata names no tumour"). */
  why: string;
}

/** The per-dataset CNV-high call saved with a run (v0.92; absent on older results). */
export interface CnvCall {
  version: number;
  /** The highest ratio of a cluster made mostly of reference cells (never under min_floor). */
  floor: number;
  min_floor: number;
  high_ratio: number;
  clusters: string[];
  n_cells: number;
  /** v0.94: the tumour context the call was made with, and the clusters that pass the rule. */
  tumour?: boolean;
  said?: boolean | null;
  why?: string;
  candidates?: string[];
  n_candidate_cells?: number;
}

/** GET /cnv: the saved result (when `available`), whether a run can start, defaults. */
export interface CnvSummary {
  available: boolean;
  runnable: CnvRunnable;
  defaults: CnvDefaults;
  running: boolean;
  n_cells_total: number;
  estimate?: { need_bytes: number; available_bytes: number | null; level: string; seconds: number };
  run_id?: string;
  genome?: string;
  assembly?: string;
  reference_column?: string;
  /** v0.94: a CNV-high call saved by 0.92-0.93 without tumour context that no longer applies
   * (its obs column is removed when the dataset opens). */
  earlier_call?: { clusters: string[]; n_cells: number } | null;
  reference_groups?: string[];
  n_reference_cells?: number;
  n_cells?: number;
  n_genes?: number;
  n_windows?: number;
  n_low?: number;
  source?: string;
  notes?: string[];
  params?: { window: number; step: number; exclude: string[]; min_frac: number; threshold: number | null };
  reference_score?: number | null;
  seconds?: number;
  method?: string;
  by_group?: { column: string; groups: CnvGroupScore[] } | null;
  by_group_error?: string;
  clusters?: CnvCluster[];
  call?: CnvCall | null;
  /** The call's rule in words. */
  call_rule?: string;
  tumour?: CnvTumourContext;
}

export interface CnvStart {
  n_cells: number;
  n_genes: number;
  n_windows: number;
  genome: string;
  assembly: string;
  reference_column: string;
  reference_groups: string[];
  n_reference_cells: number;
  source: string;
  n_low: number;
  notes: string[];
  estimate_seconds: number;
}

export interface CnvProgress {
  stage: "reference" | "windows" | "clusters";
  done: number;
  total: number;
  /** Seconds since the run began; the event comes again with a later value while a part works. */
  elapsed_s: number;
  /** Clustering only (v0.99): the part now working, `part_index` of `parts`. */
  part?: "pca" | "neighbours" | "leiden";
  part_index?: number;
  parts?: number;
}

export interface CnvRunBody {
  reference_column: string;
  reference_groups: string[];
  window?: number;
  step?: number;
  exclude_chromosomes?: string[];
  min_frac?: number;
  threshold?: number | null;
  genome?: string;
  /** Whether the cells come from a tumour (null / absent: the metadata decides). */
  tumour?: boolean | null;
}

/** GET /cnv/heatmap: sampled cells x genome as int8 codes (value = code x scale). */
export interface CnvHeatmap {
  column: string;
  groups: { group: string; n_sampled: number; n_total: number; reference: boolean }[];
  n_rows: number;
  n_cols: number;
  chromosomes: { chromosome: string; start: number; end: number }[];
  vmax: number;
  scale: number;
  values: string;
  clusters: string[];
  n_cells_total: number;
}

export function getCnv(datasetId: string, groupby?: string): Promise<CnvSummary> {
  const q = groupby ? `?${new URLSearchParams({ groupby }).toString()}` : "";
  return apiFetch(`/datasets/${datasetId}/cnv${q}`);
}

export function getCnvHeatmap(datasetId: string, groupby?: string, maxCells?: number): Promise<CnvHeatmap> {
  const p = new URLSearchParams();
  if (groupby) p.set("groupby", groupby);
  if (maxCells) p.set("max_cells", String(maxCells));
  const q = p.toString();
  return apiFetch(`/datasets/${datasetId}/cnv/heatmap${q ? `?${q}` : ""}`);
}

/**
 * Infer copy number, calling the handlers as the stream arrives; resolves with the
 * saved summary. Rejects with the server's reason; aborting `signal` stops the run
 * (nothing is saved).
 */
export async function runCnv(
  datasetId: string,
  body: CnvRunBody,
  handlers: {
    onStart?: (s: CnvStart) => void;
    onProgress?: (p: CnvProgress) => void;
    onWatchdog?: (w: WatchdogEvent) => void;
    signal?: AbortSignal;
  } = {},
): Promise<CnvSummary> {
  let result: CnvSummary | null = null;
  await streamEvents(
    `/datasets/${datasetId}/cnv/run`,
    body,
    (event, data) => {
      if (event === "start") handlers.onStart?.(data as CnvStart);
      else if (event === "progress") handlers.onProgress?.(data as CnvProgress);
      else if (event === "watchdog") handlers.onWatchdog?.(data as WatchdogEvent);
      else if (event === "result") result = data as CnvSummary;
    },
    "The copy-number run",
    handlers.signal,
  );
  if (!result) throw new Error("The copy-number run ended without a result; nothing was saved.");
  return result;
}

/**
 * Decide the CNV-high call of the saved result again: `true` the cells come from a tumour,
 * `false` they do not, `null` follow the dataset's metadata. No rerun; returns the summary.
 */
export function setCnvTumour(datasetId: string, tumour: boolean | null): Promise<CnvSummary> {
  return apiFetch(`/datasets/${datasetId}/cnv/call`, { method: "POST", body: JSON.stringify({ tumour }) });
}
