import { API_BASE } from "@/lib/constants";
import { settingRequest } from "@/lib/hvgSensitivity";
import { apiFetch, readError } from "./client";

/** Whether a resolution sweep can run on a dataset, and its limits. */
export interface SweepInfo {
  available: boolean;
  /** Why not, when it can't (e.g. no neighbour graph) */
  reason: string | null;
  method: "leiden" | "louvain";
  n_cells: number;
  default_resolutions: number[];
  max_resolutions: number;
  min_resolution: number;
  max_resolution: number;
  max_cells: number;
  silhouette_cells: number;
}

export interface SweepStart {
  method: "leiden" | "louvain";
  n_cells: number;
  resolutions: number[];
  /** obsm key the silhouette is measured in, or null when there is none */
  representation: string | null;
  silhouette_cells: number | null;
}

export interface SweepRow {
  resolution: number;
  n_clusters: number;
  /** Cluster sizes, largest first */
  sizes: number[];
  silhouette: number | null;
  /** Adjusted Rand index to the previous (lower) resolution; null for the first */
  ari_previous: number | null;
  /** The column "Keep" saves it as */
  column: string;
  /** That column exists already */
  exists: boolean;
}

/** One cluster at one resolution of the clustering tree (backend core/cluster_tree.py). */
export interface ClusterTreeNode {
  resolution: number;
  cluster: string;
  size: number;
  /** clustree's SC3 stability index, 0-1: high when its cells stay together at the other resolutions */
  sc3_stability: number;
  /** Parents at the resolution before giving it at least `prop_filter` of its cells */
  n_parents: number;
  /** Draws at least `mixed_prop` of its cells from each of two or more parents */
  mixed: boolean;
}

/** Cells shared by a cluster and one at the next resolution. */
export interface ClusterTreeEdge {
  from_resolution: number;
  from: string;
  to_resolution: number;
  to: string;
  count: number;
  /** Share of the child's cells that came from this parent */
  in_prop: number;
}

export interface ClusterTree {
  /** Edges under this share of the child are left out (clustree's default 0.1) */
  prop_filter: number;
  mixed_prop: number;
  nodes: ClusterTreeNode[];
  edges: ClusterTreeEdge[];
  n_mixed: number;
}

export function getSweepInfo(datasetId: string): Promise<SweepInfo> {
  return apiFetch(`/datasets/${datasetId}/clustering/sweep`);
}

/**
 * Cluster at each resolution without changing the dataset, calling `onStart`
 * once, `onResult` per resolution as each one finishes, then `onTree` with the
 * clustering tree across them. Rejects with the server's reason; aborting
 * `signal` stops reading.
 */
export async function runSweep(
  datasetId: string,
  body: { resolutions: number[]; method?: string },
  handlers: {
    onStart?: (s: SweepStart) => void;
    onResult: (r: SweepRow) => void;
    onTree?: (t: ClusterTree) => void;
    signal?: AbortSignal;
  },
): Promise<void> {
  await streamEvents(
    `/datasets/${datasetId}/clustering/sweep`,
    body,
    (event, data) => {
      if (event === "start") handlers.onStart?.(data as SweepStart);
      else if (event === "result") handlers.onResult(data as SweepRow);
      else if (event === "tree") handlers.onTree?.((data as { tree: ClusterTree }).tree);
    },
    "The sweep",
    handlers.signal,
  );
}

/**
 * POST `body` to a server-sent-events endpoint and hand each event to `onEvent`
 * as it arrives. Rejects with the server's reason, on an `error` event, or when
 * the stream ends before `complete`; aborting `signal` stops reading.
 * `onComplete` gets the `complete` event's data (a pipeline run's result).
 */
export async function streamEvents(
  path: string,
  body: unknown,
  onEvent: (event: string, data: unknown) => void,
  what: string,
  signal?: AbortSignal,
  onComplete?: (data: unknown) => void,
): Promise<void> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    let detail = await readError(res);
    try {
      detail = JSON.parse(detail).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  const reader = res.body?.getReader();
  if (!reader) throw new Error("No response stream");

  const decoder = new TextDecoder();
  let buffer = "";
  let event = "";
  let complete = false;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (line.startsWith("event: ")) {
        event = line.slice(7).trim();
      } else if (line.startsWith("data: ") && event) {
        const data = JSON.parse(line.slice(6));
        if (event === "error") throw new Error(String(data.error));
        if (event === "complete") {
          complete = true;
          onComplete?.(data);
        } else onEvent(event, data);
        event = "";
      }
    }
  }
  if (!complete) throw new Error(`${what} stopped before it finished.`);
}

export interface KeepResult {
  column: string;
  created: boolean;
  n_clusters: number;
  /** The sweep's own labels were saved: nothing was clustered again */
  reused?: boolean;
}

/** First event of a keep: whether the resolution has to be clustered again before it is saved. */
export interface KeepStart {
  resolution: number;
  method: string;
  /** The column is there already */
  exists: boolean;
  /** The sweep's labels are still held (or the column exists): no clustering, a short save */
  reused: boolean;
  n_cells: number;
}

/**
 * Save one resolution's clusters as its scview_<method>_r<res> column (once). Streamed:
 * when the sweep's labels are no longer held the resolution is clustered again (minutes
 * on a large dataset), and `onStart` says so before the wait.
 */
export async function keepResolution(
  datasetId: string,
  resolution: number,
  method?: string,
  onStart?: (s: KeepStart) => void,
): Promise<KeepResult> {
  let result: KeepResult | null = null;
  await streamEvents(
    `/datasets/${datasetId}/clustering/keep-stream`,
    { resolution, method },
    (event, data) => {
      if (event === "start") onStart?.(data as KeepStart);
    },
    "Keeping the resolution",
    undefined,
    (data) => {
      result = data as KeepResult;
    },
  );
  if (!result) throw new Error("Keeping the resolution stopped before it finished.");
  return result;
}

export interface SubclusterResult {
  column: string;
  group: string;
  n_cells: number;
  n_subclusters: number;
  groups: string[];
  sizes: number[];
  representation: string;
  batch_key: string | null;
}

/** Split one group of a column on its own graph, saved as `<column>_sub`. */
export function subclusterGroup(
  datasetId: string,
  column: string,
  group: string,
  resolution = 0.5,
): Promise<SubclusterResult> {
  return apiFetch(`/datasets/${datasetId}/clustering/subcluster`, {
    method: "POST",
    body: JSON.stringify({ column, group, resolution }),
  });
}

/** Distances between a column's groups in the PCs the neighbour graph used. */
export interface GroupDistances {
  column: string;
  /** Groups with cells, in the column's own order */
  groups: string[];
  sizes: number[];
  /** distances[i][j]: Euclidean distance between the centroids of groups i and j */
  distances: number[][];
  /** Group indices in complete-linkage leaf order (similar groups adjacent) */
  order: number[];
  /** obsm key of the PCs (X_pca_harmony when the graph was built on them) */
  representation: string;
  n_pcs: number;
  /** graph: the graph's own space; missing: the graph's space is not in the
   *  file; no_graph: no neighbour graph recorded */
  rep_source: "graph" | "missing" | "no_graph";
  linkage: string;
  metric: string;
  /** Cells without a value (or with non-finite PCs), left out */
  n_left_out: number;
  /** The clustering behind `order`: scipy linkage rows [a, b, height, size] */
  tree?: [number, number, number, number][];
  /** correlation[i][j]: Pearson correlation of the centroids of groups i and j */
  correlation?: number[][];
  correlation_method?: string;
}

export function getGroupDistances(datasetId: string, column: string): Promise<GroupDistances> {
  return apiFetch(`/datasets/${datasetId}/clustering/distances?column=${encodeURIComponent(column)}`);
}

// --- Variable-gene sensitivity check (backend core/hvg_sensitivity.py) ---

export type HvgFlavor = "seurat" | "cell_ranger" | "seurat_v3" | "pearson_residuals";

/** One variable-gene setting: a flavour and how many genes. */
export interface HvgSetting {
  flavor: HvgFlavor;
  n_top_genes: number;
  /** The neighbour graph's k; null/absent: as recorded */
  n_neighbors?: number | null;
  /** The clustering algorithm; null/absent: as recorded */
  method?: "leiden" | "louvain" | null;
  /** `${flavor}_${n_top_genes}`, then `_k${n_neighbors}` and `_${method}` when set */
  key: string;
  /** "Seurat, 2,000 genes", then ", 30 neighbours" and ", Louvain" when set */
  label: string;
}

/** What the server needs to run or keep a setting: the fields that are set (lib/hvgSensitivity settingRequest). */
export interface HvgSettingRequest {
  flavor: HvgFlavor;
  n_top_genes: number;
  n_neighbors?: number;
  method?: "leiden" | "louvain";
}

/** How the dataset's clustering was made, as provenance recorded it. */
export interface HvgRecorded {
  /** The obs column compared with */
  reference: string;
  method: "leiden" | "louvain";
  resolution: number;
  flavor: HvgFlavor;
  n_top_genes: number;
  hvg_batch_key: string | null;
  target_sum: number;
  n_comps: number;
  n_neighbors: number;
  /** Harmony's key, when the neighbour graph was batch-corrected */
  batch_key: string | null;
  /** What had to be assumed */
  notes: string[];
  /** The reference came with the file, not from scView's clustering */
  reference_from_file: boolean;
  /** scView version and date that made the graph's PCs (null: not recorded) */
  pcs_made_by: string | null;
  pcs_made_on: string | null;
  /** Made by an older scView: the re-runs build the PCs with this version's pipeline */
  pcs_older: boolean;
  /** Hand edits to the reference since it was clustered (merges, sub-clustering, imported labels) */
  reference_edits?: string[];
}

export interface HvgSensitivityInfo {
  available: boolean;
  reason: string | null;
  n_cells: number;
  n_genes: number;
  max_settings: number;
  min_genes: number;
  max_genes: number;
  max_cells: number;
  /** Extra seconds the first run after a server start takes (compiling) */
  first_run_seconds: number;
  // Present when available:
  recorded?: HvgRecorded;
  current?: HvgSetting;
  default_settings?: HvgSetting[];
  /** Each flavour, with why it can't run here (null when it can) */
  flavors?: { flavor: HvgFlavor; label: string; unavailable: string | null }[];
  estimate_seconds?: number;
  seconds_per_setting?: number;
  /** A setting sharing another's genes: only the graph and the clustering re-run */
  seconds_per_graph_setting?: number;
  neighbor_choices?: { min: number; max: number };
  methods?: { method: "leiden" | "louvain"; label: string }[];
}

export interface HvgStart {
  n_cells: number;
  reference: string;
  recorded: HvgRecorded;
  current: HvgSetting;
  settings: HvgSetting[];
  n_current_hvgs: number | null;
  estimate_seconds: number;
}

export type HvgClusterStatus = "stable" | "splits" | "merges" | "dissolves";

/** What became of one current cluster under a setting. */
export interface HvgClusterMatch {
  cluster: string;
  n_cells: number;
  /** Best-match Jaccard index in the new clustering */
  jaccard: number;
  /** The new cluster it matches best */
  match: string;
  /** Share of its cells in the new cluster holding most of them */
  contained: number;
  /** Share of that new cluster made of its cells */
  purity: number;
  /** New clusters holding at least 10% of its cells */
  parts: number;
  status: HvgClusterStatus;
}

export interface HvgRow extends HvgSetting {
  /** The current setting, re-run as a control */
  is_current: boolean;
  n_hvgs: number;
  /** Variable genes shared with the current ones (null when the dataset has none marked) */
  shared_hvgs: number | null;
  ari: number;
  ami: number;
  n_clusters: number;
  sizes: number[];
  clusters: HvgClusterMatch[];
  seconds: number;
  /** The column "Keep" saves it as */
  column: string;
  exists: boolean;
}

export function getHvgSensitivityInfo(datasetId: string): Promise<HvgSensitivityInfo> {
  return apiFetch(`/datasets/${datasetId}/clustering/hvg-sensitivity`);
}

/**
 * Re-cluster under each variable-gene setting without changing the dataset,
 * calling `onStart` once and `onResult` per setting. Rejects with the server's
 * reason; aborting `signal` stops reading and, on the server, the run.
 */
export async function runHvgSensitivity(
  datasetId: string,
  body: { settings: HvgSettingRequest[] },
  handlers: { onStart?: (s: HvgStart) => void; onResult: (r: HvgRow) => void; signal?: AbortSignal },
): Promise<void> {
  await streamEvents(
    `/datasets/${datasetId}/clustering/hvg-sensitivity`,
    body,
    (event, data) => {
      if (event === "start") handlers.onStart?.(data as HvgStart);
      else if (event === "result") handlers.onResult(data as HvgRow);
    },
    "The check",
    handlers.signal,
  );
}

/** Save one setting's clusters as a column (once). */
export function keepHvgSetting(
  datasetId: string,
  setting: Pick<HvgSetting, "flavor" | "n_top_genes" | "n_neighbors" | "method">,
): Promise<{ column: string; created: boolean; n_clusters: number }> {
  return apiFetch(`/datasets/${datasetId}/clustering/hvg-sensitivity/keep`, {
    method: "POST",
    body: JSON.stringify(settingRequest(setting)),
  });
}

// --- Merge check: neighbouring clusters tested on held-out counts (backend core/merge_check.py) ---

/** The clustering to check: a column (default the active clustering) or a sweep resolution. */
export interface MergeTarget {
  reference?: string;
  resolution?: number;
  method?: string;
}

export interface MergeCheckInfo {
  available: boolean;
  reason: string | null;
  n_cells: number;
  merge_max_genes: number;
  padj: number;
  log2fc: number;
  max_cells_per_side: number;
  first_run_seconds: number;
  // Present when available:
  reference?: string;
  /** False for a sweep resolution not saved as a column yet */
  reference_exists?: boolean;
  n_clusters?: number;
  recorded?: HvgRecorded;
  estimate_seconds?: number;
  /** A large-dataset-mode dataset, or one over 100,000 cells, is checked on a sample of its cells */
  sample?: MergeSample | null;
}

/** The sample a merge check runs on (up to the same number of cells from each cluster). */
export interface MergeSample {
  n_cells: number;
  of: number;
  per_cluster: number;
  text: string;
}

export interface MergeStart {
  n_cells: number;
  reference: string;
  reference_exists: boolean;
  recorded: HvgRecorded;
  estimate_seconds: number;
  /** The last run's tests are re-read (another threshold): no waiting */
  cached: boolean;
}

export interface MergeProgress {
  step: string;
  label: string;
}

/** How a pair of the checked clusters was judged. */
export type MergeEvidence = "held_out" | "together" | "untested";

export interface MergePair {
  a: string;
  b: string;
  /** Share of the smaller cluster's graph edges joining the two (training graph) */
  adjacency: number;
  n_cells_a: number;
  n_cells_b: number;
  /** held_out: tested on the held-out half; together: one training cluster holds both
   *  (never split, so not tested); untested: no clean training counterpart */
  evidence: MergeEvidence;
  /** Distinguishing genes on the held-out half (the most distinct training pair) */
  n_genes: number | null;
  up: string[];
  down: string[];
  /** Training pairs the verdict reads */
  train_pairs: string[];
  candidate: boolean;
}

export interface MergeResult {
  reference: string;
  reference_exists: boolean;
  method: "leiden" | "louvain";
  resolution: number;
  /** Resolution the training half was clustered at (to match the cluster count) */
  train_resolution: number;
  match_count: boolean;
  n_reference_clusters: number;
  epsilon: number;
  seed: number;
  max_genes: number;
  overdispersion: { n_genes_fit: number; n_cells_fit: number; median_theta: number | null; poisson_share: number | null };
  train: {
    n_clusters: number;
    ari: number;
    ami: number;
    sizes: number[];
    n_groups: number;
    clusters: { cluster: string; n_cells: number; group: number }[];
  };
  /** Checked clusters the held-out half can't tell apart, one list per group */
  groups: string[][];
  pairs: MergePair[];
  n_candidates: number;
  thresholds: {
    padj: number;
    log2fc: number;
    min_pct: number;
    merge_max_genes: number;
    max_cells_per_side: number;
    min_adjacency: number;
    host_share: number;
  };
  seconds: { train?: number; test?: number; total?: number };
  /** Set when the check ran on a sample of the cells */
  sample?: MergeSample | null;
}

function targetQuery(t: MergeTarget): string {
  const q = new URLSearchParams();
  if (t.reference) q.set("reference", t.reference);
  if (t.resolution != null) q.set("resolution", String(t.resolution));
  if (t.method) q.set("method", t.method);
  const s = q.toString();
  return s ? `?${s}` : "";
}

export function getMergeCheckInfo(datasetId: string, target: MergeTarget = {}): Promise<MergeCheckInfo> {
  return apiFetch(`/datasets/${datasetId}/clustering/merge-check${targetQuery(target)}`);
}

/**
 * Split the counts, re-cluster the training half and test neighbouring pairs on
 * the held-out half, without changing the dataset. Calls `onStart`, `onProgress`
 * per step and `onResult`. Rejects with the server's reason; aborting `signal`
 * stops reading and, on the server, the run.
 */
export async function runMergeCheck(
  datasetId: string,
  body: MergeTarget & { max_genes?: number; match_count?: boolean },
  handlers: {
    onStart?: (s: MergeStart) => void;
    onProgress?: (p: MergeProgress) => void;
    onResult: (r: MergeResult) => void;
    signal?: AbortSignal;
  },
): Promise<void> {
  await streamEvents(
    `/datasets/${datasetId}/clustering/merge-check`,
    body,
    (event, data) => {
      if (event === "start") handlers.onStart?.(data as MergeStart);
      else if (event === "progress") handlers.onProgress?.(data as MergeProgress);
      else if (event === "result") handlers.onResult(data as MergeResult);
    },
    "The merge check",
    handlers.signal,
  );
}

/** Save the clustering with `pairs` merged as `<column>_merged`. */
export function saveMergedClustering(
  datasetId: string,
  body: MergeTarget & { pairs: [string, string][] },
): Promise<{ column: string; n_clusters: number; groups: string[] }> {
  return apiFetch(`/datasets/${datasetId}/clustering/merge-check/save`, {
    method: "POST",
    body: JSON.stringify(body),
  });
}
