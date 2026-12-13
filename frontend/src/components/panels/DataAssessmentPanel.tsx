import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useDatasetStore } from "@/stores/datasetStore";
import { useDatasetActivity } from "@/hooks/useDatasetActivity";
import { bannerText, waitText } from "@/lib/datasetActivity";
import { useSettingsStore } from "@/stores/settingsStore";
import { useViewStore } from "@/stores/viewStore";
import { apiFetch, BACKEND_DOWN_MESSAGE } from "@/api/client";
import { getDataset } from "@/api/datasets";
import {
  ALL_CELLS_CHANNEL,
  getDoublets,
  type DoubletRateSuggestion,
  type FilterThresholds,
  type QcThresholdMode,
} from "@/api/qc";
import { channelsText, suggestionText } from "@/lib/doubletChannels";
import { API_BASE } from "@/lib/constants";
import { errorMessage } from "@/lib/errorMessage";
import { QcPlots } from "@/components/panels/QcPlots";
import { ClusterQcTable } from "@/components/panels/ClusterQcTable";
import { QcReportCard } from "@/components/panels/QcReportCard";
import { AnnotationControl } from "@/components/panels/AnnotationControl";
import { AnnotationConfidenceCard } from "@/components/panels/AnnotationConfidenceCard";
import { AnnotationCrosscheckCard } from "@/components/annotation/AnnotationCrosscheckCard";
import { ReferenceMappingCard } from "@/components/annotation/ReferenceMappingCard";
import { LabelImportCard } from "@/components/annotation/LabelImportCard";
import { MeanVariancePlot } from "@/components/panels/MeanVariancePlot";
import { MitoByType } from "@/components/qc/MitoByType";
import { MitoModeControl, recordedMitoParams } from "@/components/qc/MitoModeControl";
import { asDoubletSource } from "@/lib/doubletSource";
import { PcaDiagnostics } from "@/components/panels/PcaDiagnostics";
import { ObjectInspector } from "@/components/panels/ObjectInspector";
import { ConversionReport } from "@/components/panels/ConversionReport";
import { PublicSourceCard } from "@/components/panels/PublicSourceCard";
import { SubsetSourceCard } from "@/components/panels/SubsetSourceCard";
import { PreflightRunNote } from "@/components/common/PreflightNote";
import { StoreByRowsOffer } from "@/components/common/StoreByRowsOffer";
import { getStoragePlan, type StoragePlan } from "@/api/storage";
import { FastLeidenInfo } from "@/components/common/FastLeidenInfo";
import { Help } from "@/components/common/Help";
import { TargetedPanelNote, type TargetedPanelInfo } from "@/components/qc/TargetedPanelNote";
import { LabelCurationNote, type LabelCuration } from "@/components/qc/LabelCurationNote";
import { DoubletMethodInfo } from "@/components/qc/DoubletMethodInfo";
import { DOUBLET_METHOD_LABELS, DOUBLET_METHODS } from "@/lib/doubletMethods";
import { FAST_LEIDEN, FULL_LEIDEN, LEIDEN_ITERATION_LABELS } from "@/lib/fastLeiden";
import { UMAP_3D_LABELS } from "@/lib/umap3d";
import { regressOptions } from "@/lib/regressOut";
import { RegressOutChoice } from "@/components/common/RegressOutChoice";
import { QcStates } from "@/components/qc/QcStates";
import { SequencingQc } from "@/components/qc/SequencingQc";
import { AmbientRna } from "@/components/qc/AmbientRna";
import { Hashing } from "@/components/qc/Hashing";
import { CancelRunButton, RunErrors, RunOutcome, RunPeakMemory, RunWatchNotes } from "@/components/panels/RunWatch";
import {
  cancelPipelineRun,
  FINISHED_WITH_ERRORS,
  runErrorMessage,
  conversionQuestion,
  isColumnStoredRefusal,
  isConversionRefusal,
  type RunOutcomeFields,
  type WatchdogEvent,
} from "@/api/pipelineRun";
import {
  BATCH_METHOD_OPTION_LABELS,
  flattenStepParams,
  HVG_FLAVOR_OPTION_LABELS,
  RECEPTOR_GENES_OPTION_LABELS,
  normalizationMethod,
  NORMALIZATION_LABELS,
} from "@/lib/pipelineParams";
import { BatchMethodCompare } from "@/components/common/BatchMethodCompare";
import {
  ClipboardCheck,
  Check,
  AlertTriangle,
  Circle,
  Play,
  Sparkles,
  Loader2,
  ChevronDown,
  ChevronRight,
  RotateCcw,
  LayoutDashboard,
} from "lucide-react";
import {
  MSigDBCollectionTree,
  DEFAULT_MSIGDB_COLLECTIONS,
} from "./MSigDBCollectionTree";

/* ------------------------------------------------------------------ */
/* Types                                                               */
/* ------------------------------------------------------------------ */

interface StepStatus {
  done: boolean;
  confidence: "high" | "medium" | "low";
  details: string;
  /** A one-line warning about the step's result (e.g. unreliable phase calls) */
  caution?: string | null;
}

interface PreprocessingState {
  qc_metrics: StepStatus;
  doublet_detection: StepStatus;
  filtering: StepStatus;
  /** Opt-in; missing from older backends' answers (stepStatus fills it in). */
  ambient_correction?: StepStatus;
  normalization: StepStatus;
  log_transform: StepStatus;
  highly_variable_genes: StepStatus;
  scaling: StepStatus;
  pca: StepStatus;
  batch_correction: StepStatus;
  neighbors: StepStatus;
  clustering: StepStatus;
  embeddings: StepStatus;
  marker_genes: StepStatus;
  enrichment: StepStatus;
  cell_cycle: StepStatus;
  dissociation_stress: StepStatus;
}

/** Which species the gene names say (backend core/species.py). */
interface SpeciesCall {
  species: "human" | "mouse" | "unknown";
  method: string;
  evidence: string;
}

/** The assessment response: the step entries plus facts that are not steps. */
interface AssessmentResponse extends PreprocessingState {
  species?: SpeciesCall;
  /** A targeted panel's path (Xenium, CosMx, MERSCOPE); null for any other dataset. */
  targeted_panel?: TargetedPanelInfo | null;
  /** Curated cell types beside the authors' labels: mappings that look wrong (null: no such pair). */
  label_curation?: LabelCuration | null;
  /** How scView last normalised it for HVG/PCA ("log" | "pearson_residuals"); null if never. */
  normalization_method?: string | null;
  /** How scView last filtered it ("fixed" for runs before MAD mode); null if never. */
  qc_threshold_mode?: QcThresholdMode | null;
  /** Its % mito rule ("global" | "per_type") and per-type column; null if never filtered. */
  qc_mito_mode?: string | null;
  qc_mito_type_column?: string | null;
  /** Per-type filtering was never stricter than the global rule. */
  qc_mito_type_floor?: boolean | null;
}

interface PipelineResult extends RunOutcomeFields {
  steps_run: string[];
  steps_skipped: string[];
  errors: Record<string, string>;
  /** Steps that had nothing to do on this dataset, and why (not errors). */
  notes?: Record<string, string>;
  /** Steps that ran and found something to check (filtering: % mito on nuclei). */
  cautions?: Record<string, string>;
  elapsed_seconds: number;
  output_path: string | null;
}

/** Steps never selected for the user: run only when ticked. */
const OPT_IN_STEPS = new Set<string>(["ambient_correction"]);
/** Steps not selected when the assessment lists the missing ones. */
const SKIP_BY_DEFAULT = new Set<string>(["batch_correction", "enrichment", ...OPT_IN_STEPS]);
const OPTIONAL_STEP: StepStatus = { done: false, confidence: "high", details: "Optional" };

/** A step's status; an optional step an older backend does not report is "not done". */
function stepStatus(state: PreprocessingState, key: keyof PreprocessingState): StepStatus {
  return state[key] ?? OPTIONAL_STEP;
}

/** The correction step's rho as set: a number, or null for each sample's own estimate. */
function ambientRho(v: unknown): number | null {
  return typeof v === "number" && isFinite(v) && v > 0 ? v : null;
}

const stepLabel = (step: string) => STEP_ORDER.find((s) => s.key === step)?.label ?? step;

interface LLMSuggestion {
  step: string;
  recommended: boolean;
  reasoning: string;
  suggested_params: Record<string, unknown>;
}

interface AdvisorResponse {
  suggestions: LLMSuggestion[];
  raw_response: string;
}

/* ------------------------------------------------------------------ */
/* Constants                                                           */
/* ------------------------------------------------------------------ */

const STEP_ORDER: {
  key: keyof PreprocessingState;
  label: string;
  description: string;
}[] = [
  { key: "qc_metrics", label: "QC Metrics", description: "Calculate quality control metrics" },
  { key: "doublet_detection", label: "Doublet Detection", description: "Flag likely doublets in each capture channel: Scrublet (doublet_score + predicted_doublet), an scDblFinder-style classifier, or both" },
  { key: "filtering", label: "Cell/Gene Filtering", description: "Filter low-quality cells and rare genes" },
  { key: "ambient_correction", label: "Ambient RNA Correction", description: "Optional: remove ambient (soup) RNA from the counts, SoupX-style; needs each sample's raw matrix" },
  { key: "normalization", label: "Normalization", description: "Normalize library size" },
  { key: "log_transform", label: "Log Transform", description: "Log-transform expression values" },
  { key: "highly_variable_genes", label: "Variable Genes", description: "Identify highly variable genes" },
  { key: "scaling", label: "Scaling", description: "Scale and center gene expression" },
  { key: "pca", label: "PCA", description: "Principal component analysis" },
  {
    key: "batch_correction",
    label: "Batch Correction",
    description: "Correct batch effects on the PCA: Harmony or Scanorama (corrected PCs), or BBKNN (a batch-balanced neighbour graph)",
  },
  { key: "neighbors", label: "Neighbor Graph", description: "Compute nearest neighbor graph" },
  { key: "clustering", label: "Clustering", description: "Cluster cells into groups" },
  { key: "embeddings", label: "UMAP", description: "Compute the UMAP for visualization (a t-SNE already in the file is shown, not computed)" },
  { key: "marker_genes", label: "Marker Genes", description: "Find differentially expressed genes per obs column" },
  { key: "enrichment", label: "Pathway Enrichment", description: "Run pathway enrichment on marker genes" },
  { key: "cell_cycle", label: "Cell Cycle", description: "Score cell cycle phases" },
  { key: "dissociation_stress", label: "Dissociation Stress", description: "Score immediate-early / heat-shock genes induced by tissue dissociation; flags clusters driven by it" },
];

interface ParamConfig {
  param: string;
  label: string;
  type: "number" | "select" | "checkbox_list" | "msigdb_tree" | "boolean" | "regress_out";
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  /** Display text per select option (the value is sent). */
  optionLabels?: Record<string, string>;
  /** A select whose options are numbers: the value is sent as a number. */
  numeric?: boolean;
  /** One line of guidance under the input. */
  help?: string;
  default: unknown;
  dynamicOptions?: "categorical_obs_columns";
  /** Shown (and used by the backend) until the user types a value. */
  dynamicDefault?: "suggested_doublet_rate";
  /** Used only in this filtering mode (qc_threshold_mode); disabled in the other. */
  mode?: QcThresholdMode;
  /** Shown in an empty number input. */
  placeholder?: string;
  /** Shown for a targeted panel only. */
  panelOnly?: boolean;
  /** Shown for Visium HD bins only */
  gridOnly?: boolean;
  /** 0 is a value of its own (off), not "back to the default". */
  zeroAllowed?: boolean;
}

const QC_MODE_OPTION_LABELS: Record<string, string> = {
  mad: "Per-sample MAD outliers (default)",
  fixed: "Fixed cut-offs",
};

const STEP_PARAMS: Record<string, ParamConfig[]> = {
  doublet_detection: [
    {
      param: "doublet_method",
      label: "Detector",
      type: "select",
      options: [...DOUBLET_METHODS],
      optionLabels: DOUBLET_METHOD_LABELS,
      default: "scrublet",
    },
    {
      param: "doublet_channel_key",
      label: "Capture channels",
      type: "select",
      options: [],
      default: "",
      help:
        "Doublets form within one capture channel (a 10x lane or GEM well), so each detector runs in each channel " +
        "alone, with its own rate and threshold. Detect: a lane / GEM well column, else the barcodes' -N suffix " +
        "or prefix (saved as capture_channel), else the donors or batches (a guess), else all cells.",
    },
    { param: "expected_doublet_rate", label: "Expected doublet rate", type: "number", min: 0.0, max: 0.5, step: 0.001, default: null, dynamicDefault: "suggested_doublet_rate" },
  ],
  filtering: [
    {
      param: "qc_threshold_mode",
      label: "Cell thresholds",
      type: "select",
      options: ["mad", "fixed"],
      optionLabels: QC_MODE_OPTION_LABELS,
      default: "mad",
      help:
        "Per-sample MAD (default): each sample's outliers, below the median − k MADs of log counts and " +
        "genes per cell, and % mito above the median + k MADs (single-cell best practices). Fixed: one set " +
        "of cut-offs for every cell.",
    },
    { param: "qc_mad_k", label: "MADs for counts / genes", type: "number", min: 1, max: 20, step: 0.5, default: 5, mode: "mad" },
    { param: "qc_mad_k_mt", label: "MADs for % mito", type: "number", min: 1, max: 20, step: 0.5, default: 3, mode: "mad" },
    {
      param: "qc_mad_upper",
      label: "Also cut high counts / genes",
      type: "boolean",
      default: false,
      mode: "mad",
      help: "Above the median + k MADs: mostly doublets, but it also trims large cell types (DCs, erythrocytes).",
    },
    { param: "qc_sample_column", label: "Samples", type: "select", options: [], default: "", mode: "mad" },
    {
      param: "qc_counts_floor",
      label: "Min counts/cell floor",
      type: "number",
      min: 0,
      max: 1000,
      step: 1,
      default: 0,
      mode: "mad",
      panelOnly: true,
    },
    {
      param: "qc_genes_floor",
      label: "Min genes/cell floor",
      type: "number",
      min: 0,
      max: 5000,
      step: 50,
      default: null,
      placeholder: "200 cells, 100 spots",
      zeroAllowed: true,
      mode: "mad",
      help:
        "No sample's genes cut goes below this, so a sample with many near-empty cells (whose MADs are wide) " +
        "still loses them. Empty: 200 for cells, 100 for spots, none on bins and targeted panels. 0 turns it off.",
    },
    {
      param: "qc_pct_mt_floor",
      label: "Max % mito floor",
      type: "number",
      min: 0,
      max: 100,
      step: 0.5,
      default: null,
      placeholder: "2%",
      zeroAllowed: true,
      mode: "mad",
      help:
        "No sample's % mito bound goes below this. Nuclei have almost no mito reads, so median + 3 MADs can fall " +
        "under 0.2% and remove whole cell types. Empty: 2%. 0 turns it off.",
    },
    { param: "min_genes", label: "Min genes/cell", type: "number", min: 0, max: 5000, step: 50, default: 200, mode: "fixed" },
    { param: "max_genes", label: "Max genes/cell (0 = off)", type: "number", min: 0, max: 20000, step: 100, default: 0, mode: "fixed" },
    { param: "min_counts", label: "Min counts/cell (0 = off)", type: "number", min: 0, max: 100000, step: 100, default: 0, mode: "fixed" },
    {
      param: "max_counts",
      label: "Max counts/cell (0 = off)",
      type: "number",
      min: 0,
      max: 10000000,
      step: 1000,
      default: 0,
      help: "Removes cells with more counts than this, in both modes (Signac's multiome vignette uses 25,000).",
    },
    { param: "min_cells", label: "Min cells/gene", type: "number", min: 0, max: 100, step: 1, default: 3 },
    { param: "max_pct_mt", label: "Max % mito (ceiling in MAD mode)", type: "number", min: 0, max: 100, step: 1, default: 20 },
    { param: "drop_doublets", label: "Drop predicted doublets", type: "boolean", default: false },
    {
      param: "qc_grid_mito",
      label: "Apply % mito to spots and bins",
      type: "boolean",
      default: false,
      gridOnly: true,
      help: "Off: spots and bins are positions on a capture grid, and a high % mito marks mitochondria-rich tissue (cortical layers 1 and 3, hippocampal molecular layers), not a broken cell.",
    },
  ],
  ambient_correction: [
    {
      param: "ambient_rho",
      label: "Contamination fraction (rho)",
      type: "number",
      min: 0.01,
      max: 0.5,
      step: 0.01,
      default: null,
      placeholder: "each sample's own estimate",
      help:
        "The share of each droplet's UMIs that is ambient RNA. Empty: estimated per sample as SoupX does (see the " +
        "Ambient RNA card). The corrected counts are used by the rest of the run; the originals are kept, and reset " +
        "to counts brings them back.",
    },
  ],
  normalization: [
    { param: "target_sum", label: "Target sum", type: "number", min: 1000, max: 100000, step: 1000, default: 10000 },
    {
      param: "normalization_method",
      label: "For variable genes + PCA",
      type: "select",
      options: ["log", "pearson_residuals"],
      optionLabels: NORMALIZATION_LABELS,
      default: "log",
      help:
        "The shifted log is the default: benchmarks find it performs well. Pearson residuals " +
        "(Lause 2021) pick variable genes by residual variance and replace the z-scores PCA reads. " +
        "Markers, DE, scores and plots keep the log-normalised values either way.",
    },
  ],
  highly_variable_genes: [
    { param: "n_top_genes", label: "N top genes", type: "number", min: 500, max: 10000, step: 100, default: 2000 },
    {
      param: "hvg_flavor",
      label: "HVG flavor",
      type: "select",
      options: ["seurat", "cell_ranger", "seurat_v3"],
      optionLabels: HVG_FLAVOR_OPTION_LABELS,
      default: "seurat",
    },
    { param: "hvg_batch_key", label: "HVG batch column", type: "select", options: [], default: "" },
    {
      param: "hvg_exclude_receptor",
      label: "Immune receptor genes",
      type: "select",
      options: ["vdj", "vdj_constant", "off"],
      optionLabels: RECEPTOR_GENES_OPTION_LABELS,
      default: "vdj",
    },
  ],
  scaling: [
    // Covariates regressed out of the variable genes before their z-scores (none = off)
    { param: "regress_out", label: "Regress out", type: "regress_out", default: [] },
  ],
  pca: [
    { param: "n_comps", label: "N components", type: "number", min: 10, max: 200, step: 5, default: 50 },
  ],
  batch_correction: [
    { param: "batch_key", label: "Batch Column", type: "select", options: [], default: "" },
    {
      param: "batch_method",
      label: "Method",
      type: "select",
      options: ["harmony", "scanorama", "bbknn"],
      optionLabels: BATCH_METHOD_OPTION_LABELS,
      default: "harmony",
      help:
        "Harmony and Scanorama correct the PCs the neighbour graph is built on. BBKNN builds the graph itself, " +
        "taking each cell's nearest neighbours in every batch, so the Neighbors step keeps its graph.",
    },
  ],
  neighbors: [
    { param: "n_neighbors", label: "N neighbors", type: "number", min: 5, max: 100, step: 1, default: 15 },
  ],
  clustering: [
    { param: "clustering_resolution", label: "Resolution", type: "number", min: 0.1, max: 3.0, step: 0.1, default: 0.5 },
    { param: "clustering_method", label: "Method", type: "select", options: ["leiden", "louvain"], default: "leiden" },
    {
      param: "leiden_iterations",
      label: "Leiden optimisation",
      type: "select",
      options: [String(FULL_LEIDEN), String(FAST_LEIDEN)],
      optionLabels: LEIDEN_ITERATION_LABELS,
      numeric: true,
      default: FULL_LEIDEN,
      help:
        "The full optimisation repeats Leiden's passes until one improves nothing. Fast Leiden stops after two: " +
        "nearly the same clusters, much sooner on large datasets.",
    },
  ],
  embeddings: [
    { param: "umap_min_dist", label: "UMAP min dist", type: "number", min: 0.0, max: 1.0, step: 0.05, default: 0.5 },
    {
      param: "umap_3d",
      label: "3D UMAP",
      type: "select",
      options: ["auto", "on", "off"],
      optionLabels: UMAP_3D_LABELS,
      default: "auto",
      help:
        "The 3D view needs its own UMAP, about as long as the 2D one. Automatic makes it, " +
        "except in large-dataset mode, where it would add up to half an hour or more.",
    },
  ],
  marker_genes: [
    { param: "marker_columns", label: "Compute markers for these columns", type: "checkbox_list", dynamicOptions: "categorical_obs_columns", default: [] },
  ],
  enrichment: [
    { param: "enrichment_columns", label: "Compute enrichment for these columns", type: "checkbox_list", dynamicOptions: "categorical_obs_columns", default: [] },
    { param: "enrichment_n_genes", label: "Top N genes per group", type: "number", min: 10, max: 500, step: 10, default: 100 },
    { param: "enrichment_collections", label: "MSigDB Collections", type: "msigdb_tree", default: [] },
  ],
};

/** The filtering step's cell thresholds: the step's params as set, else their defaults.
 *  The QC histograms set the same params, so either place changes both. */
export function filterThresholds(
  set: Record<string, unknown> | undefined,
  panelDefaults?: Record<string, number | null> | null,
  unit?: string,
): FilterThresholds {
  const bins = unit === "bin";
  const grid = bins || unit === "spot";
  const gridMito = grid && Boolean(set?.qc_grid_mito);
  const value = (param: string) =>
    set?.[param] ??
    panelDefaults?.[param] ??
    (bins ? BIN_DEFAULTS[param] : undefined) ??
    STEP_PARAMS.filtering!.find((pc) => pc.param === param)!.default;
  return {
    min_genes: Number(value("min_genes")),
    max_genes: Number(value("max_genes")),
    min_counts: Number(value("min_counts")),
    // On spots and bins the rule is off (100 = no line on the plot) until "Apply % mito to spots and bins".
    max_pct_mt: grid && !gridMito ? 100 : Number(value("max_pct_mt")),
    drop_doublets: Boolean(value("drop_doublets")),
    ...(gridMito ? { qc_grid_mito: true } : {}),
    qc_threshold_mode: value("qc_threshold_mode") === "fixed" ? "fixed" : "mad",
    qc_mad_k: Number(value("qc_mad_k")),
    qc_mad_k_mt: Number(value("qc_mad_k_mt")),
    qc_mad_upper: Boolean(value("qc_mad_upper")),
    qc_sample_column: String(value("qc_sample_column") ?? ""),
    // Only a floor the user set is sent: a panel's own default is the backend's.
    qc_counts_floor: set?.qc_counts_floor != null ? Number(set.qc_counts_floor) : undefined,
    // Likewise the genes floor: unset, the backend picks the data's (200 cells, 100 spots).
    qc_genes_floor: set?.qc_genes_floor != null ? Number(set.qc_genes_floor) : undefined,
    // And the % mito floor: unset, the backend's 2%.
    qc_pct_mt_floor: set?.qc_pct_mt_floor != null ? Number(set.qc_pct_mt_floor) : undefined,
    max_counts: Number(value("max_counts") ?? 0),
    // The 10x Multiome ATAC cut-offs, set under the cell-loss summary (AtacFilterControl).
    qc_min_atac_counts: Number(set?.qc_min_atac_counts ?? 0),
    qc_max_atac_counts: Number(set?.qc_max_atac_counts ?? 0),
    qc_max_nucleosome_signal: Number(set?.qc_max_nucleosome_signal ?? 0),
    qc_min_tss_enrichment: Number(set?.qc_min_tss_enrichment ?? 0),
    qc_mito_mode: set?.qc_mito_mode === "per_type" ? "per_type" : "global",
    qc_mito_type_column: String(set?.qc_mito_type_column ?? ""),
    qc_mito_type_floor: Boolean(set?.qc_mito_type_floor ?? false),
    // Set from the cell-loss summary's doublet control, not the step's form.
    qc_doublet_source: asDoubletSource(set?.qc_doublet_source),
    drop_hash_negatives: Boolean(set?.drop_hash_negatives),
  };
}

/** Fixed mode's defaults on Visium HD bins (backend qc_filter.grid_rules): few genes are what a bin has. */
const BIN_DEFAULTS: Record<string, number> = { min_genes: 0, min_counts: 1 };

/** Fixed cut-offs among an AI suggestion's filtering params mean the fixed mode,
 *  unless it names a mode: in MAD mode they would do nothing. */
export function withSuggestedMode(step: string, params: Record<string, unknown>): Record<string, unknown> {
  if (step !== "filtering" || "qc_threshold_mode" in params) return params;
  const fixed = ["min_genes", "max_genes", "min_counts"].some((p) => p in params);
  return fixed ? { ...params, qc_threshold_mode: "fixed" } : params;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

function StepIcon({ status, isRunning }: { status: StepStatus; isRunning?: boolean }) {
  if (isRunning) {
    return (
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-blue-100 text-blue-600">
        <Loader2 className="h-4 w-4 animate-spin" />
      </div>
    );
  }
  if (status.done && status.confidence === "high") {
    return (
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-100 text-emerald-600">
        <Check className="h-4 w-4" />
      </div>
    );
  }
  if (status.done && (status.confidence === "medium" || status.confidence === "low")) {
    return (
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-amber-100 text-amber-600">
        <AlertTriangle className="h-4 w-4" />
      </div>
    );
  }
  return (
    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-100 text-slate-400">
      <Circle className="h-4 w-4" />
    </div>
  );
}

function confidenceBadge(confidence: "high" | "medium" | "low") {
  const colors = {
    high: "bg-emerald-50 text-emerald-700",
    medium: "bg-amber-50 text-amber-700",
    low: "bg-slate-100 text-slate-500",
  };
  return (
    <span
      className={`mr-1.5 inline-block rounded px-1.5 py-0.5 text-[10px] font-medium uppercase ${colors[confidence]}`}
    >
      {confidence}
    </span>
  );
}

/** One line under the step summary: the species and the evidence for it. */
export function SpeciesNote({ call }: { call?: SpeciesCall }) {
  if (!call) return null;
  return (
    <p className="mt-2 text-xs text-slate-500">
      Species: <span className="font-medium text-slate-700">{call.species}</span>. {call.evidence}
    </p>
  );
}

/** A step's warning about its result (e.g. phase calls on resting cells), shown
 *  in full under the step's one-line details. */
export function StepCaution({ caution }: { caution?: string | null }) {
  if (!caution) return null;
  return <p className="mt-0.5 text-xs text-amber-700">{caution}</p>;
}

/** Steps a run skipped because they had nothing to do (e.g. too few signature
 *  genes), with the reason: not errors, so not in red. */
/** What a step that ran wants checked (the filtering step on nuclei). */
export function StepCautions({ cautions }: { cautions?: Record<string, string> }) {
  const entries = Object.entries(cautions ?? {});
  if (entries.length === 0) return null;
  return (
    <div className="mt-2 text-amber-800" data-testid="step-cautions">
      {entries.map(([step, text]) => (
        <p key={step}>
          {STEP_ORDER.find((s) => s.key === step)?.label ?? step}: {text}
        </p>
      ))}
    </div>
  );
}

export function SkippedSteps({ notes }: { notes?: Record<string, string> }) {
  const entries = Object.entries(notes ?? {});
  if (entries.length === 0) return null;
  return (
    <div className="mt-2 text-slate-600">
      <p className="font-medium">Skipped:</p>
      {entries.map(([step, why]) => (
        <p key={step} className="ml-2">
          {STEP_ORDER.find((s) => s.key === step)?.label ?? step}: {why}
        </p>
      ))}
    </div>
  );
}

/** The confirm question of "Reprocess from Scratch". */
export function reprocessQuestion(fromOriginal: boolean): string {
  return fromOriginal
    ? "This starts again from the cells as uploaded (every cell an earlier filtering removed comes back), " +
        "resets to raw counts and reprocesses everything. Labels made in scView are not kept. Continue?"
    : "This will reset to raw counts and reprocess everything from scratch. Continue?";
}

/** Under the expected doublet rate: where the default comes from. */
export function SuggestedRateNote({ suggestion }: { suggestion: DoubletRateSuggestion | null }) {
  if (!suggestion) return null;
  return (
    <span className="text-[10px] text-slate-400" title={suggestion.basis}>
      {suggestionText(suggestion)}
    </span>
  );
}

/** Under the channel choice: the channels Scrublet will run in, and what to know about them. */
export function ChannelNote({ suggestion }: { suggestion: DoubletRateSuggestion | null }) {
  if (!suggestion) return null;
  const unscored = suggestion.n_unscored ?? 0;
  return (
    <span className="flex flex-col gap-0.5 text-[10px] leading-snug text-slate-500" data-testid="doublet-channel-note">
      <span>Scrublet will run in {channelsText(suggestion)}.</span>
      {suggestion.note && <span className="text-amber-700">{suggestion.note}</span>}
      {unscored > 0 && (
        <span>
          {unscored.toLocaleString()} cells are in channels under {suggestion.min_channel_cells ?? 100} cells (or have
          no channel): not scored, never called doublets.
        </span>
      )}
      {(suggestion.skipped ?? []).map((t) => (
        <span key={t} className="text-slate-400">Passed over {t}.</span>
      ))}
    </span>
  );
}

/** Shown when a pipeline run finishes: a way on to the results, not a jump. */
export function OpenInUnifiedView() {
  const setPanel = useViewStore((s) => s.setPanel);
  return (
    <div className="mt-3 flex flex-wrap items-center gap-3 border-t border-emerald-200 pt-3">
      <span>The results are ready to explore.</span>
      <button
        onClick={() => setPanel("unified")}
        className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-white transition hover:bg-primary/90"
      >
        <LayoutDashboard className="h-4 w-4" />
        Open in Unified View
      </button>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Main component                                                      */
/* ------------------------------------------------------------------ */

export function DataAssessmentPanel() {
  const datasetId = useDatasetStore((s) => s.currentDatasetId);
  // A run or an edit (started here, elsewhere or by the MCP) holding the dataset: its requests
  // wait for it, so the page says so instead of showing spinners only.
  const activity = useDatasetActivity(datasetId);
  const dataset = useDatasetStore((s) => s.currentDataset);
  const setPipelineRunning = useSettingsStore((s) => s.setPipelineRunning);
  const queryClient = useQueryClient();
  const [crosscheckPreset, setCrosscheckPreset] = useState<{ columns: string[]; key: number } | null>(null);

  const [state, setState] = useState<AssessmentResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // A run refused because the dataset is stored by columns: offered the rewrite, then run again.
  const [blockedRun, setBlockedRun] = useState<{ steps: string[]; params: Record<string, unknown> | null } | null>(null);
  // Open from its file and stored by columns (GET /storage `open_by_columns`): the rewrite offered.
  const [byColumns, setByColumns] = useState<StoragePlan | null>(null);
  const [storageKey, setStorageKey] = useState(0);
  // Bumped after each pipeline run so the QC plots refetch (e.g. to pick up a
  // newly computed doublet_score) without needing a tab switch.
  const [qcRefreshKey, setQcRefreshKey] = useState(0);
  const [ambientKey, setAmbientKey] = useState(0); // the soup changes when a raw matrix is attached
  // Bumped when doublet calls are re-thresholded: the cluster QC and report count them.
  const [callsRevision, setCallsRevision] = useState(0);

  const [running, setRunning] = useState(false);
  const [runResult, setRunResult] = useState<PipelineResult | null>(null);
  const [runningStep, setRunningStep] = useState<string | null>(null);
  const [runProgress, setRunProgress] = useState<{ current: number; total: number } | null>(null);
  const [completedRunSteps, setCompletedRunSteps] = useState<Set<string>>(new Set());
  // Steps of this run that failed, and those skipped because a step they need failed.
  const [failedRunSteps, setFailedRunSteps] = useState<Record<string, number>>({}); // step -> index
  const [skippedRunSteps, setSkippedRunSteps] = useState<Record<string, number>>({});
  const [substep, setSubstep] = useState<{ message: string; current: number; total: number } | null>(null);
  // The run watchdog's latest warnings (backend core/run_watchdog.py), and a requested cancel.
  const [memoryNote, setMemoryNote] = useState<WatchdogEvent | null>(null);
  const [slowNote, setSlowNote] = useState<WatchdogEvent | null>(null);
  const [cancelling, setCancelling] = useState(false);

  const [suggesting, setSuggesting] = useState(false);
  // Reprocess from scratch from the cells as uploaded (backend core/reset_original.py), not the cells left.
  const [fromOriginal, setFromOriginal] = useState(false);
  const [suggestions, setSuggestions] = useState<AdvisorResponse | null>(null);

  const [expandedStep, setExpandedStep] = useState<string | null>(null);
  const [selectedSteps, setSelectedSteps] = useState<Set<string>>(new Set());
  const [stepParams, setStepParams] = useState<Record<string, Record<string, unknown>>>({});

  // The doublet step's channels and their default expected rates, for its channel choice.
  const [doubletRate, setDoubletRate] = useState<DoubletRateSuggestion | null>(null);
  const doubletChannel = String(stepParams.doublet_detection?.doublet_channel_key ?? "");
  // Asked once the assessment has opened the dataset (open from its file or not is known then),
  // again after a run (a run can read it into memory) and after the rewrite. Headers only.
  const assessed = state != null;
  useEffect(() => {
    setByColumns(null);
    if (!datasetId || !assessed) return;
    const ctl = new AbortController();
    getStoragePlan(datasetId, ctl.signal)
      .then(setByColumns)
      .catch(() => {
        /* no offer: nothing else depends on it */
      });
    return () => ctl.abort();
  }, [datasetId, assessed, qcRefreshKey, storageKey]);
  useEffect(() => {
    if (!datasetId) return;
    let cancelled = false;
    setDoubletRate(null);
    getDoublets(datasetId, null, doubletChannel || undefined)
      .then((s) => {
        if (!cancelled) setDoubletRate(s.suggestion ?? null);
      })
      .catch(() => {
        /* the backend falls back to the same suggestion; the input just shows none */
      });
    return () => {
      cancelled = true;
    };
  }, [datasetId, qcRefreshKey, doubletChannel]);

  // The QC histograms set the filtering step's thresholds: one state, two places.
  const panelDefaults = state?.targeted_panel?.defaults;
  const spatialUnit = dataset?.spatial?.unit;
  const binData = spatialUnit === "bin";
  const gridData = binData || spatialUnit === "spot";
  const filterValues = useMemo(
    () => filterThresholds(stepParams.filtering, panelDefaults, spatialUnit),
    [stepParams.filtering, panelDefaults, spatialUnit],
  );
  const setFilter = useCallback(
    (patch: Partial<FilterThresholds>) =>
      setStepParams((prev) => ({ ...prev, filtering: { ...prev.filtering, ...patch } })),
    [],
  );
  const qcFilter = useMemo(() => ({ values: filterValues, onChange: setFilter }), [filterValues, setFilter]);

  /* ---- Categorical obs columns (shared by batch, markers, enrichment) ---- */
  const categoricalObsColumns = useMemo(() => {
    if (!dataset) return [];
    return dataset.obs_columns
      .filter((c) => {
        const isCat = c.dtype === "category" || c.dtype === "object" || c.dtype === "bool";
        if (!isCat) return false;
        if (c.n_unique < 2 || c.n_unique > 100) return false;
        const nCells = dataset.n_cells ?? 0;
        if (nCells > 0 && c.n_unique / nCells >= 0.9) return false;
        return true;
      })
      .map((c) => c.name);
  }, [dataset]);
  const batchColumnOptions = categoricalObsColumns;
  const regressCovariates = useMemo(() => regressOptions(dataset?.obs_columns), [dataset]);
  // Capture channels can be many (133 GEM wells): no group cap, only not one per cell.
  const channelColumnOptions = useMemo(() => {
    if (!dataset) return [];
    const nCells = dataset.n_cells ?? 0;
    return dataset.obs_columns
      .filter((c) => (c.dtype === "category" || c.dtype === "object") && c.n_unique >= 1 &&
        !(nCells > 0 && c.n_unique / nCells >= 0.5))
      .map((c) => c.name);
  }, [dataset]);

  /* ---- Reprocess from scratch ---- */
  const reprocessFromScratch = () => {
    if (!confirm(reprocessQuestion(fromOriginal))) return;
    // All steps including reset_to_counts
    // Opt-in steps only when ticked (ambient RNA correction); batch correction never.
    const allSteps = [
      "reset_to_counts",
      ...STEP_ORDER.filter(
        (s) => s.key !== "batch_correction" && (!OPT_IN_STEPS.has(s.key) || selectedSteps.has(s.key)),
      ).map((s) => s.key),
    ];
    const params = flattenStepParams(allSteps, stepParams);
    runSteps(allSteps, fromOriginal ? { ...params, reset_from_original: true } : params);
  };

  /* ---- Fetch assessment ---- */
  // ``keep``: a refresh after a run keeps the cards mounted (no "Analyzing" swap), so a
  // card awaiting the run (the annotation's decided-clusters note) keeps its state.
  const fetchAssessment = useCallback(async (keep = false) => {
    if (!datasetId) return;
    if (!keep) setLoading(true);
    setError(null);
    setBlockedRun(null);
    setRunResult(null);
    setSuggestions(null);
    try {
      const data = await apiFetch<AssessmentResponse>(
        `/datasets/${datasetId}/assessment`
      );
      setState(data);
      // Re-running a step keeps the method the dataset was processed with,
      // unless the user picked one.
      const recorded = data.normalization_method;
      if (recorded) {
        setStepParams((prev) =>
          prev.normalization?.normalization_method
            ? prev
            : { ...prev, normalization: { ...prev.normalization, normalization_method: recorded } },
        );
      }
      // Likewise the filtering mode: a dataset filtered with fixed cut-offs (before
      // MAD mode) keeps them; one never filtered by scView gets the MAD default.
      const filteredWith = data.qc_threshold_mode;
      if (filteredWith) {
        setStepParams((prev) =>
          prev.filtering?.qc_threshold_mode
            ? prev
            : { ...prev, filtering: { ...prev.filtering, qc_threshold_mode: filteredWith } },
        );
      }
      // And per-type % mito bounds, also when they came later (a re-filter): unless chosen.
      const mito = recordedMitoParams(data);
      if (mito.qc_mito_mode) {
        setStepParams((prev) =>
          prev.filtering?.qc_mito_mode ? prev : { ...prev, filtering: { ...prev.filtering, ...mito } },
        );
      }
      // Auto-select all missing steps
      const missing = STEP_ORDER.filter((s) => !stepStatus(data, s.key).done && !SKIP_BY_DEFAULT.has(s.key)).map((s) => s.key);
      setSelectedSteps(new Set(missing));
    } catch (e: unknown) {
      // The server's sentence (a 507 says how much memory the assessment needs), not "API error".
      setError(e instanceof Error ? errorMessage(e) : "Failed to fetch assessment");
      setState(null);
    } finally {
      setLoading(false);
    }
  }, [datasetId]);

  useEffect(() => {
    fetchAssessment();
  }, [fetchAssessment]);

  // Subset of categorical columns likely to be cluster/cell-type groupings (for marker default)
  const clusterLikeColumns = useMemo(() => {
    if (!dataset) return [];
    const patterns = ["leiden", "louvain", "cluster", "seurat_clusters", "cell_type", "celltype"];
    const candidates = dataset.obs_columns.filter((c) => {
      const lower = c.name.toLowerCase();
      return (
        (c.dtype === "category" || c.dtype === "object") &&
        c.n_unique >= 2 && c.n_unique <= 100 &&
        patterns.some((p) => lower.includes(p))
      );
    }).map((c) => c.name);
    // If active clustering exists, ensure it's included
    if (dataset.active_clustering && !candidates.includes(dataset.active_clustering)) {
      candidates.unshift(dataset.active_clustering);
    }
    // Fallback: if nothing matched, use just the first categorical column
    if (candidates.length === 0 && categoricalObsColumns.length > 0) {
      return [categoricalObsColumns[0]!];
    }
    return candidates;
  }, [dataset, categoricalObsColumns]);

  /* ---- Predicted clustering column (when clustering step is selected) ---- */
  const predictedClusteringCol = useMemo(() => {
    if (!selectedSteps.has("clustering")) return null;
    const method = (stepParams.clustering?.clustering_method as string) ?? "leiden";
    const res = stepParams.clustering?.clustering_resolution ?? 0.5;
    return `scview_${method}_r${res}`;
  }, [selectedSteps, stepParams.clustering?.clustering_method, stepParams.clustering?.clustering_resolution]);

  /** Categorical options augmented with predicted clustering column for checkbox_list */
  const augmentedCategoricalOptions = useMemo(() => {
    if (!predictedClusteringCol || categoricalObsColumns.includes(predictedClusteringCol)) {
      return categoricalObsColumns;
    }
    return [predictedClusteringCol, ...categoricalObsColumns];
  }, [predictedClusteringCol, categoricalObsColumns]);

  /* ---- Auto-initialize column checkboxes for marker_genes & enrichment ---- */
  useEffect(() => {
    if (!state || categoricalObsColumns.length === 0) return;
    setStepParams((prev) => {
      const next = { ...prev };
      // Markers default to cluster-like columns only (not all categorical)
      if (!next.marker_genes?.marker_columns) {
        next.marker_genes = { ...next.marker_genes, marker_columns: clusterLikeColumns };
      }
      // Enrichment defaults to same cluster-like columns
      if (!next.enrichment?.enrichment_columns) {
        next.enrichment = { ...next.enrichment, enrichment_columns: clusterLikeColumns };
      }
      if (!next.enrichment?.enrichment_collections) {
        next.enrichment = { ...next.enrichment, enrichment_collections: [...DEFAULT_MSIGDB_COLLECTIONS] };
      }
      return next;
    });
  }, [state, categoricalObsColumns, clusterLikeColumns]);

  /* ---- Sync predicted clustering column into marker/enrichment selections ---- */
  const prevPredictedRef = useRef<string | null>(null);
  useEffect(() => {
    const prev = prevPredictedRef.current;
    prevPredictedRef.current = predictedClusteringCol;

    // Remove old predicted column if it changed or clustering was unchecked
    if (prev && prev !== predictedClusteringCol) {
      setStepParams((p) => {
        const next = { ...p };
        const mc = (next.marker_genes?.marker_columns as string[]) || [];
        if (mc.includes(prev)) next.marker_genes = { ...next.marker_genes, marker_columns: mc.filter((c) => c !== prev) };
        const ec = (next.enrichment?.enrichment_columns as string[]) || [];
        if (ec.includes(prev)) next.enrichment = { ...next.enrichment, enrichment_columns: ec.filter((c) => c !== prev) };
        return next;
      });
    }

    // Add new predicted column when clustering is checked or params change
    if (predictedClusteringCol && predictedClusteringCol !== prev) {
      setStepParams((p) => {
        const next = { ...p };
        const mc = (next.marker_genes?.marker_columns as string[]) || [];
        if (!mc.includes(predictedClusteringCol)) next.marker_genes = { ...next.marker_genes, marker_columns: [predictedClusteringCol, ...mc] };
        const ec = (next.enrichment?.enrichment_columns as string[]) || [];
        if (!ec.includes(predictedClusteringCol)) next.enrichment = { ...next.enrichment, enrichment_columns: [predictedClusteringCol, ...ec] };
        return next;
      });
    }
  }, [predictedClusteringCol]);

  /* ---- Step selection helpers ---- */
  const toggleStep = (key: string) => {
    setSelectedSteps((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  };

  const selectAllMissing = () => {
    if (!state) return;
    const missing = STEP_ORDER.filter((s) => !stepStatus(state, s.key).done && !OPT_IN_STEPS.has(s.key)).map((s) => s.key);
    setSelectedSteps(new Set(missing));
  };

  const deselectAll = () => setSelectedSteps(new Set());

  /* ---- Run steps (core) — uses SSE for progress ---- */
  // allowLarge: the user said yes to converting the dataset to large-dataset layout. Without
  // it the backend refuses such a run before it starts, and the user is asked here.
  const runSteps = async (steps: string[], params: Record<string, unknown> | null = null,
                          allowLarge = false) => {
    if (!datasetId || !state || steps.length === 0) return;
    let retryLarge = false;

    setRunning(true);
    setPipelineRunning(true);
    setRunResult(null);
    setRunningStep(null);
    setRunProgress(null);
    setCompletedRunSteps(new Set());
    setFailedRunSteps({});
    setSkippedRunSteps({});
    setSubstep(null);
    setMemoryNote(null);
    setSlowNote(null);
    setCancelling(false);
    setError(null);
    setBlockedRun(null);

    try {
      const res = await fetch(
        `${API_BASE}/datasets/${datasetId}/assessment/run-stream`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ steps, params, allow_large_mode: allowLarge }),
        }
      );

      if (!res.ok) throw new Error(await runErrorMessage(res));

      const reader = res.body?.getReader();
      if (!reader) throw new Error("No response stream");

      const decoder = new TextDecoder();
      let buffer = "";
      // Outside the read loop: an event's "event:" and "data:" lines can arrive in two chunks.
      let currentEvent = "";
      let final: PipelineResult | null = null;

      while (true) {
        // A stream cut mid-run is a backend that stopped, often out of memory.
        const { done, value } = await reader.read().catch(() => {
          throw new Error(BACKEND_DOWN_MESSAGE);
        });
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        // Keep the last partial line in the buffer
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (line.startsWith("event: ")) {
            currentEvent = line.slice(7).trim();
          } else if (line.startsWith("data: ") && currentEvent) {
            const data = JSON.parse(line.slice(6));
            if (currentEvent === "step_start") {
              setRunningStep(data.step);
              setRunProgress({ current: data.index, total: data.total });
              setSubstep(null);
              setSlowNote(null);
            } else if (currentEvent === "watchdog") {
              const w = data as WatchdogEvent;
              if (w.kind === "memory") setMemoryNote(w);
              else setSlowNote(w);
            } else if (currentEvent === "step_done") {
              setCompletedRunSteps((prev) => new Set(prev).add(data.step));
              // step_done carries no total: keep step_start's (else the bar lost its segments)
              setRunProgress((p) => ({ current: data.index + 1, total: data.total ?? p?.total ?? data.index + 1 }));
              setSubstep(null);
            } else if (currentEvent === "substep") {
              setSubstep({ message: data.message, current: data.current, total: data.total });
            } else if (currentEvent === "step_error") {
              setFailedRunSteps((prev) => ({ ...prev, [data.step]: data.index }));
              setRunProgress((p) => (p ? { ...p, current: data.index + 1 } : p));
              setSubstep(null);
            } else if (currentEvent === "step_skipped") {
              // Not run: a step it needs failed.
              setSkippedRunSteps((prev) => ({ ...prev, [data.step]: data.index }));
              setRunProgress({ current: data.index + 1, total: data.total });
            } else if (currentEvent === "complete") {
              final = data as PipelineResult;
              setRunResult(final);
              setSubstep(null);
            } else if (currentEvent === "error") {
              throw new Error(data.error);
            }
            currentEvent = "";
          }
        }
      }

      setRunningStep(null);
      // Keep runProgress alive so the completed bar stays visible
      await fetchAssessment(true);
      // fetchAssessment clears the result (for a newly opened dataset); keep this run's.
      if (final) setRunResult(final);
      setQcRefreshKey((k) => k + 1); // refresh QC plots (new metrics, post-filter counts)
      // Refresh dataset metadata
      try {
        const updated = await getDataset(datasetId);
        useDatasetStore.getState().setCurrentDataset(updated);
        // Show the new clustering; as a default, so another dataset opened
        // later still gets its own best colouring.
        if (updated.active_clustering) {
          useSettingsStore.getState().setDefaultColorBy(updated.active_clustering);
        }
      } catch { /* best-effort */ }
      queryClient.invalidateQueries({ queryKey: ["embedding", datasetId] });
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : "Pipeline run failed";
      if (isColumnStoredRefusal(msg)) setBlockedRun({ steps, params });
      else if (!allowLarge && isConversionRefusal(msg) && window.confirm(conversionQuestion(msg))) retryLarge = true;
      else setError(msg);
    } finally {
      setPipelineRunning(false);
      setRunning(false);
      setRunningStep(null);
      setCancelling(false);
      // Note: runProgress is intentionally kept so the completed bar remains
      // visible until the next run starts (cleared in runSteps initialisation).
    }
    if (retryLarge) await runSteps(steps, params, true);
  };

  /* ---- Cancel the run in progress (it stops before its next step, saving nothing) ---- */
  const cancelRun = async () => {
    if (!datasetId) return;
    setCancelling(true);
    try {
      await cancelPipelineRun(datasetId);
    } catch (e: unknown) {
      setCancelling(false);
      const msg = e instanceof Error ? e.message : "Cancel failed";
      if (!msg.includes("404")) setError(msg); // 404: the run had already ended
    }
  };

  /* ---- Run selected steps ---- */
  const runSelectedSteps = () => {
    const stepsToRun = STEP_ORDER
      .filter((s) => selectedSteps.has(s.key))
      .map((s) => s.key);
    // Flatten per-step params into a single dict for PipelineParams
    runSteps(stepsToRun, flattenStepParams(stepsToRun, stepParams));
  };

  /* ---- Run cell-type annotation, then color by the new labels ---- */
  const annotate = async (params: Record<string, unknown>) => {
    await runSteps(["cell_type_annotation"], params);
    const target = (params.annotation_target as string) || "cell_type";
    useSettingsStore.getState().setColorBy(target);
  };

  /* ---- Derived: how the last run ended (cancelled / stopped = halted, nothing saved;
     finished with errors = saved, a step failed and those needing it were skipped) ---- */
  const finished = !!runResult && !running;
  const endStatus = runResult?.status ?? "complete";
  const halted = finished && endStatus !== "complete" && endStatus !== FINISHED_WITH_ERRORS;
  const withErrors = finished && endStatus === FINISHED_WITH_ERRORS;

  /* ---- Derived: re-run count ---- */
  const rerunCount = state
    ? STEP_ORDER.filter((s) => stepStatus(state, s.key).done && selectedSteps.has(s.key)).length
    : 0;

  /* ---- Set param for a step ---- */
  const setStepParam = (stepKey: string, param: string, value: unknown) => {
    setStepParams((prev) => ({
      ...prev,
      [stepKey]: { ...prev[stepKey], [param]: value },
    }));
  };

  /* ---- Apply AI suggestion params ---- */
  const applySuggestion = (suggestion: LLMSuggestion) => {
    const stepKey = suggestion.step;
    if (Object.keys(suggestion.suggested_params).length > 0) {
      setStepParams((prev) => ({
        ...prev,
        [stepKey]: { ...prev[stepKey], ...withSuggestedMode(stepKey, suggestion.suggested_params) },
      }));
    }
    setSelectedSteps((prev) => new Set(prev).add(stepKey));
  };

  /* ---- Get suggestions ---- */
  const getSuggestions = async () => {
    if (!datasetId || !state) return;
    setSuggesting(true);
    setSuggestions(null);
    try {
      const result = await apiFetch<AdvisorResponse>(
        `/datasets/${datasetId}/assessment/suggest`,
        {
          method: "POST",
          body: JSON.stringify({ preprocessing_state: state }),
        }
      );
      setSuggestions(result);
    } catch (e: unknown) {
      setError(e instanceof Error ? errorMessage(e) : "Failed to get suggestions");
    } finally {
      setSuggesting(false);
    }
  };

  /* ---- Derived values ---- */
  const missingCount = state
    ? STEP_ORDER.filter((s) => !stepStatus(state, s.key).done && !OPT_IN_STEPS.has(s.key)).length
    : 0;
  const doneCount = state ? STEP_ORDER.length - missingCount : 0;
  const selectedCount = selectedSteps.size;
  const pearson = normalizationMethod(stepParams, state?.normalization_method) === "pearson_residuals";
  const louvain = stepParams.clustering?.clustering_method === "louvain";

  /* ---- Find suggestion for a step ---- */
  const suggestionForStep = (key: string): LLMSuggestion | undefined =>
    suggestions?.suggestions.find((s) => s.step === key);

  /* ---- No dataset selected ---- */
  if (!datasetId) {
    return (
      <div className="space-y-6">
        <div className="flex items-center gap-3">
          <ClipboardCheck className="h-6 w-6 text-primary" />
          <h2 className="text-2xl font-bold text-slate-900">Data Assessment</h2>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-slate-400">
          Load a dataset first to assess its preprocessing state.
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center gap-3">
        <ClipboardCheck className="h-6 w-6 text-primary" />
        <h2 className="text-2xl font-bold text-slate-900">Data Assessment</h2>
      </div>
      <p className="text-sm text-slate-500">
        Automatically assess preprocessing state and run missing analysis steps.
      </p>
      {dataset?.conversion && <ConversionReport report={dataset.conversion} />}
      {dataset?.public_source && <PublicSourceCard source={dataset.public_source} />}
      {dataset?.subset_of && <SubsetSourceCard source={dataset.subset_of} />}

      {/* Two columns: controls + steps on the left, QC plots on the right */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start">
        {/* Left: assessment controls + steps */}
        <div className="min-w-0 flex-1 space-y-4">
      {/* A run refused for the column-stored matrix: the one action that unblocks it, then the run again */}
      {blockedRun && datasetId && (
        <div data-testid="blocked-run">
          <p className="text-sm text-slate-700">
            Not run: it does not fit in memory, so it would use large-dataset mode.
          </p>
          <StoreByRowsOffer
            datasetId={datasetId}
            doneText="Stored by rows. Running the steps again."
            onDone={() => void runSteps(blockedRun.steps, blockedRun.params)}
          />
        </div>
      )}

      {/* Open from its file and stored by columns: every read of cells reads the whole matrix */}
      {!blockedRun && byColumns?.open_by_columns && datasetId && (
        <StoreByRowsOffer
          datasetId={datasetId}
          plan={byColumns}
          reason="reads"
          onDone={() => setStorageKey((k) => k + 1)}
        />
      )}

      {/* Another run or edit holds the dataset: this page's requests wait for it */}
      {!running && bannerText(activity) && (
        <div
          data-testid="dataset-held"
          className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800"
        >
          <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
          <span>{bannerText(activity)}</span>
        </div>
      )}

      {/* Error banner */}
      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {/* Loading state */}
      {loading && (
        <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white p-12 text-slate-400">
          <Loader2 className="h-5 w-5 animate-spin" />
          <span>{(!running && waitText(activity)) || "Analyzing dataset..."}</span>
        </div>
      )}

      {/* Assessment results */}
      {state && !loading && (
        <>
          {/* Summary bar + actions */}
          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex-1 text-sm text-slate-600">
                <span className="font-semibold text-emerald-600">{doneCount}</span>{" "}
                completed,{" "}
                <span className="font-semibold text-slate-500">{missingCount}</span>{" "}
                remaining
                {selectedCount > 0 && (
                  <span className="ml-1 text-primary">
                    ({selectedCount} selected{rerunCount > 0 ? `, ${rerunCount} re-run` : ""})
                  </span>
                )}
              </div>
              <button
                onClick={runSelectedSteps}
                disabled={running || selectedCount === 0}
                className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-white transition hover:bg-primary/90 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {running ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4" />
                )}
                {running
                  ? runningStep
                    ? `Running: ${STEP_ORDER.find((s) => s.key === runningStep)?.label ?? runningStep}...`
                    : "Running..."
                  : selectedCount === 0
                    ? "All Steps Complete"
                    : rerunCount > 0 && rerunCount === selectedCount
                      ? `Re-run ${selectedCount} Step${selectedCount !== 1 ? "s" : ""}`
                      : `Run ${selectedCount} Step${selectedCount !== 1 ? "s" : ""}${rerunCount > 0 ? ` (${rerunCount} re-run)` : ""}`}
              </button>
              <button
                onClick={reprocessFromScratch}
                disabled={running}
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-4 py-2 text-sm font-medium text-amber-800 transition hover:bg-amber-100 disabled:cursor-not-allowed disabled:opacity-50"
                title="Reset to raw counts and run all preprocessing steps from scratch"
              >
                <RotateCcw className="h-4 w-4" />
                Reprocess from Scratch
              </button>
              <label
                className="inline-flex items-center gap-1.5 text-xs text-slate-600"
                title="Start from every cell of the original upload, so cells an earlier filtering removed come back. Off: the cells the dataset has now."
              >
                <input
                  type="checkbox"
                  checked={fromOriginal}
                  onChange={(e) => setFromOriginal(e.target.checked)}
                  disabled={running}
                  className="h-3.5 w-3.5"
                />
                from the cells as uploaded
              </label>
              <button
                onClick={getSuggestions}
                disabled={suggesting}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {suggesting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4 text-amber-500" />
                )}
                {suggesting ? "Thinking..." : "Get AI Suggestions"}
              </button>
            </div>
            {/* Memory and time the selected steps need, against what scView has free */}
            {!running && (
              <div className="mt-2">
                <PreflightRunNote
                  datasetId={datasetId}
                  steps={STEP_ORDER.filter((s) => selectedSteps.has(s.key)).map((s) => s.key)}
                  params={flattenStepParams(STEP_ORDER.filter((s) => selectedSteps.has(s.key)).map((s) => s.key), stepParams)}
                  onLeidenIterations={(n) => setStepParam("clustering", "leiden_iterations", n)}
                  onUmap3d={(v) => setStepParam("embeddings", "umap_3d", v)}
                  storeByRowsShownElsewhere={blockedRun != null}
                  onSkipDoublets={() =>
                    setSelectedSteps((prev) => {
                      const next = new Set(prev);
                      next.delete("doublet_detection");
                      return next;
                    })
                  }
                />
              </div>
            )}
            {/* Select/Deselect links */}
            {missingCount > 0 && (
              <div className="mt-2 flex gap-3 text-xs">
                <button
                  onClick={selectAllMissing}
                  className="text-primary hover:underline"
                >
                  Select all missing
                </button>
                <button
                  onClick={deselectAll}
                  className="text-slate-400 hover:text-slate-600 hover:underline"
                >
                  Deselect all
                </button>
              </div>
            )}
            <SpeciesNote call={state.species} />
            <TargetedPanelNote info={state.targeted_panel} />
            <LabelCurationNote info={state.label_curation} />
          </div>

          {/* "Explain this data": written QC report from the assessment facts */}
          <QcReportCard datasetId={datasetId} refreshKey={qcRefreshKey + callsRevision} />

          {/* Cell-type annotation */}
          <AnnotationControl onAnnotate={annotate} running={running} species={state.species?.species} />

          {/* Labels from an annotated reference dataset, with "not in reference" flags */}
          <ReferenceMappingCard
            datasetId={datasetId}
            onCrosscheck={(columns) => setCrosscheckPreset((p) => ({ columns, key: (p?.key ?? 0) + 1 }))}
          />

          {/* Per-cell labels from a table (an author annotation), matched by cell name */}
          <LabelImportCard datasetId={datasetId} />

          {/* How well each cell's label fits (conformal prediction sets) */}
          <AnnotationConfidenceCard datasetId={datasetId} />

          {/* Do the annotation methods agree? (pairwise ARI/AMI, mapped agreement, consensus) */}
          <AnnotationCrosscheckCard datasetId={datasetId} preset={crosscheckPreset} />

          {/* Pipeline progress bar — visible while running or just completed */}
          {(running || runResult) && runProgress && (
            <div className={`rounded-xl border p-4 ${finished ? (halted || withErrors ? "border-amber-200 bg-amber-50" : "border-emerald-200 bg-emerald-50") : "border-blue-200 bg-blue-50"}`}>
              {/* Header row: step counter + percentage (+ Cancel while running) */}
              <div className="mb-2 flex items-center justify-between gap-2 text-sm">
                <span className={`font-medium ${finished ? (halted || withErrors ? "text-amber-800" : "text-emerald-800") : "text-blue-800"}`}>
                  {finished && halted ? (
                    <>
                      {runResult!.status === "cancelled" ? "Cancelled" : "Stopped"}: {runResult!.steps_run.length} of{" "}
                      {runProgress.total} step{runProgress.total !== 1 ? "s" : ""} finished
                    </>
                  ) : withErrors ? (
                    <>
                      Finished with errors: {runResult!.steps_run.length} of {runProgress.total} step
                      {runProgress.total !== 1 ? "s" : ""} ran
                    </>
                  ) : finished ? (
                    <>All {runProgress.total} step{runProgress.total !== 1 ? "s" : ""} complete</>
                  ) : runningStep ? (
                    <>
                      Step {runProgress.current + 1}/{runProgress.total}
                      {": "}
                      {stepLabel(runningStep)}
                    </>
                  ) : (
                    <>Step {runProgress.current}/{runProgress.total}</>
                  )}
                </span>
                <span className="flex items-center gap-2">
                  {running && <CancelRunButton onCancel={cancelRun} cancelling={cancelling} />}
                  <span className={`text-xs font-medium ${finished ? (halted || withErrors ? "text-amber-600" : "text-emerald-600") : "text-blue-600"}`}>
                    {finished && !halted
                      ? "100%"
                      : `${Math.round((runProgress.current / runProgress.total) * 100)}%`}
                  </span>
                </span>
              </div>

              {/* Segmented progress bar (red: failed; grey: skipped, as it needs a failed step) */}
              <div className="flex gap-1">
                {Array.from({ length: runProgress.total }, (_, i) => {
                  const failedHere = Object.values(failedRunSteps).includes(i);
                  const skippedHere = Object.values(skippedRunSteps).includes(i);
                  const isDone = i < runProgress.current || (finished && !halted);
                  const isActive = i === runProgress.current && !!runningStep && running;
                  return (
                    <div
                      key={i}
                      className={`h-2.5 flex-1 rounded-full transition-all duration-300 ${
                        failedHere
                          ? "bg-red-400"
                          : skippedHere
                            ? "bg-slate-300"
                            : isDone
                              ? "bg-emerald-500"
                              : isActive
                                ? "animate-pulse bg-blue-400"
                                : "bg-blue-200"
                      }`}
                    />
                  );
                })}
              </div>

              {/* Sub-step progress (e.g. within marker_genes or enrichment) */}
              {substep && running && (
                <div className="mt-2 space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-blue-700 truncate">
                      {substep.message}
                    </span>
                    {substep.total > 0 && (
                      <span className="ml-2 flex-shrink-0 text-blue-500">
                        {substep.current + 1}/{substep.total}
                      </span>
                    )}
                  </div>
                  {substep.total > 1 && (
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-blue-100">
                      <div
                        className="h-full rounded-full bg-blue-400 transition-all duration-300"
                        style={{ width: `${Math.round(((substep.current + 1) / substep.total) * 100)}%` }}
                      />
                    </div>
                  )}
                </div>
              )}

              {/* The watchdog's warnings, and what a requested cancel waits for */}
              {running && (
                <RunWatchNotes
                  memory={memoryNote}
                  slow={slowNote}
                  cancelling={cancelling}
                  runningStep={runningStep}
                  label={stepLabel}
                />
              )}

              {/* Step labels (only when ≤ 13 steps so they fit) */}
              {runProgress.total <= 13 && (
                <div className="mt-2 flex gap-1">
                  {STEP_ORDER
                    .filter((s) => selectedSteps.has(s.key) || completedRunSteps.has(s.key))
                    .slice(0, runProgress.total)
                    .map((s) => {
                      const isFailed = s.key in failedRunSteps;
                      const isSkipped = s.key in skippedRunSteps;
                      const isDone = !isFailed && !isSkipped && (completedRunSteps.has(s.key) || (finished && !halted));
                      const isActive = s.key === runningStep && running;
                      return (
                        <div key={s.key} className="min-w-0 flex-1 text-center">
                          <span
                            className={`block truncate text-[9px] ${
                              isFailed
                                ? "font-medium text-red-700"
                                : isSkipped
                                  ? "text-slate-400 line-through"
                                  : isDone
                                    ? "font-medium text-emerald-700"
                                    : isActive
                                      ? "font-medium text-blue-700"
                                      : "text-blue-400"
                            }`}
                            title={isFailed ? `${s.label}: failed` : isSkipped ? `${s.label}: skipped (needs a step that failed)` : s.label}
                          >
                            {isFailed ? "✗ " : isDone ? "✓ " : ""}{s.label}
                          </span>
                        </div>
                      );
                    })}
                </div>
              )}
            </div>
          )}

          {/* A run cancelled, or stopped before a step: why, and what finished */}
          {runResult && halted && <RunOutcome result={runResult} label={stepLabel} />}

          {/* A run that finished with errors: saved; what failed, what was skipped */}
          {runResult && withErrors && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900" data-testid="run-with-errors">
              <p className="font-medium">Pipeline finished with errors in {runResult.elapsed_seconds}s</p>
              <RunPeakMemory result={runResult} tone="text-amber-700" />
              <p className="mt-1">
                {runResult.steps_run.length > 0
                  ? `Steps run and saved: ${runResult.steps_run.map(stepLabel).join(", ")}.`
                  : "No step finished; nothing changed."}
              </p>
              <RunErrors result={runResult} label={stepLabel} />
              <StepCautions cautions={runResult.cautions} />
              <SkippedSteps notes={runResult.notes} />
              {!running &&
                runResult.steps_run.length > 0 &&
                (dataset?.available_embeddings.length ?? 0) > 0 && <OpenInUnifiedView />}
            </div>
          )}

          {/* Pipeline run result */}
          {/* finished: between the stream's last event and the reload, a halted run is not
              yet "halted" and would flash as completed */}
          {runResult && finished && !halted && !withErrors && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-800">
              <p className="font-medium">
                Pipeline completed in {runResult.elapsed_seconds}s
              </p>
              <RunPeakMemory result={runResult} />
              {runResult.steps_run.length > 0 && (
                <p className="mt-1">
                  Steps run: {runResult.steps_run.join(", ")}
                </p>
              )}
              {Object.keys(runResult.errors).length > 0 && (
                <div className="mt-2 text-red-700">
                  <p className="font-medium">Errors:</p>
                  {Object.entries(runResult.errors).map(([step, err]) => (
                    <p key={step} className="ml-2">
                      {step}: {err}
                    </p>
                  ))}
                </div>
              )}
              <StepCautions cautions={runResult.cautions} />
              <SkippedSteps notes={runResult.notes} />
              {!running &&
                runResult.steps_run.length > 0 &&
                (dataset?.available_embeddings.length ?? 0) > 0 && <OpenInUnifiedView />}
            </div>
          )}

          {/* AI Suggestions card */}
          {suggestions && suggestions.suggestions.length > 0 && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
              <div className="mb-3 flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-amber-500" />
                <span className="text-sm font-medium text-amber-800">
                  AI Suggestions
                </span>
              </div>
              <div className="space-y-2">
                {suggestions.suggestions
                  .filter((s) => s.recommended)
                  .map((s) => (
                    <div
                      key={s.step}
                      className="rounded-lg border border-amber-100 bg-white/60 px-3 py-2"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold uppercase text-amber-700">
                          {stepLabel(s.step)}
                        </span>
                        <button
                          onClick={() => applySuggestion(s)}
                          className="rounded bg-amber-200/60 px-2 py-0.5 text-[10px] font-medium text-amber-800 transition hover:bg-amber-200"
                        >
                          Apply
                        </button>
                      </div>
                      <p className="mt-1 text-xs text-amber-900">{s.reasoning}</p>
                      {Object.keys(s.suggested_params).length > 0 && (
                        <p className="mt-1 text-[10px] text-amber-600">
                          Params:{" "}
                          {Object.entries(s.suggested_params)
                            .map(([k, v]) => `${k}=${String(v)}`)
                            .join(", ")}
                        </p>
                      )}
                    </div>
                  ))}
              </div>
            </div>
          )}

          {/* Pipeline stepper */}
          <div className="rounded-xl border border-slate-200 bg-white">
            <div className="divide-y divide-slate-100">
              {STEP_ORDER.map((step, idx) => {
                const status = stepStatus(state, step.key);
                const isExpanded = expandedStep === step.key;
                const suggestion = suggestionForStep(step.key);
                const isSelected = selectedSteps.has(step.key);
                const isRerun = status.done && isSelected;
                const hasParams = step.key in STEP_PARAMS;
                return (
                  <div key={step.key}>
                    {/* Step row */}
                    <div className="flex w-full items-center gap-3 px-4 py-3 transition hover:bg-slate-50">
                      {/* Checkbox for all steps */}
                      <div className="flex w-5 shrink-0 items-center justify-center">
                        <input
                          type="checkbox"
                          checked={isSelected}
                          onChange={() => toggleStep(step.key)}
                          disabled={running}
                          aria-label={`Run ${step.label}`}
                          className={`h-4 w-4 cursor-pointer rounded border-slate-300 focus:ring-primary ${
                            isRerun ? "accent-amber-500 text-amber-500" : "accent-primary text-primary"
                          }`}
                        />
                      </div>

                      {/* Icon with connector line */}
                      <div className="relative flex flex-col items-center">
                        <StepIcon status={status} isRunning={runningStep === step.key} />
                        {idx < STEP_ORDER.length - 1 && (
                          <div className="absolute top-8 h-4 w-px bg-slate-200" />
                        )}
                      </div>

                      {/* Labels — clickable to expand */}
                      <button
                        onClick={() =>
                          setExpandedStep(isExpanded ? null : step.key)
                        }
                        aria-expanded={isExpanded}
                        className="min-w-0 flex-1 text-left"
                      >
                        <div className="flex items-center gap-1">
                          {confidenceBadge(status.confidence)}
                          <span
                            className={`text-sm font-medium ${
                              status.done ? "text-slate-900" : "text-slate-500"
                            }`}
                          >
                            {step.label}
                          </span>
                          {isRerun && (
                            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[9px] font-medium text-amber-700">
                              re-run
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 truncate text-xs text-slate-400">
                          {status.details}
                        </p>
                        <StepCaution caution={status.caution} />
                      </button>

                      {/* Expand chevron */}
                      <button
                        onClick={() =>
                          setExpandedStep(isExpanded ? null : step.key)
                        }
                        aria-expanded={isExpanded}
                        aria-label={`${isExpanded ? "Hide" : "Show"} ${step.label} details`}
                        className="text-slate-300"
                      >
                        {isExpanded ? (
                          <ChevronDown className="h-4 w-4" />
                        ) : (
                          <ChevronRight className="h-4 w-4" />
                        )}
                      </button>
                    </div>

                    {/* Expanded details */}
                    {isExpanded && (
                      <div className="border-t border-slate-100 bg-slate-50 px-4 py-3 pl-16">
                        <p className="text-xs text-slate-500">
                          {step.description}
                        </p>
                        <p className="mt-2 text-xs text-slate-600">
                          <span className="font-medium">Status:</span>{" "}
                          {status.done ? "Completed" : "Not yet run"}
                        </p>
                        <p className="text-xs text-slate-600">
                          <span className="font-medium">Details:</span>{" "}
                          {status.details}
                        </p>
                        <p className="text-xs text-slate-600">
                          <span className="font-medium">Confidence:</span>{" "}
                          {status.confidence}
                        </p>
                        {/* Parameter inputs */}
                        {hasParams && (
                          <div className="mt-3 rounded border border-slate-200 bg-white px-3 py-2">
                            <p className="mb-2 text-[10px] font-medium uppercase text-slate-500">
                              Parameters
                            </p>
                            <div className="grid grid-cols-2 gap-x-4 gap-y-2">
                              {STEP_PARAMS[step.key]!.filter((pc) => (!pc.panelOnly || state.targeted_panel) && (!pc.gridOnly || gridData)).map((pc) => {
                                // Per channel, no one number stands for the default: the input stays empty.
                                const suggested =
                                  pc.dynamicDefault === "suggested_doublet_rate" && !doubletRate?.per_channel
                                    ? doubletRate?.rate
                                    : undefined;
                                const binDefault = binData && step.key === "filtering" ? BIN_DEFAULTS[pc.param] : undefined;
                                const currentVal = stepParams[step.key]?.[pc.param] ?? suggested ?? panelDefaults?.[pc.param] ?? binDefault ?? pc.default;
                                // A filtering param of the other threshold mode, or % mito on spots and bins: shown, not used.
                                const unused =
                                  (pc.mode !== undefined && pc.mode !== filterValues.qc_threshold_mode) ||
                                  (gridData && (pc.param === "max_pct_mt" || pc.param === "qc_mad_k_mt") && !filterValues.qc_grid_mito);
                                const resolvedOptions =
                                  pc.dynamicOptions === "categorical_obs_columns"
                                    ? augmentedCategoricalOptions
                                    : (pc.options ?? []);
                                return (
                                  <div key={pc.param} className={`flex flex-col gap-0.5 ${pc.type === "checkbox_list" || pc.type === "msigdb_tree" || pc.type === "regress_out" || pc.help ? "col-span-2" : ""}`}>
                                    <label className="flex items-center gap-1 text-[10px] font-medium text-slate-500">
                                      {pc.param === "doublet_method" ? (
                                        <DoubletMethodInfo>{pc.label}</DoubletMethodInfo>
                                      ) : pc.param === "leiden_iterations" ? (
                                        <FastLeidenInfo>{pc.label}</FastLeidenInfo>
                                      ) : pc.param === "hvg_exclude_receptor" ? (
                                        <Help id="run.receptor-genes">{pc.label}</Help>
                                      ) : (
                                        pc.label
                                      )}
                                    </label>
                                    {pc.type === "regress_out" ? (
                                      <RegressOutChoice
                                        options={regressCovariates}
                                        value={(currentVal as string[] | undefined) ?? []}
                                        onChange={(next) => setStepParam(step.key, pc.param, next)}
                                        disabled={running}
                                        pearson={pearson}
                                      />
                                    ) : pc.type === "msigdb_tree" ? (
                                      <MSigDBCollectionTree
                                        selected={new Set((currentVal as string[]) || DEFAULT_MSIGDB_COLLECTIONS)}
                                        onChange={(sel) => setStepParam(step.key, pc.param, Array.from(sel))}
                                        datasetId={datasetId}
                                        compact
                                      />
                                    ) : pc.type === "checkbox_list" ? (
                                      <div className="flex max-h-40 flex-col gap-1 overflow-auto rounded border border-slate-100 bg-slate-50 p-2">
                                        <div className="mb-1 flex gap-2 text-[10px]">
                                          <button
                                            type="button"
                                            onClick={() => setStepParam(step.key, pc.param, resolvedOptions)}
                                            className="text-primary hover:underline"
                                          >
                                            Select all
                                          </button>
                                          <button
                                            type="button"
                                            onClick={() => setStepParam(step.key, pc.param, [])}
                                            className="text-slate-400 hover:text-slate-600 hover:underline"
                                          >
                                            Deselect all
                                          </button>
                                          <span className="text-slate-400">
                                            ({(currentVal as string[] | undefined)?.length ?? 0}/{resolvedOptions.length})
                                          </span>
                                        </div>
                                        {resolvedOptions.map((opt) => {
                                          const currentList = (currentVal as string[]) || [];
                                          const isChecked = currentList.includes(opt);
                                          return (
                                            <label key={opt} className="flex items-center gap-1.5 text-xs text-slate-700">
                                              <input
                                                type="checkbox"
                                                checked={isChecked}
                                                onChange={() => {
                                                  const next = isChecked
                                                    ? currentList.filter((c) => c !== opt)
                                                    : [...currentList, opt];
                                                  setStepParam(step.key, pc.param, next);
                                                }}
                                                disabled={running}
                                                className="h-3.5 w-3.5 rounded border-slate-300 accent-primary"
                                              />
                                              {opt}
                                              {opt === predictedClusteringCol && (
                                                <span className="rounded bg-blue-100 px-1.5 py-0.5 text-[9px] font-medium text-blue-600">
                                                  from Clustering step
                                                </span>
                                              )}
                                            </label>
                                          );
                                        })}
                                        {resolvedOptions.length === 0 && (
                                          <span className="text-[10px] text-slate-400">No categorical columns available</span>
                                        )}
                                      </div>
                                    ) : pc.type === "boolean" ? (
                                      <label className="flex items-center gap-2 text-xs text-slate-700">
                                        <input
                                          type="checkbox"
                                          checked={Boolean(currentVal)}
                                          onChange={(e) =>
                                            setStepParam(step.key, pc.param, e.target.checked)
                                          }
                                          disabled={running || unused}
                                          className="h-3.5 w-3.5 rounded border-slate-300 text-blue-500 focus:ring-1 focus:ring-blue-100 disabled:opacity-50"
                                        />
                                        <span>{currentVal ? "Yes" : "No"}</span>
                                      </label>
                                    ) : pc.type === "number" ? (
                                      <input
                                        type="number"
                                        value={currentVal == null ? "" : Number(currentVal)}
                                        placeholder={pc.dynamicDefault === "suggested_doublet_rate" ? "each channel's own" : pc.placeholder}
                                        min={pc.min}
                                        max={pc.max}
                                        step={pc.step}
                                        onChange={(e) => {
                                          const v = parseFloat(e.target.value);
                                          setStepParam(step.key, pc.param, pc.zeroAllowed && v === 0 ? 0 : v || pc.default);
                                        }}
                                        disabled={running || unused}
                                        className="w-full rounded border border-slate-200 px-2 py-1 text-xs text-slate-700 focus:border-blue-400 focus:outline-none focus:ring-1 focus:ring-blue-100 disabled:opacity-50"
                                      />
                                    ) : (
                                      <select
                                        value={String(currentVal)}
                                        onChange={(e) =>
                                          setStepParam(step.key, pc.param, pc.numeric ? Number(e.target.value) : e.target.value)
                                        }
                                        disabled={running || unused || (pc.param === "hvg_flavor" && pearson) || (pc.param === "leiden_iterations" && louvain)}
                                        title={
                                          pc.param === "hvg_flavor" && pearson
                                            ? "Pearson residuals rank genes by residual variance (Normalization step)"
                                            : undefined
                                        }
                                        className="w-full rounded border border-slate-200 px-2 py-1 text-xs text-slate-700 focus:border-blue-400 focus:outline-none focus:ring-1 focus:ring-blue-100 disabled:opacity-50"
                                      >
                                        {pc.param === "doublet_channel_key" ? (
                                          <>
                                            <option value="">Detect (lane / GEM well, barcodes, donor)</option>
                                            <option value={ALL_CELLS_CHANNEL}>All cells as one channel</option>
                                            {channelColumnOptions.map((opt) => (
                                              <option key={opt} value={opt}>{opt}</option>
                                            ))}
                                          </>
                                        ) : pc.param === "batch_key" || pc.param === "hvg_batch_key" || pc.param === "qc_sample_column" ? (
                                          <>
                                            <option value="">
                                              {pc.param === "hvg_batch_key"
                                                ? "None (pooled)"
                                                : pc.param === "qc_sample_column"
                                                  ? "Detect (donor / sample column)"
                                                  : "Select batch column..."}
                                            </option>
                                            {batchColumnOptions.map((opt) => (
                                              <option key={opt} value={opt}>{opt}</option>
                                            ))}
                                          </>
                                        ) : (
                                          pc.options?.map((opt) => (
                                            <option key={opt} value={opt}>{pc.optionLabels?.[opt] ?? opt}</option>
                                          ))
                                        )}
                                      </select>
                                    )}
                                    {pc.dynamicDefault === "suggested_doublet_rate" &&
                                      stepParams[step.key]?.[pc.param] == null && (
                                        <SuggestedRateNote suggestion={doubletRate} />
                                      )}
                                    {pc.param === "doublet_channel_key" && <ChannelNote suggestion={doubletRate} />}
                                    {pc.help && (
                                      <p className="text-[10px] leading-snug text-slate-400">{pc.help}</p>
                                    )}
                                    {unused && (
                                      <p className="text-[10px] leading-snug text-slate-400">
                                        {pc.mode === "fixed" ? "Not used: per-sample MAD mode." : "Not used: fixed cut-offs."}
                                      </p>
                                    )}
                                    {pc.param === "hvg_flavor" && pearson && (
                                      <p className="text-[10px] leading-snug text-slate-400">
                                        Not used: Pearson residuals (chosen on Normalization) rank genes by residual variance.
                                      </p>
                                    )}
                                    {pc.param === "leiden_iterations" && louvain && (
                                      <p className="text-[10px] leading-snug text-slate-400">Not used: Louvain.</p>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                            {step.key === "filtering" && (
                              <MitoModeControl datasetId={datasetId} values={filterValues} onChange={running ? undefined : setFilter} />
                            )}
                            {step.key === "batch_correction" && datasetId && (
                              <div className="mt-3">
                                <BatchMethodCompare
                                  datasetId={datasetId}
                                  batchKey={(stepParams.batch_correction?.batch_key as string | undefined) || null}
                                  disabled={running}
                                  applyLabel="Set the step to"
                                  onApply={(m) => {
                                    if (m === "none") {
                                      setSelectedSteps((prev) => {
                                        const next = new Set(prev);
                                        next.delete("batch_correction");
                                        return next;
                                      });
                                    } else {
                                      setStepParam("batch_correction", "batch_method", m);
                                      setSelectedSteps((prev) => new Set(prev).add("batch_correction"));
                                    }
                                  }}
                                />
                              </div>
                            )}
                          </div>
                        )}
                        {/* AI suggestion for this step */}
                        {suggestion && (
                          <div className="mt-3 rounded border border-amber-100 bg-amber-50 px-3 py-2">
                            <div className="flex items-center justify-between">
                              <p className="text-[10px] font-medium uppercase text-amber-600">
                                AI Recommendation
                              </p>
                              {Object.keys(suggestion.suggested_params).length > 0 && (
                                <button
                                  onClick={() => applySuggestion(suggestion)}
                                  className="rounded bg-amber-200/60 px-2 py-0.5 text-[10px] font-medium text-amber-800 transition hover:bg-amber-200"
                                >
                                  Apply params
                                </button>
                              )}
                            </div>
                            <p className="mt-0.5 text-xs text-amber-900">
                              {suggestion.reasoning}
                            </p>
                            {Object.keys(suggestion.suggested_params).length > 0 && (
                              <p className="mt-1 text-[10px] text-amber-600">
                                Suggested params:{" "}
                                {Object.entries(suggestion.suggested_params)
                                  .map(([k, v]) => `${k}=${String(v)}`)
                                  .join(", ")}
                              </p>
                            )}
                          </div>
                        )}
                        {/* Per-step run button */}
                        <button
                          onClick={() => runSteps([step.key], flattenStepParams([step.key], stepParams))}
                          disabled={running}
                          className={`mt-3 inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition disabled:opacity-50 ${
                            status.done
                              ? "bg-amber-100 text-amber-700 hover:bg-amber-200"
                              : "bg-primary/10 text-primary hover:bg-primary/20"
                          }`}
                        >
                          {status.done ? (
                            <RotateCcw className="h-3 w-3" />
                          ) : (
                            <Play className="h-3 w-3" />
                          )}
                          {status.done ? "Re-run this step" : "Run this step only"}
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </>
      )}
        </div>
        {/* Right: QC distributions */}
        <div className="w-full flex-shrink-0 space-y-4 lg:sticky lg:top-0 lg:w-[44%] lg:self-start">
          {datasetId && <ObjectInspector datasetId={datasetId} refreshKey={qcRefreshKey} />}
          {datasetId && <SequencingQc datasetId={datasetId} onChange={() => setAmbientKey((k) => k + 1)} />}
          {datasetId && (
            <AmbientRna
              datasetId={datasetId}
              refreshKey={qcRefreshKey + ambientKey}
              step={{
                selected: selectedSteps.has("ambient_correction"),
                onSelectedChange: (on) =>
                  setSelectedSteps((prev) => {
                    const next = new Set(prev);
                    if (on) next.add("ambient_correction");
                    else next.delete("ambient_correction");
                    return next;
                  }),
                rho: ambientRho(stepParams.ambient_correction?.ambient_rho),
              }}
            />
          )}
          {datasetId && (
            <Hashing datasetId={datasetId} refreshKey={qcRefreshKey} onSaved={() => setCallsRevision((r) => r + 1)} />
          )}
          {datasetId && <ClusterQcTable datasetId={datasetId} refreshKey={qcRefreshKey + callsRevision} />}
          {datasetId && (
            <QcPlots
              datasetId={datasetId}
              refreshKey={qcRefreshKey}
              onDoubletsApplied={() => setCallsRevision((r) => r + 1)}
              filter={qcFilter}
            />
          )}
          {datasetId && (
            <MitoByType
              datasetId={datasetId}
              refreshKey={qcRefreshKey}
              onRefiltered={() => {
                void fetchAssessment();
                setQcRefreshKey((k) => k + 1);
                queryClient.invalidateQueries({ queryKey: ["embedding", datasetId] });
              }}
            />
          )}
          {datasetId && <QcStates datasetId={datasetId} refreshKey={qcRefreshKey} />}
          {datasetId && <MeanVariancePlot datasetId={datasetId} refreshKey={qcRefreshKey} />}
          {datasetId && <PcaDiagnostics datasetId={datasetId} refreshKey={qcRefreshKey} />}
        </div>
      </div>
    </div>
  );
}
