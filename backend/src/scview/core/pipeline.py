"""Preprocessing pipeline — run standard scanpy steps on an AnnData object.

This module applies standard preprocessing steps (normalization, HVG selection,
PCA, neighbor graph, clustering, UMAP) to an AnnData object in-place,
then saves the result to disk.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Generator

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from scview.core import (
    ambient,
    batch_methods,
    doublets,
    leiden,
    marker_specificity,
    normalization,
    provenance,
    qc_filter,
    receptor_genes,
    scaling,
    spatial,
    step_failures,
    stress,
    targeted_panel,
    umap_gil,
    uns_history,
)
from scview.core.run_watchdog import RunCancelled, RunControl, cancelled_reason
from scview.core import score_genes as score_genes_mod
from scview.core.anndata_adaptor import per_cell_qc
from scview.core.cell_cycle import near_zero_phase_calls
from scview.core.llm import busy_retry, chat_extra, reply_room, sync_client
from scview.core.geneset_sources import (
    ResolvedGeneSets,
    match_query_case,
    resolve_gene_sets,
    tag_records,
)
from scview.core.ora_background import write_meta
from scview.core.species import detect_species, match_genes
from scview.core.uns_keys import (
    BATCH_MIXING_KEY,
    enrichment_column,
    enrichment_key,
    enrichment_prefix,
    markers_column,
    markers_key,
    meta_prefix,
)

logger = logging.getLogger(__name__)

# Callback for sub-step progress: (message, current_index, total_count)
SubstepCallback = Callable[[str, int, int], None]

def _NOOP_CB(_msg: str, _cur: int, _tot: int) -> None:
    """No-op default for runners that don't support callbacks."""


@dataclass
class PipelineParams:
    """Parameters for each preprocessing step."""

    # Filtering (cells: see core/qc_filter.py; 0 turns a threshold off)
    # "mad": each sample's outliers (median +/- k MADs); "fixed": the cut-offs below.
    qc_threshold_mode: str = "mad"
    qc_mad_k: float = 5.0  # counts and genes per cell (log1p), below the median
    qc_mad_k_mt: float = 3.0  # % mito, above only
    qc_mad_upper: bool = False  # also cut counts / genes above median + k MADs (opt-in)
    qc_sample_column: str = ""  # the samples for MAD mode (empty = detected)
    min_genes: int = 200  # fixed mode only, as are max_genes and min_counts
    max_genes: int = 0
    min_counts: int = 0
    # Keep cells with at most this many counts (0 = off), in both modes (an absolute ceiling).
    max_counts: float = 0
    # 10x Multiome ATAC QC (core/qc_filter.py ATAC_CRITERIA), 0 = off, in both modes: ATAC counts
    # in peaks (atac_total_counts), and fragment QC's nucleosome signal and TSS enrichment.
    # The preview suggests Signac's vignette cuts (1,800-100,000, < 2, > 1); none is a default.
    qc_min_atac_counts: float = 0.0
    qc_max_atac_counts: float = 0.0
    qc_max_nucleosome_signal: float = 0.0
    qc_min_tss_enrichment: float = 0.0
    min_cells: int = 3
    # Keep cells with at least this many counts in both modes (a targeted panel's default
    # is 10, core/targeted_panel.py; 0 = none).
    qc_counts_floor: float = 0.0
    # MAD mode: a sample's genes cut never below this many genes per cell (a sample with many
    # near-empty cells has a wide MAD). None: 200 for cells, 100 for spots and Visium HD cells,
    # none on bins and targeted panels (core/qc_filter.py); 0 = no floor.
    qc_genes_floor: float | None = None
    # MAD mode: a sample's % mito bound never below this (nuclei: median + 3 MADs collapses to
    # a fraction of a percent). None: 2% (core/qc_filter.py MITO_FLOOR); 0 = no floor.
    qc_pct_mt_floor: float | None = None
    # reset_to_counts starts from the cells as uploaded (the stored original), not the cells the
    # dataset has now: a dataset filtered once gets its cells back (core/reset_original.py; the
    # run endpoints swap the data in, so a run without them ignores it).
    reset_from_original: bool = False
    # Used only when % mito can be measured (MT- genes); a ceiling in MAD mode.
    max_pct_mt: float = 20.0
    # Spots and bins: % mito rules are off, they cut tissue out (qc_filter.grid_rules); opt-in.
    qc_grid_mito: bool = False
    # "global": the rule above for every cell; "per_type": each cell type's own bound
    # (median + qc_mad_k_mt MADs) instead, for types that can have one (core/qc_filter.py).
    qc_mito_mode: str = "global"
    qc_mito_type_column: str = ""  # per_type: the cell types (empty = mito_by_type's choice)
    # per_type: never stricter than the global rule (a type's bound = max(own, global)); opt-in
    qc_mito_type_floor: bool = False
    drop_doublets: bool = False  # drop cells flagged by doublet detection (opt-in)
    # Whose doublets: "auto" (cell hashing when run, else the detectors' consensus, else the
    # one that ran) | "hashing" | "scrublet" | "classifier" | "consensus" | "either"
    # (core/doublet_source.py); hashing negatives are a separate opt-in.
    qc_doublet_source: str = "auto"
    drop_hash_negatives: bool = False

    # Doublet detection in each capture channel (core/doublets.py): "scrublet" | the
    # "scdblfinder-style" classifier (core/doublet_classifier.py) | "both"
    doublet_method: str = "scrublet"
    # None: each channel's own, from its cells (a rule of thumb); a number: every channel's
    expected_doublet_rate: float | None = None
    # The channels: an obs column, "__all__" (all cells as one channel), or empty: a
    # channel column, else the barcodes' -N / PREFIX_, else donor / batch, else all cells
    doublet_channel_key: str = ""

    # Ambient RNA correction (opt-in step, core/ambient.py): None = each sample's own
    # contamination fraction (SoupX autoEstCont), a number = every sample's
    ambient_rho: float | None = None

    # Normalization: "log" = shifted log, normalize_total + log1p (the default) |
    # "pearson_residuals" = analytic Pearson residuals of the counts, for HVG
    # selection and PCA only; .raw stays log-normalised (see core/normalization.py).
    normalization_method: str = "log"
    target_sum: float = 1e4
    # target_sum = the cells' median total counts instead (a targeted panel's default)
    target_sum_median: bool = False

    # HVG
    n_top_genes: int = 2000
    hvg_flavor: str = "seurat"
    hvg_batch_key: str = ""  # obs column for batch-aware HVG selection (empty = pooled)
    hvg_all_genes: bool = False  # no selection: every gene (a small targeted panel's default)
    # Immune receptor genes left out of the variable genes once a flavour has chosen them
    # (core/receptor_genes.py): "vdj" the V, D and J segment genes (default since 1.01),
    # "vdj_constant" the constant genes too, "off" none (runs recorded before 1.01)
    hvg_exclude_receptor: str = receptor_genes.DEFAULT_MODE

    # Scaling: numeric obs columns regressed out of the variable genes before their
    # z-scores (sc.pp.regress_out; empty = off). S_score / G2M_score / cc_difference
    # (S - G2M) are scored at the step itself (core/scaling.py).
    regress_out: list[str] = field(default_factory=list)

    # PCA
    n_comps: int = 50

    # Neighbors
    n_neighbors: int = 15
    # The obsm representation the neighbour graph is built on: "" picks the batch-corrected
    # PCs when there are some (X_pca_harmony, X_scanorama; a BBKNN graph is kept), else
    # X_pca; "X_pca" builds on the uncorrected PCs even after a correction.
    neighbors_use_rep: str = ""

    # Clustering
    clustering_resolution: float = 0.5
    clustering_method: str = "leiden"
    # Leiden's passes: -1 until one improves nothing (scanpy's default), or 2 ("fast
    # Leiden", opt-in: the same optimisation stopped early; see core/leiden.py)
    leiden_iterations: int = -1

    # Batch correction
    batch_key: str = ""  # obs column for batch identity (empty = skip)
    batch_method: str = "harmony"

    # UMAP
    umap_min_dist: float = 0.5
    # The 3D UMAP besides the 2D one: auto computes it in memory and leaves it out in
    # large-dataset mode (about half the UMAP step's time: 25 min at 1.2M cells), on / off
    umap_3d: str = "auto"

    # Marker genes: obs columns to compute markers for (empty = single-column fallback)
    marker_columns: list[str] = field(default_factory=list)

    # Enrichment: obs columns to compute enrichment for (empty = skip)
    enrichment_columns: list[str] = field(default_factory=list)
    enrichment_n_genes: int = 100
    # Drop ribosomal/mitochondrial genes from the query (scRNA-seq artifact); see
    # core/gene_filters.py.
    enrichment_exclude_ribo_mito: bool = True
    enrichment_collections: list[str] = field(default_factory=lambda: [
        "h.all", "c2.cp.kegg_medicus", "c2.cp.reactome", "c2.cp.wikipathways",
        "c5.go.bp", "c5.go.cc", "c5.go.mf", "c8.all",
    ])
    # Legacy field for backward compat — ignored if enrichment_collections is set
    enrichment_gene_sets: list[str] = field(default_factory=list)

    # Cell-type annotation
    annotation_method: str = "llm"               # llm (default, any-tissue) | celltypist | marker_score
    celltypist_model: str = "Immune_All_Low.pkl"  # CellTypist model (immune default)
    annotation_groupby: str = ""                 # cluster column for consensus (empty = active clustering / "cluster")
    # obs column to write; empty = <grouping>_celltypeAnno, scView's own. An existing column scView
    # did not write (a file's curated cell_type) is refused unless annotation_overwrite is set.
    annotation_target: str = ""
    annotation_overwrite: bool = False           # allow writing over a column scView did not write
    annotation_llm_model: str = ""               # chat model id for method="llm" (provider's name)
    # optional tissue hint for method llm, and for marker_score on the databases (types of other
    # tissues left out; without it the data's own obs 'tissue' column is read); for celltypist the
    # tissue its model is checked against (celltypist_fit.tissue_caution)
    annotation_tissue: str = ""
    annotation_marker_sets: str = "databases"    # marker_score: databases (core/marker_db.py) | builtin (14 immune sets)
    # method llm without a language model key: "" refuses the step (422 at the routes); celltypist
    # or marker_score runs that instead, recorded as the method that ran (annotation_method_plan)
    annotation_fallback: str = ""

    # Large-dataset mode (core/large_run.py): "auto" runs the steps with the matrices on
    # disk, in row blocks, when the run would not fit the memory budget in memory; "on"
    # always, "off" never.
    chunked: str = "auto"

    # The parameters the user set (a request body's keys): a targeted panel's defaults
    # (core/targeted_panel.py) never replace these.
    explicit: tuple[str, ...] = ()


CHUNKED_MODES: tuple[str, ...] = ("auto", "on", "off")


def check_chunked(value: Any) -> str:
    """``PipelineParams.chunked`` as one of ``CHUNKED_MODES`` (true/false as on/off); a
    ValueError naming the choices for anything else."""
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value if value is not None else "auto").strip().lower()
    if mode not in CHUNKED_MODES:
        raise ValueError(f"Unknown chunked mode '{value}'; choose from {', '.join(CHUNKED_MODES)}.")
    return mode


UMAP_3D_MODES: tuple[str, ...] = ("auto", "on", "off")


def check_umap_3d(value: Any) -> str:
    """``PipelineParams.umap_3d`` as one of ``UMAP_3D_MODES`` (true/false as on/off); a
    ValueError naming the choices for anything else."""
    if isinstance(value, bool):
        return "on" if value else "off"
    mode = str(value if value is not None else "auto").strip().lower()
    if mode not in UMAP_3D_MODES:
        raise ValueError(f"Unknown umap_3d setting '{value}'; choose from {', '.join(UMAP_3D_MODES)}.")
    return mode


def resolve_umap_3d(value: Any, large: bool) -> str:
    """on or off: auto is on in memory and off in large-dataset mode."""
    mode = check_umap_3d(value)
    if mode == "auto":
        return "off" if large else "on"
    return mode


@dataclass
class PipelineResult:
    """Result of running the preprocessing pipeline."""

    steps_run: list[str] = field(default_factory=list)
    # Steps not run because a step they need failed (core/step_failures.py), in order;
    # ``skipped`` gives the failed step each one needs.
    steps_skipped: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    # Results of an earlier run that a failed or skipped step would have replaced, removed
    # as stale: where (obsm, obsp, uns, var, obs, raw) -> keys.
    cleared: dict[str, list[str]] = field(default_factory=dict)
    # Steps that ran but had nothing to do, and why (not errors; see StepSkipped).
    notes: dict[str, str] = field(default_factory=dict)
    # Steps that ran and found something to check (the filtering step's nuclei % mito note).
    cautions: dict[str, str] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    output_path: str | None = None
    # "complete" (every step ran) | "finished_with_errors" (a step failed: the steps that
    # need it were skipped, the others ran, and the run was saved) | "stopped" (the
    # pre-step check stopped it before a step) | "cancelled"; neither of the last two
    # saves anything. See core/run_watchdog.py.
    status: str = "complete"
    stop_reason: str | None = None
    # Requested names that are not steps (the run endpoints refuse these with 422).
    unknown_steps: list[str] = field(default_factory=list)
    # What the run used (RunWatchdog.summary + write_s), when it was watched.
    resources: dict[str, Any] | None = None
    # Ran in large-dataset mode (core/large_run.py), and how the mode was chosen
    # (``ModeChoice.to_dict``: chunked, requested, reason, need / free bytes).
    chunked: bool = False
    mode: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RunSaveError(RuntimeError):
    """Every step ran but the result could not be written. Nothing was saved: the dataset
    reopens as it was before the run."""


def _save_failed(error: Exception) -> RunSaveError:
    return RunSaveError(
        "The run finished its steps, but the result could not be saved, so nothing was kept: the dataset "
        f"is as it was before the run. What the save reported: {str(error).strip() or type(error).__name__}"
        # anndata names the element in a note ("Error raised while writing key 'x' ... to /uns/y")
        + "".join(f" ({str(n).strip()})" for n in getattr(error, "__notes__", ())[:1]))


class StepSkipped(Exception):
    """A step with nothing to do on this dataset, e.g. too few signature genes.

    Not an error: the run goes on, nothing is recorded in provenance, and the
    reason is returned in ``PipelineResult.notes``."""


class StepNotApplicable(StepSkipped):
    """A step that does not apply to this kind of data (doublet detection on Visium
    spots): skipped as StepSkipped is, and also recorded in provenance as
    ``<step>_skipped`` with the reason, so History and the replay script show it."""


def record_skip(adata: ad.AnnData, step: str, err: StepSkipped) -> None:
    """The provenance entry of a step that does not apply (``StepNotApplicable``); a
    plain StepSkipped records nothing. Never raises."""
    if not isinstance(err, StepNotApplicable):
        return
    try:
        provenance.record_step(adata, step=f"{step}_skipped", tool="scview pipeline",
                               params={"step": step, "reason": str(err)})
    except Exception as e:  # provenance must never break the pipeline
        logger.warning("Could not record the skip of %s: %s", step, e)


# The large-dataset run's stand-ins for the steps below that read the matrix
# (core/large_run.py ``LargeBackend``): marker tests from the gene store, gene scores and
# CellTypist by row blocks, so those steps run unchanged on a copy of the dataset without
# X. None: in memory.
_LARGE: contextvars.ContextVar[Any] = contextvars.ContextVar("scview_large_backend",
                                                             default=None)


@contextlib.contextmanager
def large_backend(backend: Any):
    """Run steps in this thread with ``backend`` reading the matrices (see ``_LARGE``)."""
    token = _LARGE.set(backend)
    try:
        yield backend
    finally:
        _LARGE.reset(token)


def _wilcoxon(adata: ad.AnnData, groupby: str, key_added: str | None = None) -> None:
    """Wilcoxon markers with pts, as ``sc.tl.rank_genes_groups`` writes them (into
    ``uns[key_added or "rank_genes_groups"]``), by blocks of genes (``core/rank_genes.py``,
    bit for bit scanpy's), on log-normalised values (``core/marker_matrix.py``: never the
    raw counts an imported file keeps in .raw); in a large-dataset run from its gene store
    (X, log-normalised). Either way with the specificity frame already in
    (``sparse_markers``) unless scanpy ran."""
    from scview.core import marker_matrix
    from scview.core.sparse_markers import testable_groups

    groups, skipped = testable_groups(adata.obs[groupby])
    backend = _LARGE.get()
    if backend is not None:
        backend.rank_genes_groups(adata, groupby, key_added=key_added, groups=groups)
        adata.uns[key_added or "rank_genes_groups"]["params"]["matrix"] = marker_matrix.X_LOG
    else:
        marker_matrix.rank(adata, groupby, key_added=key_added, groups=groups)
    note_skipped(adata.uns[key_added or "rank_genes_groups"], skipped)


def note_skipped(rgg: Any, skipped: list[str]) -> None:
    """Name the groups a marker test left out (fewer than 2 cells) in its params."""
    if skipped:
        rgg.setdefault("params", {})["skipped_groups"] = [str(g) for g in skipped]


def _attach_specificity(adata: ad.AnnData, rgg: Any, col: str) -> None:
    if not marker_specificity.has_specificity(rgg):  # markers from a gene store have it
        marker_specificity.attach(adata, rgg, col)


def _score_genes(adata: ad.AnnData, genes, *, score_name: str, use_raw=None,
                 ctrl_size: int = 50, random_state: int = 0) -> None:
    """``sc.tl.score_genes`` (``core/score_genes.py``: no whole-matrix copy); in a
    large-dataset run the same scores by row blocks."""
    backend = _LARGE.get()
    if backend is not None:
        backend.score_genes(adata, genes, score_name=score_name, ctrl_size=ctrl_size,
                            random_state=random_state)
    else:
        score_genes_mod.score_genes(adata, genes, score_name=score_name, use_raw=use_raw,
                                    ctrl_size=ctrl_size, random_state=random_state)


# Ordered list of all steps
ALL_STEPS = [
    "reset_to_counts",
    "qc_metrics",
    "doublet_detection",
    "filtering",
    "ambient_correction",
    "normalization",
    "log_transform",
    "highly_variable_genes",
    "scaling",
    "pca",
    "uncorrected_embedding",
    "batch_correction",
    "neighbors",
    "clustering",
    "embeddings",
    "marker_genes",
    "enrichment",
    "cell_cycle",
    "dissociation_stress",
    "cell_type_annotation",
]


def _run_reset_to_counts(adata: ad.AnnData, params: PipelineParams) -> ad.AnnData:
    """Reset adata.X to raw counts, clearing all preprocessing artifacts.

    Returns a fresh AnnData ready for reprocessing from scratch; started from the original
    upload (``core/reset_original.py``), with what to record: the cells before and as uploaded.
    """
    from scview.core import reset_original

    mark = reset_original.take_mark(adata)
    adata = _reset_counts(adata)
    return (adata, mark) if mark is not None else adata


def _reset_counts(adata: ad.AnnData) -> ad.AnnData:
    """``_run_reset_to_counts`` without the record."""
    # Restore counts from layers or raw; counts an ambient RNA correction replaced come
    # back first (core/ambient.py), so a new run starts from the uncorrected counts.
    if ambient.restore_original(adata):
        logger.info("Restored the counts from before the ambient RNA correction")
    elif "counts" in adata.layers:
        adata.X = adata.layers["counts"].copy()
        logger.info("Restored counts from adata.layers['counts']")
    elif adata.raw is not None:
        logger.warning("No counts layer found; restoring from adata.raw (may be normalized)")
        adata = adata.raw.to_adata()
    else:
        logger.warning("No counts layer or raw found; proceeding with current X")
        return adata
    clear_processing(adata)
    logger.info("Reset to counts (%d cells, %d genes)", adata.n_obs, adata.n_vars)
    return adata


def clear_processing(adata: ad.AnnData) -> None:
    """What resetting to counts clears besides X: .raw, the variable-gene columns,
    embeddings, graphs, the results in uns and scView's obs columns (the large-dataset
    run clears the same on its matrix-free copy, core/large_run.py)."""
    adata.raw = None

    # Remove HVG annotation from var (both flavours' columns)
    for col in ["highly_variable", "means", "dispersions", "dispersions_norm",
                "variances", "residual_variances", "highly_variable_rank",
                "highly_variable_nbatches", "highly_variable_intersection"]:
        if col in adata.var.columns:
            del adata.var[col]

    # Clear embeddings, keeping the file's own UMAP and PCA (kept first if this is the first run)
    # and its other 2D / 3D layouts
    keep_original_umap(adata)
    keep_original_pca(adata)
    keys_to_clear = [k for k in list(adata.obsm) if k.startswith("X_") and k not in ORIGINAL_KEYS
                     and not is_file_layout(k, adata.obsm[k])]
    for k in keys_to_clear:
        del adata.obsm[k]

    # Clear neighbor graphs
    for k in list(adata.obsp.keys()):
        del adata.obsp[k]

    # Clear uns entries (fixed keys + multi-column marker/enrichment keys)
    for key in ["neighbors", "rank_genes_groups", "scview_active_clustering",
                "pca", "umap", "leiden", "louvain", BATCH_MIXING_KEY, scaling.PLAN_KEY]:
        if key in adata.uns:
            del adata.uns[key]
    multi_keys = [k for k in list(adata.uns.keys())
                  if k.startswith("rank_genes_groups__") or k.startswith("enrichment__")]
    for key in multi_keys:
        del adata.uns[key]

    # Remove scview-generated obs columns, except the cell types a per-type % mito
    # filter judges by (core/mito_refilter.py): an input to filtering, not a result.
    scview_cols = [c for c in adata.obs.columns if c.startswith("scview_") and c != "scview_mito_type"]
    if scview_cols:
        adata.obs.drop(columns=scview_cols, inplace=True, errors="ignore")
        from scview.core.cell_ontology import drop_columns

        drop_columns(adata, scview_cols)  # their labels may name other cells next time


# The QC metrics step on a dataset without counts: nothing is written (the columns would be
# sums of log or scaled values that read as counts).
QC_NEEDS_COUNTS = ("QC metrics need raw counts: X holds processed values and there is no counts "
                   "layer or counts in .raw. No QC columns were written.")


def qc_input_note(where: str) -> str:
    """The run's note when the QC metrics came from the counts beside X."""
    return f"X holds processed values: the QC metrics were counted on the counts in {where}."


def _qc_matrix(adata: ad.AnnData):
    """(matrix, gene names, where from) the QC metrics are counted on: X, or the counts
    beside a processed X (``_doublet_counts``; where: "layers['counts']" / ".raw", None for
    X). A public import often has the authors' log-normalised X with counts in .raw: summed
    as it was, its "total counts" had a median of 6,628 where the counts give 1,382."""
    if not _holds_processed_values(adata.X):
        return adata.X, adata.var_names, None
    counts = _doublet_counts(adata)
    if counts is None:
        raise StepSkipped(QC_NEEDS_COUNTS)
    return counts


def _run_qc_metrics(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any] | None:
    """Calculate QC metrics including mitochondrial gene percentage, always from counts:
    X, or ``layers['counts']`` / ``.raw`` when X holds processed values (recorded as
    ``input``; .raw's own genes count, and the per-gene columns are given to X's genes).
    Without counts anywhere the step is skipped and writes nothing."""
    M, names, where = _qc_matrix(adata)
    adata.var["mt"] = adata.var_names.str.startswith("MT-") | adata.var_names.str.startswith("mt-")
    if where is None:
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    else:
        names = pd.Index(names)
        counted = ad.AnnData(M, obs=pd.DataFrame(index=adata.obs_names),
                             var=pd.DataFrame({"mt": names.str.startswith("MT-") | names.str.startswith("mt-")},
                                              index=names))
        sc.pp.calculate_qc_metrics(counted, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
        for c in counted.obs.columns:
            adata.obs[c] = counted.obs[c].to_numpy()
        per_gene = counted.var.drop(columns="mt").reindex(adata.var_names)
        for c in per_gene.columns:
            adata.var[c] = per_gene[c].to_numpy()
    logger.info(
        "QC metrics (%s): median genes/cell=%d, median counts/cell=%d", where or "X",
        int(adata.obs["n_genes_by_counts"].median()),
        int(adata.obs["total_counts"].median()),
    )
    return {"input": where} if where is not None else None


def _holds_processed_values(M) -> bool:
    """Values that are not counts (negative or fractional); an empty matrix is not."""
    if sp.issparse(M):
        has = M.nnz > 0
    else:
        has = bool(np.any(np.asarray(M).ravel()[:_COUNTS_SAMPLE * 4]))
    return has and not looks_like_counts(M)


def _doublet_counts(adata: ad.AnnData):
    """(matrix, gene names, where from) of the counts beside a processed X, or None."""
    if "counts" in adata.layers and looks_like_counts(adata.layers["counts"]):
        return adata.layers["counts"], adata.var_names, "layers['counts']"
    if adata.raw is not None and looks_like_counts(adata.raw.X):
        return adata.raw.X, adata.raw.var_names, ".raw"
    return None


def _doublet_matrix(adata: ad.AnnData):
    """(counts, where from) for Scrublet: X, or the counts beside a processed X (where:
    "layers['counts']" / ".raw"; None for X)."""
    if not _holds_processed_values(adata.X):
        return adata.X, None
    # Run alone on a processed dataset, X is scaled: Scrublet then filled a 6 GB
    # backend and failed ("Bin edges must be unique: nan"). Score the counts.
    counts = _doublet_counts(adata)
    if counts is None:
        raise StepSkipped("Doublet detection needs raw counts: X holds processed values and "
                          "there is no counts layer or counts in .raw.")
    return counts[0], counts[2]


def _run_doublet_detection(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Detect doublets with Scrublet, the scDblFinder-style classifier or both
    (``doublet_method``: scrublet | scdblfinder-style | both; ``doublets.run_doublets``)
    in each capture channel; annotate ``.obs`` only (removal is opt-in). The classifier
    runs in the same channels with the same rates and writes its own columns
    (``doublet_score_classifier``, ``predicted_doublet_classifier``).

    Writes ``doublet_score`` (float; NaN for a cell not scored) and ``predicted_doublet``
    (bool) to ``.obs``. Ordered before normalization so Scrublet sees raw counts. The
    flags are informational here — actual removal happens in the filtering step when
    ``params.drop_doublets`` is set, so users can inspect the QC distribution first.

    Scrublet runs on each capture channel's cells alone, one after another
    (``doublets.run_scrublet``: the channels from ``doublet_channel_key``, else a channel
    column, the barcodes, the donors / batches, else all cells as one; channels read from
    the barcodes are written to ``capture_channel``). Each channel gets its own expected
    rate from its cells unless ``expected_doublet_rate`` is set, its own threshold, and
    exact neighbours up to ``doublets.EXACT_KNN_MAX_CELLS`` cells; a channel under
    ``doublets.MIN_CHANNEL_CELLS`` is not scored. The channels and each one's rate,
    threshold and calls are recorded in provenance. Scrublet scores a sparse matrix of
    the counts alone (``scrublet_lean.scrublet_counts``: the scores ``sc.pp.scrublet``
    gives, without copying the whole dataset); they come from ``layers['counts']`` or
    ``.raw`` when X holds processed values (recorded as ``input``).
    """
    if reason := spatial.doublet_skip(adata):
        raise StepNotApplicable(reason)
    if spatial.targeted_panel(adata):
        raise StepNotApplicable(targeted_panel.DOUBLET_SKIP)
    counts, where = _doublet_matrix(adata)
    # A channel column that is not there, or an unknown method, raises DoubletError: the
    # step's error.
    found = doublets.run_doublets(adata, counts, params.doublet_method,
                                  params.expected_doublet_rate, params.doublet_channel_key or None)
    if where is not None:
        found["input"] = where
    return found


def _run_ambient_correction(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Remove ambient ("soup") RNA from the counts (opt-in; ``core/ambient.py``): each
    sample's contamination fraction (``ambient_rho``, else its own SoupX-style
    estimate) times each cell's UMIs is taken off, shared out by the soup profile the
    attached raw matrix gave. X holds the corrected counts the rest of the run uses; the
    originals stay in ``layers['counts_uncorrected']`` (reset to counts restores them).
    An AmbientError (no raw matrix, no counts, no estimate) is the step's error. Clusters made
    for the estimate (none yet) leave out the immune receptor genes as the run's variable-gene
    step does (``hvg_exclude_receptor``)."""
    if spatial.targeted_panel(adata):
        raise StepNotApplicable(targeted_panel.AMBIENT_SKIP)
    rho = params.ambient_rho
    return ambient.run_correction(adata, None if rho is None or rho == "" else float(rho),
                                  exclude_receptor=params.hvg_exclude_receptor)


def _run_filtering(adata: ad.AnnData, params: PipelineParams) -> tuple[ad.AnnData, dict[str, Any]]:
    """Filter cells on QC thresholds, then genes seen in too few cells.

    Returns the new AnnData and what to record beside the params: in MAD mode
    each sample's thresholds and loss (``qc_thresholds``). Cells are judged on
    the per-cell QC values the QC plots show (``per_cell_qc``: obs QC columns,
    else computed from the counts) by ``qc_filter.judge``, as the Data Assessment
    preview is, so its loss is what this removes, and a re-run on processed data
    (X scaled, every gene "detected") still counts genes in the counts. % mito is
    used only when measurable; predicted doublets are dropped when
    ``drop_doublets`` is set (``qc_doublet_source``: cell hashing when it was run,
    else Scrublet, by default), hashing negatives when ``drop_hash_negatives`` is.
    V(D)J clone sizes are recomputed on the cells kept (``qc_filter.after_filter``).

    The cells removed are recorded in ``uns[qc_filter.RECORD_KEY]`` (their QC
    values and labels), so the Data Assessment audit can show who was removed
    after they are gone.

    With ``qc_mito_mode`` "per_type" each cell type's own % mito bound replaces
    the global rule for its cells (``qc_mito_types``: every type's rule and loss);
    with ``qc_mito_type_floor`` never stricter than the global rule.
    """
    n_before = adata.n_obs
    t, keep, record, found = filter_judgement(adata, params)
    if not keep.all():
        adata = subset_lean(adata, obs=keep)
    adata.uns[qc_filter.RECORD_KEY] = record
    # Whose doublets were dropped; V(D)J clone sizes recomputed on the cells kept.
    found.update(qc_filter.after_filter(adata, t, int((~keep).sum())))
    adata = _filter_genes_lean(adata, params.min_cells)
    logger.info("Filtering (%s): %d -> %d cells", t.mode, n_before, adata.n_obs)
    return adata, found


def filter_judgement(adata: ad.AnnData, params: PipelineParams):
    """The cells the filtering step keeps, from obs alone: (thresholds, keep mask, removal
    record, what to record beside the params). ``_run_filtering`` and the large-dataset
    run (core/large_run.py) then cut the matrices each its own way."""
    n_before = adata.n_obs
    t = qc_filter.Thresholds.from_params(params)
    samples = qc_filter.samples_of(adata, params.qc_sample_column or None)
    cells = per_cell_qc(adata)
    t, cells = qc_filter.grid_rules(adata, t, cells, params)
    t = qc_filter.resolve_floor(adata, t)
    removed, bounds, types = qc_filter.judge_types(adata, cells, t, samples)
    keep = qc_filter.keep_mask(removed, n_before)
    record = qc_filter.removal_record(adata, cells, removed, ~keep, t, samples.column, types=types)
    for name, mask in removed.items():
        logger.info("Filtering: %s removes %d cells on its own", name, int(mask.sum()))
    # Only the params this mode used, so the record says what was applied.
    used = (("min_genes", "max_genes", "min_counts") if t.mode == "fixed"
            else ("qc_mad_k", "qc_mad_k_mt", "qc_mad_upper", "qc_sample_column"))
    found: dict[str, Any] = {k: getattr(params, k) for k in used}
    if t.mode == "mad":  # recorded by every run since the floor existed (0: none); older runs had none
        found["qc_genes_floor"] = t.genes_floor or 0.0
        found["qc_pct_mt_floor"] = t.pct_mt_floor or 0.0  # likewise, since v0.78
    if t.max_counts > 0:  # absent: off (before v0.78 there was none)
        found["max_counts"] = t.max_counts
    for c in qc_filter.atac_on(t):
        found[f"qc_{c}"] = getattr(t, c)
    nuclei = qc_filter.nuclei_mito_warnings(adata, cells, removed, samples)
    if nuclei:
        found["qc_nuclei_note"] = nuclei[0]["message"]
    if t.counts_floor > 0:  # within each sample's bound in MAD mode, min_counts in fixed
        found["qc_counts_floor"] = t.counts_floor
        if t.mode == "fixed":
            found["min_counts"] = t.min_counts
    if spatial.has_spatial(adata) and spatial.technology(adata)["unit"] in ("spot", "bin"):  # what was applied
        found.update(max_pct_mt=t.max_pct_mt, qc_grid_mito=bool(params.qc_grid_mito))
        if t.mode == "fixed":
            found.update(min_genes=t.min_genes, max_genes=t.max_genes, min_counts=t.min_counts)
    if bounds is not None:
        found["qc_thresholds"] = bounds.to_dict(~keep)
    if t.mito_mode == "per_type":  # a global run records what it always did
        found.update(qc_mito_mode="per_type", qc_mad_k_mt=params.qc_mad_k_mt,
                     qc_mito_type_floor=bool(params.qc_mito_type_floor))  # absent in old records: off
        if types is not None:
            found.update(qc_mito_type_column=types.column, qc_mito_types=types.to_dict())
        else:
            found.update(qc_mito_type_column=params.qc_mito_type_column,
                         qc_mito_note="% mito can't be measured (no MT- genes): no per-type bounds.")
    return t, keep, record, found


def _plain_matrix(M) -> bool:
    return M is None or isinstance(M, np.ndarray) or sp.issparse(M)


def subset_lean(adata: ad.AnnData, obs=None, var=None) -> ad.AnnData:
    """``adata[obs, var].copy()`` (boolean masks, one axis at a time), taking one copy of
    each matrix instead of two, and none of a matrix whose genes all stay.

    anndata subsets X, every layer and .raw into a view and then copies that: two new
    arrays per matrix while ``adata`` still holds its own. On the hashing PBMC (a dense
    scaled X of every gene, 1.7 GiB) that filled a 6 GB backend. Here X, the layers and
    .raw are taken off ``adata`` first, anndata subsets the rest as it always does (obs
    with its unused categories and their colours in uns, var, uns, obsm, obsp, varm,
    varp), and each matrix is cut once, the old one let go as soon as its cut exists.

    ``adata`` gives its matrices up: it is the copy of the dataset the run replaces
    (core/processing.py evicts it and reloads the dataset from disk when the run ends,
    saved, stopped or cancelled). If anndata's part fails, ``adata`` gets them back
    untouched. A backed or view object, or a matrix that is not numpy or scipy, takes
    anndata's own way."""
    raw = adata.raw
    # (no list of the matrices kept: it would hold each old one until the end)
    plain = all(_plain_matrix(M) for M in (adata.X, *adata.layers.values(),
                                            raw.X if raw is not None else None))
    if adata.isbacked or adata.is_view or not plain:
        return adata[slice(None) if obs is None else obs,
                     slice(None) if var is None else var].copy()
    rows = None if obs is None else np.flatnonzero(obs)
    cols = None if var is None or np.all(var) else np.flatnonzero(var)
    X, layers = adata.X, dict(adata.layers)
    adata.X = None
    for k in layers:
        del adata.layers[k]
    adata.raw = None
    try:
        new = adata[slice(None) if rows is None else rows,
                    slice(None) if var is None else np.asarray(var, dtype=bool)].copy()
    except BaseException:
        adata.X = X
        for k, M in layers.items():
            adata.layers[k] = M
        if raw is not None:
            adata.raw = ad.AnnData(X=raw.X, var=raw.var, varm=dict(raw.varm))
        raise

    def cut(M, x: bool = False):
        if rows is not None:
            return np.ascontiguousarray(M[rows]) if x and isinstance(M, np.ndarray) else M[rows]
        if cols is None:
            return M  # every gene stays: the same matrix (anndata would re-lay it out)
        # As anndata's copy lays them out: a dense X row-major (np.take: in one copy;
        # M[:, cols] is column-major), a dense layer as numpy's indexing leaves it.
        if x and isinstance(M, np.ndarray):
            return np.take(M, cols, axis=1)
        return M[:, cols]

    if X is not None:
        new.X = cut(X, x=True)
        del X
    for k in list(layers):
        new.layers[k] = cut(layers.pop(k))
    if raw is not None:  # rows only: subsetting genes leaves .raw as it is
        new.raw = ad.AnnData(X=raw.X[rows] if rows is not None else raw.X, var=raw.var.copy(),
                             varm={k: v.copy() for k, v in raw.varm.items()})
    return new


def _filter_genes_lean(adata: ad.AnnData, min_cells: int) -> ad.AnnData:
    """``sc.pp.filter_genes(adata, min_cells=...)`` (``var["n_cells"]``, then the genes kept)
    through ``subset_lean``: scanpy subsets every matrix even when every gene stays."""
    gene_subset, number = sc.pp.filter_genes(adata, min_cells=min_cells, inplace=False)
    adata.var["n_cells"] = number
    return subset_lean(adata, var=np.asarray(gene_subset, dtype=bool))


# Non-zero values sampled when deciding whether a matrix holds raw counts.
_COUNTS_SAMPLE = 20_000
_COUNTS_ROWS = 2_000  # rows read from an on-disk matrix to judge it


def looks_like_counts(M) -> bool:
    """Non-negative integers with some signal: a raw-count matrix."""
    if M is None:
        return False
    if not sp.issparse(M) and not isinstance(M, np.ndarray) and hasattr(M, "shape"):
        # An on-disk (backed) matrix, e.g. a file over 2 GB: read the first rows only (a CSC's
        # first columns: its rows would read all of it). np.asarray of the whole thing failed
        # (sparse) or read every value (dense).
        try:
            from scview.core import sparse_sums

            M = (sparse_sums.first_columns(M, _COUNTS_SAMPLE) if sparse_sums.csc_on_disk(M)
                 else M[: min(M.shape[0], _COUNTS_ROWS)])
        except Exception:  # noqa: BLE001 - not sliceable: nothing to judge
            return False
    if sp.issparse(M):
        vals = np.asarray(M.data[:_COUNTS_SAMPLE])
    else:
        arr = np.asarray(M)
        vals = arr.ravel()[:_COUNTS_SAMPLE * 4]
        vals = vals[vals != 0][:_COUNTS_SAMPLE]
    if vals.size == 0:
        return False
    vals = vals.astype(np.float64, copy=False)
    return bool(np.all(vals >= 0) and np.all(np.mod(vals, 1) == 0))


def _keep_raw_counts(adata: ad.AnnData) -> None:
    """Copy counts held only in ``.raw`` into ``layers['counts']``.

    Uploads often carry counts in ``.raw`` alone. ``_run_scaling`` replaces
    ``.raw`` with the log-normalised matrix, which would leave no counts anywhere.
    """
    if "counts" in adata.layers or adata.raw is None:
        return
    if not looks_like_counts(adata.raw.X):
        return
    if len(adata.var_names.difference(adata.raw.var_names)):
        logger.warning("adata.raw lacks some genes in X; raw counts not copied to layers")
        return
    adata.layers["counts"] = adata.raw[:, adata.var_names].X.copy()
    logger.info("Kept raw counts from adata.raw in layers['counts']")


def _run_normalization(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any] | None:
    """Normalize to target sum per cell, store raw counts.

    Under both normalisation methods: with Pearson residuals, this shifted log
    still becomes .raw, which markers, DE and the scores read. With
    ``target_sum_median`` (a targeted panel) the target is the cells' median total
    counts, recorded as the step's target_sum."""
    normalization.check_method(params.normalization_method)  # fail before any work
    # Save raw counts before normalization
    if "counts" not in adata.layers:
        if adata.raw is None or looks_like_counts(adata.X):
            adata.layers["counts"] = adata.X.copy()
        else:
            _keep_raw_counts(adata)
    target = params.target_sum
    found = None
    if params.target_sum_median:
        target = targeted_panel.median_total(np.asarray(adata.X.sum(axis=1)).ravel(), sp.issparse(adata.X))
        found = {"target_sum": target, "target_sum_rule": "median total counts (targeted panel)"}
    sc.pp.normalize_total(adata, target_sum=target)
    scaling.drop_plan(adata)  # X changed: a scaling plan's statistics no longer hold
    logger.info("Normalized to target sum %.0f", target)
    return found


def _run_log_transform(adata: ad.AnnData, params: PipelineParams) -> None:
    """Log-transform expression values (log1p)."""
    sc.pp.log1p(adata)
    scaling.drop_plan(adata)
    logger.info("Applied log1p transformation")


# What the variable-genes step records when it keeps every gene (a small targeted panel).
ALL_GENES_RECORD = {"hvg_flavor": "all_genes", "hvg_rule": "every gene of a targeted panel"}

# Flavours offered in the UI. `seurat_v3` ranks the raw counts (loess via scikit-misc).
HVG_FLAVORS: tuple[str, ...] = ("seurat", "cell_ranger", "seurat_v3")


def _var_from_hvg_frame(adata: ad.AnnData, df: pd.DataFrame) -> None:
    """Replace the variable-gene columns in ``var`` with one flavour's results."""
    for col in ("dispersions", "dispersions_norm", "variances", "variances_norm",
                "highly_variable_rank", "residual_variances"):  # another flavour's, now stale
        if col in adata.var.columns and col not in df.columns:
            del adata.var[col]
    for col in df.columns:
        adata.var[col] = df[col].to_numpy()
    adata.var["highly_variable"] = adata.var["highly_variable"].astype(bool)


def _wide_ints(counts):
    """Dense counts of a small integer type as int64. scanpy squares a dense matrix in
    its own dtype for the gene variances, so an int32 count over 46,340 overflowed
    into a negative variance and wrong Seurat v3 variable genes."""
    if isinstance(counts, np.ndarray) and counts.dtype.kind in "iu" and counts.dtype.itemsize < 8:
        return counts.astype(np.int64)
    return counts


def _seurat_v3_hvg(adata: ad.AnnData, params: PipelineParams, batch_key: str | None) -> dict[str, Any]:
    """Variable genes ranked by the standardised variance of the counts (Seurat v3)."""
    _keep_raw_counts(adata)
    try:
        counts, source = normalization.find_counts(adata)
    except ValueError:
        raise ValueError(
            "The Seurat v3 flavour ranks raw counts (layers['counts'], .raw or X), and this "
            "dataset has none: choose the Seurat or Cell Ranger flavour."
        ) from None
    tmp = ad.AnnData(X=_wide_ints(counts), obs=adata.obs[[batch_key]] if batch_key else None)
    tmp.var_names = adata.var_names
    df = sc.pp.highly_variable_genes(
        tmp, flavor="seurat_v3", n_top_genes=min(params.n_top_genes, adata.n_vars),
        batch_key=batch_key, inplace=False,
    )
    _var_from_hvg_frame(adata, df)
    logger.info("Selected %d highly variable genes (Seurat v3; counts from %s, batch_key=%s)",
                int(adata.var["highly_variable"].sum()), source, batch_key)
    return {"counts_source": source}


def _pearson_hvg(adata: ad.AnnData, params: PipelineParams, batch_key: str | None) -> dict[str, Any]:
    """Variable genes ranked by the variance of their Pearson residuals, from the counts."""
    _keep_raw_counts(adata)  # counts held only in .raw: kept, as scaling would keep them
    counts, source = normalization.find_counts(adata)
    tmp = ad.AnnData(X=counts, obs=adata.obs[[batch_key]] if batch_key else None)
    tmp.var_names = adata.var_names
    df = sc.experimental.pp.highly_variable_genes(
        tmp, flavor="pearson_residuals", n_top_genes=min(params.n_top_genes, adata.n_vars),
        batch_key=batch_key, theta=normalization.THETA, inplace=False,
    )
    _var_from_hvg_frame(adata, df)
    logger.info("Selected %d highly variable genes (Pearson residuals; counts from %s, "
                "batch_key=%s)", int(adata.var["highly_variable"].sum()), source, batch_key)
    return {"hvg_flavor": "pearson_residuals", "theta": normalization.THETA,
            "counts_source": source}


def _run_hvg(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any] | None:
    """Identify highly variable genes: on the log values, or with Pearson residuals
    chosen, by residual variance (``hvg_flavor`` is then not used)."""
    method = normalization.check_method(params.normalization_method)
    if method == "log" and params.hvg_flavor not in HVG_FLAVORS:
        raise ValueError(
            f"Unsupported HVG flavor '{params.hvg_flavor}'; choose from {', '.join(HVG_FLAVORS)}."
        )
    if params.hvg_all_genes:
        adata.var["highly_variable"] = True
        logger.info("All %d genes kept (no variable-gene selection)", adata.n_vars)
        return dict(ALL_GENES_RECORD, n_top_genes=int(adata.n_vars))
    # A batch key ranks genes by how many batches call them variable, so a gene
    # that only differs *between* batches isn't picked as biology.
    batch_key = params.hvg_batch_key or None
    if batch_key and batch_key not in adata.obs.columns:
        raise ValueError(f"HVG batch key '{batch_key}' not found in obs columns.")
    if method == "pearson_residuals":
        return _receptor_rule(adata, params, _pearson_hvg(adata, params, batch_key))
    if params.hvg_flavor == "seurat_v3":
        return _receptor_rule(adata, params, _seurat_v3_hvg(adata, params, batch_key))
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=params.n_top_genes,
        flavor=params.hvg_flavor,
        batch_key=batch_key,
    )
    n_hvg = int(adata.var["highly_variable"].sum())
    logger.info("Selected %d highly variable genes (flavor=%s, batch_key=%s)",
                n_hvg, params.hvg_flavor, batch_key)
    return _receptor_rule(adata, params, None)


def _receptor_rule(adata: ad.AnnData, params: PipelineParams, found: dict[str, Any] | None,
                   ) -> dict[str, Any]:
    """The flavour's variable genes less the immune receptor genes ``hvg_exclude_receptor``
    names (core/receptor_genes.py), with what the step records about it."""
    record = receptor_genes.apply(adata, params.hvg_exclude_receptor)
    if record.get("n_receptor_genes_left_out"):
        logger.info("Left %d immune receptor genes out of the variable genes (%s): %d kept",
                    record["n_receptor_genes_left_out"], record["hvg_exclude_receptor"],
                    record["n_variable_genes"])
    return {**(found or {}), **record}


def _run_scaling(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Plan the matrix PCA reads (core/scaling.py): z-scores of the log values of the
    variable genes (every gene without them), or, with Pearson residuals chosen, the
    residuals of the counts. Nothing dense is made here: X keeps the log-normalised
    matrix of every gene, .raw is set to it (markers, DE and the scores read it), and
    the PCA step builds the scaled matrix for its own length. The old step made X dense
    float32 for every gene and z-scored it: 38 of a 46 GB run peak at 250k cells."""
    method = normalization.check_method(params.normalization_method)
    keys = scaling.check_regress_out(params.regress_out)
    if keys and method == "pearson_residuals":
        raise ValueError(_REGRESS_PEARSON)
    # Counts held only in .raw: kept in layers['counts'] before .raw is replaced.
    _keep_raw_counts(adata)
    if method == "pearson_residuals":
        counts, source = normalization.find_counts(adata)
        if looks_like_counts(adata.X):
            raise ValueError(
                "Pearson residuals replace only the matrix PCA reads: run normalization "
                "and log transform too, so markers, DE and plots keep log-normalised values."
            )
        _raw_from_x(adata)
        clip = normalization.default_clip(adata.n_obs)
        found = scaling.plan_residuals(adata, normalization.THETA, clip, source)
        return {"theta": normalization.THETA, "clip": round(clip, 3), "counts_source": source,
                **found}
    _raw_from_x(adata)
    scored = regress_covariates(adata, params, keys)
    found = scaling.plan_zscores(adata, max_value=scaling.MAX_VALUE, regress_out=keys)
    return {**found, **scored}


_REGRESS_PEARSON = (
    "Regress-out works on the log-normalised values, before their z-scores. Pearson residuals "
    "already take sequencing depth into account: choose the shifted log (Normalization step) "
    "to regress covariates out, or leave regress-out empty."
)


def regress_covariates(adata: ad.AnnData, params: PipelineParams, keys: list[str]) -> dict[str, Any]:
    """Make the cell-cycle covariates ``keys`` asks for, as the scanpy tutorial does
    before ``regress_out``: S and G2M scores on the log values now (the cell-cycle step
    gives the same later), and ``cc_difference`` = S - G2M. Returns what to record."""
    if not set(keys) & set(scaling.CELL_CYCLE_COVARIATES):
        return {}
    try:
        found = _run_cell_cycle(adata, params)
    except StepNotApplicable as e:  # the user asked for it: the scaling step fails, not skips
        raise ValueError(f"Regressing out the cell cycle needs its scores. {e}.") from e
    if scaling.CC_DIFFERENCE in keys:
        adata.obs[scaling.CC_DIFFERENCE] = (adata.obs["S_score"].to_numpy(dtype=np.float64)
                                            - adata.obs["G2M_score"].to_numpy(dtype=np.float64))
    return {"cell_cycle_scored": True, "n_s_genes": found["n_s_genes"],
            "n_g2m_genes": found["n_g2m_genes"]}


def _raw_from_x(adata: ad.AnnData) -> None:
    """``.raw = adata``: the log-normalised matrix, X itself. Over an X an older scView
    scaled (z-scores or residuals), .raw keeps the log values it has."""
    if adata.raw is not None and scaling.holds_scaled(adata.X):
        logger.info("X holds scaled values (an older run): .raw kept as it is")
        return
    adata.raw = adata


def _run_pca(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any] | None:
    """PCA on the matrix the scaling step planned (``scaling.run_pca``: the variable
    genes, scaled for this step only), else on X as it is: the log values when scaling
    was skipped, or the z-scores an older scView wrote into X. Stored as sc.tl.pca
    stores it either way."""
    from scview.core.chunked import pca_size_problem

    keep_original_pca(adata)
    mask = scaling.gene_mask(adata)
    problem = pca_size_problem(params.n_comps, adata.n_obs,
                               adata.n_vars if mask is None else int(mask.sum()))
    if problem:
        raise ValueError(problem)
    n_comps = min(params.n_comps, adata.n_obs - 1, adata.n_vars - 1)
    found = None
    if scaling.read_plan(adata) is not None:
        found = scaling.run_pca(adata, n_comps)
    else:
        sc.tl.pca(adata, n_comps=n_comps, svd_solver="arpack")
    # A corrected embedding (or BBKNN graph) of the previous PCA would otherwise still
    # be picked up by the neighbour step; the batch-correction step rebuilds it if it runs.
    batch_methods.clear(adata)
    adata.uns.pop(BATCH_MIXING_KEY, None)  # scored the previous PCA
    logger.info("PCA: %d components", n_comps)
    return found


def _run_uncorrected_embedding(adata: ad.AnnData, params: PipelineParams) -> None:
    """UMAP of the *uncorrected* PCA, stored as ``X_umap_uncorrected``.

    Run before batch correction so the corrected and uncorrected layouts can be
    compared side by side — the most direct check of whether integration mixed
    the batches (or over-corrected real differences). Uses its own neighbor
    graph so the main ``neighbors`` graph is left for the corrected space.
    """
    if "X_pca" not in adata.obsm:
        raise ValueError("PCA must be computed before the uncorrected embedding.")
    key = "uncorrected"
    sc.pp.neighbors(adata, n_neighbors=params.n_neighbors, use_rep="X_pca", key_added=key)
    umap_gil.umap(adata, min_dist=params.umap_min_dist, neighbors_key=key,
                  key_added="X_umap_uncorrected")
    # Only the layout is kept; the graph would roughly double the file size.
    for k in (f"{key}_connectivities", f"{key}_distances"):
        adata.obsp.pop(k, None)
    adata.uns.pop(key, None)
    adata.uns.pop("X_umap_uncorrected", None)
    logger.info("Uncorrected UMAP -> X_umap_uncorrected %s", adata.obsm["X_umap_uncorrected"].shape)


def _run_batch_correction(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Correct the PCA for batch with ``params.batch_method`` (core/batch_methods.py):
    Harmony -> obsm X_pca_harmony, Scanorama -> obsm X_scanorama, BBKNN -> the
    neighbour graph itself (the neighbours step then keeps it). Returns what to record."""
    found = batch_methods.apply(adata, params.batch_method, params.batch_key,
                                n_neighbors=params.n_neighbors)
    adata.uns.pop(BATCH_MIXING_KEY, None)  # scored the previous correction
    logger.info("Batch correction (%s) using key '%s': %s", params.batch_method,
                params.batch_key, found)
    return found


def _run_neighbors(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Compute the nearest-neighbour graph on the corrected PCs when there are some
    (Harmony, Scanorama), else on X_pca. A BBKNN graph made by batch correction (since
    the last PCA) is the graph: kept, and recorded as kept. ``neighbors_use_rep`` names
    the representation instead (then a BBKNN graph is replaced)."""
    chosen = (params.neighbors_use_rep or "").strip()
    if chosen and chosen not in adata.obsm:
        have = ", ".join(k for k in adata.obsm if k.startswith(("X_pca", "X_scanorama"))) or "none"
        raise ValueError(f"neighbors_use_rep '{chosen}' is not in this dataset; its PCs: {have}.")
    if not chosen and batch_methods.is_bbknn_graph(adata):
        p = adata.uns["neighbors"]["params"]
        logger.info("Neighbor graph: BBKNN graph from batch correction kept")
        return {"graph": "bbknn", "kept": True, "n_neighbors_total": int(p.get("n_neighbors", 0))}
    use_rep = chosen or batch_methods.neighbour_rep(adata)
    sc.pp.neighbors(adata, n_neighbors=params.n_neighbors, use_rep=use_rep)
    logger.info("Neighbor graph: k=%d, use_rep=%s", params.n_neighbors, use_rep)
    return {"use_rep": use_rep}


def _louvain_igraph(adata: ad.AnnData, resolution: float, key_added: str, seed: int = 0) -> None:
    """Louvain clustering on the neighbour graph with python-igraph.

    ``sc.tl.louvain`` needs the unmaintained ``louvain`` package, and its igraph
    flavor ignores ``resolution``; igraph's own multilevel method honours it.
    Clusters are numbered by size, largest first, as Leiden's are.
    """
    import random

    import igraph as ig
    import pandas as pd

    adj = sp.triu(adata.obsp["connectivities"], k=1).tocoo()
    g = ig.Graph(n=adata.n_obs, edges=np.column_stack([adj.row, adj.col]).tolist(), directed=False)
    g.es["weight"] = adj.data.tolist()
    ig.set_random_number_generator(random.Random(seed))
    try:
        membership = np.asarray(g.community_multilevel(weights="weight", resolution=resolution).membership)
    finally:
        ig.set_random_number_generator(random)
    order = np.argsort(-np.bincount(membership), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    labels = rank[membership].astype(str)
    adata.obs[key_added] = pd.Categorical(labels, categories=[str(i) for i in range(order.size)])


def _run_clustering(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any] | None:
    """Run clustering (Leiden or Louvain).

    Stores results in a custom column ``scview_{method}_r{resolution}`` so that
    the original dataset's clustering column (if any) is preserved.  The active
    column name is recorded in ``adata.uns["scview_active_clustering"]`` for
    downstream steps (marker genes, violin groupby, etc.).

    Leiden runs until a pass improves nothing, or with ``leiden_iterations`` 2 stops
    after two passes (fast Leiden, recorded with the step and in the column's
    ``uns[column]["params"]``, as ``sc.tl.leiden(..., n_iterations=2)`` stores it).
    """
    method = params.clustering_method
    # Written straight to the scview_* column: scanpy's default key ("leiden" /
    # "louvain") would overwrite a clustering the dataset came with.
    scview_col = f"scview_{method}_r{params.clustering_resolution}"
    found = None
    if method == "leiden":
        n_iterations = leiden.check_iterations(params.leiden_iterations)
        # In a child process
        leiden.leiden(adata, params.clustering_resolution, scview_col, n_iterations=n_iterations)
        found = {"leiden_iterations": n_iterations}
    else:
        _louvain_igraph(adata, params.clustering_resolution, scview_col)
    adata.uns["scview_active_clustering"] = scview_col

    n_clusters = adata.obs[scview_col].nunique()
    logger.info(
        "Clustering (%s%s): %d clusters at resolution %.2f → column '%s'",
        method, ", fast" if found and found["leiden_iterations"] != leiden.N_ITERATIONS else "",
        n_clusters, params.clustering_resolution, scview_col,
    )
    return found


ORIGINAL_UMAP_KEY = "X_umap_original"


def file_umap_key(keys) -> str | None:
    """The file's own 2D UMAP key: ``X_umap``, else one spelled in other case
    (Jäkel 2019 on CELLxGENE has ``X_UMAP``); None when there is none."""
    keys = list(keys)
    if "X_umap" in keys:
        return "X_umap"
    return next((k for k in keys if k.lower() == "x_umap"), None)


def keep_original_umap(adata: ad.AnnData) -> bool:
    """Copy the file's own ``X_umap`` (any case) to ``X_umap_original`` before scView's UMAP
    overwrites it, so the author's layout stays beside the new one. Only when no
    earlier scView run made that ``X_umap`` (no ``embeddings`` step in provenance)
    and nothing is kept yet. Returns True when it copied."""
    key = file_umap_key(adata.obsm.keys())
    if key is None or ORIGINAL_UMAP_KEY in adata.obsm:
        return False
    history = provenance.read_provenance(adata).get("history") or []
    if any(h.get("step") == "embeddings" for h in history):
        return False
    xy = np.asarray(adata.obsm[key])
    if xy.ndim != 2 or xy.shape[1] < 2:
        return False
    adata.obsm[ORIGINAL_UMAP_KEY] = np.array(xy[:, :2], dtype=np.float32)
    logger.info("Kept the file's own UMAP (%s) as %s", key, ORIGINAL_UMAP_KEY)
    return True


ORIGINAL_PCA_KEY = "X_pca_original"
# A subset's parent UMAP (core/subset.py): kept by runs as the file's own UMAP is.
PARENT_UMAP_KEY = "X_umap_parent"
ORIGINAL_KEYS = (ORIGINAL_UMAP_KEY, ORIGINAL_PCA_KEY, PARENT_UMAP_KEY)


# The obsm names scView writes itself (any case, as a file may spell X_UMAP): a run clears them.
# "umap_s0_k15" is a kept layout of the stability check, "umap_ref_*" a reference mapping's.
# A new X_* result of scView with 2 or 3 columns must be named here
# (tests/test_original_layouts.py). The replay script uses the same pattern.
SCVIEW_OBSM = (r"(?i)X_(pca|pca_harmony|scanorama|umap|umap_3d|umap_uncorrected|umap_wnn|umap_protein|umap_atac"
               r"|umap_wnn_atac|umap_s\d+_k\d+|umap_ref_.*|lsi|cnv|nmf_usage|nmf_usage_raw|diffmap|spatial)")


def is_file_layout(key: str, value: Any) -> bool:
    """Whether obsm ``key`` is a layout the file came with (a t-SNE, a UMAP of the authors'
    integration): 2 or 3 columns under a name scView never writes. Runs keep it as it is.
    Wider ones (an scVI latent space) are inputs of a graph, not plots: cleared as before."""
    shape = np.shape(value)
    return (key.startswith("X_") and len(shape) == 2 and shape[1] in (2, 3)
            and not re.fullmatch(SCVIEW_OBSM, key))


def keep_original_pca(adata: ad.AnnData) -> bool:
    """Copy the file's own ``X_pca`` to ``X_pca_original`` before scView's PCA replaces it
    (Pijuan-Sala's 50 author PCs were lost), as ``keep_original_umap`` keeps the UMAP. Only
    when no earlier scView run made that ``X_pca`` (no ``pca`` step in provenance) and
    nothing is kept yet. Returns True when it copied."""
    if "X_pca" not in adata.obsm or ORIGINAL_PCA_KEY in adata.obsm:
        return False
    history = provenance.read_provenance(adata).get("history") or []
    if any(h.get("step") == "pca" for h in history):
        return False
    pcs = np.asarray(adata.obsm["X_pca"])
    if pcs.ndim != 2 or pcs.shape[1] < 2:
        return False
    adata.obsm[ORIGINAL_PCA_KEY] = np.array(pcs, dtype=np.float32)
    logger.info("Kept the file's own PCA (%d components) as %s", pcs.shape[1], ORIGINAL_PCA_KEY)
    return True


def _run_embeddings(adata: ad.AnnData, params: PipelineParams) -> dict:
    """Compute the 2D UMAP and, unless ``umap_3d`` leaves it out, the 3D one. Returns
    the 3D setting the step used (on / off), for the History and the replay. The
    file's own 2D UMAP, if any, is kept first (``keep_original_umap``)."""
    keep_original_umap(adata)
    # sc.tl.umap hands umap-learn the neighbour graph without copying it, and
    # umap-learn zeroes the graph's weakest edges in place. The saved graph was
    # then not the one the clustering ran on: re-clustering it (the resolution
    # sweep, "Keep this one") gave 11 clusters on Kang where the pipeline's had 10.
    key = (adata.uns.get("neighbors") or {}).get("connectivities_key", "connectivities")
    graph = adata.obsp[key].copy() if key in adata.obsp else None

    # Large-dataset mode resolves auto to off before the step runs (large_run.run_streamed)
    three_d = resolve_umap_3d(params.umap_3d, large=False)
    if three_d == "on":
        # 3D UMAP first (stored temporarily in X_umap, then moved)
        umap_gil.umap(adata, min_dist=params.umap_min_dist, n_components=3)
        adata.obsm["X_umap_3d"] = adata.obsm["X_umap"].copy()
    else:
        adata.obsm.pop("X_umap_3d", None)  # an older run's, from another graph

    # 2D UMAP (overwrites X_umap)
    umap_gil.umap(adata, min_dist=params.umap_min_dist, n_components=2)
    if graph is not None:
        adata.obsp[key] = graph
    logger.info("UMAP computed: 2D%s (min_dist=%.2f)", " and 3D" if three_d == "on" else "",
                params.umap_min_dist)
    return {"umap_3d": three_d}


def _run_marker_genes(adata: ad.AnnData, params: PipelineParams, cb: SubstepCallback = _NOOP_CB) -> None:
    """Find marker genes, optionally for multiple obs columns."""
    columns = list(params.marker_columns) if params.marker_columns else []

    # Auto-include active clustering column created by a preceding clustering step
    active_clust = adata.uns.get("scview_active_clustering")
    if active_clust and active_clust in adata.obs.columns and active_clust not in columns:
        columns.insert(0, active_clust)
        logger.info("Auto-including active clustering column for markers: %s", active_clust)

    if not columns:
        # Backward-compatible: single column fallback
        groupby = adata.uns.get("scview_active_clustering")
        if groupby and groupby in adata.obs.columns:
            columns = [groupby]
        else:
            for candidate in ("leiden", "louvain", "cluster", "clusters",
                              "seurat_clusters", "cell_type"):
                if candidate in adata.obs.columns:
                    columns = [candidate]
                    break
        if not columns:
            raise ValueError("No clustering column found. Run clustering first.")

    active_clustering = adata.uns.get("scview_active_clustering", "")
    computed = 0

    for i, col in enumerate(columns):
        if col not in adata.obs.columns:
            logger.warning("Column '%s' not in obs, skipping markers", col)
            continue
        n_unique = adata.obs[col].nunique()
        if n_unique < 2:
            logger.warning("Column '%s' has < 2 unique values, skipping markers", col)
            continue
        if n_unique > 100:
            logger.warning("Column '%s' has %d unique values (> 100), skipping markers", col, n_unique)
            continue

        logger.info("Computing markers for column '%s' (%d/%d)", col, i + 1, len(columns))
        cb(f"Markers for '{col}'", i, len(columns))
        # rank_genes_groups needs a categorical groupby — coerce bool/numeric/object
        # columns (e.g. predicted_doublet) so they don't raise a .cat accessor error.
        if adata.obs[col].dtype.name != "category":
            adata.obs[col] = adata.obs[col].astype(str).astype("category")
        _wilcoxon(adata, col)
        # Store under namespaced key
        adata.uns[markers_key(col)] = adata.uns["rank_genes_groups"].copy()
        _attach_specificity(adata, adata.uns[markers_key(col)], col)
        drop_enrichment_cache(adata, col)
        computed += 1

    # Leave rank_genes_groups pointing to the active clustering for backward compat
    if active_clustering and markers_key(active_clustering) in adata.uns:
        adata.uns["rank_genes_groups"] = adata.uns[markers_key(active_clustering)]
    elif computed > 0:
        # Point to the first computed column
        first_key = next(k for k in adata.uns if k.startswith("rank_genes_groups__"))
        adata.uns["rank_genes_groups"] = adata.uns[first_key]

    logger.info("Marker genes computed for %d column(s)", computed)


def _run_enrichment(adata: ad.AnnData, params: PipelineParams,
                    cb: SubstepCallback = _NOOP_CB) -> dict[str, Any] | None:
    """Run pathway enrichment for marker genes across specified obs columns.

    Uses local MSigDB JSON files via MSigDBLoader when enrichment_collections
    is specified; falls back to Enrichr string library names via
    enrichment_gene_sets for backward compatibility.
    """
    columns = list(params.enrichment_columns) if params.enrichment_columns else []

    # Auto-include active clustering column if set by a preceding clustering step
    active_clust = adata.uns.get("scview_active_clustering")
    if active_clust and active_clust in adata.obs.columns and active_clust not in columns:
        columns.insert(0, active_clust)
        logger.info("Auto-including active clustering column for enrichment: %s", active_clust)

    if not columns:
        logger.info("No enrichment columns specified, skipping")
        return

    try:
        import gseapy as gp
    except ImportError:
        logger.warning("gseapy not installed; skipping enrichment pipeline step")
        return

    # Determine gene_sets source: local MSigDB dicts or Enrichr names
    gene_sets_arg: Any  # dict[str, list[str]] or list[str]
    # Track the gene-set selection actually used, so the cache sidecar records it and a
    # later request with a different selection recomputes instead of reusing this payload.
    used_collections: list[str]
    # MSigDB + custom collections merged, when local gene sets are used.
    resolved: ResolvedGeneSets | None = None
    species = detect_species(adata).species
    collections = list(params.enrichment_collections or [])
    if params.enrichment_collections:
        import os
        from pathlib import Path

        from scview.config import get_settings
        from scview.core import msigdb_fetch
        from scview.core.custom_genesets import get_custom_store
        from scview.core.msigdb_loader import DEFAULT_COLLECTIONS, defaults_for, get_msigdb_loader

        msigdb_dir = os.environ.get("MSIGDB_DIR", "/msigdb")
        loader = get_msigdb_loader(msigdb_dir)
        # The untouched default selection on a mouse dataset means the mouse defaults.
        if species == "mouse" and sorted(collections) == sorted(DEFAULT_COLLECTIONS):
            collections = defaults_for("mouse")
        try:
            msigdb_fetch.require(collections, Path(msigdb_dir) if loader else None,
                                 get_settings().MSIGDB_AUTO_DOWNLOAD)
        except msigdb_fetch.MSigDBUnavailable as e:
            if collections == defaults_for("mouse"):
                logger.warning("%s Using the human collections instead.", e)
                collections = list(DEFAULT_COLLECTIONS)
            else:
                logger.warning("%s", e)
        resolved = resolve_gene_sets(
            collections, loader, get_custom_store(get_settings().DATA_DIR), species=species
        )
        if resolved.missing_custom:
            logger.warning("Custom gene-set collections not found (deleted?): %s",
                           resolved.missing_custom)
        if loader or resolved.custom_names:
            gene_sets_arg = resolved.gene_sets
            if not gene_sets_arg:
                logger.warning("No gene sets loaded from collections: %s", collections)
                return None
            logger.info("Using %d local gene sets from %d collections", len(gene_sets_arg), len(collections))
            used_collections = collections
        else:
            logger.warning("MSigDB loader not available; falling back to Enrichr libraries")
            resolved = None
            gene_sets_arg = params.enrichment_gene_sets or ["GO_Biological_Process_2025"]
            used_collections = list(gene_sets_arg)
    elif params.enrichment_gene_sets:
        gene_sets_arg = params.enrichment_gene_sets
        used_collections = list(gene_sets_arg)
    else:
        logger.warning("No enrichment collections or gene sets specified, skipping")
        return

    # Build a flat list of (col, uns_key, groups) for progress tracking
    work_items: list[tuple[str, str, str]] = []  # (col, uns_key, group)
    for col in columns:
        uns_key = markers_key(col)
        if uns_key not in adata.uns:
            if "rank_genes_groups" in adata.uns:
                rgg = adata.uns["rank_genes_groups"]
                if rgg.get("params", {}).get("groupby") == col:
                    uns_key = "rank_genes_groups"
                else:
                    logger.warning("No markers for column '%s', skipping enrichment", col)
                    continue
            else:
                logger.warning("No markers for column '%s', skipping enrichment", col)
                continue

        rgg = adata.uns[uns_key]
        groups = list(rgg["names"].dtype.names) if hasattr(rgg["names"].dtype, "names") else []
        for group in groups:
            work_items.append((col, uns_key, group))

    total_items = len(work_items)
    total_groups = 0
    queries: dict[str, dict[str, list[str]]] = {}
    from scview.core.marker_selection import group_markers

    for wi, (col, uns_key, group) in enumerate(work_items):
        cb(f"Enrichment: {col} / {group}", wi, total_items)

        rgg = adata.uns[uns_key]
        # The full ranked list is the set of genes the DE test could see, and is
        # the correct ORA universe. Without it gseapy tests against every gene in
        # the selected collections and p-values come out anti-conservative.
        background = [str(g) for g in rgg["names"][group]]
        # The query is marker_selection's choice (in >= 20% of the group, adjusted
        # p < 0.05, by fold change), computed once per column for all its groups.
        if col not in queries:
            queries[col] = group_markers(
                adata, col, n=params.enrichment_n_genes, key=uns_key,
                exclude_ribo_mito=params.enrichment_exclude_ribo_mito,
            )
        top_genes = queries[col].get(str(group), [])

        try:
            enr = gp.enrich(
                gene_list=top_genes,
                gene_sets=(
                    match_query_case(resolved, top_genes, background)
                    if resolved is not None else gene_sets_arg
                ),
                background=background,
                outdir=None,
                no_plot=True,
                cutoff=0.5,
            )
            store_key = enrichment_key(col, group)
            # With no overlap at all gseapy leaves results as an empty list.
            if not getattr(enr.results, "empty", True):
                from scview.api.v1.enrichment import _normalize_gseapy_record
                normalized = [
                    _normalize_gseapy_record(r) for r in enr.results.to_dict(orient="records")
                ]
                if resolved is not None:
                    tag_records(normalized, resolved)
                adata.uns[store_key] = json.dumps(normalized)
            else:
                adata.uns[store_key] = "[]"
            write_meta(
                adata,
                col,
                group,
                background_n=len(background),
                n_genes=params.enrichment_n_genes,
                collections=used_collections,
                exclude_ribo_mito=params.enrichment_exclude_ribo_mito,
            )
            total_groups += 1
        except Exception as e:
            logger.warning("Enrichment failed for %s/%s: %s", col, group, e)

    logger.info("Enrichment completed: %d total group results", total_groups)
    if resolved is None:
        return None
    from scview.core import msigdb_species

    # Recorded with the step: the collections used and their species, for replay and the co-pilot.
    return {"enrichment_collections": used_collections,
            "enrichment_gene_set_species": msigdb_species.describe(used_collections, species)}


# Tirosh et al. 2016 (Science 352:189) S and G2/M genes, as in scanpy's tutorial
# list and Seurat's cc.genes. Written as human symbols and matched ignoring case:
# each gene's mouse ortholog is the title-cased symbol (MCM5 -> Mcm5).
CELL_CYCLE_S_GENES = (
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG",
    "GINS2", "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "MLF1IP",
    "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76",
    "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51",
    "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM",
    "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8",
)
CELL_CYCLE_G2M_GENES = (
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A",
    "NDC80", "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF",
    "TACC3", "FAM64A", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB",
    "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP",
    "CDCA3", "HN1", "CDC20", "TTK", "CDC25C", "KIF2C", "RANGAP1",
    "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR",
    "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF",
    "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA",
)
# Three genes were renamed in both species after 2016 (Seurat's
# cc.genes.updated.2019; mouse Cenpu, Pimreg, Jpt1). References differ, and one can
# mix them: Kang 2018 has CENPU but HN1. That list's MCM2->MCM7, RPA2->POLR1B and
# BRIP1->MRPL36 are alias mix-ups, not renames, and are not followed.
CELL_CYCLE_ALIASES = {"MLF1IP": ("CENPU",), "FAM64A": ("PIMREG",), "HN1": ("JPT1",)}


def _lognorm_scoring_names(adata: ad.AnnData, what: str) -> tuple[bool, list[str]]:
    """``use_raw`` for scanpy's gene scoring and that matrix's gene names, on
    log-normalised expression: ``.raw`` after scaling, else X. Never counts: a fresh
    upload can hold counts in ``.raw`` beside a log-normalised X (Kang), and
    scanpy's default would score the counts."""
    if adata.raw is not None and not looks_like_counts(adata.raw.X):
        return True, list(adata.raw.var_names)
    if not looks_like_counts(adata.X):
        return False, list(adata.var_names)
    raise ValueError(
        f"{what} needs log-normalised expression: run normalization and log transform first."
    )


def _run_cell_cycle(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Score cell cycle phases (Tirosh 2016 genes), for human or mouse gene names. A targeted
    panel with under half of the list has no score worth writing (``StepNotApplicable``)."""
    why = targeted_panel.cell_cycle_skip(adata)
    if why:
        raise StepNotApplicable(why)
    try:
        species = detect_species(adata).species
        # The dataset's own spelling: scanpy drops a gene whose name differs only
        # in case, so a mouse dataset had none of the (human) list.
        use_raw, names = _lognorm_scoring_names(adata, "Cell cycle scoring")
        s_present = match_genes(CELL_CYCLE_S_GENES, names, CELL_CYCLE_ALIASES)
        g2m_present = match_genes(CELL_CYCLE_G2M_GENES, names, CELL_CYCLE_ALIASES)

        if len(s_present) < 5 or len(g2m_present) < 5:
            logger.warning(
                "Too few cell cycle genes found (S: %d, G2M: %d). Skipping.",
                len(s_present),
                len(g2m_present),
            )
            raise ValueError(
                f"Too few cell cycle genes found (S: {len(s_present)}, G2M: {len(g2m_present)}). "
                "Need at least 5 of each."
            )

        backend = _LARGE.get()
        if backend is not None:
            backend.score_genes_cell_cycle(adata, s_genes=s_present, g2m_genes=g2m_present)
        else:
            score_genes_mod.score_genes_cell_cycle(
                adata, s_genes=s_present, g2m_genes=g2m_present, use_raw=use_raw
            )
        logger.info("Cell cycle scored (%s; %d S genes, %d G2M genes)",
                    species, len(s_present), len(g2m_present))
    except Exception as e:
        raise ValueError(f"Cell cycle scoring failed: {e}") from e
    # Recorded with the step: how many phase calls rest on scores that are noise.
    return {"species": species, "n_s_genes": len(s_present), "n_g2m_genes": len(g2m_present),
            **(near_zero_phase_calls(adata.obs) or {})}


def _run_dissociation_stress(adata: ad.AnnData, params: PipelineParams) -> dict[str, Any]:
    """Score each cell for the dissociation-stress signature (see core/stress.py).

    On log-normalised expression: ``.raw`` after scaling, else X. Skipped, not
    failed, when too few signature genes are present."""
    why = targeted_panel.stress_skip(adata)
    if why:
        raise StepNotApplicable(why)
    use_raw, names = _lognorm_scoring_names(adata, "The dissociation-stress score")
    genes = stress.signature_genes(names)
    if len(genes) < stress.MIN_GENES:
        raise StepSkipped(
            f"Only {len(genes)} of the {len(stress.STRESS_GENES)} dissociation-stress genes "
            f"are in this dataset (at least {stress.MIN_GENES} are needed), so no score "
            "was written."
        )
    n_pool = len(names) - len(genes)
    _score_genes(
        adata, genes, score_name=stress.SCORE_COLUMN, use_raw=use_raw,
        ctrl_size=max(1, min(50, n_pool)), random_state=0,
    )
    species = detect_species(adata).species
    logger.info("Dissociation stress scored (%s; %d genes) -> obs['%s']",
                species, len(genes), stress.SCORE_COLUMN)
    return {"species": species, "n_genes": len(genes), "genes": genes}


class AnnotationTargetError(ValueError):
    """An annotation would write over a column scView did not create (a 422 at the routes)."""


class AnnotationMethodError(ValueError):
    """The AI annotation was asked for without a language model key and no fallback named
    (a 422 at the routes; a skipped step with this note in a run that got past them)."""


ANNOTATION_FALLBACKS = ("celltypist", "marker_score")
_METHOD_WORDS = {"llm": "the AI annotation", "celltypist": "CellTypist", "marker_score": "the marker-score annotation"}
NO_LLM_KEY = (
    "The AI annotation needs a language model key and none is set (DEEPINFRA_API_KEY, or LLM_API_KEY for "
    "another provider, in the .env file; then restart scView). Nothing was annotated. Pick annotation_method "
    "celltypist or marker_score, or set annotation_fallback to one of them to run it in place of the AI.")


def annotation_method_plan(params: PipelineParams) -> tuple[str, str | None]:
    """(the method that will run, a note when it is not the one asked for). Until v0.80 the AI method
    without a key ran CellTypist's immune model silently while the recipe said "llm" (QA round 6: kidney
    podocytes became "Alveolar macrophages"). Now it is refused unless ``annotation_fallback`` names
    the method to run instead; raises ``AnnotationMethodError``."""
    method = (params.annotation_method or "llm").lower()
    fallback = (params.annotation_fallback or "").strip().lower()
    if fallback and fallback not in ANNOTATION_FALLBACKS:
        raise AnnotationMethodError(
            f"annotation_fallback '{params.annotation_fallback}' is not one of: {', '.join(ANNOTATION_FALLBACKS)}.")
    if method != "llm":
        return method, None
    from scview.config import get_settings

    if get_settings().llm_api_key:
        return method, None
    if not fallback:
        raise AnnotationMethodError(NO_LLM_KEY)
    return fallback, (f"The AI annotation was asked for, but no language model key is set: "
                      f"{_METHOD_WORDS[fallback]} ran instead (annotation_fallback).")


def default_annotation_target(groupby: str) -> str:
    """scView's own column for an annotation of ``groupby`` (the UI suggests the same)."""
    return f"{groupby}_celltypeAnno" if groupby else "celltypeAnno"


def annotation_columns(adata: ad.AnnData) -> set[str]:
    """Columns an earlier annotation step wrote (provenance; before v0.75.0 the default
    target was 'cell_type' and a record could leave it out)."""
    out: set[str] = set()
    for h in provenance.read_provenance(adata).get("history") or []:
        if isinstance(h, dict) and h.get("step") == "cell_type_annotation":
            out.add(str((h.get("params") or {}).get("annotation_target") or "cell_type"))
    return out


def check_annotation_target(adata: ad.AnnData, target: str, overwrite: bool = False) -> None:
    """Raise ``AnnotationTargetError`` when ``target`` is a column of the dataset that scView
    did not write (an author's or a curated annotation, e.g. CELLxGENE's cell_type) and
    ``overwrite`` is off. A column an earlier annotation wrote, or a ``scview_`` one, is fine."""
    if overwrite or target not in adata.obs.columns:
        return
    if target.startswith("scview_") or target in annotation_columns(adata):
        return
    raise AnnotationTargetError(
        f"Not run: '{target}' is a column scView did not write (it came with the data, e.g. a "
        "curated or author annotation), and annotation would overwrite it. Leave the output "
        "column empty for scView's own (<grouping>_celltypeAnno), name a new column, or set "
        "annotation_overwrite to replace it.")


def resolve_annotation_target(adata: ad.AnnData, params: PipelineParams) -> str:
    """The column the annotation step writes: the one named, else scView's own."""
    return (params.annotation_target or "").strip() or default_annotation_target(
        _resolve_annotation_groupby(adata, params))


def _resolve_annotation_groupby(adata: ad.AnnData, params: PipelineParams) -> str:
    """Clustering column to take per-cluster consensus over, or "" if none exists.

    When a clustering is present we pass it to CellTypist as ``over_clustering`` so
    labels align 1:1 with the user's clusters; when "", CellTypist computes its own
    over-clustering for majority voting (the canonical no-clustering call)."""
    from scview.core.preflight import annotation_groupby

    active = adata.uns.get("scview_active_clustering")
    return annotation_groupby(adata.obs.columns, active if isinstance(active, str) else "",
                              params.annotation_groupby or "",
                              varies=lambda c: adata.obs[c].nunique() > 1)


def _annotate_celltypist(
    adata: ad.AnnData, params: PipelineParams, groupby: str, target: str
) -> dict[str, Any]:
    """Reference-based annotation with CellTypist, per-cluster consensus (majority voting).

    Returns what the run used (model, species, gene overlap) for provenance; the
    same record is kept in uns for the per-label summary (core/celltypist_fit.py)."""
    try:
        import celltypist
        from celltypist import models
    except ImportError as e:  # pragma: no cover - dependency guard
        raise ValueError(
            "CellTypist is not installed. Add 'celltypist' to the backend image."
        ) from e

    model_name = params.celltypist_model or "Immune_All_Low.pkl"
    if not model_name.endswith(".pkl"):
        model_name += ".pkl"
    try:
        models.download_models(model=[model_name], force_update=False)
    except Exception as e:  # already cached, or offline — fail only if load fails below
        logger.warning("CellTypist model fetch issue (%s); trying cached copy.", e)

    # CellTypist expects log1p of counts-per-10k. Build that from raw counts so the
    # result is correct regardless of the current X state (scaled/HVG-subset/etc.).
    # layers['counts'] first: after scaling, .raw holds log-normalised values.
    backend = _LARGE.get()
    inp = None
    if backend is not None:  # the counts' genes; the input is built a block of cells at a time
        input_genes = pd.Index(adata.var_names)
    else:
        if "counts" in adata.layers:
            counts, var_names = adata.layers["counts"], list(adata.var_names)
        elif adata.raw is not None:
            counts, var_names = adata.raw.X, list(adata.raw.var_names)
        else:
            counts, var_names = adata.X, list(adata.var_names)
        inp = ad.AnnData(X=counts.copy() if hasattr(counts, "copy") else counts)
        inp.obs_names = adata.obs_names
        inp.var_names = var_names
        sc.pp.normalize_total(inp, target_sum=1e4)
        sc.pp.log1p(inp)
        input_genes = inp.var_names

    # How well the model suits the data (core/celltypist_fit.py): its species
    # against the dataset's, and the share of its genes the dataset has.
    from scview.core import celltypist_fit, marker_tissues
    from scview.core.species import detect_species

    dataset_species = detect_species(adata).species
    model: Any = model_name
    # and its tissues against the dataset's (the hint, else obs 'tissue'), when known
    organs, tissue_from = marker_tissues.dataset_tissue(adata, params.annotation_tissue)
    run: dict[str, Any] = {"model": model_name, "dataset_species": dataset_species,
                           "model_species": celltypist_fit.model_species(model_name),
                           "model_organs": celltypist_fit.model_organs(model_name)}
    if organs:
        run.update(dataset_organs=sorted(organs), dataset_tissue_from=tissue_from)
        if not (params.annotation_tissue or "").strip():  # read from obs: the per-cell check's column
            column = next((c for c in marker_tissues.TISSUE_COLUMNS if tissue_from.startswith(f"obs '{c}'")), None)
            if column:
                run["dataset_tissue_column"] = column
    try:
        model = models.Model.load(model=model_name)
        details = str((getattr(model, "description", None) or {}).get("details", ""))
        run["model_species"] = celltypist_fit.model_species(model_name, details)
        run["model_organs"] = celltypist_fit.model_organs(model_name, details)
        from scview.core.disease_context import model_condition

        run["model_condition"] = model_condition(model_name, details)
        run.update(celltypist_fit.gene_overlap(model.features, input_genes))
    except Exception as e:  # no local copy: CellTypist's own load below says why
        logger.warning("CellTypist model %s not loaded for the overlap check: %s", model_name, e)
    if run.get("n_shared_genes") == 0:
        warning = celltypist_fit.species_warning(run["model_species"], dataset_species)
        raise ValueError(
            f"None of the {run['n_model_genes']:,} genes of {model_name} are in this dataset. "
            + (warning or "CellTypist needs gene symbols matching the model's (not Ensembl ids).")
        )
    if backend is not None:  # per block of cells, then the vote over the clustering
        pred = backend.celltypist(adata, model, groupby)
    else:
        annotate_kwargs: dict[str, Any] = {"model": model, "majority_voting": True}
        if groupby:
            inp.obs[groupby] = adata.obs[groupby].values  # consensus over the user's clusters
            annotate_kwargs["over_clustering"] = groupby
        pred = celltypist.annotate(inp, **annotate_kwargs)
    labels = pred.predicted_labels
    col = "majority_voting" if "majority_voting" in labels.columns else "predicted_labels"
    adata.obs[target] = labels[col].astype(str).astype("category").values
    if "predicted_labels" in labels.columns and col != "predicted_labels":
        adata.obs[f"{target}_percell"] = (
            labels["predicted_labels"].astype(str).astype("category").values
        )
    if getattr(pred, "probability_matrix", None) is not None:
        adata.obs[f"{target}_confidence"] = np.asarray(
            pred.probability_matrix.max(axis=1), dtype="float32"
        )
        # The probabilities of the target's labels, for the annotation confidence
        # check to score cells by the reference model (core/annotation_confidence.py).
        from scview.core.annotation_confidence import store_reference_probabilities

        store_reference_probabilities(adata, target, pred.probability_matrix, model_name)
    else:
        adata.obs.drop(columns=[f"{target}_confidence"], errors="ignore", inplace=True)
    celltypist_fit.record_run(adata, target, run)
    logger.info(
        "CellTypist: annotated %d cells -> obs['%s'] (model=%s, groupby=%s, %d types, "
        "gene overlap %s)",
        adata.n_obs, target, model_name, groupby or "celltypist-internal",
        int(adata.obs[target].nunique()), run.get("gene_overlap"),
    )
    return run


def _top_markers_per_group(adata: ad.AnnData, groupby: str, n: int = 25) -> dict[str, list[str]]:
    """Each cluster's markers for the LLM, best first (``core/marker_selection.py``:
    expressed in >= 20% of the cluster, adjusted p < 0.05, by fold change, no
    ribosomal/mito genes).

    Computes wilcoxon markers under the column's own key first when none are
    stored: the default rank_genes_groups follows the clustering, and the Marker
    Genes panel reads it."""
    from scview.core.marker_selection import group_markers
    from scview.core.ora_background import resolve_markers_key

    if resolve_markers_key(adata.uns, groupby) is None:
        if adata.obs[groupby].dtype.name != "category":
            adata.obs[groupby] = adata.obs[groupby].astype(str).astype("category")
        _wilcoxon(adata, groupby, key_added=markers_key(groupby))
    return group_markers(adata, groupby, n=n)


_LIST_MARK = re.compile(r"^(?:[-*•]+\s*|\d+[.)]\s+)")
_ID_PREFIX = re.compile(r"^(?:cluster|group)\s*", re.I)


def _reply_cluster_id(cid: str, cluster_set: set[str]) -> str | None:
    """The cluster a reply line's id names: exact, then without "Cluster"/"#"/case, then
    the LONGEST cluster the id ends with at a word boundary ("Cluster 13" is 13, not 3)."""
    if cid in cluster_set:
        return cid
    bare = _ID_PREFIX.sub("", cid).strip(" #`'\"")
    if bare in cluster_set:
        return bare
    by_lower = {c.lower(): c for c in cluster_set}
    if bare.lower() in by_lower:
        return by_lower[bare.lower()]
    ends = [c for c in cluster_set if cid.endswith(c) and (len(cid) == len(c) or not cid[-len(c) - 1].isalnum())]
    return max(ends, key=len) if ends else None


def _parse_cluster_labels(raw: str, clusters: list[str]) -> dict[str, str]:
    """Parse an LLM reply ('cluster_id: cell type' per line) into {cluster: label}.

    Only a list mark is taken off the front ("- ", "* ", "1. "): numeric cluster ids
    ("3: B cells") used to be stripped with it, so every numeric clustering fell back
    to line order, and one extra line in the reply shifted every label."""
    cluster_set = {str(c) for c in clusters}
    out: dict[str, str] = {}
    for line in raw.splitlines():
        line = _LIST_MARK.sub("", line.strip()).replace("**", "").strip()
        if ":" not in line:
            continue
        cid, label = (p.strip() for p in line.split(":", 1))
        c = _reply_cluster_id(cid, cluster_set)
        if c is not None and c not in out:
            out[c] = label
    if not out:  # fall back to positional zip if the model ignored the id format
        labels = []
        for ln in raw.splitlines():
            if ln.strip() and not ln.strip().lower().startswith("tissue:"):
                lab, cl = _split_cl_id(ln.strip())  # the colon of "CL:..." is not the id's
                labels.append(lab.split(":", 1)[-1].strip() + (f" | {cl}" if cl else ""))
        out = {str(c): lab for c, lab in zip(clusters, labels)}
    return out


def _annotate_llm(adata: ad.AnnData, params: PipelineParams, groupby: str, target: str) -> dict[str, Any]:
    """Tissue-agnostic annotation: name each cluster's cell type from its top markers via an LLM.

    No reference model to choose — works for any tissue (GPTCelltype-style). Best treated as a
    reviewable first pass; pair with CellTypist when a matching reference model exists.
    """
    if not groupby:
        raise ValueError("LLM-from-markers annotation needs a clustering; run clustering first.")
    # Ribosomal and mitochondrial genes say nothing about cell type, yet they can
    # fill a large cluster's whole top list (Kang's main T-cell cluster: 15 of 15
    # were RPS/RPL, and the model called it "Ribosomal cells"); score order put
    # FTL, CD63, ANXA5 first in CD14 monocytes. See core/marker_selection.py.
    marker_map = _top_markers_per_group(adata, groupby)
    if not marker_map:
        raise ValueError(f"No marker genes available for '{groupby}'.")

    from scview.config import get_settings

    settings = get_settings()
    api_key = settings.llm_api_key
    if not api_key:
        raise ValueError("LLM annotation requires a language model key (LLM_API_KEY or DEEPINFRA_API_KEY).")
    model = params.annotation_llm_model or settings.chat_model

    hint = params.annotation_tissue.strip()
    qc = _annotation_qc_notes(adata, groupby)
    # Damaged cells are decided here, not by the AI; the rest are sent (annotation benchmark arms
    # ox + dq, 2026-11-11), marker lists no better than random ones with a note saying so.
    cnv_high = _cnv_high_groups(adata, groupby)
    seen: dict[str, Any] = {}
    decided, decided_record = _annotation_decided(adata, groupby, marker_map, hint, cnv_high, seen=seen)
    from scview.core.marker_randomness import NOTE as RANDOM_NOTE

    rich = set(decided_record.get(RANDOM_RICH, []))
    for g in decided_record.get(RANDOM_NOTED, []):
        note = RANDOM_RICH_NOTE if g in rich else RANDOM_NOTE
        qc[g] = f"{qc[g]}; {note}" if g in qc else note
    for g in decided_record.get(HIGH_MITO_RICH, []):
        qc[g] = f"{qc[g]}; {HIGH_MITO_RICH_NOTE}" if g in qc else HIGH_MITO_RICH_NOTE
    for g in decided_record.get(CNV_NOTED, []):
        note = cnv_note((cnv_high or {}).get(g, {}), decided_record.get(CNV_ONE_SAMPLE, {}).get(g))
        qc[g] = f"{qc[g]}; {note}" if g in qc else note
    sent = {g: genes for g, genes in marker_map.items() if str(g) not in decided}
    listing = "\n".join(f"{g}: {', '.join(genes)}" + (f" [QC: {qc[str(g)]}]" if str(g) in qc else "")
                        for g, genes in sent.items())
    prompt = _annotation_prompt(listing, hint, targeted_panel.prompt_line(adata),
                                cnv=any(str(g) in sent for g in decided_record.get(CNV_NOTED, [])),
                                tumour=_is_tumour_dataset(adata))
    client = sync_client(api_key, settings.llm_base_url)
    clusters = list(sent.keys())

    busy = 0

    def ask(max_tokens: int) -> tuple[str, bool]:
        nonlocal busy
        resp, waited = busy_retry(lambda: client.chat.completions.create(
            model=model,
            **chat_extra(model),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
        ))
        busy += waited
        cut = getattr(resp.choices[0], "finish_reason", None) == "length"
        return _complete_lines(resp.choices[0].message.content or "", cut), cut

    budget = _annotation_max_tokens(len(clusters), reply_room(model))
    raw, cut = ask(budget) if clusters else ("", False)  # every cluster decided: nothing to ask
    labels = _parse_cluster_labels(raw, clusters)
    notes: dict[str, Any] = dict(decided_record)
    if cut and budget < _ANNOTATION_TOKEN_CAP:
        # A reasoning model, or long labels: the later clusters would be Unknown. Once
        # more with room to spare; the reply naming more clusters is kept.
        retry = min(_ANNOTATION_TOKEN_CAP, 2 * budget + 1000)
        logger.warning("LLM annotation reply cut at %d tokens (%d of %d clusters named); retrying at %d",
                       budget, len(labels), len(clusters), retry)
        raw2, cut2 = ask(retry)
        labels2 = _parse_cluster_labels(raw2, clusters)
        notes["llm_retry"] = f"reply cut at {budget:,} tokens; asked again with {retry:,}"
        if len(labels2) >= len(labels):
            raw, cut, labels, budget = raw2, cut2, labels2, retry
    if cut:
        missing = [str(g) for g in clusters if str(g) not in labels]
        logger.warning("LLM annotation reply cut at %d tokens: %d of %d clusters Unknown",
                       budget, len(missing), len(clusters))
        if missing:
            notes["llm_reply_cut"] = (
                f"reply cut at {budget:,} tokens: {len(missing)} of {len(clusters)} clusters left Unknown "
                f"({', '.join(missing[:10])}{', ...' if len(missing) > 10 else ''})")
    tissue = _parse_tissue_line(raw) or hint
    if qc:
        notes["llm_qc_notes"] = len(qc)
    if cnv_high is None and (suggest := cnv_suggestion(adata)):
        notes[CNV_SUGGEST] = suggest
    if busy:  # the model answered 429 "busy" and was asked again after a wait
        notes["llm_busy_retries"] = busy

    mapping, model_ids = {}, {}
    for g in marker_map:
        if str(g) in decided:
            mapping[str(g)] = decided[str(g)]
            continue
        label, cid = _split_cl_id(labels.get(str(g), "Unknown"))
        if _LOW_QUALITY.match(label):
            label, cid = LOW_QUALITY_LABEL, None
        mapping[str(g)] = _label_case(label or "Unknown")
        if cid and not model_ids.get(mapping[str(g)]):
            model_ids[mapping[str(g)]] = cid
    # A mature label on markers of a progenitor type: qualified after the AI answered (no prompt change)
    if immature := immature_markers(seen.get("check"), mapping, decided, has_type=seen.get("has_type")):
        notes[IMMATURE_MARKERS] = immature
    if seen.get(MARKER_DB_UNUSED):  # the checks above ran without some marker databases
        notes[LLM_DB_UNUSED] = {"unused": seen[MARKER_DB_UNUSED], "used": seen.get("databases") or []}
    adata.obs[target] = (
        adata.obs[groupby].astype(str).map(lambda g: mapping.get(g, "Unknown")).astype("category")
    )
    adata.uns[f"{target}_llm_mapping"] = mapping
    if tissue:
        adata.uns[f"{target}_llm_tissue"] = tissue
    cl = _record_llm_cl_ids(adata, target, {lab: model_ids.get(lab) for lab in dict.fromkeys(mapping.values())})
    logger.info(
        "LLM annotation: %d clusters -> obs['%s'] (model=%s, groupby=%s, tissue=%s, CL ids %s)",
        len(mapping), target, model, groupby, tissue or "?", cl.get("cl_ids", "not checked"),
    )
    return {**cl, **notes}  # recorded with the step: History shows a cut reply


_ANNOTATION_TOKEN_CAP = 8192


def _annotation_max_tokens(n_clusters: int, room: int = 0) -> int:
    """Room for the tissue line plus one 'id: label | CL:0000000' line per cluster (about
    25 tokens; 40 allowed), plus ``room`` for a model that reasons first (``llm.reply_room``).
    A fixed 800 cut the reply at about 30 clusters."""
    return min(_ANNOTATION_TOKEN_CAP, 200 + 40 * max(1, n_clusters) + room)


def _complete_lines(raw: str, cut: bool) -> str:
    """A reply cut at max_tokens without its unfinished last line ("8: endoth"): a
    cluster whose label was cut off is Unknown, not a fragment."""
    if not cut or raw.endswith("\n"):
        return raw
    return raw[: raw.rfind("\n") + 1]


_CL_SUFFIX = re.compile(r"\s*[|(\[,;]?\s*(?:CL[:_ ]?(\d{7,})|CL[:_ ]?none)\s*[)\]]?\s*$", re.I)
# What a malformed reply leaves after the suffix is gone: "CL:none | CL:none" (no label at
# all) or "Endothelial cells | CL" (the id cut off). Never kept in the label text.
_CL_LEFTOVER = re.compile(r"\s*\|\s*CL\s*$|^\s*CL[:_ ]?(?:none|\d{7,})\s*$", re.I)
# A mixture answered with one id per part: "NK cells / monocytes | CL:0000623 / CL:0000576"
# (V4-Pro, 137 replies in the benchmark cache). The suffix alone kept "| CL:0000623 /" in the label.
_CL_MULTI = re.compile(r"\s*\|\s*CL[:_ ]?(?:\d+|none)(?:\s*[/;,&+]\s*CL[:_ ]?(?:\d+|none))+\s*$", re.I)


def _split_cl_id(text: str) -> tuple[str, str | None]:
    """'B cells | CL:0000236' -> ('B cells', 'CL:0000236'); 'NK | CL:none' -> ('NK', None).

    An id of the wrong length ('CL:00002077', seen from gemma-4) is dropped, not guessed.
    One id per part of a mixture ('X / Y | CL:a / CL:b') gives no id: no one term is the mixture."""
    text = (text or "").strip()
    multi = _CL_MULTI.search(text)
    if multi:
        return _CL_LEFTOVER.sub("", text[: multi.start()]).strip(), None
    m = _CL_SUFFIX.search(text)
    label, digits = (text[: m.start()], m.group(1)) if m else (text, None)
    cl = f"CL:{digits}" if digits and len(digits) == 7 else None
    return _CL_LEFTOVER.sub("", label).strip(), cl


def _record_llm_cl_ids(adata: ad.AnnData, target: str, model_ids: dict[str, str | None]) -> dict[str, Any]:
    """Keep the model's CL id per label (core/cell_ontology.py): used only when the term
    exists and its name or exact synonyms agree with the label, else the label's strict
    match. Best effort: without the ontology (offline, download off) the model's ids
    are kept unchecked and checked when the labels are next mapped."""
    from scview.core import cell_ontology

    try:
        index = cell_ontology.get_index()
    except Exception as exc:  # offline, download off, unreadable file
        logger.info("LLM annotation: Cell Ontology unavailable (%s); CL ids not checked", exc)
        index = None
    rec = cell_ontology.record_annotator_ids(adata, target, model_ids, index)
    if index is None:
        return {}
    rows = rec["labels"].values()
    return {"cl_ids": sum(bool(r["cl_id"]) for r in rows), "cl_from_model": sum(r["source"] == "model" for r in rows),
            "cl_version": rec["version"]}


LOW_QUALITY_LABEL = "Low-quality cells"
_LOW_QUALITY = re.compile(r"^\s*(?:likely\s+|probable\s+)?low[-\s]?quality(?:\s+cells?)?\s*$", re.I)
# The label scView gave a cluster whose markers do not beat 9 of 10 random gene lists of the same
# size against the marker databases (core/marker_randomness.py), without asking the AI, from
# v0.71.0 to v0.74.0 (record key ``llm_random_markers``). Not "Unknown": that is the label of
# clusters a cut reply never reached. Since v0.75.0 such a cluster goes to the AI with a note
# (``RANDOM_NOTED``): disease and injury states are not in the databases (kidney PT_VCAM1).
UNIDENTIFIED_LABEL = "Unidentified"
# The step record's key for the clusters sent with that note. A new key, not the old one with a new
# meaning: records of v0.71.0-v0.74.0 still say their clusters were labelled Unidentified.
RANDOM_NOTED = "llm_random_markers_noted"
# The random-noted clusters whose cells have at least the typical cluster's genes and no damage or
# high-mito flag (v0.92): they are told the list is unusual, not damaged. QA round 10 (Wu 2021 breast
# cancer): 9 of 13 tumour clusters had random-like markers (a tumour's own program is in no cell-type
# database) with MORE genes than typical (2,575 vs 1,876), and the AI named them "Low-quality cells".
RANDOM_RICH = "llm_random_markers_rich"
RANDOM_RICH_NOTE = ("markers match no cell type of the marker databases well (they do not beat 9 of 10 random "
                    "gene lists of the same size), but its cells have at least the typical number of genes: an "
                    "unusual program, not damaged cells")
# Clusters flagged high_mito alone (not low_quality, not low_genes) whose cells have at least the typical
# cluster's genes (v0.92, user decision 2026-12-04): sent to the AI with ``HIGH_MITO_RICH_NOTE`` instead of
# labelled "Low-quality cells" here. Damaged cells lose genes as they leak; these have not. QA round 10
# (Wu 2021 breast cancer, 6-tumour subset, no copy-number result): two tumour clusters, 4,237 cells with
# 2,084-2,734 genes against 1,812 typical and 11-13% mito, were labelled Low-quality cells by this rule.
HIGH_MITO_RICH = "llm_high_mito_rich_to_ai"
HIGH_MITO_RICH_NOTE = ("high mitochondrial RNA, but its cells have at least the typical number of genes: "
                       "damaged cells lose genes, so this may be a cell type or state rich in mitochondria "
                       "(or tumour cells), not necessarily damaged")
# Clusters whose cells are mostly CNV-high in scView's copy-number result (core/cnv.py, v0.92): never
# labelled "Low-quality cells" by scView, sent to the AI with ``cnv_note``.
CNV_NOTED = "llm_cnv_high_noted"
CNV_ONE_SAMPLE = "llm_cnv_high_one_sample"  # {cluster: share of its cells from one sample}
CNV_SUGGEST = "annotation_cnv_suggestion"  # a cancer dataset annotated without a copy-number result


def cnv_note(group: dict, one_sample: float | None = None) -> str:
    """The QC note of a CNV-high cluster for the AI annotator."""
    share = group.get("share")
    part = f"{share:.0%} of its cells " if isinstance(share, int | float) else ""
    tail = f"; {one_sample:.0%} of its cells from one sample, as tumour cells of one patient" if one_sample else ""
    return (f"CNV-high in scView's copy-number result ({part}in clusters with chromosome-arm gains or losses, "
            f"inferred from expression){tail}")


def _cnv_high_groups(adata: ad.AnnData, groupby: str) -> dict[str, dict] | None:
    """``cnv.high_groups`` of the annotated clustering; None without a result. Best effort."""
    from scview.core import cnv

    try:
        return cnv.high_groups(adata, groupby)
    except Exception as exc:  # noqa: BLE001 - a note only
        logger.warning("CNV-high clusters not read for the annotation: %s", exc)
        return None


def cnv_suggestion(adata: ad.AnnData) -> str | None:
    """The note for an AI annotation of a cancer dataset without a copy-number result."""
    from scview.core.disease_context import dataset_disease

    try:
        disease = dataset_disease(adata)
    except Exception:  # noqa: BLE001
        return None
    if not disease or disease["kind"] != "cancer":
        return None
    return (f"The dataset is from {disease['text']} ({disease['from']}) and has no copy-number result. Tumour "
            "cells have programs no cell-type database lists, and the AI cannot tell them from unusual normal "
            "cells: run Copy number (Unified View) first, then annotate again, so clusters of likely malignant "
            "cells are named as such.")


# Cluster QC flags that mean damaged cells: scView labels these clusters "Low-quality cells" itself.
# low_genes is not one: erythrocytes and platelets have few genes by nature.
_DAMAGE_FLAGS = ("low_quality", "high_mito")
# Cell types with much mitochondrial RNA by nature. A flagged cluster whose markers best match one of
# them goes to the AI with its QC note instead, which may name the type when its lineage genes are clear.
# Gut epithelium (v0.81.0): QA-7 (Garrido-Trigo 2023 IBD colon, 10x 3') colonocytes (SLC26A3, CEACAM7)
# at 38% and goblet cells (MUC2, ITLN1) at 28% mito against 9.4% for the typical cluster, 5,608 cells
# labelled "Low-quality cells" here; the authors kept epithelium up to 65% mito on purpose, the
# marker databases matched them as Enterocytes (p 2e-26) and Goblet cells (p 8e-42), and CellTypist's
# gut model called them Colonocyte and BEST2+ Goblet cell. Colonocytes run on butyrate oxidation;
# Osorio & Cai 2021 (Bioinformatics, 1,349 PanglaoDB datasets) list colon among the human tissues
# averaging over 5% mito. Matching only sends the cluster to the AI: it is not kept unasked.
_HIGH_MITO_TYPE = re.compile(
    r"cardiomyocyte|cardiac muscle|cardiac myocyte|heart muscle|myocardial|hepatocyte|hepatoblast|"
    r"hepatic cell|hepatocellular|(?<!peri)(?<!pre)(?<!pre-)tubul(?!o)|loop of henle|collecting duct|"
    r"intercalated|skeletal muscle (?:cell|fiber)|myofiber|^myocytes$|striated muscle|brown adipocyte|"
    r"beige adipocyte|^parietal cells$|oxyphil|colonocyte|enterocyte|intestinal absorptive|"
    r"intestinal epithelial|goblet", re.I)
# The step record's key for damaged clusters sent to the AI because their type could not be read:
# the marker databases were not there (download off or failed) when the annotation ran. Labelling
# them "Low-quality cells" blind called QA-7's colonocytes damaged on a first run.
UNCHECKED_TO_AI = "llm_damaged_unchecked_to_ai"
# Cluster QC flags worth a note beside a cluster's markers (core/cluster_qc.py).
# low_malat1 stays although it fires on real mouse Smart-seq2 clusters: leaving it out
# (2026-11-09) cut visible-doublet naming in the T4 lung set from 52/54 to 46/54.
_QC_NOTE_FLAGS = ("low_quality", "high_mito", "low_genes", "low_malat1", "doublet_rich", "doublet_like")


# The annotator's own checks that could not run in this annotation ({check: why}), for the
# step's record and the run's result: a check that fails must not fail the annotation, but a
# log line alone told the user nothing (a large run lost all three, QA round 9).
_CHECKS_SKIPPED: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "scview_annotation_checks_skipped", default=None)
CHECKS_SKIPPED = "annotation_checks_skipped"
CHECK_QC_NOTES = "QC notes for the model"
CHECK_DAMAGED = "damaged-cluster check"
CHECK_RANDOM = "random-marker check"
CHECK_QUALIFIERS = "label qualifiers"
CHECK_ABSENT = "absent-marker check"


def check_skipped(what: str, exc: BaseException | str) -> None:
    """Note that the check ``what`` did not run (``_CHECKS_SKIPPED``)."""
    held = _CHECKS_SKIPPED.get()
    if held is not None:
        why = str(exc).strip() or type(exc).__name__
        held[what] = why if len(why) <= 200 else why[:197] + "..."


def checks_skipped_text(skipped: dict[str, str]) -> str:
    """The sentence the run's result shows for checks that did not run."""
    parts = "; ".join(f"{what} ({why})" for what, why in skipped.items())
    return (f"Not run in this annotation: {parts}. The labels were made without "
            f"{'it' if len(skipped) == 1 else 'them'}: look at cluster QC before trusting a label.")


def _annotation_cluster_qc(adata: ad.AnnData, groupby: str):
    """Cluster QC for the annotator. A large-dataset run's copy has no matrix: its per-cell
    QC comes from obs and, for the shares the QC step does not store (ribosomal,
    haemoglobin, MALAT1), from the counts on disk by blocks, as in memory."""
    from scview.core import cluster_qc

    backend = _LARGE.get()
    if backend is not None:
        return cluster_qc.cluster_qc(adata, groupby, backend.qc_cells(adata), backend.gene_columns)
    return cluster_qc.cluster_qc(adata, groupby)


def _annotation_qc_notes(adata: ad.AnnData, groupby: str) -> dict[str, str]:
    """{cluster: short QC note} for the clusters cluster QC flags as damaged cells or
    doublets, with the numbers against the typical cluster. The marker list leaves
    mitochondrial genes out, so without it the annotator cannot see high mito.
    Best effort: {} when cluster QC cannot run."""
    try:
        report = _annotation_cluster_qc(adata, groupby)
    except Exception as exc:
        logger.warning("Annotation QC notes skipped: %s", exc, exc_info=True)
        check_skipped(CHECK_QC_NOTES, exc)
        return {}
    t = report.typical
    out: dict[str, str] = {}
    for row in report.clusters:
        flags = [f for f in row.flags if f in _QC_NOTE_FLAGS]
        if not flags:
            continue
        parts = []
        if row.median_genes is not None and t.get("median_genes"):
            parts.append(f"median {row.median_genes:,.0f} genes/cell vs {t['median_genes']:,.0f} typical")
        if row.median_pct_mt is not None and t.get("median_pct_mt") is not None:
            mito, typical = f"{row.median_pct_mt:.1f}", f"{t['median_pct_mt']:.1f}"
            # Both 0.0 in single-nucleus data (median % mito 0): the part says nothing (v0.94)
            if not (mito == typical == "0.0"):
                parts.append(f"{mito}% mitochondrial vs {typical}%")
        if "low_malat1" in flags and row.median_pct_malat1 is not None:
            parts.append(f"low MALAT1 ({row.median_pct_malat1:.2f}% of reads)")
        if "doublet_rich" in flags and row.doublet_fraction is not None:
            parts.append(f"{row.doublet_fraction:.0%} predicted doublets")
        if "doublet_like" in flags and row.doublet_like_of:
            parts.append("markers look like a mix of clusters " + " and ".join(row.doublet_like_of))
        out[str(row.group)] = "; ".join(parts + ["flagged " + ", ".join(f.replace("_", " ") for f in flags)])
    return out


def _annotation_decided(adata: ad.AnnData, groupby: str, marker_map: dict[str, list[str]],
                        tissue: str = "", cnv_high: dict[str, dict] | None = None,
                        seen: dict[str, Any] | None = None) -> tuple[dict[str, str], dict[str, list[str]]]:
    """({cluster: label} that scView gives without the AI, {step-record key: clusters}).

    - "Low-quality cells": cluster QC flags it ``low_quality`` (few genes and high mito) or
      ``high_mito``, unless its markers best match a type with much mito RNA by nature
      (``_HIGH_MITO_TYPE``): that cluster goes to the AI with its QC note. The marker databases are
      fetched first when missing (the step waits, ~1.5 min once); without them no type can be read,
      so such clusters go to the AI with their QC note too (record ``UNCHECKED_TO_AI``). A cluster
      flagged ``high_mito`` alone whose cells have at least the typical number of genes goes to the AI
      with ``HIGH_MITO_RICH_NOTE`` (record ``HIGH_MITO_RICH``): damaged cells lose genes.
    - Markers that do not beat 9 of 10 random gene lists of the same size against the marker
      databases (``core/marker_randomness.py``) are not decided: the cluster goes to the AI with a
      QC note saying so (record ``RANDOM_NOTED``). Damaged wins when both hold. When its cells have
      at least the typical number of genes and no damage or high-mito flag, the note says the list
      is unusual, not damaged (``RANDOM_RICH``).
    - A cluster mostly CNV-high in the copy-number result (``cnv_high``: ``cnv.high_groups``) is
      never decided: it goes to the AI with ``cnv_note`` instead of the random-marker note (record
      ``CNV_NOTED``), damaged or not. Tumour cells carry high mito and one patient's own program.

    In the annotation benchmark the AI's low-quality call moved with the wording and with the other
    clusters in the prompt (arms pp, ox); deciding it here kept it (arm dq). Random-like lists were
    labelled "Unidentified" here too until v0.75.0 (user decision 2026-11-12): disease and injury
    states that the databases lack (kidney PT_VCAM1) were hidden that way, and cluster QC catches
    most junk. Best effort: a check that cannot run decides nothing. ``seen`` gets the random-marker
    check (``seen["check"]``) for ``immature_markers``."""
    from scview.core import marker_randomness

    # Fetched first where missing and allowed (worker thread): the high-mito exception reads the type.
    # None (download off or failed): the check skips, and damaged clusters go to the AI.
    db = _marker_db_or_none()
    try:
        check = marker_randomness.check(adata, marker_map, db=db, tissue=tissue)  # types of the tissue only
    except Exception as exc:
        logger.warning("Random-marker check skipped: %s", exc, exc_info=True)
        check_skipped(CHECK_RANDOM, exc)
        check = marker_randomness.RandomCheck(skipped="check failed")
    if seen is not None:
        seen["check"] = check
        seen[MARKER_DB_UNUSED], seen["databases"] = _databases_unused(adata, db)
        seen["has_type"] = _db_type_matcher(adata, db)
    try:
        report = _annotation_cluster_qc(adata, groupby)
    except Exception as exc:
        logger.warning("Damaged-cluster check skipped: %s", exc, exc_info=True)
        check_skipped(CHECK_DAMAGED, exc)
        report = None
    return decide_clusters(check, report, marker_map, cnv_high)


def decide_clusters(check, report, marker_map, cnv_high: dict[str, dict] | None = None
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """``_annotation_decided`` from a random-marker check, a cluster QC report (None: not run) and
    the CNV-high clusters (None: no copy-number result), so ``core/cluster_evidence.py`` shows the
    decision the annotator makes from the same inputs. A check that did not run (``skipped``)
    reads no type: damaged clusters then go to the AI."""
    in_map = {str(g) for g in marker_map}
    cnv = sorted((str(g) for g in (cnv_high or {}) if str(g) in in_map), key=str)
    damaged = [str(r.group) for r in report.clusters if any(f in _DAMAGE_FLAGS for f in r.flags)
               and str(r.group) not in cnv] if report else []
    best = {str(g): t for g, t in check.best.items()}
    unchecked = sorted((g for g in damaged if g in in_map), key=str) if getattr(check, "skipped", None) else []
    to_ai = sorted((g for g in damaged if g in in_map and _HIGH_MITO_TYPE.search(best.get(g, ""))), key=str)
    rows = {str(r.group): r for r in report.clusters} if report else {}
    typical = (getattr(report, "typical", None) or {}).get("median_genes") if report else None

    def gene_rich(g: str) -> bool:
        genes = getattr(rows.get(g), "median_genes", None)
        return bool(typical) and genes is not None and genes >= typical

    mito_rich = sorted((g for g in damaged if g in in_map and g not in to_ai and g not in unchecked
                        and not set(rows[g].flags) & {"low_quality", "low_genes"} and gene_rich(g)), key=str)
    low = sorted((g for g in damaged if g in in_map and g not in to_ai and g not in unchecked
                  and g not in mito_rich), key=str)
    noted = sorted((str(g) for g in check.flagged if str(g) in in_map and str(g) not in low
                    and str(g) not in cnv), key=str)
    rich = sorted((g for g in noted if g in rows and gene_rich(g)
                   and not set(rows[g].flags) & {*_DAMAGE_FLAGS, "low_genes"}), key=str)
    one_sample = {g: rows[g].top_donor_share for g in cnv if g in rows and "one_donor" in rows[g].flags
                  and getattr(rows[g], "top_donor_share", None) is not None}
    decided = {g: LOW_QUALITY_LABEL for g in low}
    record = {k: v for k, v in (("llm_decided_low_quality", low), (RANDOM_NOTED, noted),
                                ("llm_high_mito_type_to_ai", to_ai), (UNCHECKED_TO_AI, unchecked),
                                (RANDOM_RICH, rich), (CNV_NOTED, cnv), (CNV_ONE_SAMPLE, one_sample),
                                (HIGH_MITO_RICH, mito_rich)) if v}
    return decided, record


# The AI step's record of clusters it gave a mature type whose markers best match a progenitor or
# immature type ({cluster: {label, best_type, evidence}}, v0.97; types: ``label_qualifiers.IMMATURE_TYPE``).
# Their label gets "(<type> markers)" in <target>_qualified, after the answer: a prompt change would need
# the annotation benchmark. QA round 12 (mid-gestation cortex): radial glia / IPC called "Astrocytes"
# while the marker databases matched Radial glia cells (p 1e-2.7, past the 1-in-10 random bar).
IMMATURE_MARKERS = "llm_immature_markers"


def _db_type_matcher(adata: ad.AnnData, db):
    """label -> whether the marker databases hold a type of that name (``matcher.match``), or None."""
    from scview.core import marker_db

    if db is None:
        return None
    try:
        species = marker_db._species(adata, None)[0]
        sdb = db.species(species, db.view("annotate", species))
        return lambda label: bool(sdb.matcher.match(str(label), "C")[0])
    except Exception as exc:  # noqa: BLE001 - best effort: no matcher, every label counts as known
        logger.info("Database type matcher not built: %s", exc)
        return None


def immature_markers(check, mapping: dict[str, str], decided: dict[str, str] | None = None,
                     has_type=None) -> dict[str, dict[str, str]]:
    """The AI's labels of a mature type (not progenitor-like, not a no-type label, not decided by scView)
    on clusters whose markers best match a progenitor or immature database type. Only lists the
    random-marker check judged and did not flag (>= 10 database genes, past the 1-in-10 random bar).
    ``has_type`` (label -> bool): only labels the databases hold a type for, so the markers could have
    matched the AI's type and matched the progenitor better. Live check on Kang PBMC: "Erythrocytes"
    was qualified as erythroid precursors because PanglaoDB has no mature red-cell type at all."""
    from scview.core import label_qualifiers as LQ
    from scview.core.cluster_evidence import p_text

    if check is None or getattr(check, "skipped", None):
        return {}
    out = {}
    for g, label in mapping.items():
        sc = check.scores.get(str(g)) or {}
        if (str(g) in (decided or {}) or LQ.is_no_type(label) or sc.get("null_cut") is None
                or str(g) in check.flagged):
            continue
        best = str(sc.get("best_type") or "")
        if LQ.is_immature(best) and not LQ.is_immature(label) and (has_type is None or has_type(label)):
            out[str(g)] = {"label": str(label), "best_type": best, "evidence": (
                f"best p {p_text(sc['best_log10p'])} ({best}); 1 in 10 random lists of {sc['named']} database "
                f"genes reach {p_text(sc['null_cut'])}")}
    return out


def immature_text(found: dict[str, dict], target: str) -> str:
    """The run result's caution for AI labels on markers of a progenitor type."""
    shown = [f"{g} {w.get('label')} ({w.get('best_type')})" for g, w in list(found.items())[:5]]
    return ("The AI gave a mature type to cluster" + ("s " if len(found) > 1 else " ") + ", ".join(shown)
            + (", ..." if len(found) > 5 else "") + ", whose markers best match the progenitor or immature type "
            f"in brackets: {target}_qualified adds that type's markers to the label. Check whether these cells "
            "are immature before using the label.")


def _is_tumour_dataset(adata: ad.AnnData) -> bool:
    """A tumour dataset: the annotation prompt then gets ``TUMOUR_RULE``. With a copy-number result,
    the tumour context its CNV-high call was made with (``cnv.summary_context``: the user's word, else
    the metadata); without one, ``disease_context.dataset_disease`` kind cancer. A copy-number result
    alone no longer makes a dataset a tumour (v0.94, QA round 11: 0.92-0.93 sent a normal liver's
    hepatocytes to the AI as CNV-high under the tumour rule). Best effort."""
    from scview.core import cnv
    from scview.core.disease_context import dataset_disease

    try:
        info = cnv.stored(adata)
        if info is not None:
            return bool(cnv.summary_context(adata, info)["tumour"])
        disease = dataset_disease(adata)
        return bool(disease and disease["kind"] == "cancer")
    except Exception:  # noqa: BLE001 - a prompt sentence only
        return False


# On a tumour dataset only (v0.92, annotation benchmark wu6, 6 breast tumours, 3 reps): without it the AI named a
# normal luminal cluster "Breast cancer cells" 3 of 3 (552-768 of 769 normal epithelial cells) when no copy-number
# result existed, taking the call over from neighbouring tumour clusters, and a cycling T-cell cluster with no
# CNV note "Proliferating tumour cells" 2 of 3 with one. Normal-tissue prompts are unchanged.
TUMOUR_RULE = ("These cells come from a tumour. Call a cluster malignant, tumour or cancer cells only when its own "
               "QC note says CNV-high (from scView's copy-number result); name every other cluster by its lineage "
               "(e.g. 'Luminal epithelial cells'), whatever the clusters around it are. Cell-cycle genes alone "
               "(MKI67, TOP2A, CENPF) name no lineage: name the lineage its other genes show, with 'cycling' "
               "(e.g. 'Cycling CD8+ T cells'), or 'Cycling cells' when none is clear. ")


def _annotation_prompt(listing: str, tissue_hint: str = "", panel_line: str = "", cnv: bool = False,
                       tumour: bool = False) -> str:
    """The marker-based annotation prompt.

    The tissue comes first, from every cluster together (or the user's hint), so
    cells are named as they occur there. Without it, blood monocytes (S100A8, LYZ)
    were called "macrophages" and plasmacytoid DCs (JCHAIN, IRF7) "plasma cells".
    """
    tissue = (
        f"These cells come from {tissue_hint}. Start with the line 'tissue: {tissue_hint}'."
        if tissue_hint else
        "First infer the tissue or sample type from all the clusters together, and write it "
        "as the first line, 'tissue: <tissue>'."
    )
    return (
        "You are an expert in single-cell RNA-seq. " + (panel_line + " " if panel_line else "")
        + tissue + " Then, for each cluster, "
        "identify the most likely cell type from its top marker genes, naming cells as they "
        "occur in that tissue: in blood, CD14/LYZ/S100A8 cells are monocytes, not macrophages. "
        "Decide by lineage-defining genes when markers overlap: CD3D/CD3E/CD8A mean T cells "
        "even with NKG7/GZMB; plasmacytoid dendritic cells (LILRA4, IL3RA, CLEC4C, TCF4, IRF7) "
        "are not plasma cells (MZB1, XBP1, SDC1 with high immunoglobulin genes), though both "
        "express JCHAIN. "
        "Some clusters carry a '[QC: ...]' note after their markers, comparing them with the "
        "typical cluster. A cluster of damaged or dying cells is not a cell type: when its markers hold no "
        "lineage-defining genes and are mostly mitochondrial-encoded or nuclear-retained transcripts "
        "(MTRNR2L genes, NEAT1, MALAT1), or when its QC note says few genes and high mitochondrial "
        "RNA and its markers do not name a type, answer 'Low-quality cells | CL:none'. A QC note "
        "alone is not enough: some cell types have high mitochondrial RNA by nature "
        "(cardiomyocytes, hepatocytes, kidney tubule cells), so name the type when its lineage "
        "genes are clear. A heat-shock, stress or activation program (HSPA1A, DNAJB1, FOS, JUN, "
        "NR4A1) is a state of living cells, not low quality: name the cell type under the stress genes. "
        # Only when a cluster carries a CNV-high note (v0.92): the prompt of other datasets is unchanged.
        + ("A cluster whose QC note says CNV-high is not low quality: copy-number changes inferred from its "
           "RNA mark likely tumour cells; name its lineage as likely malignant, e.g. 'Malignant epithelial "
           "cells (inferred)'. " if cnv else "")
        + (TUMOUR_RULE if tumour or cnv else "")
        # The mixture rule comes last of the naming rules: placed before the low-quality text (v0.66.0), the
        # default model named one parent of a two-lineage cluster more often (annotation benchmark T4).
        + "If a cluster shows two lineages, name the mixture (e.g. 'NK cells / CD8+ T cells'), "
        "even when one lineage is stronger or the tissue suggests one of them. "
        "Output one line per cluster as "
        "'cluster_id: cell type | CL id', with concise standard cell-type names and the "
        "Cell Ontology id of that cell type (e.g. 'B cells | CL:0000236'; 'CL:none' when "
        "no term fits or you are unsure), and nothing else.\n\n"
        "Clusters and marker genes:\n" + listing
    )


def _parse_tissue_line(raw: str) -> str:
    for line in raw.splitlines():
        head, _, rest = line.strip().lstrip("-*# ").partition(":")
        if head.strip().lower() == "tissue" and rest.strip():
            return rest.strip().rstrip(".")
    return ""


def _label_case(label: str) -> str:
    """Sentence case for labels the model wrote in lower case ("macrophages" and
    "Macrophages" came back on different runs); "pDC" and "CD8+ T" are kept."""
    return label[:1].upper() + label[1:] if label[:1].islower() and not label[1:2].isupper() else label


# Curated marker sets for the offline 'marker_score' method (common PBMC/immune plus
# a few stromal/epithelial types): the fallback when the marker databases
# (core/marker_db.py) are not downloaded or their download is turned off.
_MARKER_SETS: dict[str, list[str]] = {
    "T cell": ["CD3D", "CD3E", "CD3G", "TRAC"],
    "CD4+ T cell": ["CD4", "IL7R"],
    "CD8+ T cell": ["CD8A", "CD8B", "GZMK"],
    "B cell": ["CD79A", "CD79B", "MS4A1", "CD19"],
    "Plasma cell": ["MZB1", "IGHG1", "TNFRSF17", "SDC1"],
    "NK cell": ["NKG7", "GNLY", "KLRD1", "NCAM1"],
    "Monocyte": ["CD14", "LYZ", "S100A8", "S100A9", "FCN1"],
    "CD16+ monocyte": ["FCGR3A", "MS4A7", "LST1", "CDKN1C"],
    "Macrophage": ["C1QA", "C1QB", "C1QC", "APOE", "MARCO"],
    "Dendritic cell": ["FCER1A", "CD1C", "CLEC10A", "CLEC9A"],
    "Plasmacytoid dendritic cell": ["LILRA4", "CLEC4C", "IL3RA", "LAMP5"],
    "Megakaryocyte": ["PPBP", "PF4", "ITGA2B"],
    "Erythrocyte": ["HBB", "HBA1", "HBA2", "GYPA"],
    "Epithelial cell": ["EPCAM", "KRT8", "KRT18"],
    "Fibroblast": ["COL1A1", "DCN", "LUM", "PDGFRB"],
    "Endothelial cell": ["PECAM1", "VWF", "CLDN5"],
}
# Version 2 (v0.45.0) added pDC and CD16+ monocyte sets: on Kang, pDC were called
# "Plasma cell" (JCHAIN, MZB1) and CD16 monocytes "Macrophage" (C1QA/B, CD68).
# Runs recorded before then replay with the sets they used.
MARKER_SETS_VERSION = 2


# The sets before version 2, for replaying older runs.
_MARKER_SETS_V1: dict[str, list[str]] = {
    "T cell": ["CD3D", "CD3E", "CD3G", "TRAC"],
    "CD4+ T cell": ["CD4", "IL7R"],
    "CD8+ T cell": ["CD8A", "CD8B", "GZMK"],
    "B cell": ["CD79A", "CD79B", "MS4A1", "CD19"],
    "Plasma cell": ["MZB1", "IGHG1", "JCHAIN", "XBP1"],
    "NK cell": ["NKG7", "GNLY", "KLRD1", "NCAM1"],
    "Monocyte": ["CD14", "LYZ", "S100A8", "S100A9", "FCN1"],
    "Macrophage": ["CD68", "C1QA", "C1QB", "MARCO"],
    "Dendritic cell": ["FCER1A", "CD1C", "CLEC9A", "LILRA4"],
    "Megakaryocyte": ["PPBP", "PF4", "ITGA2B"],
    "Erythrocyte": ["HBB", "HBA1", "HBA2", "GYPA"],
    "Epithelial cell": ["EPCAM", "KRT8", "KRT18"],
    "Fibroblast": ["COL1A1", "DCN", "LUM", "PDGFRB"],
    "Endothelial cell": ["PECAM1", "VWF", "CLDN5"],
}


def _marker_db_or_none():
    """The merged marker database (fetched on first use when allowed), or None."""
    from scview.core import marker_db

    try:
        return marker_db.get_db()
    except Exception as exc:  # not downloaded, download off or failed: use the built-in sets
        logger.info("marker_score: marker databases unavailable (%s); using the built-in sets", exc)
        return None


# The marker-score step's record of the marker databases its labels could not use ({source: why}, v0.97),
# and the sentence the run's result shows for it. QA round 12: CellMarker and ACT timed out on a
# closed network; the labels rested on PanglaoDB alone and the result said nothing.
MARKER_DB_UNUSED = "annotation_marker_db_unused"


# The AI step's record of marker databases its own checks (random-marker, progenitor-marker) could not
# use ({"unused": {source: why}, "used": [labels]}, v0.97). The AI's labels do not come from the
# databases, so the sentence says which checks ran on fewer sources, or did not run at all.
LLM_DB_UNUSED = "llm_marker_db_unused"


def _databases_unused(adata: ad.AnnData, db) -> tuple[dict[str, str], list[str]]:
    """({source: why} the annotate view lacks, labels of the parts used) for the AI step's checks.
    Best effort: an error here names nothing."""
    from scview.core import marker_db

    try:
        species = marker_db._species(adata, None)[0]
        used = db.labels(db.view("annotate", species)) if db is not None else []
        return marker_db.unused("annotate", species, db), used
    except Exception as exc:  # noqa: BLE001 - a caution, never a reason to fail the step
        logger.info("Marker database status for the AI checks not read: %s", exc)
        return {}, []


def llm_db_unused_text(rec: dict[str, Any]) -> str:
    """The run result's caution for marker databases the AI annotator's checks could not use."""
    unused = dict(rec.get("unused") or {})
    used = list(rec.get("used") or [])
    names = "; ".join(f"{label} ({why})" for label, why in unused.items())
    rest = (f"scView's checks of the AI labels (random-like markers, progenitor markers) used {_and(used)}"
            f"{' alone' if len(used) == 1 else ''}" if used else
            "scView's checks of the AI labels (random-like markers, progenitor markers) did not run")
    return f"Marker databases not used: {names}. So {rest}."


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def marker_db_unused_text(unused: dict[str, str], used: list[str]) -> str:
    """The run result's caution for marker databases the marker-score labels could not use."""
    names = "; ".join(f"{label} ({why})" for label, why in unused.items())
    rest = (f"the labels rest on {_and(used)}{' alone' if len(used) == 1 else ''}" if used else
            f"the labels come from scView's {len(_MARKER_SETS)} built-in marker sets instead (immune cells "
            "and a few stromal and epithelial types only)")
    return f"Marker databases not used: {names}. So {rest}."


def _annotate_marker_score(
    adata: ad.AnnData, params: PipelineParams, groupby: str, target: str
) -> dict[str, Any]:
    """Offline annotation, one cell type per cluster. Deterministic, no LLM.

    With the marker databases (PanglaoDB + CellMarker 3.0 curated rows, or 2.0 + ACT; see
    core/marker_db.py) each cluster gets the database type its top 25 markers
    over-represent most (hypergeometric against the full database set), "Unknown"
    when no type shares a marker; when the tissue is known (``annotation_tissue``, else
    the data's obs 'tissue') only types of that tissue or found in every tissue compete
    (``core/marker_tissues.py``). Without them, the 14 curated sets above are
    scored per cell and each cluster gets the highest mean. Which one ran is
    recorded in ``uns[f"{target}_markerscore_source"]`` and returned for the
    provenance."""
    if not groupby:
        raise ValueError("marker_score annotation needs a clustering; run clustering first.")
    from scview.core import marker_db

    # "builtin" is the user's choice, not a fallback: on PBMC the 14 sets named 8 of
    # Kang's 11 Leiden clusters right against the databases' 5 (fine T subtypes,
    # CD14 Mono), while the databases win elsewhere (paul15 11 of 19 against 2).
    builtin = (params.annotation_marker_sets or "databases").lower() == "builtin"
    db = None if builtin else _marker_db_or_none()
    if db is not None:
        # In a large-dataset run the database check reads stored markers only (it would
        # rank the matrix otherwise): the clustering's, for the check alone.
        key = markers_key(groupby)
        temporary = (_LARGE.get() is not None and key not in adata.uns
                     and adata.obs[groupby].dtype.name == "category")
        if temporary:
            _wilcoxon(adata, groupby, key_added=key)
        try:
            markers = marker_db._markers_for(adata, groupby)
            mapping, info = marker_db.annotate(adata, groupby, db=db, tissue=params.annotation_tissue,
                                               markers=markers)
            weak = _weak_matches(adata, mapping, markers, db, params.annotation_tissue)
        finally:
            if temporary:
                adata.uns.pop(key, None)
    else:
        weak = {}
        mapping = _marker_set_mapping(adata, groupby)
        info = {"marker_source": "built-in", "n_types": len(_MARKER_SETS),
                "chosen": builtin, "marker_sets_version": MARKER_SETS_VERSION}
    adata.obs[target] = (
        adata.obs[groupby].astype(str).map(lambda g: mapping.get(g, "Unknown")).astype("category")
    )
    adata.uns[f"{target}_markerscore_mapping"] = mapping
    adata.uns[f"{target}_markerscore_source"] = info
    logger.info("marker_score: %d clusters -> obs['%s'] (%s)", len(mapping), target, info)
    # The sources the labels could not use, said in the run's result (none when built-in was chosen)
    unused = {} if builtin else marker_db.unused("annotate", info.get("species") or "human", db)
    return {**info, **({MARKER_DB_UNUSED: unused} if unused else {}), **({WEAK_MATCH: weak} if weak else {})}


# The marker-score step's record of labelled clusters whose markers match the databases weakly
# ({cluster: {label, evidence}}, v0.97): not beating 9 of 10 random gene lists of the same size, or beating them
# by less than 10-fold (``marker_randomness.weak_match``). Their label gets ``WEAK_NOTE`` in
# <target>_qualified. QA round 12: immature excitatory neurons "Oligodendrocytes" (1e-3.3 vs a 1e-2.5
# bar) and GE progenitors "Erythroid-like and erythroid precursor cells" (1e-2.7 vs 1e-2.7), stated
# plainly. Qualified, not "Unidentified": the right label of that run (Radial glia, 1e-2.7 vs 1e-2.6)
# was as weak, so the rule tells weak evidence from strong, not wrong labels from right ones. Since v1.01
# lists of 2-9 database genes are held to the same bar (``marker_randomness.MIN_NAMED_WEAK``): QA round 13's
# "T memory cells" on a B-cell clone rested on 9 that did not beat random lists of 9.
WEAK_MATCH = "annotation_weak_marker_match"
WEAK_NOTE = "weak marker match"


def _weak_matches(adata: ad.AnnData, mapping: dict[str, str], markers: dict[str, list[str]], db,
                  tissue: str = "") -> dict[str, dict[str, str]]:
    """{cluster: {label, evidence}} for the clusters given a type whose markers match it weakly. The random-marker
    check on the annotator's own lists (every cluster's, as ``core/cluster_evidence.py`` runs it, so the
    numbers agree). Best effort: a check that fails is named in the result and qualifies nothing."""
    from scview.core import marker_randomness
    from scview.core.cluster_evidence import p_text

    if not any(lab != "Unknown" for lab in mapping.values()):
        return {}
    try:
        check = marker_randomness.check(adata, markers, db=db, tissue=tissue)
    except Exception as exc:  # noqa: BLE001 - a note only
        logger.warning("Weak-match check skipped: %s", exc, exc_info=True)
        check_skipped(CHECK_RANDOM, exc)
        return {}
    out = {}
    for g, lab in mapping.items():
        w = marker_randomness.weak_match(check, g) if lab != "Unknown" else None
        if w:
            out[str(g)] = {"label": str(lab), "evidence": (
                f"best p {p_text(w['best_log10p'])} ({w['best_type']}); 1 in 10 random lists of {w['named']} "
                f"database genes reach {p_text(w['null_cut'])}")}
    return out


def weak_match_text(weak: dict[str, dict], target: str) -> str:
    """The run result's caution for marker-score labels on a weak marker match."""
    shown = [f"{g} ({(w or {}).get('label', '?')})" for g, w in list(weak.items())[:5]]
    return (f"Weak marker match for cluster{'s' if len(weak) > 1 else ''} {', '.join(shown)}"
            f"{', ...' if len(weak) > 5 else ''}: the markers match the marker databases less than 10-fold "
            "better than 1 in 10 random gene lists of the same size do, so take these labels as a guess; "
            f"{target}_qualified marks them '({WEAK_NOTE})'.")


def _label_notes(fit: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """{cluster: note} for ``label_qualifiers.apply`` from what the annotator recorded. A cluster with
    two notes (a weak match and an absent marker) gets both, joined: "weak marker match; absent marker
    MS4A1 detected"."""
    from scview.core.label_qualifiers import type_words

    fit = fit or {}
    notes = {str(g): {"note": WEAK_NOTE, "kind": "weak_marker_match", "label": w.get("label"),
                      "evidence": w.get("evidence")}
             for g, w in (fit.get(WEAK_MATCH) or {}).items() if isinstance(w, dict)}
    notes.update({str(g): {"note": f"{type_words(w.get('best_type', ''))} markers", "kind": "immature_markers",
                           "label": w.get("label"), "evidence": w.get("evidence")}
                  for g, w in (fit.get(IMMATURE_MARKERS) or {}).items() if isinstance(w, dict)})
    for g, w in (fit.get(ABSENT_MARKER) or {}).items():
        if not isinstance(w, dict) or not w.get("note"):
            continue
        n = notes.get(str(g))
        absent = {k: w[k] for k in ("types", "genes", "shares", "evidence", "table_version") if k in w}
        if n is not None and n.get("label") in (None, w.get("label")):
            notes[str(g)] = {**n, "note": f"{n['note']}; {w['note']}", "kind": f"{n.get('kind')}+{ABSENT_KIND}",
                             "absent": absent}
        else:
            notes[str(g)] = {"note": w["note"], "kind": ABSENT_KIND, "label": w.get("label"),
                             "evidence": w.get("evidence"), "absent": absent}
    return notes


# The annotation step's record of labelled clusters in which a gene their type lacks is detected in most cells
# ({cluster: {label, types, genes, shares, note, evidence}}, v1.02; ``core/absent_markers.py``, its table
# ``absent_markers.json``). QA round 13: "Plasma cells" on switched-memory and naive B cells (MS4A1 in 97% of
# the cluster), a call no marker-database signal could tell apart. Their label gets the note in <target>_qualified;
# any annotator (marker score, CellTypist, AI) on cluster-level labels.
ABSENT_MARKER = "annotation_absent_marker"
ABSENT_KIND = "absent_marker"


def _absent_markers(adata: ad.AnnData, groupby: str, target: str) -> dict[str, dict[str, Any]]:
    """{cluster: record} for the clusters whose label an absent marker contradicts (cluster-level labels
    only). Reads a few genes: from the gene store in a large run, else ``.raw`` / X / counts. Best effort:
    a check that fails is named in the result and qualifies nothing."""
    from scview.core import absent_markers, label_qualifiers
    from scview.core.marker_db import _species

    try:
        labels = label_qualifiers.cluster_labels(adata, groupby, target)
        if not labels:
            return {}
        backend = _LARGE.get()
        if backend is not None:  # X on disk: the gene store's columns (log-normalised)
            def read(genes):
                return backend.gene_columns(genes).toarray()
            names = adata.var_names
        else:
            got = absent_markers.adata_reader(adata)
            if got is None:
                return {}
            read, names = got
        found = absent_markers.check(labels, adata.obs[groupby].astype(str).to_numpy(), read, names,
                                     _species(adata, None)[0], absent_markers.ontology_on_disk())
    except Exception as exc:  # noqa: BLE001 - a note only
        logger.warning("Absent-marker check skipped: %s", exc, exc_info=True)
        check_skipped(CHECK_ABSENT, exc)
        return {}
    return {g: {"label": e["label"], "types": e["types"], "genes": absent_markers.detected_genes(e),
                "shares": {x["gene"]: x["share"] for x in e["genes"] if x["detected"]},
                "note": absent_markers.note(e), "evidence": absent_markers.evidence(e),
                "table_version": absent_markers.version()}
            for g, e in absent_markers.contradicted(found).items()}


def absent_marker_text(found: dict[str, dict], target: str) -> str:
    """The run result's caution for labels an absent marker contradicts."""
    from scview.core.absent_markers import MIN_SHARE

    shown = [f"{g} ({(w or {}).get('label', '?')}: {(w or {}).get('evidence', '')})" for g, w in list(found.items())[:5]]
    return (f"Absent marker detected for cluster{'s' if len(found) > 1 else ''} {'; '.join(shown)}"
            f"{'; ...' if len(found) > 5 else ''}. A gene the named type lacks is in at least "
            f"{round(100 * MIN_SHARE)}% of the cluster's cells, so the cluster may be another type or a mixture; "
            f"{target}_qualified marks it '(absent marker ... detected)'.")


def _marker_set_mapping(adata: ad.AnnData, groupby: str) -> dict[str, str]:
    """Score the built-in marker sets per cell; each cluster -> the set with the top mean."""
    upper = {str(g).upper(): str(g) for g in adata.var_names}
    score_cols: dict[str, str] = {}
    try:
        for ct, genes in _MARKER_SETS.items():
            present = [upper[g.upper()] for g in genes if g.upper() in upper]
            if len(present) < 2:
                continue
            key = f"_ms__{ct}"
            _score_genes(adata, present, score_name=key, ctrl_size=min(50, adata.n_vars - 1))
            score_cols[ct] = key
        if not score_cols:
            raise ValueError("None of the marker-set genes are present in this dataset.")
        inv = {v: k for k, v in score_cols.items()}
        means = adata.obs.groupby(groupby, observed=True)[list(score_cols.values())].mean()
        return {str(idx): inv[means.loc[idx].idxmax()] for idx in means.index}
    finally:
        adata.obs.drop(columns=[k for k in score_cols.values() if k in adata.obs.columns], inplace=True)


def _run_cell_type_annotation(
    adata: ad.AnnData, params: PipelineParams
) -> dict[str, Any] | None:
    """Annotate cell types per cluster, writing a reviewable obs[target] column.

    Methods: 'llm' (LLM-from-markers, tissue-agnostic, default), 'celltypist'
    (reference-based, tissue-specific model), and 'marker_score' (offline curated
    marker scoring). See docs/CELLTYPE_ANNOTATION.md.
    """
    try:  # never a silent fallback: the routes refuse this first (422), a run that got past them skips
        method, fell_back = annotation_method_plan(params)
    except AnnotationMethodError as e:
        raise StepSkipped(str(e)) from e
    groupby = _resolve_annotation_groupby(adata, params)
    target = resolve_annotation_target(adata, params)
    check_annotation_target(adata, target, params.annotation_overwrite)
    if fell_back:
        logger.warning("Annotation: %s", fell_back)

    skipped: dict[str, str] = {}
    held = _CHECKS_SKIPPED.set(skipped)
    try:
        return _annotate(adata, params, method, fell_back, groupby, target, skipped)
    finally:
        _CHECKS_SKIPPED.reset(held)


def _annotate(adata: ad.AnnData, params: PipelineParams, method: str, fell_back: str | None,
              groupby: str, target: str, skipped: dict[str, str]) -> dict[str, Any]:
    """``_run_cell_type_annotation`` once the method, clustering and column are settled;
    ``skipped`` fills with the checks that could not run (``check_skipped``)."""
    fit: dict[str, Any] | None = None
    if method == "celltypist":
        fit = _annotate_celltypist(adata, params, groupby, target)
    elif method == "llm":
        fit = _annotate_llm(adata, params, groupby, target)
    elif method == "marker_score":
        fit = _annotate_marker_score(adata, params, groupby, target)
    else:
        raise ValueError(
            f"Unknown annotation method '{method}' (expected celltypist | llm | marker_score)."
        )
    if method != "llm":  # an earlier LLM run's CL ids named other labels
        from scview.core.cell_ontology import annotator_key

        adata.uns.pop(annotator_key(target), None)
    if method != "celltypist":
        from scview.core.annotation_confidence import drop_reference_probabilities
        from scview.core.celltypist_fit import drop_run

        drop_reference_probabilities(adata, target)  # an earlier CellTypist run's
        drop_run(adata, target)

    # Marker genes for the new column, so enrichment and the marker plots can use it
    # straight away. The default rank_genes_groups stays on the clustering.
    _markers_for_column(adata, target)
    # A gene the labelled type lacks, in most of the cluster's cells (core/absent_markers.py, v1.02)
    if groupby and (absent := _absent_markers(adata, groupby, target)):
        fit = {**(fit or {}), ABSENT_MARKER: absent}
    # A shared or mixture label gets the genes that set its cluster apart, in
    # <target>_qualified beside it (core/label_qualifiers.py).
    from scview.core import label_qualifiers

    backend = _LARGE.get()  # a large run: the matrix the markers were ranked on, read by blocks
    qual = label_qualifiers.apply(adata, groupby, target,
                                  matrix=backend.ranked_matrix(adata) if backend is not None else None,
                                  on_failure=lambda exc: check_skipped(CHECK_QUALIFIERS, exc),
                                  notes=_label_notes(fit)) if groupby else {}
    if not groupby:
        label_qualifiers.drop(adata, target)
    # Recorded with the step: the column written (so a later run may write it again), the
    # model's species and gene overlap (CellTypist only).
    # The method that ran is the one recorded (History, replay script, methods text), with the one asked.
    ran = {"annotation_method": method, "annotation_method_requested": params.annotation_method,
           "annotation_fallback_note": fell_back} if fell_back else {}
    return {**{k: v for k, v in (fit or {}).items() if k != "model"}, **qual, **ran,
            **({CHECKS_SKIPPED: dict(skipped)} if skipped else {}),
            "annotation_target": target,
            **({"annotation_overwrite": True} if params.annotation_overwrite else {})}


def drop_enrichment_cache(adata: ad.AnnData, col: str) -> None:
    """Forget cached enrichment for a column whose markers or groups changed.

    The cache is keyed by column and group name only, so after re-annotation or
    new markers a surviving label would otherwise be served its old result.
    """
    for prefix in (enrichment_prefix(col), meta_prefix(col)):
        for k in [k for k in adata.uns if isinstance(k, str) and k.startswith(prefix)]:
            del adata.uns[k]


def _markers_for_column(adata: ad.AnnData, col: str) -> None:
    """Store wilcoxon markers for one obs column under rank_genes_groups__{col}.
    Best effort: a failure is logged and leaves the column without markers."""
    if col not in adata.obs.columns or not 2 <= adata.obs[col].nunique() <= 100:
        return
    try:
        if adata.obs[col].dtype.name != "category":
            adata.obs[col] = adata.obs[col].astype(str).astype("category")
        _wilcoxon(adata, col, key_added=markers_key(col))
        _attach_specificity(adata, adata.uns[markers_key(col)], col)
        drop_enrichment_cache(adata, col)
    except Exception as exc:
        logger.warning("Markers for '%s' failed: %s", col, exc)


# Map step names to their runner functions
_STEP_RUNNERS: dict[str, Any] = {
    "reset_to_counts": _run_reset_to_counts,
    "qc_metrics": _run_qc_metrics,
    "doublet_detection": _run_doublet_detection,
    "filtering": _run_filtering,
    "ambient_correction": _run_ambient_correction,
    "normalization": _run_normalization,
    "log_transform": _run_log_transform,
    "highly_variable_genes": _run_hvg,
    "scaling": _run_scaling,
    "pca": _run_pca,
    "uncorrected_embedding": _run_uncorrected_embedding,
    "batch_correction": _run_batch_correction,
    "neighbors": _run_neighbors,
    "clustering": _run_clustering,
    "embeddings": _run_embeddings,
    "marker_genes": _run_marker_genes,
    "enrichment": _run_enrichment,
    "cell_cycle": _run_cell_cycle,
    "dissociation_stress": _run_dissociation_stress,
    "cell_type_annotation": _run_cell_type_annotation,
}

# Steps that return a new AnnData object (instead of modifying in-place), alone or
# with a dict of what to record (see _new_adata)
_STEPS_RETURNING_ADATA = {"filtering", "reset_to_counts"}


def _new_adata(step_name: str, ret: Any) -> tuple[ad.AnnData | None, Any]:
    """(the step's new AnnData or None, what to record) from a runner's return."""
    if step_name not in _STEPS_RETURNING_ADATA:
        return None, ret
    if isinstance(ret, tuple) and len(ret) == 2 and isinstance(ret[0], ad.AnnData):
        return ret
    return (ret, None) if isinstance(ret, ad.AnnData) else (None, ret)


# The doublet step's tool by the detectors it ran (doublets.METHODS).
_DOUBLET_TOOLS = {
    "scdblfinder-style": "scview scDblFinder-style classifier (per capture channel)",
    "both": "scanpy.pp.scrublet + scview scDblFinder-style classifier (per capture channel)",
}

# The batch-correction step's tool by method (core/batch_methods.py).
_BATCH_TOOLS = {
    "harmony": "harmonypy (Harmony on the PCA)",
    "scanorama": "scview Scanorama port (= scanorama 1.7.4 assemble, exact neighbours)",
    "bbknn": "scview BBKNN port (= bbknn 1.6.0, cKDTree; replaces the neighbour graph)",
}

# step -> (human tool label, PipelineParams fields worth recording)
_STEP_PROVENANCE: dict[str, tuple[str, tuple[str, ...]]] = {
    "reset_to_counts": ("scview.reset_to_counts", ()),
    "qc_metrics": ("scanpy.pp.calculate_qc_metrics", ()),
    "doublet_detection": ("scanpy.pp.scrublet (per capture channel)",
                          ("doublet_method", "expected_doublet_rate", "doublet_channel_key")),
    # The mode's own params (fixed cut-offs, or k and per-sample thresholds) come
    # back from the step itself.
    "filtering": ("scview.qc_filter + scanpy.pp.filter_genes",
                  ("qc_threshold_mode", "min_cells", "max_pct_mt", "drop_doublets")),
    # Each sample's rho, its source and the raw matrices come back from the step.
    "ambient_correction": ("scview.ambient (SoupX-style subtraction per cell)", ("ambient_rho",)),
    "normalization": ("scanpy.pp.normalize_total", ("target_sum", "normalization_method")),
    "log_transform": ("scanpy.pp.log1p", ()),
    "highly_variable_genes": ("scanpy.pp.highly_variable_genes",
                              ("n_top_genes", "hvg_flavor", "hvg_batch_key",
                               "normalization_method", "hvg_exclude_receptor")),
    "scaling": ("scanpy.pp.scale", ("normalization_method", "regress_out")),
    "pca": ("scanpy.pp.pca", ("n_comps",)),
    "uncorrected_embedding": ("scanpy.tl.umap (uncorrected PCA)", ("n_neighbors", "umap_min_dist")),
    "batch_correction": ("scview.batch_correction", ("batch_key", "batch_method")),
    "neighbors": ("scanpy.pp.neighbors", ("n_neighbors", "n_comps", "neighbors_use_rep")),
    "clustering": ("scanpy.tl.leiden/louvain", ("clustering_method", "clustering_resolution")),
    "embeddings": ("scanpy.tl.umap", ("umap_min_dist", "umap_3d")),
    "marker_genes": ("scanpy.tl.rank_genes_groups", ("marker_columns",)),
    "enrichment": ("scview.enrichment",
                   ("enrichment_columns", "enrichment_n_genes", "enrichment_collections")),
    "cell_cycle": ("scanpy.tl.score_genes_cell_cycle", ()),
    "dissociation_stress": ("scanpy.tl.score_genes (van den Brink 2017 dissociation genes)", ()),
    "cell_type_annotation": ("scview.cell_type_annotation",
                             ("annotation_method", "celltypist_model", "annotation_llm_model",
                              "annotation_tissue", "annotation_marker_sets", "annotation_groupby",
                              "annotation_target")),
}


# What those steps run instead when Pearson residuals are chosen.
_PEARSON_TOOLS = {
    "highly_variable_genes": "scanpy.experimental.pp.highly_variable_genes (pearson_residuals)",
    "scaling": "analytic Pearson residuals (scanpy.experimental.pp.normalize_pearson_residuals)",
}


def _note_caution(result: PipelineResult, step: str, ret: Any) -> None:
    """A step's recorded note the run's result shows beside it (``PipelineResult.cautions``)."""
    if isinstance(ret, dict) and (ret.get("annotation_fallback_note") or ret.get(CHECKS_SKIPPED)
                                  or ret.get(CNV_SUGGEST) or ret.get(MARKER_DB_UNUSED) or ret.get(WEAK_MATCH)
                                  or ret.get(IMMATURE_MARKERS) or ret.get(LLM_DB_UNUSED)
                                  or ret.get(ABSENT_MARKER)):
        parts = [str(ret["annotation_fallback_note"])] if ret.get("annotation_fallback_note") else []
        if ret.get(MARKER_DB_UNUSED):  # marker-score labels made without some of the databases
            parts.append(marker_db_unused_text(dict(ret[MARKER_DB_UNUSED]), list(ret.get("databases") or [])))
        if ret.get(WEAK_MATCH):  # marker-score labels on a weak marker match
            target = str(ret.get("annotation_target") or "cell_type")
            parts.append(weak_match_text(dict(ret[WEAK_MATCH]), target))
        if ret.get(ABSENT_MARKER):  # labels whose type lacks a gene most of the cluster's cells have
            parts.append(absent_marker_text(dict(ret[ABSENT_MARKER]), str(ret.get("annotation_target") or "cell_type")))
        if ret.get(IMMATURE_MARKERS):  # AI labels of a mature type on markers of a progenitor type
            parts.append(immature_text(dict(ret[IMMATURE_MARKERS]),
                                       str(ret.get("annotation_target") or "cell_type")))
        if ret.get(LLM_DB_UNUSED):  # the AI annotator's checks made without some of the databases
            parts.append(llm_db_unused_text(dict(ret[LLM_DB_UNUSED])))
        if ret.get(CHECKS_SKIPPED):  # the annotator's own checks that could not run
            parts.append(checks_skipped_text(ret[CHECKS_SKIPPED]))
        if ret.get(CNV_SUGGEST):  # a cancer dataset annotated by the AI without a copy-number result
            parts.append(str(ret[CNV_SUGGEST]))
        result.cautions[step] = " ".join(parts)
    if step == "qc_metrics" and isinstance(ret, dict) and ret.get("input"):
        result.cautions[step] = qc_input_note(str(ret["input"]))
    if step == "highly_variable_genes" and isinstance(ret, dict) and ret.get("receptor_genes_variable"):
        # Receptor genes kept and chosen: B / T cells may cluster by clone (QA round 13)
        result.cautions[step] = receptor_genes.step_text(ret)
    if isinstance(ret, dict) and (ret.get("qc_nuclei_note") or ret.get("from_original")):
        if ret.get("from_original"):  # reset from the original upload: the cells it brought back
            text = (f"Started from the {ret.get('n_original', 0):,} cells as uploaded "
                    f"({ret.get('n_before', 0):,} before). " + str(ret.get("note") or "")).strip()
        else:
            text = str(ret["qc_nuclei_note"])
        result.cautions[step] = text


def _record_pipeline_step(
    adata: ad.AnnData, step_name: str, params: PipelineParams, ret: Any = None,
    resources: dict[str, Any] | None = None,
) -> None:
    """Append a provenance entry for a completed step. Never raises.

    A runner that returns a dict adds it to the recorded params: what the step
    found rather than was told (the species, how many signature genes it had).
    ``resources`` (the step's seconds and sampled peak memory, from a watched
    run) is kept beside the params, not in them, so replay ignores it."""
    tool, keys = _STEP_PROVENANCE.get(step_name, (f"scview.{step_name}", ()))
    if step_name == "doublet_detection" and isinstance(ret, dict):
        tool = _DOUBLET_TOOLS.get(ret.get("doublet_method"), tool)
    if step_name == "batch_correction":
        tool = _BATCH_TOOLS.get(params.batch_method, tool)
    if step_name == "neighbors" and isinstance(ret, dict) and ret.get("kept"):
        tool = "BBKNN graph from batch correction (kept)"
    if params.normalization_method == "pearson_residuals":
        tool = _PEARSON_TOOLS.get(step_name, tool)
    try:
        recorded = {k: getattr(params, k) for k in keys}
        if isinstance(ret, dict):
            recorded.update(ret)
        provenance.record_step(adata, step=step_name, tool=tool, params=recorded,
                               resources=resources)
    except Exception as e:  # provenance must never break the pipeline
        logger.warning("Could not record provenance for step '%s': %s", step_name, e)


def _finalize_current(adata: ad.AnnData, params: PipelineParams, steps_run: list[str],
                      result: PipelineResult | None = None) -> None:
    """Update the denormalised ``current`` state summary after a pipeline run. With
    ``result``: how the run ended (``last_run``), and, when it removed stale results
    (``result.cleared``), the summary of what is left, emptied where nothing is."""
    try:
        ran = set(steps_run)
        cleared = result.cleared if result is not None else {}
        current: dict[str, Any] = {}
        if result is not None:
            current["last_run"] = {"status": result.status, "failed": sorted(result.errors),
                                   "skipped": list(result.steps_skipped)}
        if "normalization" in ran:
            current["normalized"] = True
        if "log_transform" in ran:
            current["log1p"] = True
        if "scaling" in ran:
            current["scaled"] = True
        elif scaling.PLAN_KEY in cleared.get("uns", []):
            current["scaled"] = False
        if ran & {"highly_variable_genes", "scaling"}:
            # What X and the variable genes came from: z-scored log values or residuals.
            current["normalization_method"] = params.normalization_method
        if "pca" in ran or "X_pca" in adata.obsm:
            current["pca"] = True
        elif "X_pca" in cleared.get("obsm", []):
            current["pca"] = False
        embs = sorted(k for k in adata.obsm.keys() if k.startswith("X_"))
        if embs or cleared:
            current["embeddings"] = embs
        active = adata.uns.get("scview_active_clustering")
        if not active and "scview_active_clustering" in cleared.get("uns", []):
            current["clustering"] = None  # stale: the clustering stopped being active
        if active and "clustering" in ran:
            current["clustering"] = {
                "column": active,
                "method": params.clustering_method,
                "resolution": params.clustering_resolution,
            }
            if params.clustering_method == "leiden":  # what re-clustering follows
                current["clustering"]["leiden_iterations"] = int(params.leiden_iterations)
        elif active:
            # Clustering did not run, so params.clustering_* are just defaults: keep
            # what the run that made the column recorded.
            recorded = provenance.read_provenance(adata)["current"].get("clustering") or {}
            if recorded.get("column") != active:
                current["clustering"] = {"column": active}
        markers_for = sorted(
            c for c in (markers_column(k) for k in adata.uns) if c is not None
        )
        if markers_for or cleared:
            current["markers_for"] = markers_for
        enr_for = sorted(
            {c for c in (enrichment_column(k) for k in adata.uns) if c is not None}
        )
        if enr_for or cleared:
            current["enrichment_for"] = enr_for
        anchors = []
        if "counts" in adata.layers:
            anchors.append("counts")
        if adata.raw is not None:
            anchors.append("lognorm")  # pre-scaling state stored in adata.raw
        if anchors:
            current["anchors"] = anchors
        if current:
            provenance.set_current(adata, **current)
    except Exception as e:
        logger.warning("Could not finalise provenance state: %s", e)


def _step_scope(control: RunControl | None, step: str):
    """Times and watches the step when the run is watched (``RunControl.step``)."""
    return control.step(step) if control is not None else contextlib.nullcontext()


def _step_resources(control: RunControl | None, step: str) -> dict[str, Any] | None:
    return control.watchdog.steps.get(step) if control is not None else None


def _unknown_requested(steps: list[str]) -> list[str]:
    unknown = list(dict.fromkeys(s for s in steps if s not in ALL_STEPS))
    if unknown:
        logger.warning("Unknown steps ignored: %s", unknown)
    return unknown


def _halted(result: PipelineResult, halt: tuple[str, str]) -> None:
    result.status, result.stop_reason = halt
    logger.info("Run %s: %s", result.status, result.stop_reason)


def _cancelled_during(result: PipelineResult, step: str) -> None:
    _halted(result, ("cancelled", cancelled_reason("during", step)))


# How a run ended when it is saved (the others save nothing).
SAVED_STATUSES = ("complete", step_failures.FINISHED_WITH_ERRORS)


def _new_outcome(adata: ad.AnnData, ordered_steps: list[str],
                 params: PipelineParams) -> step_failures.Outcome:
    active = adata.uns.get("scview_active_clustering")
    return step_failures.Outcome(list(ordered_steps), params,
                                 active_before=active if isinstance(active, str) else None)


def _skip_if_blocked(adata: ad.AnnData, result: PipelineResult, outcome: step_failures.Outcome,
                     step: str) -> str | None:
    """When a step ``step`` needs failed: record it as skipped, remove its stale results,
    and return the failed step's name (None: it runs)."""
    because = outcome.blocked_by(step)
    if because is None:
        return None
    outcome.skipped[step] = because
    result.steps_skipped.append(step)
    result.skipped[step] = because
    step_failures.settle(adata, step, outcome)
    logger.info("Step '%s' skipped: it needs '%s', which failed", step, because)
    return because


def _step_failed(adata: ad.AnnData, result: PipelineResult, outcome: step_failures.Outcome,
                 step: str, error: str) -> None:
    logger.error("Step '%s' failed: %s", step, error)
    result.errors[step] = error
    outcome.failed[step] = error
    step_failures.settle(adata, step, outcome)


def _end_status(result: PipelineResult, outcome: step_failures.Outcome) -> None:
    """A run that reached its end with a failed step finished with errors."""
    if result.status == "complete" and outcome.any:
        result.status = step_failures.FINISHED_WITH_ERRORS
    result.cleared = {k: list(v) for k, v in outcome.cleared.items() if v}


def _record_errors(adata: ad.AnnData, result: PipelineResult,
                   outcome: step_failures.Outcome | None) -> None:
    """The run's failed and skipped steps (and the stale results removed) in provenance,
    after its steps: ``run_errors``, which the replay script follows. Never raises."""
    if outcome is None or result.status != step_failures.FINISHED_WITH_ERRORS:
        return
    try:
        provenance.record_step(adata, step="run_errors", tool="scview pipeline",
                               params=outcome.record())
    except Exception as e:  # provenance must never break the pipeline
        logger.warning("Could not record the run's errors in provenance: %s", e)


def _finish_run(
    adata: ad.AnnData,
    params: PipelineParams,
    result: PipelineResult,
    t0: float,
    output_path: str | None,
    control: RunControl | None,
    outcome: step_failures.Outcome | None = None,
    write: Callable[[ad.AnnData, str], None] | None = None,
) -> None:
    """Finalise and save a run that reached its end, also one that finished with
    errors (what ran is saved; ``run_errors`` in provenance lists what did not). A
    cancelled run, or one the pre-step check stopped, saves nothing: a reprocess or
    re-filter stopped halfway would otherwise replace the dataset with a
    half-processed one (reset to counts, not yet normalised). The dataset reopens as
    it was before the run.

    The file is written beside the derived file and then swapped in, so a backend
    killed mid-write (out of memory) leaves the previous file whole. ``write(adata,
    path)`` writes it (default: ``adata.write_h5ad``, gzip); a run on the dataset without
    its matrices (``large_run.run_light``) copies them from its file instead."""
    if outcome is not None:
        step_failures.settle_unrun(adata, outcome)  # markers of a column clustered again
        _end_status(result, outcome)
    if result.status in SAVED_STATUSES and control is not None and control.cancelled:
        # Cancelled after the last step ended but before the save.
        _halted(result, ("cancelled", cancelled_reason("before", "saving")))
    save = result.status in SAVED_STATUSES
    if save:
        _record_errors(adata, result, outcome)
        _finalize_current(adata, params, result.steps_run, result)
    result.elapsed_seconds = round(time.time() - t0, 2)
    write_s = None
    if output_path and save:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        tw = time.time()
        partial = output_path + ".partial"
        uns_history.before_save(output_path, adata)  # markers / enrichment this run replaced
        try:
            if write is None:
                adata.write_h5ad(partial, compression="gzip")
            else:
                write(adata, partial)
            os.replace(partial, output_path)
        except BaseException as e:
            Path(partial).unlink(missing_ok=True)
            if isinstance(e, Exception) and not isinstance(e, (MemoryError, OSError, RunSaveError)):
                raise _save_failed(e) from e  # not a bare "Incompatible object (Dataset) already exists"
            raise
        write_s = round(time.time() - tw, 2)
        result.output_path = output_path
        logger.info("Saved processed dataset to %s", output_path)
    if control is not None:
        result.resources = {**control.watchdog.summary(), "write_s": write_s}


def widen_half(adata: ad.AnnData) -> None:
    """Store float16 matrices (X, layers, .raw) as float32, in place, before any step.

    A published h5ad saved in half precision (infercnvpy's maynard2020_3k) overflows in
    expm1 (65,504 is float16's largest value: highly variable genes raised "infinity")
    and scanpy's numba kernels refuse it ("float16"). scipy.sparse has no float16, so
    only dense arrays can hold it."""
    def wide(m):
        return m.astype(np.float32) if isinstance(m, np.ndarray) and m.dtype == np.float16 else None

    if (w := wide(adata.X)) is not None:
        adata.X = w
        logger.info("X stored as float32 (was float16)")
    for key in list(adata.layers.keys()):
        if (w := wide(adata.layers[key])) is not None:
            adata.layers[key] = w
            logger.info("layers[%r] stored as float32 (was float16)", key)
    if adata.raw is not None and (w := wide(adata.raw.X)) is not None:
        adata.raw = ad.AnnData(X=w, obs=adata.obs[[]], var=adata.raw.var.copy())
        logger.info(".raw stored as float32 (was float16)")


def run_pipeline(
    adata: ad.AnnData,
    steps: list[str],
    params: PipelineParams | None = None,
    output_path: str | None = None,
    control: RunControl | None = None,
    write: Callable[[ad.AnnData, str], None] | None = None,
) -> tuple[ad.AnnData, PipelineResult]:
    """Run a subset of preprocessing steps on the AnnData object.

    Parameters
    ----------
    adata
        The AnnData object to process (modified in-place where possible).
    steps
        List of step keys to execute (see ALL_STEPS).
    params
        Pipeline parameters. Defaults are used if None.
    output_path
        If provided, save the processed AnnData to this path.
    control
        Checked before each step (cancel, the pre-step hook) and times and
        watches each step (``core/run_watchdog.py``). None: neither.
    write
        Writes the saved file (``_finish_run``); None: ``write_h5ad``.

    A step that fails skips the steps that need it (``core/step_failures.py``); the
    others run, and the run is saved with status "finished_with_errors".

    Returns
    -------
    Tuple of (processed AnnData, PipelineResult).
    """
    if params is None:
        params = PipelineParams()
    params = targeted_panel.for_run(adata, params)

    # Fix common pandas conflict: obs.index.name clashes with a column name.
    # This happens when e.g. index is named 'cell_id' and a 'cell_id' column
    # also exists with different values. Rename the index to avoid the error.
    widen_half(adata)
    if adata.obs.index.name is not None and adata.obs.index.name in adata.obs.columns:
        logger.warning(
            "obs.index.name '%s' conflicts with a column of the same name; "
            "renaming index to avoid pandas error.",
            adata.obs.index.name,
        )
        adata.obs.index.name = None

    result = PipelineResult()
    t0 = time.time()

    # Ensure steps are in canonical order
    ordered_steps = [s for s in ALL_STEPS if s in steps]
    result.unknown_steps = _unknown_requested(steps)
    outcome = _new_outcome(adata, ordered_steps, params)

    for step_name in ordered_steps:
        runner = _STEP_RUNNERS[step_name]
        # A step that needs a failed one is skipped; the others still run.
        if _skip_if_blocked(adata, result, outcome, step_name) is not None:
            continue
        halt = control.halt_before(step_name, adata, params) if control is not None else None
        if halt is not None:
            _halted(result, halt)
            break

        try:
            logger.info("Running step: %s", step_name)
            with _step_scope(control, step_name):
                ret = runner(adata, params)
            # Some steps return a new AnnData object
            new, ret = _new_adata(step_name, ret)
            if new is not None:
                provenance.carry(adata, new)  # keep history across the new object
                adata = new
            result.steps_run.append(step_name)
            outcome.succeeded.append(step_name)
            _note_caution(result, step_name, ret)
            _record_pipeline_step(adata, step_name, params, ret,
                                  _step_resources(control, step_name))
        except StepSkipped as e:
            logger.info("Step '%s' skipped: %s", step_name, e)
            result.notes[step_name] = str(e)
            record_skip(adata, step_name, e)
        except Exception as e:
            if control is not None and control.cancelled:  # e.g. its Leiden child was ended
                _cancelled_during(result, step_name)
                break
            _step_failed(adata, result, outcome, step_name, str(e))

    _finish_run(adata, params, result, t0, output_path, control, outcome, write)
    return adata, result


def run_pipeline_streamed(
    adata: ad.AnnData,
    steps: list[str],
    params: PipelineParams | None = None,
    output_path: str | None = None,
    control: RunControl | None = None,
    write: Callable[[ad.AnnData, str], None] | None = None,
) -> Generator[tuple[str, dict[str, Any]], None, tuple[ad.AnnData, PipelineResult]]:
    """Run preprocessing steps, yielding progress events after each step.

    ``control`` as in ``run_pipeline``; a streamed run also stops between the
    substeps of marker genes and enrichment when cancelled.

    Yields
    ------
    Tuples of (event_type, event_data) where event_type is one of:
      "step_start", "step_done", "step_error", "step_skipped" (a step not run because
      one it needs failed: ``skipped_event``), "substep", "complete". The "complete"
      data is the result, with ``status`` complete | finished_with_errors | stopped |
      cancelled.
    """
    if params is None:
        params = PipelineParams()
    params = targeted_panel.for_run(adata, params)

    widen_half(adata)
    if adata.obs.index.name is not None and adata.obs.index.name in adata.obs.columns:
        adata.obs.index.name = None

    result = PipelineResult()
    t0 = time.time()

    ordered_steps = [s for s in ALL_STEPS if s in steps]
    total = len(ordered_steps)
    result.unknown_steps = _unknown_requested(steps)
    outcome = _new_outcome(adata, ordered_steps, params)

    # Runners that accept a substep progress callback (3rd arg)
    _SUBSTEP_RUNNERS = {"marker_genes", "enrichment"}
    _SENTINEL = object()  # marks thread completion

    for idx, step_name in enumerate(ordered_steps):
        runner = _STEP_RUNNERS[step_name]
        because = _skip_if_blocked(adata, result, outcome, step_name)
        if because is not None:
            yield ("step_skipped", skipped_event(step_name, idx, total, because))
            continue
        halt = control.halt_before(step_name, adata, params) if control is not None else None
        if halt is not None:
            _halted(result, halt)
            break

        yield ("step_start", {"step": step_name, "index": idx, "total": total})
        step_t0 = time.time()

        try:
            with _step_scope(control, step_name):
                if step_name in _SUBSTEP_RUNNERS:
                    # Run in a thread so substep events can stream in real-time
                    q: queue.Queue = queue.Queue()
                    exc_holder: list[Exception] = []
                    ret_holder: list[Any] = [None]

                    def _substep_cb(msg: str, current: int, sub_total: int) -> None:
                        if control is not None and control.cancelled:
                            raise RunCancelled()  # ends the step between substeps
                        q.put({"message": msg, "current": current, "total": sub_total})

                    def _run_in_thread(r=runner, a=adata, p=params, cb=_substep_cb):
                        try:
                            ret_holder[0] = r(a, p, cb)
                        except Exception as e:
                            exc_holder.append(e)
                        finally:
                            q.put(_SENTINEL)

                    t = threading.Thread(target=_run_in_thread, daemon=True)
                    t.start()

                    # Drain substep events from the queue while thread runs. If the
                    # consumer stops at a substep, still wait for the step's thread:
                    # whoever runs this generator owns the dataset until it returns.
                    try:
                        while True:
                            item = q.get()
                            if item is _SENTINEL:
                                break
                            yield ("substep", {"step": step_name, **item})
                    finally:
                        t.join()
                    if exc_holder:
                        raise exc_holder[0]
                    ret = ret_holder[0]
                else:
                    ret = runner(adata, params)

            new, ret = _new_adata(step_name, ret)
            if new is not None:
                provenance.carry(adata, new)  # keep history across the new object
                adata = new
            result.steps_run.append(step_name)
            outcome.succeeded.append(step_name)
            _note_caution(result, step_name, ret)
            _record_pipeline_step(adata, step_name, params, ret,
                                  _step_resources(control, step_name))
            elapsed = round(time.time() - step_t0, 2)
            yield ("step_done", {"step": step_name, "index": idx, "elapsed": elapsed})
        except StepSkipped as e:
            logger.info("Step '%s' skipped: %s", step_name, e)
            result.notes[step_name] = str(e)
            record_skip(adata, step_name, e)
            yield ("step_done", {"step": step_name, "index": idx, "skipped": True,
                                 "note": str(e), "elapsed": round(time.time() - step_t0, 2)})
        except Exception as e:
            if control is not None and control.cancelled:  # its Leiden child ended, or a substep
                _cancelled_during(result, step_name)
                break
            _step_failed(adata, result, outcome, step_name, str(e))
            yield ("step_error", {"step": step_name, "index": idx, "error": str(e)})

    _finish_run(adata, params, result, t0, output_path, control, outcome, write)
    yield ("complete", result.to_dict())

    return adata, result


def skipped_event(step: str, index: int, total: int, because: str) -> dict[str, Any]:
    """The ``step_skipped`` event of a step not run because ``because`` failed."""
    return {"step": step, "index": index, "total": total, "because": because,
            "reason": step_failures.skip_reason(step, because)}
