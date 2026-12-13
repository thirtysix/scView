"""Sub-clustering one group on its own graph.

A cluster that mixes two cell types at the dataset-wide resolution (on Kang,
CD8 T cells and NK cells share one Leiden cluster at 0.5) often separates once
its own cells get their own variable genes, PCA and neighbour graph: genes that
vary within the group are swamped by the dataset-wide differences otherwise.
Raising the global resolution instead splits every other cluster too.

The result goes into ``<column>_sub``: a copy of the column in which the group
is replaced by ``<group>.0``, ``<group>.1``, ... (numbered by size). Splitting
another group of the same column, or the same group again, edits that column.
"""

from __future__ import annotations

import logging
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from scview.core import column_values, leiden, memory_budget, provenance, receptor_genes
from scview.core.obs_writes import forget_column_results

logger = logging.getLogger(__name__)

MIN_CELLS = 30
DEFAULT_RESOLUTION = 0.5
MIN_RESOLUTION, MAX_RESOLUTION = 0.01, 5.0
N_TOP_GENES = 2000
N_PCS = 30
N_NEIGHBORS = 15

# What works when the group's rows and work do not fit beside the open datasets (an older
# file: when its read-in does not) (``more_memory_advice``'s alternative, after "or"): a new
# dataset holds only the group's cells. As ``hvg_sensitivity.SUBSET_WAY``.
SUBSET_ALTERNATIVE = ("make a dataset of that group first (Unified View > New dataset…, or the "
                      "MCP tool subset_dataset) and cluster it there")
SEED = 0


class SubclusterError(ValueError):
    """A request that can't be served (too few cells, unknown group): a 400."""


def target_column(column: str) -> str:
    return column if column.endswith("_sub") else f"{column}_sub"


def _sources(adata: ad.AnnData) -> list[tuple[Any, pd.Index]]:
    """The matrices ``_log_expression`` tries, in its order, each with its genes' names:
    the counts layer alone when the dataset keeps one, else .raw (if any), then X."""
    if "counts" in adata.layers:
        return [(adata.layers["counts"], adata.var_names)]
    raw = [(adata.raw.X, adata.raw.var_names)] if adata.raw is not None else []
    return [*raw, (adata.X, adata.var_names)]


def _log_expression(adata: ad.AnnData, mask: np.ndarray) -> ad.AnnData:
    """The group's cells, log-normalised, all genes: from counts when the dataset
    keeps them, else .raw or X when they hold log-normalised values.

    Of a dataset opened from disk (backed) only the group's rows are read, in blocks
    (``working_copy.read_rows_in_blocks``): the same matrix as a slice of the dataset in
    memory, so the sub-clusters are the same, and a 709k-cell atlas that cannot be read
    in gives up a 30k-cell group."""
    import scanpy as sc

    from scview.core.pipeline import looks_like_counts
    from scview.core.working_copy import read_rows_in_blocks

    for X, names in _sources(adata):
        X = read_rows_in_blocks(X, mask)
        counts = "counts" in adata.layers or looks_like_counts(X)
        if not counts and float(X.min()) < 0:  # scaled data has negatives: the next source
            continue
        # The rows are this call's own (a slice by a mask or a read from the file, never the
        # dataset's matrix): float32 rows are normalised where they are, and the AnnData
        # alone holds them, so a step that makes a new matrix lets the old one go. A second
        # copy stood beside them until this function returned, and on a first run through
        # the variable genes too: a compile's leftover frames keep their callers' variables
        # until a collection (a 47k-cell group rose 3,443 MiB with 3,288 reserved).
        sub = ad.AnnData(X=X.astype(np.float32, copy=False), var=pd.DataFrame(index=names))
        del X
        if counts:
            sc.pp.normalize_total(sub, target_sum=1e4)
            sc.pp.log1p(sub)
        return sub
    raise SubclusterError(
        "Sub-clustering needs counts or log-normalised expression; this dataset only has "
        "scaled values. Re-run the pipeline from the counts."
    )


def _ordered_categories(base: pd.Series, group: str, new: list[str]) -> list[str]:
    """The column's own order, with the group (or its earlier split) replaced
    in place by its new sub-clusters."""
    cats = list(base.cat.categories) if hasattr(base, "cat") else sorted(base.dropna().unique())
    out: list[str] = []
    for c in map(str, cats):
        if c == group or c.startswith(f"{group}."):
            if new[0] not in out:
                out.extend(new)
        else:
            out.append(c)
    return out + [c for c in new if c not in out]


def check_request(adata: ad.AnnData, column: str, group: str,
                  resolution: float = DEFAULT_RESOLUTION) -> np.ndarray:
    """The group's cells, or ``SubclusterError`` for a request that cannot be served. Reads
    obs alone, so the route asks it before any memory: QA round 12 (a backed 709k-cell atlas)
    had a group that does not exist answered with the 27.6 GB read-in refusal."""
    if column not in adata.obs.columns:
        raise SubclusterError(f"Column '{column}' not found.")
    if not MIN_RESOLUTION <= resolution <= MAX_RESOLUTION:
        raise SubclusterError(f"Resolution must be between {MIN_RESOLUTION} and {MAX_RESOLUTION}.")
    labels = adata.obs[column]
    mask = (labels.astype(str).where(labels.notna()) == group).to_numpy()
    n = int(mask.sum())
    if n == 0:
        cats = labels.cat.categories if labels.dtype.name == "category" else []
        if group in set(map(str, cats)):  # a category no cell has any more
            raise SubclusterError(f"No cells have {column} = '{group}'.")
        raise SubclusterError(column_values.missing_value(group, column, column_values.present(labels)))
    if n < MIN_CELLS:
        raise SubclusterError(f"'{group}' has {n} cells; sub-clustering needs at least {MIN_CELLS}.")
    return mask


# Memory of the group's own work beyond the open dataset (``need_bytes``): the group's values
# (float32 copy, normalise, HVG's expm1 copy), the scaled HVG matrix (dense), the Leiden child
# (= copy-number's, ``preflight.CNV_LEIDEN_*``) and the graph's compile while it is still to come
# (``numba_warm.library_bytes``). Kang backed, 4 GB, 2 CPUs, anon rise with the read-in (221 MiB
# said), warm / cold: 646 cells 308 / 381 MiB (said 412 warm), 1,353 377 / 399 (446), 4,225
# 493 / 487 (585), 6,573 620 / 549 (698), 13,836 938 / 973 (1,046). The cold compile rose less
# than ``library_bytes`` says (+650 MiB): over in a fresh backend only (research/v097/subcluster).
# Step by step in one process (v0.99, research/v099/subrows; RssAnon at 0.02 s), a 47,156-cell
# group of 107.1M stored values, 2,000 variable genes, and a 31,392-cell one of 43.2M:
# - the values: float32 rows 8 B a value (indices as int32); normalising them 16 (a CSR, in
#   place) or 23.5 (a CSC: scanpy makes a new matrix); the variable genes 24.3 (scanpy's copy,
#   then its expm1 beside both). 26 reserved. A first run also leaves 4 B a value of scanpy's
#   temporaries in the compile's frames: given back before the variable genes (``subcluster``).
# - the PCA: 24 B a cell and variable gene (6 x the scaled float32 matrix); the Leiden child
#   comes after it. The second term covers the PCA only with the child's share added (50.5 KB
#   a cell against 48), and only since the all-genes matrix is let go before scaling.
# 0.98.0 held the rows twice (32 B a value at the variable genes on a first run) and rose past
# its reservation on the larger group: 7,729 MiB with 7,394 reserved, read-in included.
NEED_BYTES_PER_VALUE = 26
NEED_BYTES_PER_CELL_GENE = 20
NEED_FIXED = 100 * 1024**2


def _stored_values(X) -> int:
    """Stored values of a matrix in memory, on disk (a backed dataset) or dense."""
    import scipy.sparse as sp

    if sp.issparse(X):
        return int(X.nnz)
    if hasattr(X, "group"):  # a sparse matrix on disk
        return int(X.group["data"].shape[0])
    return int(np.prod(X.shape))


def need_bytes(adata: ad.AnnData, n_cells: int, values: float | None = None) -> int:
    """Estimated peak of sub-clustering a group of ``n_cells`` beyond the dataset as it is
    held: the group's rows and the work on them. Reads no matrix. ``values``: the group's
    stored values in the source (``_log_expression``'s first choice) when the caller counted
    them (``memory_need``); else its share of the source's, which is under for a group whose
    cells are richer than the rest. Reading the rows from a backed dataset's file takes
    ``memory_need``'s second number more."""
    from scview.core import numba_warm, preflight

    X = _sources(adata)[0][0]
    n_all, n_genes = (int(x) for x in X.shape)
    if values is None:
        values = _stored_values(X) * n_cells / max(1, n_all)
    hvg = min(N_TOP_GENES, n_genes)
    leiden_child = preflight.CNV_LEIDEN_FIXED + n_cells * preflight.CNV_LEIDEN_PER_CELL
    work = max(values * NEED_BYTES_PER_VALUE, n_cells * hvg * NEED_BYTES_PER_CELL_GENE + leiden_child)
    search = "euclidean" if n_cells >= numba_warm.SEARCH_MIN_CELLS else None  # exact below it
    return int(work + numba_warm.library_bytes(search) + NEED_FIXED)


def memory_need(adata: ad.AnnData, mask: np.ndarray, from_disk: bool = True) -> tuple[int, int]:
    """What sub-clustering the cells ``mask`` reserves: ``need_bytes`` on the group's stored
    values, counted from the source's index arrays (a CSR's ``indptr``; a CSC's row indices,
    on disk a pass over that array, in a worker thread), and what reading its rows from the
    file takes beyond them (``working_copy.rows_in_blocks_bytes``; 0 for a dataset in memory
    or with ``from_disk`` False: one that is read in whole first, the route's older files).
    Both for ``_log_expression``'s first choice of matrix, as ``need_bytes``."""
    from scview.core import working_copy

    X = _sources(adata)[0][0]
    values = working_copy.rows_stored_values(X, mask)
    read = working_copy.rows_in_blocks_bytes(X, mask, values) if from_disk else 0
    return need_bytes(adata, int(mask.sum()), values), read


def subcluster(
    adata: ad.AnnData,
    column: str,
    group: str,
    resolution: float = DEFAULT_RESOLUTION,
    batch_key: str | None = None,
    exclude_receptor: str = receptor_genes.DEFAULT_MODE,
) -> dict[str, Any]:
    """Split ``group`` of ``column`` into sub-clusters on its own graph, writing
    ``target_column(column)``. ``batch_key`` (the dataset's Harmony key) is
    corrected for within the group too, as for the whole dataset. ``exclude_receptor``
    (core/receptor_genes.py) leaves immune receptor genes out of the group's variable genes:
    a B or T cell group is where V genes would split it by clone (QA round 13)."""
    import scanpy as sc

    exclude_receptor = receptor_genes.check_mode(exclude_receptor)
    mask = check_request(adata, column, group, resolution)
    n = int(mask.sum())
    sub = _log_expression(adata, mask)
    # Given back before the variable genes, the values' peak: what a first run's compile
    # left behind (its frames keep scanpy's temporaries, 4 bytes a value, until a
    # collection) and the pieces a by-columns read was joined from (glibc keeps them).
    memory_budget.release_memory()
    sub.obs_names = adata.obs_names[mask]
    use_batch = bool(batch_key and batch_key in adata.obs.columns
                     and adata.obs.loc[mask, batch_key].nunique() >= 2)
    if use_batch:
        sub.obs[batch_key] = adata.obs.loc[mask, batch_key].astype(str).to_numpy()

    n_top = min(N_TOP_GENES, sub.n_vars)
    sc.pp.highly_variable_genes(sub, n_top_genes=n_top, flavor="seurat")
    raw = adata.raw.var if adata.raw is not None else None
    left_out = receptor_genes.receptor_gene_names([adata.var, raw], exclude_receptor)
    out = sub.var_names.astype(str).isin(sorted(left_out)) & sub.var["highly_variable"].to_numpy(dtype=bool)
    if out.any():  # as pipeline._receptor_rule: left out after the flavour chose
        sub.var["highly_variable"] = sub.var["highly_variable"].to_numpy(dtype=bool) & ~out
    full = sub
    sub = full[:, full.var["highly_variable"]].copy()
    # The all-genes matrix is let go now. An AnnData sits in reference cycles, so it stayed
    # until some later garbage collection, beside the scaled matrix and the PCA: a 31,392-cell
    # group of a 709k-cell atlas rose 1,790 MiB once the libraries were loaded (1,762
    # reserved), 330 of them this matrix; a first run's imports happened to collect it.
    full.X = None
    del full
    sc.pp.scale(sub, max_value=10)
    n_comps = max(2, min(N_PCS, n - 1, sub.n_vars - 1))
    sc.tl.pca(sub, n_comps=n_comps, random_state=SEED)
    rep = "X_pca"
    if use_batch:
        from scview.core.pipeline import PipelineParams, _run_batch_correction

        _run_batch_correction(sub, PipelineParams(batch_key=batch_key))
        rep = "X_pca_harmony"
    sc.pp.neighbors(sub, n_neighbors=min(N_NEIGHBORS, n - 1), use_rep=rep, random_state=SEED)
    # Leiden's passes as the split column (else the dataset's clustering) was made: fast
    # Leiden's 2 there gives sub-clusters of the same kind, and a large group fast ones.
    n_iterations = leiden.recorded_iterations(adata, column)
    leiden.leiden(sub, resolution, "s", random_state=SEED, n_iterations=n_iterations)
    codes = sub.obs["s"].astype(str).to_numpy()  # Leiden numbers communities by size
    new_cats = [f"{group}.{k}" for k in sorted(set(codes), key=int)]

    target = target_column(column)
    base = adata.obs[target] if target in adata.obs.columns else adata.obs[column]
    values = base.astype(str).where(base.notna()).astype(object).to_numpy()
    values[mask] = [f"{group}.{k}" for k in codes]
    adata.obs[target] = pd.Categorical(values, categories=_ordered_categories(base, group, new_cats))
    forget_column_results(adata, target)  # markers / enrichment of the old groups

    sizes = [int((codes == k.split(".")[-1]).sum()) for k in new_cats]
    params = {"column": column, "group": group, "resolution": resolution, "target": target,
              "n_top_genes": int(n_top), "n_pcs": n_comps, "n_neighbors": min(N_NEIGHBORS, n - 1),
              "batch_key": batch_key if use_batch else None, "leiden_iterations": n_iterations,
              "hvg_exclude_receptor": exclude_receptor, "n_receptor_genes_left_out": int(out.sum()),
              "n_variable_genes": int(sub.n_vars)}
    try:
        provenance.record_step(adata, step="subcluster",
                               tool="scanpy HVG + PCA + neighbors + leiden on the group's cells",
                               params=params)
    except Exception as e:  # provenance must never block the result
        logger.warning("Could not record sub-clustering provenance: %s", e)
    return {"column": target, "group": group, "n_cells": n, "n_subclusters": len(new_cats),
            "groups": new_cats, "sizes": sizes, "representation": rep,
            "batch_key": batch_key if use_batch else None,
            "hvg_exclude_receptor": exclude_receptor, "n_receptor_genes_left_out": int(out.sum())}
