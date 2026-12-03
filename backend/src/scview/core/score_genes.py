"""``sc.tl.score_genes`` without the whole-matrix copies.

scanpy 1.11 averages every gene over all cells to bin them for the control genes, and its
``_sparse_nanmean`` copies the matrix twice to do it (a boolean NaN mask and a copy with
the NaNs zeroed): about 15 bytes per stored value for a 20-gene set (research/v088/notes.md
section 7). numpy's ``nanmean`` copies a dense matrix the same way.

With no NaN in the matrix, those copies change nothing: ``score_genes`` here takes the
same gene means straight from the matrix (scipy's column sum is a product with a vector
of ones: no copy; numpy's sum over axis 0 likewise), then hands them to scanpy's own
binning and seeded draw. The scores are bit for bit scanpy's (tests/test_score_genes.py).
A matrix holding a NaN, or of a type not handled here, goes to scanpy itself.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

# Values per NaN check: the boolean mask of one span is all that is allocated.
NAN_CHECK_SPAN = 4_000_000
# Stored values per row block of the per-cell means: a block costs ~25-40 B per value
# (slice, int32 indices, the subset and scanpy's two copies of it).
ROW_BLOCK_VALUES = 1_000_000


def _has_nan(values: np.ndarray) -> bool:
    flat = values.reshape(-1)
    for start in range(0, flat.size, NAN_CHECK_SPAN):
        if np.isnan(flat[start:start + NAN_CHECK_SPAN]).any():
            return True
    return False


def row_means(X, idx: np.ndarray) -> np.ndarray:
    """Each cell's mean over the genes at ``idx``: scanpy's ``_nan_means(X[:, idx], axis=1,
    dtype="float64")``, a block of rows at a time for CSR and dense X (a row's mean depends on
    that row alone, its entries in their stored order: the same bits)."""
    from scanpy.tools._score_genes import _nan_means

    sparse = sp.issparse(X)
    if not ((sparse and X.format == "csr") or isinstance(X, np.ndarray)) or X.shape[0] == 0:
        return _nan_means(X[:, idx], axis=1, dtype="float64")
    n = X.shape[0]
    per_row = (X.nnz if sparse else X.shape[1]) / n
    step = max(1, int(ROW_BLOCK_VALUES // max(per_row, 1.0)))
    return np.concatenate([np.asarray(_nan_means(X[r0:r0 + step][:, idx], axis=1, dtype="float64")).ravel()
                           for r0 in range(0, n, step)])


def gene_means(X) -> np.ndarray | None:
    """Each gene's mean over all cells as scanpy's ``_nan_means(X, axis=0)`` gives it, with
    no copy of X; None when X holds a NaN or is not a numpy / scipy matrix (scanpy then)."""
    if sp.issparse(X) and X.format in ("csr", "csc"):
        if not np.issubdtype(X.dtype, np.floating) or _has_nan(X.data):
            return None
        # scanpy: y.sum(0, dtype="float64") / (n - NaN count), the sum run in X's dtype and
        # then cast. On CSC, scipy reduces each column in place (no copy). On CSR it is
        # ``ones @ X``: a matvec over X's transpose, adding each value to its gene's running
        # sum in storage order; building that transpose narrows int64 indices to int32, a copy
        # of them all. ``np.add.at`` over spans does the same additions in the same order.
        if X.format == "csc":
            sums = np.asarray(X.sum(axis=0, dtype="float64")).ravel()
        else:
            acc = np.zeros(X.shape[1], dtype=X.dtype)
            for start in range(0, X.nnz, NAN_CHECK_SPAN):
                end = start + NAN_CHECK_SPAN
                np.add.at(acc, X.indices[start:end], X.data[start:end])
            sums = acc.astype(np.float64)
        return sums / X.shape[0]
    if isinstance(X, np.ndarray) and X.ndim == 2:
        if not np.issubdtype(X.dtype, np.floating) or _has_nan(X):
            return None
        # numpy's nanmean: sum in X's dtype, then divided by the count in place.
        tot = np.sum(X, axis=0)
        return np.true_divide(tot, np.intp(X.shape[0]), out=tot, casting="unsafe")
    return None


def score_genes(adata, gene_list: Sequence[str] | pd.Index, *, ctrl_size: int = 50,
                n_bins: int = 25, score_name: str = "score", random_state: int | None = 0,
                use_raw: bool | None = None, layer: str | None = None) -> None:
    """``sc.tl.score_genes(adata, gene_list, ...)`` (``ctrl_as_ref``, no ``gene_pool``): the
    score is written to ``adata.obs[score_name]``; raises as scanpy does."""
    import scanpy as sc
    from scanpy._utils import _check_use_raw
    from scanpy.get import _get_obs_rep
    from scanpy.tools._score_genes import _check_score_genes_args, _score_genes_bins

    use_raw = _check_use_raw(adata, use_raw, layer=layer)
    X = _get_obs_rep(adata, use_raw=use_raw, layer=layer)
    means = gene_means(X)
    if means is None:
        sc.tl.score_genes(adata, gene_list, ctrl_size=ctrl_size, n_bins=n_bins, score_name=score_name,
                          random_state=random_state, use_raw=use_raw, layer=layer)
        return

    if random_state is not None:
        np.random.seed(random_state)
    gene_list, gene_pool, get_subset = _check_score_genes_args(adata, gene_list, None,
                                                               use_raw=use_raw, layer=layer)
    n_genes = len(gene_pool)

    def subset_or_means(genes: pd.Index):
        # The bins ask for every gene: hand them the means as a one-row matrix (its
        # nanmean over axis 0 is the means themselves, dtype kept).
        if len(genes) == n_genes:
            return means[None, :]
        return get_subset(genes)

    control = pd.Index([], dtype="string")
    for r_genes in _score_genes_bins(gene_list, gene_pool, ctrl_as_ref=True, ctrl_size=ctrl_size,
                                     n_bins=n_bins, get_subset=subset_or_means):
        control = control.union(r_genes)
    if len(control) == 0:
        raise RuntimeError("No control genes found in any cut. Try setting `ctrl_as_ref=False`.")
    var_names = adata.raw.var_names if use_raw else adata.var_names
    means_list, means_control = (row_means(X, var_names.get_indexer(genes))
                                 for genes in (gene_list, control))
    score = means_list - means_control
    adata.obs[score_name] = pd.Series(np.array(score).ravel(), index=adata.obs_names, dtype="float64")
    logger.debug("Scored %r: %d genes, %d control genes", score_name, len(gene_list), len(control))


def score_genes_cell_cycle(adata, *, s_genes: Sequence[str], g2m_genes: Sequence[str],
                           use_raw: bool | None = None) -> None:
    """``sc.tl.score_genes_cell_cycle``: ``S_score``, ``G2M_score`` and ``phase`` in obs."""
    ctrl_size = min(len(s_genes), len(g2m_genes))
    for genes, name in ((s_genes, "S_score"), (g2m_genes, "G2M_score")):
        score_genes(adata, genes, score_name=name, ctrl_size=ctrl_size, use_raw=use_raw)
    scores = adata.obs[["S_score", "G2M_score"]]
    phase = pd.Series("S", index=scores.index)
    phase[scores["G2M_score"] > scores["S_score"]] = "G2M"
    phase[np.all(scores < 0, axis=1)] = "G1"
    adata.obs["phase"] = phase
