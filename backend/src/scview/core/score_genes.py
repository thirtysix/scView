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


# ---------------------------------------------------------------------------
# A backed dataset, scored from its file
# ---------------------------------------------------------------------------

# Stored values per block when a backed dataset is scored from its file (``score_on_disk``):
# a block costs about 40 B per value (the values read, their indices, the shifted log's float64
# copy, the subset of the set's genes).
DISK_BLOCK_VALUES = 2_000_000
DISK_BYTES_PER_VALUE = 40
# The columns a backed CSC matrix gives for the set and its controls are read whole: the
# read, its float64 log values and the column subset, about 40 B per value too.

# loaded (backed) dataset object -> {(matrix, source): gene means}: the means are a pass over
# the whole file, the same for every set scored on it.
_MEANS = None


class NeedsReadIn(Exception):
    """The matrix on disk holds a NaN, or values that are not floating point: scanpy's own
    score_genes handles those, on the dataset read into memory."""


def _indptr(M) -> np.ndarray:
    return np.asarray(M.group["indptr"][:], dtype=np.int64)


def _spans(ptr: np.ndarray, values: int):
    """(start, stop) spans of the compressed axis holding about ``values`` stored values."""
    n, start = len(ptr) - 1, 0
    while start < n:
        stop = int(np.searchsorted(ptr, ptr[start] + values, side="right")) - 1
        stop = min(n, max(stop, start + 1))
        yield start, stop
        start = stop


class _OnDisk:
    """The matrix ``activity.Lognorm`` scores, for a backed dataset: read a block of cells at a
    time (CSR or dense on disk), or a span of genes at a time (CSC on disk: its rows would read
    all of it, ``sparse_sums.csc_on_disk``). Every number equals the one taken from
    ``Lognorm.whole()``, bit for bit."""

    def __init__(self, choice, values: int = DISK_BLOCK_VALUES) -> None:
        from scview.core.sparse_sums import csc_on_disk

        self.choice = choice
        self.M = choice.M
        self.values = values
        self.csc = csc_on_disk(self.M)
        self.n_cells = int(self.M.shape[0])
        self.n_genes = len(choice.names)

    # -- cells at a time (CSR or dense on disk) -------------------------------------------

    def row_blocks(self):
        M = self.M
        if hasattr(M, "group"):
            spans = _spans(_indptr(M), self.values)
        else:
            step = max(1, self.values // max(1, int(M.shape[1])))
            spans = ((a, min(self.n_cells, a + step)) for a in range(0, self.n_cells, step))
        for a, b in spans:
            B = M[a:b]
            yield a, self.choice._log(B if sp.issparse(B) else np.asarray(B))

    # -- genes at a time (CSC on disk) ----------------------------------------------------

    def _raw_columns(self) -> np.ndarray:
        """The matrix column of each scored gene (``Lognorm.cols``, or every column)."""
        cols = self.choice.cols
        return np.arange(self.n_genes) if cols is None else np.asarray(cols, dtype=np.int64)

    def _column_spans(self):
        """(first column, span as CSC, float, sorted) over the columns of M that are scored."""
        gene_of = np.full(int(self.M.shape[1]), -1, dtype=np.int64)
        gene_of[self._raw_columns()] = np.arange(self.n_genes)
        for j0, j1 in _spans(_indptr(self.M), self.values):
            if (gene_of[j0:j1] >= 0).any():
                B = sp.csc_matrix(self.M[:, j0:j1])
                B.sort_indices()
                yield gene_of[j0:j1], B

    def _totals(self) -> np.ndarray:
        """Each cell's total over the scored genes (``normalization.shifted_log``): counts are
        whole numbers, so the order the columns are added in changes no bit."""
        tot = np.zeros(self.n_cells, dtype=np.float64)
        for genes, B in self._column_spans():
            keep = np.repeat(genes >= 0, np.diff(B.indptr))
            np.add.at(tot, B.indices[keep], B.data[keep])
        return tot

    def _scale(self) -> np.ndarray:
        tot = self._totals()
        return np.divide(1e4, tot, out=np.zeros_like(tot), where=tot > 0)

    def _log_columns(self, B: sp.csc_matrix, scale: np.ndarray | None):
        """A span's values as scored: log1p(count x the cell's scale) for counts, as
        ``shifted_log`` takes them (one multiply per value)."""
        if scale is None:
            return B
        out = B.astype(np.float64, copy=True)
        out.data *= scale[out.indices]
        np.log1p(out.data, out=out.data)
        return out

    def columns(self, genes: np.ndarray, scale: np.ndarray | None = None):
        """The scored genes at ``genes`` (positions, no repeats) over every cell, in the layout
        ``Lognorm.whole()[:, genes]`` has: CSC for log values on disk, CSR for counts (their
        shifted log is a CSR)."""
        genes = np.asarray(genes, dtype=np.int64)
        order = np.argsort(genes, kind="stable")
        raw = self._raw_columns()[genes[order]]
        by_raw = np.argsort(raw, kind="stable")
        B = sp.csc_matrix(self.M[:, raw[by_raw]])  # anndata reads ascending columns
        B.sort_indices()
        if self.choice.counts:
            B = self._log_columns(B, self._scale() if scale is None else scale)
        # back to ascending gene position (the whole matrix's column order), then to ``genes``
        back = np.empty_like(by_raw)
        back[by_raw] = np.arange(by_raw.size)
        B = B[:, back]
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        if self.choice.counts:
            B = sp.csr_matrix(B)
            B.sort_indices()
        return B[:, inv]

    # -- what score_genes takes ------------------------------------------------------------

    def gene_means(self) -> np.ndarray:
        """``gene_means(choice.whole())``; ``NeedsReadIn`` where that would be None."""
        n = self.n_cells
        if self.csc:
            scale = self._scale() if self.choice.counts else None
            if scale is None:  # log values in CSC: scipy reduces each column (``gene_means``)
                sums = np.zeros(self.n_genes, dtype=np.float64)
                for genes, B in self._column_spans():
                    if not np.issubdtype(B.dtype, np.floating) or _has_nan(B.data):
                        raise NeedsReadIn("not floating point, or a NaN")
                    sums[genes] = np.asarray(B.sum(axis=0, dtype="float64")).ravel()  # genes: all >= 0
                return sums / n
            # counts: their shifted log is a CSR whose values ``gene_means`` adds in storage
            # order, so each gene's in cell order: a span's columns hold them in that order.
            acc = np.zeros(self.n_genes, dtype=np.float64)
            for genes, B in self._column_spans():
                L = self._log_columns(B, scale)
                at = np.repeat(genes, np.diff(L.indptr))
                keep = at >= 0
                if _has_nan(L.data):
                    raise NeedsReadIn("a NaN")
                np.add.at(acc, at[keep], L.data[keep])
            return acc.astype(np.float64) / n
        acc = None
        for _, B in self.row_blocks():
            if not np.issubdtype(B.dtype, np.floating) or _has_nan(B.data if sp.issparse(B) else B):
                raise NeedsReadIn("not floating point, or a NaN")
            if acc is None:
                acc = np.zeros(self.n_genes, dtype=B.dtype)
            if sp.issparse(B):  # ``gene_means`` on a CSR: its values in storage order
                for s in range(0, B.nnz, NAN_CHECK_SPAN):
                    np.add.at(acc, B.indices[s:s + NAN_CHECK_SPAN], B.data[s:s + NAN_CHECK_SPAN])
            else:  # numpy's sum over cells: a row at a time, in the matrix's dtype
                for row in B:
                    np.add(acc, row, out=acc)
        if acc is None:
            acc = np.zeros(self.n_genes, dtype=np.float64)
        if self.choice.counts or sp.issparse(self.M) or hasattr(self.M, "group"):
            return acc.astype(np.float64) / n
        return np.true_divide(acc, np.intp(n), out=acc, casting="unsafe")

    def row_means(self, sets: list[np.ndarray]) -> list[np.ndarray]:
        """``row_means(choice.whole(), idx)`` for each of ``sets``."""
        from scanpy.tools._score_genes import _nan_means

        if self.csc:
            scale = self._scale() if self.choice.counts else None
            out = []
            for idx in sets:
                sub = self.columns(idx, scale)
                if sp.isspmatrix_csr(sub):  # the counts' CSR: as ``row_means`` takes it
                    out.append(row_means(sub, np.arange(len(idx))))
                else:
                    out.append(np.asarray(_nan_means(sub, axis=1, dtype="float64")).ravel())
            return out
        parts: list[list[np.ndarray]] = [[] for _ in sets]
        for _, B in self.row_blocks():
            for k, idx in enumerate(sets):
                parts[k].append(np.asarray(_nan_means(B[:, idx], axis=1, dtype="float64")).ravel())
        return [np.concatenate(p) if p else np.zeros(0) for p in parts]


def disk_means(adata, choice) -> np.ndarray:
    """Each scored gene's mean over all cells of a backed dataset (``_OnDisk.gene_means``),
    kept against the loaded object: the next set scored on it reads the file once."""
    global _MEANS
    from scview.core.object_cache import ObjectCache

    if _MEANS is None:
        _MEANS = ObjectCache()
    key = (choice.where, choice.source)
    means = _MEANS.get(adata, key)
    if means is None:
        means = _OnDisk(choice).gene_means()
        _MEANS.put(adata, means, key)
    return means


def score_on_disk(adata, choice, gene_list: Sequence[str], *, ctrl_size: int = 50,
                  n_bins: int = 25, random_state: int | None = 0):
    """(score per cell, the set's genes used, the control genes) of ``score_genes`` on the
    matrix ``choice`` (``activity.lognorm_source`` of the backed ``adata``), read from the file a
    block at a time: the genes' means (one pass, kept), then the cells' means over the set and
    its controls (a second pass, or their columns of a CSC). The scores are those of
    ``score_genes`` on ``choice.whole()``, bit for bit. ``NeedsReadIn`` where scanpy's own
    function would be used."""
    import anndata as ad

    from scview.core.large_scores import _controls, _positions

    names = pd.Index(np.asarray(choice.names, dtype=str))
    light = ad.AnnData(var=pd.DataFrame(index=names), obs=pd.DataFrame(index=pd.RangeIndex(0).astype(str)))
    means = disk_means(adata, choice)
    genes, control = _controls(light, means, gene_list, ctrl_size=ctrl_size,
                               random_state=random_state, n_bins=n_bins)
    m_list, m_ctrl = _OnDisk(choice).row_means([_positions(light, genes), _positions(light, control)])
    logger.debug("Scored from disk: %d genes, %d control genes", len(genes), len(control))
    return np.asarray(m_list - m_ctrl, dtype=np.float64).ravel(), genes, control


def on_disk_bytes(choice, n_genes: int, ctrl_size: int = 50, n_bins: int = 25) -> int:
    """Memory ``score_on_disk`` holds at its peak: one block of ``DISK_BLOCK_VALUES``; on a CSC
    file also the columns of the set (``n_genes``) or its controls (at most ``ctrl_size`` per
    bin), at the matrix's mean stored values per gene."""
    from scview.core.sparse_sums import csc_on_disk

    need = DISK_BLOCK_VALUES * DISK_BYTES_PER_VALUE
    M = choice.M
    if csc_on_disk(M):
        per_gene = int(M.group["data"].shape[0]) / max(1, int(M.shape[1]))
        cols = max(n_genes, min(len(choice.names), ctrl_size * n_bins))
        need = max(need, int(per_gene * cols * DISK_BYTES_PER_VALUE))
    return int(need + 16 * int(M.shape[0]) + 8 * len(choice.names))
