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
    if sparse and X.format == "csc" and X.dtype in (np.float32, np.float64) and len(idx) and X.shape[0]:
        return _csc_row_means(X, idx)
    if not ((sparse and X.format == "csr") or isinstance(X, np.ndarray)) or X.shape[0] == 0:
        return _nan_means(X[:, idx], axis=1, dtype="float64")
    n = X.shape[0]
    # Values copied per row: a CSR's stored values; of a dense X the genes taken (its rows are
    # views). Dense blocks were sized by genes / cells, so one block held every cell: the whole
    # subset and nanmean's copy of it (173 MiB for 1,168 control genes of 13,836 cells).
    per_row = X.nnz / n if sparse else len(idx)
    step = max(1, int(ROW_BLOCK_VALUES // max(per_row, 1.0)))
    return np.concatenate([np.asarray(_nan_means(X[r0:r0 + step][:, idx], axis=1, dtype="float64")).ravel()
                           for r0 in range(0, n, step)])


def _csc_row_means(X, idx: np.ndarray) -> np.ndarray:
    """``row_means`` of a CSC holding no NaN, without the subset: scanpy copies ``X[:, idx]``
    twice more (17 B per stored value of the set or its control genes: 190 MiB for 500 genes of
    a 89,637-cell matrix). scipy sums a CSC over its columns as a product with a vector of ones:
    a column at a time, each value added to its cell's running sum in X's dtype. The same
    additions in the same order here, into one array of cells."""
    acc = np.zeros(X.shape[0], dtype=X.dtype)
    _add_columns(acc, X, idx)
    return acc.astype(np.float64) / len(idx)


def _add_columns(acc: np.ndarray, X, cols) -> None:
    ptr = X.indptr
    for j in np.asarray(cols):
        a, b = ptr[j], ptr[j + 1]
        np.add.at(acc, X.indices[a:b], X.data[a:b])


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

# Stored values per block when a backed dataset is scored from its file (``score_on_disk``).
DISK_BLOCK_VALUES = 2_000_000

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

    def __init__(self, choice, values: int | None = None) -> None:
        from scview.core.sparse_sums import csc_on_disk

        self.choice = choice
        self.M = choice.M
        # Read when called: as a default argument it was fixed at import, and the tests that
        # set a small block ran one block.
        self.values = DISK_BLOCK_VALUES if values is None else values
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
            B = self.choice._log(B if sp.issparse(B) else np.asarray(B))
            yield a, B
            del B  # not held while the next is read (the reader lets go of it too)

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
                del B

    def _totals(self) -> np.ndarray:
        """Each cell's total over the scored genes (``normalization.shifted_log``): counts are
        whole numbers, so the order the columns are added in changes no bit."""
        tot = np.zeros(self.n_cells, dtype=np.float64)
        for genes, B in self._column_spans():
            keep = np.repeat(genes >= 0, np.diff(B.indptr))
            np.add.at(tot, B.indices[keep], B.data[keep])
            del B, keep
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

    def _added_columns(self, genes: np.ndarray) -> np.ndarray | None:
        """Each cell's mean over the scored genes at ``genes``, of log values stored by columns:
        ``_csc_row_means(whole()[:, genes])``, the columns read a few at a time in the set's own
        order (about ``values`` stored values) and added to one running sum per cell. The
        subset read whole and scanpy's two copies of it took 16 B per stored value of the set's
        or the controls' columns (246 MiB for 500 genes of 89,637 cells). None when the values
        are not float32 / float64 (the caller takes the subset)."""
        raw = self._raw_columns()[np.asarray(genes, dtype=np.int64)]
        ptr = _indptr(self.M)
        ends = np.cumsum(ptr[raw + 1] - ptr[raw])
        acc, k0 = None, 0
        while k0 < len(raw):
            done = int(ends[k0 - 1]) if k0 else 0
            k1 = max(k0 + 1, int(np.searchsorted(ends, done + self.values, side="right")))
            part = raw[k0:k1]
            by_raw = np.argsort(part, kind="stable")
            B = sp.csc_matrix(self.M[:, part[by_raw]])  # anndata reads ascending columns
            if B.dtype not in (np.float32, np.float64):
                return None
            if acc is None:
                acc = np.zeros(self.n_cells, dtype=B.dtype)
            at = np.empty_like(by_raw)
            at[by_raw] = np.arange(by_raw.size)
            _add_columns(acc, B, at)
            del B
            k0 = k1
        return None if acc is None else acc.astype(np.float64) / len(raw)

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
                    del B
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
                del B, L, at, keep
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
                row = None  # a view of the block
            del B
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
                added = self._added_columns(idx) if scale is None and self.n_cells and len(idx) else None
                if added is not None:  # log values: no subset held
                    out.append(added)
                    continue
                sub = self.columns(idx, scale)
                if sp.isspmatrix_csr(sub):  # the counts' CSR: as ``row_means`` takes it
                    out.append(row_means(sub, np.arange(len(idx))))
                else:
                    out.append(np.asarray(_nan_means(sub, axis=1, dtype="float64")).ravel())
                del sub  # the set's columns are not held while its controls' are read
            return out
        parts: list[list[np.ndarray]] = [[] for _ in sets]
        for _, B in self.row_blocks():
            for k, idx in enumerate(sets):
                parts[k].append(np.asarray(_nan_means(B[:, idx], axis=1, dtype="float64")).ravel())
            del B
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


# ---------------------------------------------------------------------------
# What scoring holds (the routes reserve it)
# ---------------------------------------------------------------------------
#
# Built from what the code above holds, then checked against the anonymous-memory rise of
# ``POST /genesets/score`` on two datasets (13,836 x 14,053, 9.7M values; 89,637 x 32,596,
# 178-185M values), each stored by rows and by columns, log values and counts, in memory and
# backed, after a give-back (research/v099/score/notes.md). The rise right after a load is
# lower: the request reuses heap the load freed, which hid that the 0.98 estimates were under.

MIB = 1024 ** 2
# A request's own share whatever the matrix: the row block of ``row_means``, the genes' means
# and bins, scanpy's draw.
MEMORY_FIXED_BYTES = 40 * MIB
# From a file: the same, the HDF5 reads' buffers, and heap the passes leave unusable while
# they run (blocks of unequal sizes): 22-46 MiB beside the blocks and the per-cell arrays.
DISK_FIXED_BYTES = 56 * MIB
# The reads that judge a backed dataset's sparse matrices (``judging_bytes``) rise by about 1.5
# times the bytes they return, the fixed part aside (gzip files stored by rows: 60-93 / 132 /
# 268 MiB for 32 / 77 / 147 MiB read); a dense matrix's by what they return (170 for 177).
SPARSE_READ_FACTOR = 1.6
# Per cell: the running sums, the two means, the scores and their JSON list (in memory, log
# values by rows: 32 / 43 / 73 MiB for 13,836 / 89,637 / 268,911 cells: 145-167 B a cell).
BYTES_PER_CELL = 192
BYTES_PER_GENE = 24
MARGIN = 1.05


def _sizes(M) -> tuple[int, int, int]:
    """(values held, bytes per value, bytes per index) of a matrix in memory or on disk; a
    dense one holds every value and no index."""
    if sp.issparse(M):
        return int(M.nnz), int(M.dtype.itemsize), int(M.indices.dtype.itemsize)
    g = getattr(M, "group", None)
    if g is not None:  # a sparse matrix on disk
        return int(g["data"].shape[0]), int(g["data"].dtype.itemsize), int(g["indices"].dtype.itemsize)
    return int(M.shape[0]) * int(M.shape[1]), int(np.dtype(M.dtype).itemsize), 0


def shifted_log_bytes(counts) -> int:
    """Memory ``normalization.shifted_log`` holds at its peak for a whole matrix of counts: a
    float64 CSR of them (8 B + its index per value); stored by columns, the CSR conversion
    beside it until the cast is done (20 B per value of float32 counts with int32 indices,
    measured 20.0 on 185M values; 12.4 stored by rows). A dense matrix: the cast, the product
    and its log."""
    from scview.core.normalization import SHIFTED_LOG_ENTRIES

    nnz, b, i = _sizes(counts)
    n = int(counts.shape[0])
    if not (sp.issparse(counts) or hasattr(counts, "group")):
        return nnz * 8 * 3
    if getattr(counts, "format", "csr") == "csr":
        peak = nnz * (8 + i)
    else:  # tocsr picks its own index type
        i = 4 if max(nnz, *(int(x) for x in counts.shape)) < 2**31 else 8
        peak = nnz * (b + i) + (nnz * (8 + i) if b != 8 else 0)
    return peak + SHIFTED_LOG_ENTRIES * 8 + 24 * n


def in_memory_bytes(M, counts: bool, n_genes: int | None = None) -> int:
    """Memory ``score_genes`` adds on the matrix ``M`` in memory: nothing that grows with its
    stored values (the genes' means are added up in place, the cells' means a block of rows
    or a gene at a time), except the shifted log's copy when ``M`` holds counts. A matrix with
    a NaN goes to scanpy's own function (about 15 B per stored value): not known here without
    reading every value."""
    n = int(M.shape[0])
    genes = int(M.shape[1]) if n_genes is None else int(n_genes)
    need = MEMORY_FIXED_BYTES + (shifted_log_bytes(M) if counts else 0)
    return int(MARGIN * (need + BYTES_PER_CELL * n + BYTES_PER_GENE * genes))


def judging_bytes(adata, choice) -> int:
    """What ``activity.lognorm_source`` read of the backed ``adata`` to tell counts from log
    values before it picked ``choice``: the first 2,000 cells of a matrix (``looks_like_counts``;
    a column-stored one: its first columns), 1,000 more of the one found to hold log values,
    each of .raw and X as often as the search looks at it. Read one after the other, yet the
    measured rise follows their sum, and more than it for sparse reads (``SPARSE_READ_FACTOR``)."""
    from scview.core.pipeline import _COUNTS_ROWS
    from scview.core.sparse_sums import csc_on_disk
    from scview.core.working_copy import on_disk

    raw = adata.raw.X if adata.raw is not None else None
    look, more = _COUNTS_ROWS, 1000  # looks_like_counts; activity._non_negative
    if not choice.counts:  # .raw first; X only when .raw is not log values
        reads = [(choice.M, [look, more])]
        if choice.where != "raw/X" and raw is not None:
            reads.append((raw, [look]))
    else:  # nothing held log values: every matrix judged, then again for the counts
        reads = [(raw, [look] * 3), (adata.X, [look] * 2), (adata.layers.get("counts"), [look] * 2)]
    total = 0
    for M, rows in reads:
        if not on_disk(M):
            continue
        _, b, i = _sizes(M)
        for r in rows:
            r = min(int(M.shape[0]), r)
            if csc_on_disk(M):
                total += int(SPARSE_READ_FACTOR * 200_000 * (b + i))
            elif hasattr(M, "group"):
                total += int(SPARSE_READ_FACTOR * int(M.group["indptr"][r]) * (b + i))
            else:
                total += r * int(M.shape[1]) * b
    return total


def kept_means(adata, choice) -> np.ndarray | None:
    """The genes' means ``disk_means`` keeps for this loaded dataset, if it has them."""
    return None if _MEANS is None else _MEANS.get(adata, (choice.where, choice.source))


def means_first(adata, choice) -> bool:
    """Counts stored by columns: scoring reads the set's and its control genes' columns whole
    (``_OnDisk.columns``), and which genes the controls are is known only once the genes'
    means are. The caller takes the means first (``disk_means``, held at ``on_disk_bytes``),
    then asks again."""
    from scview.core.sparse_sums import csc_on_disk

    return bool(choice.counts and csc_on_disk(choice.M) and kept_means(adata, choice) is None)


def _column_values(adata, choice, gene_list, ctrl_size: int, n_bins: int) -> int:
    """Stored values of the set's columns or of its control genes', whichever is more (the
    means are kept: the control genes are the ones the score will draw)."""
    import anndata as ad

    from scview.core.large_scores import _controls, _positions

    names = pd.Index(np.asarray(choice.names, dtype=str))
    light = ad.AnnData(var=pd.DataFrame(index=names), obs=pd.DataFrame(index=pd.RangeIndex(0).astype(str)))
    genes, control = _controls(light, kept_means(adata, choice), gene_list, ctrl_size=ctrl_size,
                               random_state=0, n_bins=n_bins)
    cols = np.arange(len(names)) if choice.cols is None else np.asarray(choice.cols, dtype=np.int64)
    ptr = _indptr(choice.M)
    return max(int((ptr[c + 1] - ptr[c]).sum())
               for c in (cols[_positions(light, genes)], cols[_positions(light, control)]))


def on_disk_bytes(adata, choice, gene_list: Sequence[str], ctrl_size: int = 50, n_bins: int = 25) -> int:
    """Memory a request scoring the backed ``adata`` from its file holds at its peak: the
    reads that judged its matrices (``judging_bytes``), or one block of ``DISK_BLOCK_VALUES``
    as a pass of ``score_on_disk`` works on it. With ``b`` bytes per value and ``i`` per
    index on disk:

    * log values: the block and the part of it ``nanmean`` copies for the set or its controls
      (rows), or a span of columns (stored by columns): 2 (b + i);
    * counts stored by rows: the block, its float64 shifted log, each value's cell scale, and
      nanmean's copy: (b + i) + 2 (8 + i) + 8;
    * counts stored by columns: the genes' means pass holds a span, its log, and the gene and
      mask of each value (about 53 B per value); after it (``means_first``) the cells' totals
      (a span and its scored values, counted twice), then the columns of the set or of its
      controls read whole: as read, their float64 log and each value's cell scale,
      (b + i) + (8 + i) + 8 per stored value of those columns."""
    from scview.core.sparse_sums import csc_on_disk

    M = choice.M
    _, b, i = _sizes(M)
    read, V = b + i, DISK_BLOCK_VALUES
    if not choice.counts:
        work = 2 * read * V
    elif not csc_on_disk(M):
        work = (read + 2 * (8 + i) + 8) * V
    elif kept_means(adata, choice) is None:
        work = (read + (8 + i) + 8 + 8 + (8 + 8) + 1) * V
    else:
        # The cells' totals (a span and its scored values), and as much again: beside the
        # columns the rise was 57-94 MiB, more than one such block and the fixed part.
        work = 2 * (2 * read + 1) * V
        try:
            work += _column_values(adata, choice, gene_list, ctrl_size, n_bins) * (read + (8 + i) + 8)
        except Exception as e:  # noqa: BLE001 - too few genes to bin: the score says so
            logger.debug("No column count for the scoring estimate: %s", e)
    work += BYTES_PER_CELL * int(M.shape[0]) + BYTES_PER_GENE * len(choice.names)
    # Judging came first and is over when the passes start: the larger of the two.
    return int(MARGIN * (DISK_FIXED_BYTES + max(judging_bytes(adata, choice), work)))
