"""Sums over a cells x genes matrix that never copy it whole.

A Seurat file converted by the R converter holds its counts as CSC. ``onehot @ M`` with a CSR
one-hot converts M to CSR first: a full copy (+1.5-1.6 GB on a deep 23,578 x 34,209 file, in
the ambient RNA card and the pseudobulk sample QC), and ``(M > 0).sum(axis=1)`` another 0.7 GB.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def csc_on_disk(M) -> bool:
    """A backed dataset's CSC matrix: any rows cut from it read all of it (anndata reads every
    column: 250 rows of a deep 23,578 x 34,209 file, +1.58 GB), columns are cheap."""
    return (M is not None and not sp.issparse(M) and not isinstance(M, np.ndarray)
            and getattr(M, "format", None) == "csc")


def stored_share(M, cols, sample_rows: int = 2000) -> float | None:
    """The share of a matrix on disk's stored values that lie in columns ``cols``, from its
    index arrays only (no values read): a CSC's ``indptr`` exactly, a CSR's first
    ``sample_rows`` rows. None when it cannot tell (in memory, empty, no h5 group)."""
    try:
        g, fmt = M.group, getattr(M, "format", None)
        cols = np.asarray(cols, dtype=np.int64)
        if fmt == "csc":
            indptr = np.asarray(g["indptr"][:], dtype=np.int64)
            total = int(indptr[-1])
            return float(np.diff(indptr)[cols].sum()) / total if total else None
        if fmt == "csr":
            ip = np.asarray(g["indptr"][: sample_rows + 1], dtype=np.int64)
            lo, hi = int(ip[0]), int(ip[-1])
            if hi <= lo:
                return None
            return float(np.isin(g["indices"][lo:hi], cols).sum()) / (hi - lo)
    except Exception:  # noqa: BLE001 - the caller falls back to its stand-in
        return None
    return None


def first_columns(M, values: int):
    """The first columns of ``M`` holding about ``values`` stored values (at least one)."""
    from scview.core.anndata_adaptor import column_spans

    j0, j1 = column_spans(M, values)[0]
    return M[:, j0:j1]


def onehot(codes: np.ndarray, k: int) -> sp.csr_matrix:
    """k x cells: 1 where a cell has the code (codes < 0: in no group)."""
    codes = np.asarray(codes)
    ok = codes >= 0
    return sp.csr_matrix((np.ones(int(ok.sum())), (codes[ok], np.flatnonzero(ok))),
                         shape=(k, codes.size))


# Stored values per block when an in-memory matrix that is not float64 meets a float64
# left factor. In one product scipy casts the WHOLE matrix to float64 first: a float32
# counts layer of 65.7M values (Papalexi, 19,249 cells) took a 0.5 GB copy per call.
PRODUCT_BLOCK_VALUES = 4_000_000


def row_spans(M, n_rows: int, values: int = PRODUCT_BLOCK_VALUES):
    """(start, stop) row spans of an in-memory CSR or dense ``M`` of about ``values`` stored
    values each (at least one row)."""
    if sp.issparse(M):
        indptr = np.asarray(M.indptr)
        start = 0
        while start < n_rows:
            stop = int(np.searchsorted(indptr, indptr[start] + values, side="right")) - 1
            stop = min(n_rows, max(stop, start + 1))
            yield start, stop
            start = stop
    else:
        step = max(1, values // max(1, M.shape[1]))
        for start in range(0, n_rows, step):
            yield start, min(n_rows, start + step)


def left_product(W, M, values: int = PRODUCT_BLOCK_VALUES):
    """``W @ M`` as float64 for a k x cells ``W`` and an in-memory cells x genes ``M``,
    without a float64 copy of M: sparse M gives a CSR matrix, dense M an ndarray. M that is
    not float64 is cast one block of about ``values`` stored values at a time (row spans
    of a CSR or dense M, column spans of a CSC one); a CSC M is multiplied through its
    transpose (no CSR copy). Sums of whole numbers equal the one-step product exactly;
    other values differ by float64 rounding (blocks are added in order)."""
    W = sp.csr_matrix(W, dtype=np.float64)
    dense = not sp.issparse(M)
    if dense:
        M = np.asarray(M)
    elif M.format not in ("csr", "csc"):
        M = sp.csr_matrix(M)
    csc = not dense and M.format == "csc"
    if M.dtype == np.float64:
        out = (M.T @ W.T).T if csc else W @ M
        return sp.csr_matrix(out) if not dense else np.asarray(out, dtype=np.float64)
    if csc:
        from scview.core.anndata_adaptor import column_spans

        parts = [sp.csr_matrix((M[:, j0:j1].astype(np.float64).T @ W.T).T)
                 for j0, j1 in column_spans(M, values)]
        return sp.csr_matrix(sp.hstack(parts, format="csr")) if parts else sp.csr_matrix(
            (W.shape[0], M.shape[1]), dtype=np.float64)
    Wc = W.tocsc()
    out = (np.zeros((W.shape[0], M.shape[1])) if dense
           else sp.csr_matrix((W.shape[0], M.shape[1]), dtype=np.float64))
    for start, stop in row_spans(M, M.shape[0], values):
        part = Wc[:, start:stop]
        if not part.nnz:
            continue
        prod = sp.csr_matrix(part) @ M[start:stop].astype(np.float64)
        if dense:
            out += np.asarray(prod)
        else:
            out = out + prod
    return np.asarray(out) if dense else sp.csr_matrix(out)


def group_sums(M, codes: np.ndarray, k: int) -> np.ndarray:
    """k x genes, float64: ``M``'s rows summed by ``codes`` (0..k-1, -1: left out). In
    memory by ``left_product`` (a CSC matrix through its transpose, never cast whole); one on
    disk (a backed dataset) a span at a time: columns of a CSC, rows otherwise."""
    oh = onehot(codes, k)
    if sp.issparse(M) or isinstance(M, np.ndarray):
        out = left_product(oh, M)
        return np.asarray(out.toarray() if sp.issparse(out) else out, dtype=np.float64)
    from scview.core.anndata_adaptor import ROW_BLOCK_VALUES, column_spans, stored_values

    n, g = (int(x) for x in M.shape)
    out = np.zeros((k, g))
    if getattr(M, "format", None) == "csc":
        for j0, j1 in column_spans(M, ROW_BLOCK_VALUES):
            B = sp.csc_matrix(M[:, j0:j1])
            out[:, j0:j1] = np.asarray((B.T @ oh.T).T.toarray())
        return out
    step = max(1, int(ROW_BLOCK_VALUES // max(1.0, stored_values(M) / max(1, n))))
    oh = oh.tocsc()
    for a in range(0, n, step):
        b = min(n, a + step)
        B = M[a:b]
        part = oh[:, a:b] @ (B if sp.issparse(B) else np.asarray(B))
        out += np.asarray(part.toarray() if sp.issparse(part) else part)
    return out


def row_totals(M) -> np.ndarray:
    """Each row's sum, float64: in memory as it is, on disk in bounded blocks."""
    if sp.issparse(M) or isinstance(M, np.ndarray):
        return np.asarray(M.sum(axis=1), dtype=np.float64).ravel()
    from scview.core.anndata_adaptor import _row_sums

    return _row_sums(M, [])[0]


def detected_per_row(M) -> np.ndarray:
    """Values above 0 per row, float64, read in bounded blocks (``anndata_adaptor._row_sums``)."""
    from scview.core.anndata_adaptor import _row_sums

    if isinstance(M, np.ndarray):
        return (M > 0).sum(axis=1).astype(np.float64)
    if sp.issparse(M) and M.format not in ("csr", "csc"):
        M = M.tocsr()
    return _row_sums(M, [])[1]
