"""AnnDataAdaptor – read-only interface to an h5ad dataset."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import threading
import time
import weakref
from collections.abc import Callable
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata._core.file_backing import AnnDataFileManager

from scview.core import (
    category_order, cnv, expression_range, haemoglobin, large_layout, large_mode, marker_specificity,
    protein, request_pins, scaling, spatial,
)
from scview.core import gene_store as gene_store_mod
from scview.core import uns_history, uns_left_out
from scview.core.ora_background import resolve_markers_key
from scview.core.species import detect_species
from scview.core.uns_keys import markers_column, plain_params, repair_slash_keys
from scview.core.user_labels import user_columns

# Obs columns taken as the clustering when none is recorded (a file processed elsewhere).
CLUSTERING_CANDIDATES = (
    "leiden", "louvain", "cluster", "clusters", "seurat_clusters", "cell_type",
)

logger = logging.getLogger(__name__)


def _backed_min_bytes() -> int:
    """Files larger than this open backed (X read from disk when needed):
    ``SCVIEW_BACKED_MIN_MB`` in .env, default 2048 (2 GiB)."""
    raw = os.environ.get("SCVIEW_BACKED_MIN_MB", "").strip()
    try:
        mb = float(raw) if raw else 2048.0
    except ValueError:
        logger.warning("SCVIEW_BACKED_MIN_MB=%r is not a number; using 2048", raw)
        mb = 2048.0
    return int(mb * 1024**2)


# The adaptor opens an h5ad larger than this in anndata's backed mode (preflight
# reads the same number). Work that needs the matrix in memory reads it in first
# (core/working_copy.py).
BACKED_MIN_BYTES = _backed_min_bytes()


def opens_backed(file_bytes: int) -> bool:
    """Whether the adaptor opens an h5ad of ``file_bytes`` backed."""
    return file_bytes > BACKED_MIN_BYTES


def _dense_rows(block) -> np.ndarray:
    return block.toarray() if hasattr(block, "toarray") else np.asarray(block)


def _looks_like_counts(M) -> bool:
    """Non-negative integers in the first rows: raw counts, not log or scaled values."""
    from scview.core import sparse_sums

    if sparse_sums.csc_on_disk(M):  # its rows would read all of it: its first columns' values
        sample = sparse_sums.first_columns(M, 20_000).data
        return sample.size == 0 or (sample.min() >= 0 and np.allclose(sample, np.round(sample)))
    sample = _dense_rows(M[: min(200, M.shape[0])])
    return sample.size == 0 or (sample.min() >= 0 and np.allclose(sample, np.round(sample)))


def _counts_matrix(adata):
    """The best available counts matrix and its gene names: layers['counts'], .raw, X."""
    candidates = []
    if "counts" in adata.layers:
        candidates.append((adata.layers["counts"], adata.var_names))
    if adata.raw is not None:
        candidates.append((adata.raw.X, adata.raw.var_names))
    candidates.append((adata.X, adata.var_names))
    for M, names in candidates:
        try:
            if _looks_like_counts(M):
                return M, names
        except Exception:  # an unreadable layer: try the next one
            continue
    return adata.X, adata.var_names


# obsm entries named like embeddings that are not coordinates: gene-program usages
# (core/gene_programs.py), one column per program; inferred copy number (core/cnv.py),
# one column per genomic window.
# obsm keys with an X_ prefix that are not plots of the cells' expression (X_spatial: tissue
# coordinates, served as obsm "spatial" by name, never in the embedding list).
NOT_EMBEDDINGS = ("X_nmf_usage", "X_nmf_usage_raw", "X_cnv", "X_spatial", "X_lsi")


# Values per row block of an in-memory matrix in ``_row_sums``: each block is copied (and
# compared, and column-sliced), so a whole 10k x 33k matrix at 19% density read as one
# block took ~1.3 GB on top of the matrix itself.
ROW_BLOCK_VALUES = 8_000_000


def _row_spans(M, chunk: int) -> list[tuple[int, int]]:
    """Row ranges of at most ``chunk`` rows and about ``ROW_BLOCK_VALUES`` stored values."""
    n = M.shape[0]
    indptr = getattr(M, "indptr", None)
    if indptr is not None and getattr(M, "format", "") == "csr":
        spans, start = [], 0
        while start < n:
            stop = int(np.searchsorted(indptr, indptr[start] + ROW_BLOCK_VALUES, side="right")) - 1
            stop = min(max(stop, start + 1), start + chunk, n)
            spans.append((start, stop))
            start = stop
        return spans
    step = max(1, min(chunk, ROW_BLOCK_VALUES // max(1, M.shape[1])))
    return [(i, min(i + step, n)) for i in range(0, n, step)]


def _row_sums(M, masks: list[np.ndarray], chunk: int = 20000):
    """Per-cell totals, detected genes and one sum per gene mask, read in row
    blocks so a backed (on-disk) matrix, which has no .sum, works too, and an
    in-memory one is never copied whole."""
    if getattr(M, "format", None) == "csc" and not hasattr(M, "row_blocks"):
        return _csc_row_sums(M, masks)
    tc, ng = [], []
    sums: list[list[np.ndarray]] = [[] for _ in masks]
    # A large dataset's on-disk matrix: blocks of a bounded number of values.
    blocks = (M.row_blocks() if hasattr(M, "row_blocks")
              else ((a, M[a:b]) for a, b in _row_spans(M, chunk)))
    for _i, block in blocks:
        if not hasattr(block, "toarray"):
            block = np.asarray(block)
        tc.append(np.asarray(block.sum(axis=1)).ravel())
        ng.append(np.asarray((block > 0).sum(axis=1)).ravel())
        for parts, mask in zip(sums, masks):
            if mask.any():
                parts.append(np.asarray(block[:, mask].sum(axis=1)).ravel())
    cat = lambda parts: np.concatenate(parts).astype(np.float64) if parts else np.zeros(0)  # noqa: E731
    total = cat(tc)
    return total, cat(ng), [cat(p) if p else np.zeros_like(total) for p in sums]


def stored_values(M) -> int:
    """Stored values of a sparse matrix in memory or on disk (a backed dataset's group), else
    every cell x gene."""
    nnz = getattr(M, "nnz", None)
    if isinstance(nnz, (int, np.integer)):
        return int(nnz)
    group = getattr(M, "group", None)
    try:
        return int(group["data"].shape[0])
    except Exception:  # noqa: BLE001 - not a stored sparse matrix
        return int(M.shape[0]) * int(M.shape[1])


def column_spans(M, budget: int) -> list[tuple[int, int]]:
    """Column ranges of a CSC matrix (in memory: by its indptr; on disk: evenly) of about
    ``budget`` stored values each."""
    g = int(M.shape[1])
    ptr = getattr(M, "indptr", None)
    if isinstance(ptr, np.ndarray):
        spans, start = [], 0
        while start < g:
            stop = int(np.searchsorted(ptr, ptr[start] + budget, side="right")) - 1
            stop = min(max(stop, start + 1), g)
            spans.append((start, stop))
            start = stop
        return spans
    step = max(1, int(budget // max(1.0, stored_values(M) / max(1, g))))
    return [(j, min(j + step, g)) for j in range(0, g, step)]


# Stored values per block of ``on_disk_csr_columns``: the block's column indices, their
# positions and its values are held together, about 20 bytes a value (2M: ~40 MB).
COLUMN_BLOCK_VALUES = 2_000_000
# One block in memory at a time, whatever number of requests read columns: h5py reads one
# call at a time anyway, so the reads lose no speed, and their memory no longer grows with
# the number of requests (each waiting reader holds its small result only).
_column_block = threading.Lock()


def is_on_disk_csr(M) -> bool:
    """Whether ``M`` is a backed dataset's CSR matrix on disk (anndata's sparse dataset over
    an h5 group), not a large dataset's guarded matrix (its genes come from the gene store)."""
    return (getattr(M, "format", None) == "csr" and getattr(M, "group", None) is not None
            and not sp.issparse(M) and not hasattr(M, "row_blocks"))


class _ColumnRequest:
    """One caller's columns in ``on_disk_csr_columns``, waiting for a pass over the matrix."""

    def __init__(self, cols: np.ndarray) -> None:
        self.cols = cols
        self.event = threading.Event()
        self.done = False
        self.out: np.ndarray | None = None
        self.error: BaseException | None = None


# Requests waiting per on-disk matrix (key: its h5 group's id, which is the file's own, so a
# replaced file is another matrix) and whether a pass over it is running.
_column_waiting: dict = {}
_column_busy: set = set()
_column_state = threading.Lock()


def _csr_columns_pass(M, cols: np.ndarray) -> np.ndarray:
    """One pass over the on-disk CSR ``M`` for the columns ``cols`` (increasing, each once)."""
    group = M.group
    indptr = np.asarray(group["indptr"][:], dtype=np.int64)
    indices, data = group["indices"], group["data"]
    out = np.zeros((int(M.shape[0]), len(cols)), dtype=np.float32)
    last = len(cols) - 1
    for a in range(0, int(indptr[-1]), COLUMN_BLOCK_VALUES):
        b = min(a + COLUMN_BLOCK_VALUES, int(indptr[-1]))
        with _column_block:
            idx = indices[a:b]
            at = np.minimum(np.searchsorted(cols, idx), last)
            hit = np.flatnonzero(cols[at] == idx)
            if hit.size:
                rows = np.searchsorted(indptr, a + hit, side="right") - 1
                # add, as scipy does for a row that stores one column twice
                np.add.at(out, (rows, at[hit]), data[a:b][hit])
            del idx, at, hit
    return out


def on_disk_csr_columns(M, cols: np.ndarray) -> np.ndarray:
    """The columns ``cols`` (increasing, each once) of the on-disk CSR ``M`` as a dense
    float32 table (rows x len(cols)), read in blocks of ``COLUMN_BLOCK_VALUES`` stored values.

    anndata answers ``M[:, cols]`` by reading the WHOLE matrix into memory first: one gene
    of a 73,260 x 10,237 file (93M values) held 700 MB for 2.9 s, and twenty overlay requests
    at once took a 3 GB backend past its limit. Here one block is held at a time.

    A pass reads every stored value whatever the columns, so requests that arrive while one
    runs share the next pass: a 24-gene grid takes two passes, not 24. The caller whose pass
    has ended hands the lead to a waiting one, so nobody works on after its own answer."""
    cols = np.asarray(cols, dtype=np.int64)
    key = M.group.id
    mine = _ColumnRequest(cols)
    with _column_state:
        _column_waiting.setdefault(key, []).append(mine)
        lead = key not in _column_busy
        if lead:
            _column_busy.add(key)
    if not lead:
        mine.event.wait()  # answered, or woken to lead the next pass
    if not mine.done:
        with _column_state:
            batch = _column_waiting.pop(key)
        try:
            wanted = np.unique(np.concatenate([r.cols for r in batch]))
            table = _csr_columns_pass(M, wanted)
            for r in batch:
                r.out = table[:, np.searchsorted(wanted, r.cols)]
        except BaseException as e:  # noqa: BLE001 - every waiting caller hears of it
            for r in batch:
                r.error = e
        with _column_state:
            waiting = _column_waiting.get(key)
            if not waiting:
                _column_busy.discard(key)
        for r in batch:
            r.done = True
            r.event.set()
        if waiting:
            waiting[0].event.set()  # leads the next pass (it sees ``done`` False)
    if mine.error is not None:
        raise mine.error
    return mine.out


def _csc_row_sums(M, masks: list[np.ndarray]):
    """``_row_sums`` of a CSC matrix, in memory (a converted Seurat file) or on disk: summed by
    cell over spans of columns of about ``ROW_BLOCK_VALUES`` stored values, never a row block.
    Row blocks of a CSC each scan every stored value (233-row blocks of a 23,578 x 34,209 deep
    file took 14 s), and on disk each reads the whole matrix."""
    n = M.shape[0]
    tc = np.zeros(n)
    ng = np.zeros(n)
    sums = [np.zeros(n) for _ in masks]
    for j0, j1 in column_spans(M, ROW_BLOCK_VALUES):
        B = M[:, j0:j1]
        if not sp.issparse(B):
            B = sp.csc_matrix(B)
        idx, data = B.indices, B.data
        tc += np.bincount(idx, weights=data, minlength=n)
        ng += np.bincount(idx[data > 0], minlength=n)
        for out, mask in zip(sums, masks):
            cols = mask[j0:j1]
            if cols.any():
                out += np.asarray(B[:, cols].sum(axis=1), dtype=np.float64).ravel()
    return tc, ng, sums


def _row_stats(M, mt_mask: np.ndarray, chunk: int = 20000):
    """Per-cell totals, detected genes and mito counts (see ``_row_sums``)."""
    total, detected, (mt,) = _row_sums(M, [mt_mask], chunk)
    return total, detected, mt


# obs names for the same per-cell metric: scanpy, older scanpy / Kang, Seurat.
_QC_OBS_NAMES = {
    "total_counts": ("total_counts", "n_counts", "nCount_RNA"),
    "n_genes": ("n_genes_by_counts", "n_genes", "nFeature_RNA"),
    "pct_mt": ("pct_counts_mt", "percent.mt", "pct_counts_mito", "percent_mito"),
    "pct_ribo": ("pct_counts_ribo", "percent.ribo", "percent.rb", "pct_counts_rb"),
    "pct_hb": ("pct_counts_hb", "percent.hb", "percent.HB", "pct_counts_hemo"),
    "pct_malat1": ("pct_counts_malat1", "percent.malat1", "percent.MALAT1", "pct_malat1"),
}

# MALAT1 is retained in the nucleus: a cell with little of it may be cytoplasm
# without its nucleus (core/cluster_qc.py ``low_malat1``).
MALAT1_NAMES = ("MALAT1",)  # matched case-insensitively (mouse Malat1)


def malat1_mask(var_names: pd.Index) -> np.ndarray:
    """The MALAT1 / Malat1 column(s) of a gene index."""
    return np.asarray(pd.Index(var_names).str.upper().isin(MALAT1_NAMES))


def per_cell_qc(adata, ribo: bool = False, counts=None) -> dict:
    """Per-cell QC arrays: ``total_counts``, ``n_genes``, ``pct_mt`` and, when they
    can be had cheaply, ``pct_ribo``, ``pct_hb`` (haemoglobin genes for the
    dataset's species, ``core/haemoglobin.py``) and ``pct_malat1`` (share of
    counts from MALAT1); each None when not worked out or the genes are absent.

    Read from ``obs`` when present, otherwise computed from the counts matrix in
    one chunked pass (no mutation of the AnnData, no disk write). ``computed`` is
    True when one of the three core metrics had to be computed; ``has_mt`` is
    False when it was computed and no MT- genes exist (pct_mt is then all zero).
    ``counts``: (matrix, gene names) to compute from instead of the AnnData's own (a
    large dataset's counts sidecar).
    """
    obs = adata.obs

    def _first(names: tuple[str, ...]) -> np.ndarray | None:
        for n in names:
            if n in obs.columns:
                try:
                    return np.asarray(obs[n].to_numpy(), dtype=np.float64)
                except (TypeError, ValueError):
                    continue
        return None

    out = {k: _first(names) for k, names in _QC_OBS_NAMES.items()}
    if "transcript_counts" in obs.columns and "n_genes_by_counts" not in obs.columns:
        # Xenium's total_counts also holds its controls, which left X; the QC metrics step
        # replaces it with the genes' total, which is this column.
        out["total_counts"] = _first(("transcript_counts",))
    need = [k for k in ("total_counts", "n_genes", "pct_mt") if out[k] is None]
    # Ribosomal, haemoglobin and MALAT1 % are a bonus: worked out in the pass the
    # core metrics need, or, when ``ribo`` asks for them, in a pass of their own if the
    # matrix is in memory (one sparse pass is cheap; a backed file would be read
    # again from disk).
    extra_ok = bool(need) or (ribo and not adata.isbacked)
    want_ribo = out["pct_ribo"] is None and extra_ok
    want_hb = out["pct_hb"] is None and extra_ok
    want_malat1 = out["pct_malat1"] is None and extra_ok
    has_mt = True
    if need or want_ribo or want_hb or want_malat1:
        M, var_names = counts if counts is not None else _counts_matrix(adata)
        mt_mask = np.asarray(var_names.str.startswith("MT-") | var_names.str.startswith("mt-"))
        none = np.zeros(len(var_names), dtype=bool)
        ribo_mask = np.asarray(var_names.str.startswith(("RPS", "RPL", "Rps", "Rpl"))) \
            if want_ribo else none
        hb_mask = haemoglobin.hb_mask(var_names, detect_species(adata).species) if want_hb else none
        mal_mask = malat1_mask(var_names) if want_malat1 else none
        if (want_ribo or want_hb or want_malat1) and not _looks_like_counts(M):
            ribo_mask = hb_mask = mal_mask = none  # log or scaled X: no meaningful %
        if need or ribo_mask.any() or hb_mask.any() or mal_mask.any():
            tc, ng, (mt_counts, ribo_counts, hb_counts, mal_counts) = _row_sums(
                M, [mt_mask, ribo_mask, hb_mask, mal_mask])
            with np.errstate(divide="ignore", invalid="ignore"):
                pct = lambda part: np.where(tc > 0, part / tc * 100.0, 0.0)  # noqa: E731
                if out["pct_mt"] is None:
                    has_mt = bool(mt_mask.any())
                    out["pct_mt"] = pct(mt_counts) if has_mt else np.zeros_like(tc)
                if ribo_mask.any():
                    out["pct_ribo"] = pct(ribo_counts)
                if hb_mask.any():
                    out["pct_hb"] = pct(hb_counts)
                if mal_mask.any():
                    out["pct_malat1"] = pct(mal_counts)
            if out["total_counts"] is None:
                out["total_counts"] = tc
            if out["n_genes"] is None:
                out["n_genes"] = ng
    if has_mt and out["pct_mt"] is not None and not np.any(out["pct_mt"] > 0) and not _has_mt_genes(adata):
        # A % mito column of zeros on a matrix without MT- genes (the QC step ran
        # but had nothing to count) measures nothing: report it as unmeasurable,
        # not as a clean 0 %. A non-zero column is kept even then: authors often
        # drop MT genes after computing it.
        has_mt = False
    return {**out, "computed": bool(need), "has_mt": has_mt, "ribo_checked": bool(need) or ribo}


def _has_mt_genes(adata) -> bool:
    """Whether the matrix (or .raw) has any mitochondrial MT-/mt- genes."""
    names = [adata.var_names]
    if getattr(adata, "raw", None) is not None:
        names.append(adata.raw.var_names)
    return any(bool(n.str.startswith(("MT-", "mt-")).any()) for n in names)


def _keep_open() -> None:
    """Stands in for the file manager's ``close`` during ``_read_in_keeping_open``."""


def _read_in_keeping_open(adata: ad.AnnData) -> ad.AnnData:
    """anndata's ``AnnData.to_memory`` of the backed ``adata``, without the file close it
    ends with: a request may still be reading the backed matrices in another thread
    (``AnnDataAdaptor.pin``), and the adaptor closes the file once it is done
    (``_close_file``). The close is shadowed on this file manager only, for this call."""
    manager = adata.file
    manager.close = _keep_open
    try:
        return adata.to_memory()
    finally:
        del manager.close


def _close_file(adata: ad.AnnData) -> None:
    """Close a backed object's file (the class's close: never the stand-in above)."""
    manager = getattr(adata, "file", None)
    if manager is not None:
        type(manager).close(manager)


class _GatedFileManager(AnnDataFileManager):
    """The file manager of a dataset opened backed (not a large one: ``large_mode`` guards its
    own): opening, closing and looking up an element wait while an in-place save of the file
    holds the gate with the file closed (``AnnDataAdaptor.closed_for_write``), so a request that
    starts meanwhile reads the saved file, never a half-written one, and a drop of the dataset
    meanwhile closes the file after the save opened it again."""

    _gate: threading.RLock

    def __getitem__(self, key: str):
        with self._gate:
            return super().__getitem__(key)

    def open(self, file_name=None, filemode=None):
        with self._gate:
            if self.is_open and file_name is None and filemode is None:
                return
            super().open(file_name, filemode)

    def close(self):
        with self._gate:
            super().close()


def _gate_file(adata: ad.AnnData, gate: threading.RLock) -> None:
    """Make a backed AnnData's file manager a ``_GatedFileManager`` on ``gate``."""
    manager = adata.file
    manager.__class__ = _GatedFileManager
    manager._gate = gate


# How long an in-place save waits for the other requests reading a backed dataset to end
# before it saves by copying the file instead (``AnnDataAdaptor.closed_for_write``). Short:
# the atlas's reads beside an edit take under 0.6 s, and a long one (a 37 s gene filter) is
# not shortened by waiting, which only adds to the copy (10 s: 30-32 s per edit, Roihu).
IN_PLACE_WAIT_SECONDS = 2.0


# Adaptors still holding a backed object they no longer serve, its file open for the
# requests reading it (``AnnDataAdaptor._retire``); gone from here at the last unpin.
_closing: weakref.WeakSet = weakref.WeakSet()
_closing_lock = threading.Lock()


def closing(dataset_id: str) -> list[AnnDataAdaptor]:
    """The adaptors of ``dataset_id`` that still keep a let-go backed file open, the dataset
    manager's own or one it has dropped since. A request that took the backed object before
    a wait pins these as well when its read starts (``working_copy._pin``): looked up by id
    alone, a dropped adaptor is not found, and the last other reader's unpin closed the file
    under the late read (h5py: invalid identifier)."""
    with _closing_lock:
        return [a for a in _closing if getattr(a, "dataset_id", None) == dataset_id]


# Layer key -> obsm key of the protein modality (core/protein.py).
PROTEIN_LAYERS = {"protein": protein.CLR_KEY, "protein_counts": protein.COUNTS_KEY,
                  "protein_dsb": protein.DSB_KEY}

class AnnDataAdaptor:
    """Provides read-only access to a single h5ad file.

    Loads the AnnData object lazily on first access.
    """

    def __init__(self, h5ad_path: str, backed: bool = False) -> None:
        self.h5ad_path = h5ad_path
        # Open backed although the file is under BACKED_MIN_BYTES: the dataset manager
        # found its in-memory peak too big for the memory left (DatasetManager.reserve).
        self.force_backed = bool(backed)
        self.dataset_id: str | None = None  # set by the dataset manager
        self._adata: ad.AnnData | None = None
        self._memory_lock = threading.Lock()  # one read of a backed file into memory at a time
        # Requests reading the backed object (``pin``), and the backed objects let go of
        # while they read (``to_memory``, ``close``): their files are closed at the last unpin.
        self._pin_lock = threading.Lock()
        self._pins = 0
        self._pin_owners: dict[int | None, int] = {}  # request token (request_pins.owner) -> pins
        self._retired: list[ad.AnnData] = []
        # Held by an in-place save while the backed file is closed (``closed_for_write``).
        self._file_gate = threading.RLock()
        # The last save wrote the backed object's own file in place: nothing to reopen.
        self.saved_backed_in_place = False
        self._qc_cache: dict | None = None
        self._qc_cells: dict | None = None
        self._qc_lock = threading.Lock()  # ``qc_per_cell``: one pass, the others wait for it
        self._fingerprint: tuple[pd.Index, str] | None = None  # (obs_names hashed, hash)
        self._ranges: dict[tuple, tuple[float, float]] = {}  # (layer, id, shape) -> colour range
        self._large = _LargeFiles()  # a large dataset's sidecars (core/large_mode.py)

    @property
    def adata(self) -> ad.AnnData:
        if self._adata is None:
            logger.info("Loading %s", self.h5ad_path)
            file_size = Path(self.h5ad_path).stat().st_size
            # A large dataset (matrices on disk, core/large_layout.py) opens backed at any
            # size, its X behind a guard that refuses whole-matrix reads.
            large = large_mode.file_is_large(self.h5ad_path)
            # Backed mode for very large files (BACKED_MIN_BYTES, 2 GiB by default)
            if large or self.force_backed or opens_backed(file_size):
                # Large uns entries scView has no use for are not read (core/uns_left_out.py).
                adata = uns_left_out.read_h5ad(self.h5ad_path, backed="r")
                if large:
                    large_mode.guard_backed(adata, self._large.lock)
                    self._large.serve(adata, weakref.ref(self))
                else:
                    _gate_file(adata, self._file_gate)
                logger.info("Loaded in backed mode (%d bytes%s)", file_size,
                            ", large dataset" if large else "")
            else:
                adata = uns_left_out.read_h5ad(self.h5ad_path)
                logger.info("Loaded in memory (%d bytes)", file_size)
            if repair_slash_keys(adata.uns):
                logger.info("Re-keyed cached results saved under '/' keys")
            plain_params(adata.uns)  # a file from anndata < 0.7: one-element arrays
            if not adata.isbacked:
                # Protein counts that came without the CLR (a converted Seurat ADT
                # assay, totalVI's obsm): normalised here, in memory.
                protein.adopt_obsm(adata)
            # Spatial coordinates in scanpy/squidpy's layout (obs and uns are in memory
            # even when X is backed): library_id, uns["scview_spatial"].
            spatial.adopt(adata)
            cnv.drop_earlier_call(adata)  # a 0.92-0.93 call without tumour context
            self._large.opened(self.h5ad_path, large)
            # The markers / enrichment as saved, so a re-run's save keeps the old ones.
            uns_history.capture(self, adata)
            self._adata = adata
        return self._adata

    @property
    def isbacked(self) -> bool:
        """Whether the dataset is open backed (its X read from disk when used)."""
        return bool(getattr(self.adata, "isbacked", False))

    @property
    def is_large(self) -> bool:
        """Whether this is a large dataset: its matrices stay on disk, genes are read
        from the gene store, counts from their sidecar (``core/large_mode.py``)."""
        self.adata  # noqa: B018 - opening the file decides it
        return self._large.large

    def to_memory(self) -> ad.AnnData:
        """The dataset in memory from now on: a backed one is read whole and this adaptor
        serves the in-memory copy, so the backed object and its file handle are let go
        (``_retire``: at once, or when the last request reading it ends); one already in
        memory is returned as it is. Callers make room first (``core/working_copy.py``).
        A large dataset is never read in (``LargeDatasetError``): work on it reads its
        files in chunks."""
        if self.is_large:
            large_mode.refuse("Reading this dataset into memory", large_mode.REPROCESS)
        with self._memory_lock:
            adata = self.adata
            if getattr(adata, "isbacked", False):
                mem = _read_in_keeping_open(adata)  # arrays already in memory are shared
                protein.adopt_obsm(mem)  # as an in-memory open does
                spatial.adopt(mem)
                cnv.drop_earlier_call(mem)
                self._adata = mem
                request_pins.let_go(self)  # the request that reads it in is done with the file
                self._retire(adata)
                logger.info("Read %s into memory (%d x %d)", self.h5ad_path, mem.n_obs, mem.n_vars)
            return self._adata

    # -- requests reading the backed object ----------------------------------

    def pin(self, owner: int | None = None) -> Callable[[], None]:
        """Record that a request is reading this dataset (in a worker thread): a backed
        object the adaptor lets go of meanwhile (``to_memory``, ``close``) keeps its file
        open until the last such request ends, so a read that took the backed matrix
        before the switch finishes on it. Never waits. Returns the unpin (safe to call
        twice); call it when the read has ended, errors included.

        Without it, anndata's ``to_memory`` closed the file under a DE test that was
        reading the backed X in another thread (h5py: invalid identifier).

        ``owner``: whose read it is (``other_readers``); default the current request's."""
        owner = request_pins.owner() if owner is None else owner
        with self._pin_lock:
            self._pins += 1
            self._pin_owners[owner] = self._pin_owners.get(owner, 0) + 1
        done = False

        def unpin() -> None:
            nonlocal done
            with self._pin_lock:
                if done:
                    return
                done = True
                self._pins -= 1
                left = self._pin_owners.get(owner, 0) - 1
                if left > 0:
                    self._pin_owners[owner] = left
                else:
                    self._pin_owners.pop(owner, None)
                retired, self._retired = (self._retired, []) if self._pins == 0 else ([], self._retired)
                if retired:
                    with _closing_lock:
                        _closing.discard(self)
            for old in retired:
                _close_file(old)

        return unpin

    @contextlib.contextmanager
    def pinned(self):
        """``pin`` for the length of a block."""
        unpin = self.pin()
        try:
            yield self
        finally:
            unpin()

    def other_readers(self) -> int:
        """Pins of this adaptor (``pin``) taken by other requests than the current one
        (``request_pins.owner``; outside a request every pin is another's): the reads that may
        be using its backed file."""
        owner = request_pins.owner()
        with self._pin_lock:
            return self._pins - (self._pin_owners.get(owner, 0) if owner is not None else 0)

    @contextlib.contextmanager
    def closed_for_write(self, wait: float | None = None):
        """For a save written into the file this adaptor opened backed (``obs_writes``): yields
        True with the file closed and no other request reading it, and opens it again after the
        block; requests that start meanwhile wait for that (``_GatedFileManager``). Yields False,
        closing nothing, when other requests still read it after ``wait`` seconds (default
        ``IN_PLACE_WAIT_SECONDS``): a matrix they took from the file would stop working when it
        closed. A dataset in memory yields True at once (this adaptor holds no file open)."""
        adata = self._adata
        if adata is None or not getattr(adata, "isbacked", False):
            yield adata is not None
            return
        if self._large.large or not isinstance(adata.file, _GatedFileManager):
            yield False
            return
        deadline = time.monotonic() + (IN_PLACE_WAIT_SECONDS if wait is None else wait)
        while True:
            self._file_gate.acquire()
            if self.other_readers() <= 0 and not self._retired:
                break
            self._file_gate.release()
            if time.monotonic() >= deadline:
                yield False
                return
            time.sleep(0.05)
        try:
            manager = adata.file
            manager.close()
            try:
                yield True
            finally:
                manager.open()
        finally:
            self._file_gate.release()

    def _retire(self, old: ad.AnnData) -> None:
        """A backed object this adaptor no longer serves: its file is closed now, or by the
        last unpin while requests read it."""
        with self._pin_lock:
            if self._pins:
                self._retired.append(old)
                with _closing_lock:
                    _closing.add(self)
                return
        _close_file(old)

    # ------------------------------------------------------------------
    # Shape
    # ------------------------------------------------------------------

    def n_cells(self) -> int:
        return self.adata.n_obs

    def cells_fingerprint(self) -> str:
        """A short hash of the cell barcodes in order: equal for two datasets
        whose cell i is the same cell, so a saved session's cell indices and
        camera still mean the same cells. Labels, embeddings and genes don't
        change it; filtering or reordering cells does."""
        names = self.adata.obs_names
        if self._fingerprint is not None and self._fingerprint[0] is names:
            return self._fingerprint[1]
        h = hashlib.sha256(f"{len(names)}\n".encode())
        for start in range(0, len(names), 100_000):
            h.update("\n".join(map(str, names[start:start + 100_000])).encode())
            h.update(b"\n")
        fingerprint = h.hexdigest()[:24]
        self._fingerprint = (names, fingerprint)
        return fingerprint

    def known_cells_fingerprint(self) -> str | None:
        """The fingerprint when it is already hashed for the current cells, else
        None: never reads the file or hashes (the dataset list asks for it)."""
        if self._adata is None or self._fingerprint is None:
            return None
        names, fingerprint = self._fingerprint
        return fingerprint if names is self._adata.obs_names else None

    def n_genes(self) -> int:
        return self.adata.n_vars

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def available_embeddings(self) -> list[dict]:
        """Return list of embedding info dicts (name + dimensions)."""
        results = []
        for key in self.adata.obsm_keys():
            if key.startswith("X_") and key not in NOT_EMBEDDINGS:
                arr = self.adata.obsm[key]
                results.append({"name": key, "dimensions": arr.shape[1] if arr.ndim > 1 else 1})
        return results

    def get_embedding(self, name: str) -> np.ndarray:
        """Return embedding coordinates as float32 array, shape (n_cells, dims)."""
        if name not in self.adata.obsm:
            raise KeyError(f"Embedding '{name}' not found. Available: {self.adata.obsm_keys()}")
        arr = np.asarray(self.adata.obsm[name], dtype=np.float32)
        return arr

    # ------------------------------------------------------------------
    # Metadata (obs columns)
    # ------------------------------------------------------------------

    def obs_columns_info(self) -> list[dict]:
        """Return info about each obs column: name, dtype, n_unique, values (if categorical),
        and for a saved per-cell score what it holds (``saved_score``, core/saved_scores.py)."""
        from scview.core import saved_scores

        saved = saved_scores.record(self.adata)
        try:
            runs = saved_scores.current_runs(self.adata, saved) if saved else None
        except Exception as e:  # the listing never fails on it: no earlier-run flag then
            logger.warning("Could not read the runs saved scores came from: %s", e)
            runs = None
        results = []
        for col in self.adata.obs.columns:
            series = self.adata.obs[col]
            info: dict = {"name": col, "dtype": str(series.dtype)}
            if hasattr(series, "cat") or series.dtype.name == "category":
                cats = series.cat.categories.tolist()
                info["n_unique"] = len(cats)
                # Only inline values for low-cardinality categoricals usable as
                # discrete selectors/colour groups. High-cardinality columns
                # (e.g. cell_id, mis-typed continuous coords) would bloat the
                # payload by tens of MB across all datasets — mirror the object
                # branch and omit values beyond the cap.
                if len(cats) <= 100:
                    info["values"] = [str(c) for c in cats]
                    # Palette slot per value once a reorder pinned colours to labels.
                    slots = category_order.color_slots(self.adata, col)
                    if slots is not None:
                        info["color_slots"] = slots
            elif pd.api.types.is_bool_dtype(series):
                # A two-level categorical; the colour codes are int(value), see embeddings.
                info["n_unique"] = int(series.nunique())
                info["values"] = ["False", "True"]
            elif series.dtype == object:
                unique = series.unique()
                info["n_unique"] = len(unique)
                if len(unique) <= 100:
                    info["values"] = [str(v) for v in unique]
            else:
                info["n_unique"] = int(series.nunique())
            if col in saved:
                info["saved_score"] = saved_scores.obs_flag(saved[col], runs)
            results.append(info)
        return results

    def get_obs_column(self, name: str) -> pd.Series:
        """Return a single obs column as a pandas Series."""
        if name not in self.adata.obs.columns:
            raise KeyError(f"Column '{name}' not found in obs.")
        return self.adata.obs[name]

    def get_obs_summary(self, groupby: str) -> dict:
        """Return cell counts per group for a categorical obs column."""
        col = self.get_obs_column(groupby)
        counts = col.value_counts()
        return {str(k): int(v) for k, v in counts.items()}

    # ------------------------------------------------------------------
    # QC metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _qc_summary(arr: np.ndarray, n_bins: int) -> dict:
        """Histogram + summary stats for one QC metric."""
        arr = np.asarray(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {
                "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "q1": 0.0, "q3": 0.0,
                "hist": {"bin_edges": [], "counts": []},
            }
        counts, edges = np.histogram(arr, bins=n_bins)
        return {
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "q1": float(np.percentile(arr, 25)),
            "q3": float(np.percentile(arr, 75)),
            "hist": {"bin_edges": edges.tolist(), "counts": counts.tolist()},
        }

    def qc_per_cell(self, ribo: bool = False) -> dict:
        """Per-cell QC arrays (see ``per_cell_qc``), cached for the dataset's
        lifetime in memory; shared by the QC plots and the per-cluster flags.
        ``ribo`` also works out % ribosomal when obs lacks it (an extra pass)."""
        # One pass at a time: Data Assessment asks for it from several panels at once, and
        # each first call used to make its own pass over the counts (OOM at 4 GB, 10k cells).
        with self._qc_lock:
            cells = self._qc_cells
            if cells is None or (ribo and not cells["ribo_checked"]):
                counts = None
                if self.is_large:  # X holds log values: counts come from their sidecar
                    counts = (self.counts_matrix(what="Per-cell QC metrics not stored in obs"),
                              self.adata.var_names) if _qc_missing(self.adata.obs) else None
                self._qc_cells = per_cell_qc(self.adata, ribo=ribo, counts=counts)
            return self._qc_cells

    def qc_cached(self, ribo: bool = False) -> bool:
        """Whether ``qc_per_cell(ribo)`` answers from its cache (no pass over the counts)."""
        cells = self._qc_cells
        return cells is not None and (not ribo or bool(cells["ribo_checked"]))

    def qc_distributions(self, n_scatter: int = 5000, n_bins: int = 40) -> dict:
        """Per-cell QC distributions for the Data Assessment tab.

        Reads ``total_counts`` / ``n_genes_by_counts`` / ``pct_counts_mt`` from
        ``obs`` when present, otherwise computes them on demand from ``X`` (no
        mutation of the AnnData, no disk write). Returns per-metric histograms +
        summary stats and a downsampled total_counts-vs-genes scatter (coloured
        by % mito) so the payload stays small even for hundreds of thousands of
        cells. Result is cached on the adaptor for the dataset's lifetime.
        """
        if self._qc_cache is not None:
            return self._qc_cache

        obs = self.adata.obs

        def _col(name: str) -> np.ndarray | None:
            if name in obs.columns:
                return np.asarray(obs[name].to_numpy(), dtype=np.float64)
            return None

        # Counts, not whatever X holds: summing a scaled X gave negative
        # "counts per cell" (see _counts_matrix). ``ribo``: the extras too (MALAT1 %),
        # in the pass cluster QC needs anyway (cached).
        cells = self.qc_per_cell(ribo=True)
        total_counts, n_genes, pct_mt = cells["total_counts"], cells["n_genes"], cells["pct_mt"]
        computed = cells["computed"]

        has_mt = bool(cells.get("has_mt", True))
        metrics = {
            "n_genes_by_counts": self._qc_summary(n_genes, n_bins),
            "total_counts": self._qc_summary(total_counts, n_bins),
        }
        if has_mt:  # else no MT genes: a histogram of zeros would read as "clean"
            metrics["pct_counts_mt"] = self._qc_summary(pct_mt, n_bins)
        # Optional metrics contributed by later QC analyses (doublet detection,
        # cell-cycle scoring, ribo/hemo QC) — included once they exist in obs, so
        # the plot set grows as the user runs more steps.
        for name in ("doublet_score", "doublet_score_classifier", "S_score", "G2M_score",
                     "dissociation_stress_score",
                     "pct_counts_ribo", "pct_counts_hb", "pct_control"):
            col = _col(name)
            if col is not None:
                metrics[name] = self._qc_summary(col, n_bins)
        if cells.get("pct_malat1") is not None:  # None: no MALAT1 gene, or not counts
            metrics["pct_malat1"] = self._qc_summary(cells["pct_malat1"], n_bins)

        n = int(len(total_counts))
        idx = np.linspace(0, n - 1, n_scatter).astype(int) if n > n_scatter else np.arange(n)
        scatter = {
            "x": total_counts[idx].tolist(),
            "y": n_genes[idx].tolist(),
            "color": pct_mt[idx].tolist() if has_mt else [],
            "x_label": "total_counts",
            "y_label": "n_genes_by_counts",
            "color_label": "pct_counts_mt" if has_mt else "",
            "n_shown": int(len(idx)),
        }

        result = {
            "n_cells": n,
            "computed_on_demand": computed,
            "has_mt": has_mt,
            "metrics": metrics,
            "scatter": scatter,
        }
        from scview.core.qc_filter import not_counts_note

        note = not_counts_note(self.adata)  # obs QC columns an old QC metrics step took from a processed X
        if note:
            result["not_counts_note"] = note
        self._qc_cache = result
        return result

    # ------------------------------------------------------------------
    # Expression layers
    # ------------------------------------------------------------------

    def _protein_layer(self, layer: str) -> bool:
        """Whether ``layer`` is a protein layer this dataset has (``protein_dsb`` only
        once DSB was computed, ``core/dsb.py``)."""
        return (layer in PROTEIN_LAYERS and protein.has_protein(self.adata)
                and PROTEIN_LAYERS[layer] in self.adata.obsm)

    def _var_names_for_layer(self, layer: str) -> list[str]:
        """Return gene names for a given expression layer key. The protein
        modality (CITE-seq) is read as more layers: ``protein`` (CLR),
        ``protein_counts`` and, once computed, ``protein_dsb``, with the protein
        names as its genes."""
        if self._protein_layer(layer):
            return protein.protein_names(self.adata)
        if layer == "raw":
            if self.adata.raw is not None:
                return self.adata.raw.var_names.tolist()
            raise KeyError("Layer 'raw' requested but adata.raw is not available.")
        if layer == "X":
            return self.adata.var_names.tolist()
        # Named layer in adata.layers — shares var_names with adata.X
        if layer in self.adata.layers:
            return self.adata.var_names.tolist()
        raise KeyError(
            f"Layer '{layer}' not found. Available: {[lyr['key'] for lyr in self.available_expression_layers()]}"
        )

    def _get_matrix_for_layer(self, layer: str):
        """Return the expression matrix for a given layer key."""
        if self._protein_layer(layer):
            return self.adata.obsm[PROTEIN_LAYERS[layer]].to_numpy(dtype=np.float32)
        if layer == "raw":
            if self.adata.raw is not None:
                return self.adata.raw.X
            raise KeyError("Layer 'raw' requested but adata.raw is not available.")
        if layer == "X":
            return self.adata.X
        if layer in self.adata.layers:
            return self.adata.layers[layer]
        raise KeyError(f"Layer '{layer}' not found.")

    def available_expression_layers(self) -> list[dict]:
        """Return list of available expression layers with metadata.

        Each entry has keys: key, label, n_genes.
        """
        layers: list[dict] = []

        # raw: log-normalised after scView's pipeline; an imported file's .raw often holds
        # the raw COUNTS instead (CELLxGENE), and the label says so.
        if self.adata.raw is not None:
            try:
                counts = _looks_like_counts(self.adata.raw.X)
            except Exception:  # noqa: BLE001 - an unreadable .raw: no claim about it
                counts = False
            layers.append({
                "key": "raw",
                "label": "Counts (raw)" if counts else "Log-normalized (raw)",
                "n_genes": len(self.adata.raw.var_names),
            })

        # X: the log-normalised values after scView's pipeline (scaling plans only the
        # matrix PCA reads, core/scaling.py); z-scores or residuals of every gene in a
        # dataset an older scView processed; or whatever an upload holds.
        n_x = self.adata.n_vars
        try:
            scaled = scaling.holds_scaled(self.adata.X, rows=200)
        except Exception:  # noqa: BLE001 - an unreadable X: no claim about it
            scaled = False
        if scaled:
            label = "Scaled (X)"
        elif scaling.read_plan(self.adata) is not None:
            label = "Log-normalized (X)"
        else:
            label = "Main matrix (X)"
        if self.adata.raw is not None and n_x < len(self.adata.raw.var_names):
            label = f"{label}, {n_x} of {len(self.adata.raw.var_names)} genes"
        layers.append({"key": "X", "label": label, "n_genes": n_x})

        # Named layers (counts, spliced, unspliced, etc.)
        for name in self.adata.layers:
            layers.append({
                "key": name,
                "label": name,
                "n_genes": self.adata.n_vars,
            })

        return layers

    def protein_info(self) -> dict | None:
        """The protein modality (CITE-seq antibodies), or None: names in panel
        order, the isotype controls among them, and the layer keys to read it."""
        names = protein.protein_names(self.adata)
        if not names:
            return None
        from scview.core import dsb

        rec = dsb.read_record(self.adata)
        return {
            "names": names,
            "controls": [n for n in names if protein.is_control(n)],
            "layer": "protein",
            "counts_layer": "protein_counts",
            "normalisation": "CLR per cell",
            # DSB (core/dsb.py), once computed: its layer and how it was made
            "dsb_layer": "protein_dsb" if rec is not None else None,
            "dsb": None if rec is None else {
                "mode": rec["mode"], "isotypes": rec["isotypes"], "n_droplets": rec["n_droplets"],
                "denoise": rec["denoise"], "method": rec["method"]},
        }

    def uns_left_out(self) -> dict | None:
        """The large uns entries of the file that scView does not read, with their sizes
        and the sentence that says so (``core/uns_left_out.py``); None when there are none.
        A large dataset is edited in place: its file keeps them on disk, and the note says so."""
        return uns_left_out.summary(self.adata, in_place=self.is_large)

    def _raw_holds_counts(self) -> bool:
        from scview.core.pipeline import looks_like_counts

        try:
            return looks_like_counts(self.adata.raw.X)
        except Exception:  # noqa: BLE001 - an unreadable .raw: no claim about it
            return False

    def layer_label(self, layer: str) -> str:
        """The layer's label as the layer menu shows it ("Counts (raw)", "Log-normalized (X)")."""
        return next((lyr["label"] for lyr in self.available_expression_layers() if lyr["key"] == layer),
                    layer)

    def default_expression_layer(self) -> str:
        """The default layer key: 'raw' when there is one, else 'X'; but 'X' when .raw
        holds raw counts beside a log-normalised X of (nearly) the same genes, as a
        CELLxGENE file does. Plots on counts track library depth (Wilson 2022: per-donor
        dot plots and violins on counts ranked donors by depth); log-normalised values
        are what the per-donor box, DE and markers read."""
        raw = self.adata.raw
        if raw is None:
            return "X"
        key = (id(raw.X), id(self.adata.X))
        cached = getattr(self, "_default_layer", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        layer = "raw"
        try:
            X = self.adata.X
            if (_looks_like_counts(raw.X) and X is not None and self.adata.n_vars >= 0.9 * raw.n_vars
                    and not _looks_like_counts(X) and not scaling.holds_scaled(X, rows=200)):
                from scview.core import sparse_sums

                # A backed CSC: its first columns. 200 of its rows read every column
                # (PSC liver: +1.36 GiB and 7.5 s on every open, reserved 0.11 GB).
                head = (sparse_sums.first_columns(X, 20_000).data if sparse_sums.csc_on_disk(X)
                        else _dense_rows(X[: min(200, X.shape[0])]))
                if head.size and head.min() >= 0:
                    layer = "X"
        except Exception:  # noqa: BLE001 - an unreadable matrix: keep the old default
            layer = "raw"
        self._default_layer = (key, layer)
        return layer

    # ------------------------------------------------------------------
    # Gene names and expression
    # ------------------------------------------------------------------

    def _expression_var_names(self) -> list[str]:
        """Return gene names from the best available expression source.

        Prefers adata.raw.var_names (log-normalized, all genes) over
        adata.var_names (which may be scaled/subset to HVGs after pipeline).
        """
        return self._var_names_for_layer(self.default_expression_layer())

    def gene_names(self) -> list[str]:
        """Return all gene/variable names."""
        return self._expression_var_names()

    def search_genes(self, query: str, limit: int = 20) -> list[str]:
        """Case-insensitive prefix search for gene names."""
        q = query.lower()
        results = [
            name
            for name in self._expression_var_names()
            if name.lower().startswith(q)
        ]
        results.sort(key=str.lower)
        return results[:limit]

    def get_expression(
        self, gene_names: list[str], layer: str | None = None
    ) -> np.ndarray:
        """Return expression matrix for requested genes, shape (n_cells, n_genes).

        Parameters
        ----------
        gene_names : list[str]
            Gene names to retrieve.
        layer : str, optional
            Expression layer key (e.g. "raw", "X", "counts"). Defaults to
            ``default_expression_layer()``.

        Returns dense float32 array with NaN replaced by 0.
        """
        if layer is None:
            layer = self.default_expression_layer()

        var_names = self._var_names_for_layer(layer)
        X = self._get_matrix_for_layer(layer)

        # Find gene indices
        indices = []
        for g in gene_names:
            if g in var_names:
                indices.append(var_names.index(g))

        if not indices:
            return np.zeros((self.n_cells(), 0), dtype=np.float32)

        if layer == "X" and self.is_large:  # from the gene store, never the on-disk CSR
            dense = self.n_cells() * len(indices) * 4
            if dense > large_mode.MAX_READ_BYTES:
                large_mode.refuse(
                    f"Every cell's values for {len(indices)} genes at once",
                    f"they would take {dense / 2**30:.1f} GB as a dense table; ask for fewer genes")
            block = self.gene_block(np.asarray(indices))
            return np.nan_to_num(block.toarray().astype(np.float32, copy=False), nan=0.0)

        # Extract expression data — handle scipy sparse, backed sparse datasets,
        # and dense arrays via duck typing
        # Read the columns in increasing order, once each (an on-disk h5py matrix
        # rejects anything else), then put them back in the requested order.
        order, inverse = np.unique(np.asarray(indices), return_inverse=True)
        if is_on_disk_csr(X):  # never ``X[:, order]``: anndata would read all of it
            data = on_disk_csr_columns(X, order)
        else:
            sliced = X[:, order]
            if hasattr(sliced, 'toarray'):
                data = sliced.toarray()
            else:
                data = np.asarray(sliced)
        data = data[:, inverse]

        return np.nan_to_num(data.astype(np.float32), nan=0.0)

    def get_expression_for_violin(
        self, gene: str, groupby: str, layer: str | None = None
    ) -> dict[str, list[float]]:
        """Return expression values grouped for violin plot rendering."""
        expr = self.get_expression([gene], layer=layer)
        if expr.shape[1] == 0:
            return {}

        values = expr[:, 0]
        groups = self.get_obs_column(groupby)
        result: dict[str, list[float]] = {}
        for group_val in groups.unique():
            mask = groups == group_val
            result[str(group_val)] = values[mask].tolist()
        return result

    def expression_by_group(
        self, gene_names: list[str], groupby: str, layer: str | None = None,
        values: np.ndarray | None = None,
    ) -> dict:
        """Mean expression and fraction of expressing cells per group, for the
        marker dot plot and heatmap. Genes missing from the layer are dropped.
        ``values``: what ``get_expression(gene_names, layer)`` gave a caller that has
        read it already (the gene report), used instead of a second read.

        ``mean``, ``mean_expressing`` and ``fraction`` are indexed [group][gene].
        ``mean`` is over all of a group's cells, so it mixes how many cells
        express a gene with how much; ``mean_expressing`` is over the cells
        with a value above 0 only (0 when none), so it carries the level alone
        (Seurat / scanpy's ``mean_only_expressed``). ``scale_range`` is the
        layer's fixed colour range (``core/expression_range.py``), the same
        whatever genes and groups are asked for.
        """
        if layer is None:
            layer = self.default_expression_layer()
        present = set(self._var_names_for_layer(layer))
        genes = [g for g in dict.fromkeys(gene_names) if g in present]
        col = self.get_obs_column(groupby)
        if isinstance(col.dtype, pd.CategoricalDtype):
            groups = [str(c) for c in col.cat.categories if (col == c).any()]
        else:
            groups = sorted(str(v) for v in col.dropna().unique())
        labels = col.astype(str).to_numpy()
        if values is not None and values.shape != (len(labels), len(genes)):
            values = None  # not these genes (one missing from the layer): read
        if layer == "X" and self.is_large and genes:
            block = self.gene_block(genes) if values is None else values
            stats = _group_stats_sparse(block, labels, groups)
            return {
                "groupby": groupby, "layer": layer, "layer_label": self.layer_label(layer),
                "groups": groups, "genes": genes, **stats,
                "scale_range": list(self.layer_scale_range(layer)),
            }
        if values is not None:
            expr = values
        else:
            expr = self.get_expression(genes, layer=layer) if genes else np.zeros((len(labels), 0))
        mean, mean_expressing, fraction = [], [], []
        for g in groups:
            sub = expr[labels == g]
            expressing = sub > 0
            n_expressing = expressing.sum(axis=0)
            level = np.where(sub > 0, sub, 0).sum(axis=0) / np.maximum(n_expressing, 1)
            mean.append([round(float(v), 4) for v in sub.mean(axis=0)])
            mean_expressing.append([round(float(v), 4) for v in level])
            fraction.append([round(float(v), 4) for v in expressing.mean(axis=0)])
        return {
            "groupby": groupby, "layer": layer, "layer_label": self.layer_label(layer),
            "groups": groups, "genes": genes,
            "mean": mean, "mean_expressing": mean_expressing, "fraction": fraction,
            "scale_range": list(self.layer_scale_range(layer)),
        }

    def expression_for_cells(
        self, gene_names: list[str], cells: np.ndarray, layer: str | None = None
    ) -> dict:
        """``expression_by_group``'s mean, mean_expressing and fraction over one set
        of cells (a selection: C035's "Selection" row of the marker plots), one value
        per gene found in the layer. ``cells``: unique row positions."""
        if layer is None:
            layer = self.default_expression_layer()
        present = set(self._var_names_for_layer(layer))
        genes = [g for g in dict.fromkeys(gene_names) if g in present]
        cells = np.asarray(cells, dtype=np.int64)
        labels = np.full(len(cells), "selection", dtype=object)
        if not genes:
            stats = {"mean": [[]], "mean_expressing": [[]], "fraction": [[]]}
        elif layer == "X" and self.is_large:
            stats = _group_stats_sparse(self.gene_block(genes, cells), labels, ["selection"])
        else:
            sub = self.get_expression(genes, layer=layer)[cells]
            n_expressing = (sub > 0).sum(axis=0)
            level = np.where(sub > 0, sub, 0).sum(axis=0) / np.maximum(n_expressing, 1)
            as_row = lambda a: [[round(float(v), 4) for v in a]]  # noqa: E731
            stats = {"mean": as_row(sub.mean(axis=0)), "mean_expressing": as_row(level),
                     "fraction": as_row(n_expressing / max(len(cells), 1))}
        return {"layer": layer, "genes": genes, "n_cells": int(len(cells)),
                "mean": stats["mean"][0], "mean_expressing": stats["mean_expressing"][0],
                "fraction": stats["fraction"][0]}

    def layer_scale_range(self, layer: str) -> tuple[float, float]:
        """The layer's fixed colour range for marker plots, cached per matrix."""
        source = (
            self.adata.obsm[PROTEIN_LAYERS[layer]]
            if self._protein_layer(layer)
            else self._get_matrix_for_layer(layer)
        )
        # A backed X is a new object at each access: its key is the file, not the object.
        key = ((layer, "on disk", tuple(source.shape)) if self.isbacked and layer == "X"
               else (layer, id(source), tuple(source.shape)))
        if key not in self._ranges:
            self._ranges[key] = expression_range.layer_range(self._get_matrix_for_layer(layer))
        return self._ranges[key]

    # ------------------------------------------------------------------
    # Clustering helpers
    # ------------------------------------------------------------------

    _CLUSTERING_CANDIDATES = CLUSTERING_CANDIDATES

    def active_clustering_column(self) -> str | None:
        """Return the best clustering column name.

        Checks adata.uns['scview_active_clustering'] first (set by pipeline
        re-clustering), then falls back to standard candidate column names.
        """
        active = self.adata.uns.get("scview_active_clustering")
        if active and active in self.adata.obs.columns:
            return active
        for candidate in self._CLUSTERING_CANDIDATES:
            if candidate in self.adata.obs.columns:
                return candidate
        return None

    def user_annotation_columns(self) -> list[str]:
        """The hand-label columns (uns ``scview_user_annotations``) still in obs."""
        return user_columns(self.adata)

    def app_annotation_columns(self) -> dict[str, str]:
        """Cell-type columns scView's annotator wrote, and how (celltypist | llm |
        marker_score), so pickers can put an author's own labels first."""
        from scview.core import celltypist_fit

        uns, obs = self.adata.uns, self.adata.obs.columns
        out = {c: "celltypist" for c in celltypist_fit.run_columns(self.adata)}
        for suffix, method in (("_llm_mapping", "llm"), ("_markerscore_mapping", "marker_score")):
            for key in uns:
                col = str(key)[: -len(suffix)] if str(key).endswith(suffix) else None
                if col and col in obs:
                    out.setdefault(col, method)
        return out

    # ------------------------------------------------------------------
    # Marker genes
    # ------------------------------------------------------------------

    def has_markers(self, column: str | None = None) -> bool:
        if column:  # a table ranked on raw counts is stale: none (core/marker_matrix.py)
            return resolve_markers_key(self.adata.uns, column, self.adata) is not None
        return "rank_genes_groups" in self.adata.uns or any(
            markers_column(k) is not None for k in self.adata.uns
        )

    def marker_columns(self) -> list[str]:
        """Return list of obs columns that have pre-computed markers."""
        cols = []
        for key in self.adata.uns:
            if markers_column(key) is not None:
                cols.append(markers_column(key))
        if not cols and "rank_genes_groups" in self.adata.uns:
            rgg = self.adata.uns["rank_genes_groups"]
            groupby = rgg.get("params", {}).get("groupby", "")
            if groupby:
                cols.append(groupby)
        return cols

    def get_markers(
        self, groupby: str | None = None, column: str | None = None, n_genes: int = 100,
    ) -> pd.DataFrame | None:
        """Extract marker genes from adata.uns.

        Parameters
        ----------
        groupby : str, optional
            Filter to a specific group value.
        column : str, optional
            Obs column whose markers to retrieve. If None, uses default key.
        n_genes : int
            Max genes to return per group (default 100).

        Returns a DataFrame with columns: group, gene, logfoldchange, pval, pval_adj,
        pct_in, pct_out, and the specificity columns of ``core/marker_specificity.py``
        (tau, pct_max_other, max_other_group, pct_ratio) when they can be computed.
        """
        # A file's own markers are often under the bare key with params.groupby set.
        uns_key = resolve_markers_key(self.adata.uns, column or "", self.adata)
        if uns_key is None:
            return None

        rgg = self.adata.uns[uns_key]
        groups = list(rgg["names"].dtype.names) if hasattr(rgg["names"].dtype, "names") else []

        if not groups:
            return None

        rows = []
        for group in groups:
            if groupby and group != groupby:
                continue
            total_genes = len(rgg["names"][group])
            limit = min(n_genes, total_genes)
            genes = [str(g) for g in rgg["names"][group][:limit]]
            spec = marker_specificity.columns_for_group(rgg, str(group), genes)
            for i in range(limit):
                gene_name = str(rgg["names"][group][i])
                row = {
                    "group": str(group),
                    "gene": gene_name,
                }
                if "logfoldchanges" in rgg:
                    row["logfoldchange"] = float(rgg["logfoldchanges"][group][i])
                if "pvals" in rgg:
                    row["pval"] = float(rgg["pvals"][group][i])
                if "pvals_adj" in rgg:
                    row["pval_adj"] = float(rgg["pvals_adj"][group][i])
                if "pts" in rgg and rgg["pts"] is not None:
                    pts = rgg["pts"]
                    try:
                        if hasattr(pts, "loc"):
                            # pts is a DataFrame (scanpy >= 1.8) — index by gene name
                            row["pct_in"] = float(pts.loc[gene_name, group])
                        elif hasattr(pts.dtype, "names") and group in pts.dtype.names:
                            # pts is a recarray
                            row["pct_in"] = float(pts[group][i])
                    except (KeyError, IndexError):
                        pass
                if "pts_rest" in rgg and rgg["pts_rest"] is not None:
                    pts_rest = rgg["pts_rest"]
                    try:
                        if hasattr(pts_rest, "loc"):
                            row["pct_out"] = float(pts_rest.loc[gene_name, group])
                        elif hasattr(pts_rest.dtype, "names") and group in pts_rest.dtype.names:
                            row["pct_out"] = float(pts_rest[group][i])
                    except (KeyError, IndexError):
                        pass
                for field, values in spec.items():
                    value = values[i]
                    row[field] = value if value is None or isinstance(value, str) else float(value)
                rows.append(row)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Trajectory / pseudotime
    # ------------------------------------------------------------------

    def available_pseudotime_columns(self) -> list[str]:
        """Find obs columns that look like pseudotime values."""
        candidates = []
        for col in self.adata.obs.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in ("pseudotime", "dpt_", "latent_time", "monocle")):
                if pd.api.types.is_numeric_dtype(self.adata.obs[col]):
                    candidates.append(col)
        return candidates

    # ------------------------------------------------------------------
    # Cell-level metadata
    # ------------------------------------------------------------------

    def get_cell_metadata(self, index: int) -> dict:
        """Return all obs values for a single cell at the given integer index."""
        if index < 0 or index >= self.n_cells():
            raise IndexError(f"Cell index {index} out of range [0, {self.n_cells()}).")
        row = self.adata.obs.iloc[index]
        result: dict = {}
        for col in self.adata.obs.columns:
            val = row[col]
            # Convert numpy/pandas types to JSON-serializable Python types
            if pd.isna(val):
                result[col] = None
            elif hasattr(val, "item"):
                result[col] = val.item()
            else:
                result[col] = str(val) if not isinstance(val, (int, float, bool, str)) else val
        return result

    # ------------------------------------------------------------------
    # Cross-tabulation
    # ------------------------------------------------------------------

    def get_obs_crosstab(self, row_col: str, col_col: str, facet_col: str | None = None) -> dict:
        """Return a cross-tabulation of two obs columns.

        Returns dict with keys: row_values, col_values, counts (2-D list). With
        ``facet_col`` (e.g. the condition, for one bar per sample split by
        condition) also facet_values and facet_counts[facet][row][col], on the
        same rows and columns.
        """
        row_series = self.get_obs_column(row_col)
        col_series = self.get_obs_column(col_col)
        ct = pd.crosstab(row_series, col_series)
        out = {
            "row_values": [str(v) for v in ct.index.tolist()],
            "col_values": [str(v) for v in ct.columns.tolist()],
            "counts": ct.values.tolist(),
        }
        if facet_col:
            facet = self.get_obs_column(facet_col)
            if isinstance(facet.dtype, pd.CategoricalDtype):
                present = set(facet.dropna().astype(str))
                facet_values = [str(c) for c in facet.cat.categories if str(c) in present]
            else:
                facet_values = sorted({str(v) for v in facet.dropna()})
            labels = facet.astype(str).where(facet.notna())
            out["facet_values"] = facet_values
            out["facet_counts"] = [
                pd.crosstab(row_series[(labels == f).to_numpy()], col_series[(labels == f).to_numpy()])
                .reindex(index=ct.index, columns=ct.columns, fill_value=0)
                .astype(int).values.tolist()
                for f in facet_values
            ]
        return out

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Called when the dataset manager drops this adaptor. A backed file is closed
        (reading it again is cheap). An in-memory dataset is kept for the requests
        that took this adaptor before the drop: dropping it made their next ``adata``
        read the whole file again outside the manager's cache and its memory check
        (after a stopped run on ovary, 3.2 GB beside the copy being reopened: the
        backend was killed). It is freed when the last of them lets go. A large
        dataset's files are closed (its gene store, counts and h5ad, opened again,
        without a new check, if such a request reads a gene) but its tables are kept
        the same way: at a million cells they are a gigabyte a re-read would hold twice.
        A gene-store rebuild is stopped."""
        self._large.close()
        if self._large.large and self._adata is not None:
            if self._adata.file is not None:
                self._adata.file.close()
            return
        if self._adata is not None and getattr(self._adata, "isbacked", False):
            old, self._adata = self._adata, None
            self._retire(old)  # after the requests still reading it

    def drop_read_in(self) -> None:
        """Let go of a backed dataset's in-memory copy (``to_memory``) once the manager has
        dropped this adaptor after the edit that read it in has saved
        (``working_copy.reopen_backed``): the copy is then garbage for the memory give-back
        rather than kept for as long as the route holds the adaptor. A request still reading
        this adaptor opens the file backed again (a file handle and the tables, never the
        matrix) instead of the copy. Only for a dataset that opens backed (``close`` keeps
        an in-memory dataset on purpose); a no-op otherwise."""
        if self.holds_read_in():
            self._adata = None

    def holds_read_in(self) -> bool:
        """Whether this adaptor serves an in-memory copy (``to_memory``) of a file that opens
        backed: ``drop_read_in`` would put the dataset back on disk."""
        if self._large.large or self._adata is None or getattr(self._adata, "isbacked", False):
            return False
        return bool(self.force_backed or opens_backed(Path(self.h5ad_path).stat().st_size))

    # ------------------------------------------------------------------
    # Large datasets: matrices on disk (core/large_mode.py)
    # ------------------------------------------------------------------

    def gene_store(self) -> gene_store_mod.GeneStore | None:
        """The large dataset's open gene store, checked against X once (``mismatch``);
        None when it is missing, stale or being rebuilt (``large_info`` says why)."""
        return self._large.store(self.adata) if self.is_large else None

    def gene_block(self, genes, cells=None):
        """Genes (names or X column positions) as a sparse cells x genes block (CSC) of a
        large dataset's X: from the gene store, or, while it is missing or rebuilt, by
        one pass over the on-disk rows (memory-bounded, slow)."""
        store = self.gene_store()
        if store is not None:
            return store.genes(genes, cells)
        return self._large.scan_genes(self.adata, genes, cells)

    def gene_means(self) -> np.ndarray:
        """A large dataset's genes' means over all cells (for score_genes' control
        genes): one pass over the gene store, kept while the store is."""
        store = self.gene_store()
        if store is None:
            large_mode.refuse("Gene means", "the gene-major copy is not ready")
        cached = self._large.means
        if cached is None or cached[0] != self._large.store_stat():
            from scview.core.large_views import gene_means

            self._large.means = cached = (self._large.store_stat(), gene_means(store))
        return cached[1]

    def counts_matrix(self, what: str = "This view"):
        """A large dataset's counts (``OnDiskMatrix`` of the counts sidecar, row reads
        only), checked once against the cells and genes; ``LargeDatasetError`` naming
        ``what`` when the sidecar is missing or holds other cells."""
        if not self.is_large:
            raise ValueError("Only a large dataset keeps its counts in a sidecar")
        return self._large.counts(self.adata, what)

    def large_info(self) -> dict | None:
        """For the UI: whether the matrices stay on disk, and the state of the gene store
        and the counts (None for a dataset in memory)."""
        if not self.is_large:
            return None
        return self._large.info(self.adata)

    def store_rebuild_needed(self) -> bool:
        """Whether a large dataset's gene store is missing or stale and not being rebuilt."""
        return self.is_large and self._large.rebuild_needed(self.adata)

    def start_store_rebuild(self) -> bool:
        """Rebuild a missing or stale gene store in a background thread (the dataset
        manager makes room first); whether one was started."""
        return self.is_large and self._large.start_rebuild(self.adata)

    def write_in_place(self, *, obs: bool = True, uns_keys=(), uns_removed=(), obsm_keys=(),
                       obsp_keys=(), var: bool = False) -> None:
        """Save an obs / uns / obsm / obsp edit of a large dataset into its h5ad, X untouched
        (``large_mode.write_in_place``). Call with the dataset's edit lock held, in a
        worker thread."""
        uns_history.before_save(self, self.adata)
        large_mode.write_in_place(self.adata, self.h5ad_path, self._large.lock, obs=obs,
                                  uns_keys=uns_keys, uns_removed=uns_removed, obsm_keys=obsm_keys,
                                  obsp_keys=obsp_keys, var=var)


def _qc_missing(obs: pd.DataFrame) -> bool:
    """Whether obs lacks one of the per-cell QC metrics ``per_cell_qc`` must have."""
    return any(not any(n in obs.columns for n in _QC_OBS_NAMES[k])
               for k in ("total_counts", "n_genes", "pct_mt"))


def _group_stats_sparse(block, labels: np.ndarray, groups: list[str]) -> dict:
    """``expression_by_group``'s mean, mean_expressing and fraction from a sparse
    cells x genes block (CSC) without densifying it: per gene, sums of its stored
    values by group (every value not stored is 0)."""
    import scipy.sparse as sp

    block = sp.csc_matrix(block)
    index = {g: i for i, g in enumerate(groups)}
    codes = pd.Series(labels).map(index).fillna(-1).to_numpy(dtype=np.int64)
    n_groups, k = len(groups), block.shape[1]
    size = np.bincount(codes[codes >= 0], minlength=n_groups).astype(np.float64)
    sums = np.zeros((n_groups, k))
    pos_sums = np.zeros((n_groups, k))
    n_pos = np.zeros((n_groups, k))
    for j in range(k):
        p0, p1 = block.indptr[j], block.indptr[j + 1]
        c = codes[block.indices[p0:p1]]
        v = np.asarray(block.data[p0:p1], dtype=np.float64)
        ok = c >= 0
        c, v = c[ok], v[ok]
        sums[:, j] = np.bincount(c, weights=v, minlength=n_groups)
        pos = v > 0
        pos_sums[:, j] = np.bincount(c[pos], weights=v[pos], minlength=n_groups)
        n_pos[:, j] = np.bincount(c[pos], minlength=n_groups)
    per_cell = np.maximum(size, 1)[:, None]
    level = pos_sums / np.maximum(n_pos, 1)
    as_rows = lambda a: [[round(float(v), 4) for v in row] for row in a]  # noqa: E731
    return {"mean": as_rows(sums / per_cell), "mean_expressing": as_rows(level),
            "fraction": as_rows(n_pos / per_cell)}


# Free disk a gene-store rebuild needs per stored value: the store (~6 bytes, gzip) and the
# build's spill files beside it (8 bytes, core/gene_store.py).
REBUILD_DISK_PER_VALUE = 14


class _LargeFiles:
    """The sidecars of one adaptor's large dataset: the gene store and the counts,
    opened on first use, checked once, closed with the adaptor; and a background
    rebuild of a missing or stale gene store."""

    def __init__(self) -> None:
        # Orders reads of the backed file against in-place writes (large_mode).
        self.lock = threading.RLock()
        self.large = False
        self.path: str | None = None
        self._open_lock = threading.RLock()
        self._store: gene_store_mod.GeneStore | None = None
        self._store_ok: tuple | None = None  # (path, mtime_ns, size) of the store found good
        self._store_note: str | None = None
        self._counts: tuple | None = None  # (h5py file, OnDiskMatrix)
        self._counts_ok: tuple | None = None
        self._counts_note: str | None = None
        self._rebuild: threading.Thread | None = None
        self._rebuild_stop = threading.Event()
        self._rebuild_progress: tuple[int, int] | None = None
        self.means: tuple | None = None  # (store file's stat, per-gene means): gene_means

    def opened(self, h5ad_path: str, large: bool) -> None:
        self.path, self.large = h5ad_path, large

    @staticmethod
    def serve(adata, adaptor_ref) -> None:
        """Let the backed X answer reads of a few genes from the gene store, and the
        helpers that look for counts find the sidecar (core/large_mode.py). Weak
        references: the AnnData must not keep its adaptor alive."""

        def columns(pos, cells):
            adaptor = adaptor_ref()
            if adaptor is None:
                raise large_mode.LargeDatasetError("Reading genes", "the dataset was closed")
            return adaptor.gene_block(pos, cells)

        def counts():
            adaptor = adaptor_ref()
            return None if adaptor is None else adaptor.counts_matrix("Reading the counts")

        guard = adata.file._guard
        guard.columns, guard.counts = columns, counts

    @staticmethod
    def _stat(path: Path) -> tuple | None:
        try:
            st = path.stat()
        except OSError:
            return None
        return (str(path), st.st_mtime_ns, st.st_size)

    def store_stat(self) -> tuple | None:
        return self._store_ok

    def rebuilding(self) -> bool:
        return self._rebuild is not None and self._rebuild.is_alive()

    # -- gene store
    def _genes_path(self, adata) -> Path:
        return large_layout.genes_path(self.path, adata.uns)

    def store(self, adata):
        with self._open_lock:
            if self._store is not None:
                return self._store
            if self.rebuilding():
                return None
            path = self._genes_path(adata)
            stat = self._stat(path)
            if stat is None:
                self._store_note = f"{path.name} is missing"
                return None
            try:
                store = gene_store_mod.GeneStore(path)
            except gene_store_mod.GeneStoreError as e:
                self._store_note = str(e)
                return None
            if self._store_ok != stat:
                why = store.mismatch((adata.X, adata.obs_names, adata.var_names), source="X")
                if why is not None:
                    store.close()
                    self._store_note = f"{path.name} does not match the dataset: {why}"
                    logger.warning("Gene store %s: %s", path, self._store_note)
                    return None
                self._store_ok = stat
            self._store, self._store_note = store, None
            return store

    def rebuild_needed(self, adata) -> bool:
        return not self.rebuilding() and self.store(adata) is None

    def scan_genes(self, adata, genes, cells=None):
        """Genes from one pass over the on-disk rows (no gene store to read them from)."""
        import scipy.sparse as sp

        arr = np.asarray([genes] if isinstance(genes, (str, int, np.integer)) else list(genes))
        pos = (arr.astype(np.int64) if arr.dtype.kind in "iu"
               else adata.var_names.get_indexer([str(g) for g in arr]))
        if (pos < 0).any():
            raise KeyError(f"Genes not in the dataset: {', '.join(map(str, arr[pos < 0][:5]))}")
        parts = [sp.csr_matrix(block)[:, pos] for _start, block in adata.X.row_blocks()]
        m = sp.vstack(parts, format="csc") if parts else sp.csc_matrix((adata.n_obs, len(pos)))
        if cells is None:
            return m
        idx = np.asarray(cells)
        return sp.csc_matrix(m.tocsr()[np.flatnonzero(idx) if idx.dtype == bool else idx])

    def start_rebuild(self, adata) -> bool:
        if not self.rebuild_needed(adata):
            return False
        path = self._genes_path(adata)
        x = adata.X
        x._row_values(0)  # caches the row pointer
        values = int(x._guard.indptr[-1])
        free = shutil.disk_usage(path.parent).free
        need = values * REBUILD_DISK_PER_VALUE
        if free < need:
            self._store_note = (f"{self._store_note}; not rebuilt: that needs about "
                                f"{need / 2**30:.1f} GB of free disk, {free / 2**30:.1f} GB is free")
            return False
        self._rebuild_stop.clear()
        obs_names, var_names = adata.obs_names.copy(), adata.var_names.copy()
        n_obs = adata.n_obs

        def run() -> None:
            try:
                with gene_store_mod.GeneStoreWriter(path, obs_names=obs_names, var_names=var_names,
                                                    source="X", source_nnz=values) as writer:
                    for start, block in adata.X.row_blocks():
                        if self._rebuild_stop.is_set():
                            raise InterruptedError
                        writer.add(block, copy=False)
                        self._rebuild_progress = (start + block.shape[0], n_obs)
                    writer.finish()
                logger.info("Rebuilt the gene store %s", path)
                with self._open_lock:
                    self._store_note, self._store_ok = None, None
            except InterruptedError:
                logger.info("Gene store rebuild of %s stopped", path)
            except Exception as e:  # noqa: BLE001 - reported in the dataset's note
                if self._rebuild_stop.is_set():  # the dataset was closed or deleted meanwhile
                    logger.info("Gene store rebuild of %s stopped (%s)", path, e)
                    return
                logger.exception("Gene store rebuild of %s failed", path)
                self._store_note = f"rebuilding {path.name} failed: {e}"
            finally:
                self._rebuild_progress = None

        self._store_note = f"{self._store_note}; rebuilding it"
        self._rebuild = threading.Thread(target=run, name=f"gene-store-{path.name}", daemon=True)
        self._rebuild.start()
        return True

    # -- counts
    def counts(self, adata, what: str):
        with self._open_lock:
            if self._counts is not None:
                return self._counts[1]
            try:
                path = large_layout.counts_path(self.path, adata.uns)
            except large_layout.LargeLayoutError as e:
                large_mode.refuse(what, str(e))
            stat = self._stat(path)
            if stat is None or self._counts_ok != stat:
                why = large_layout.counts_mismatch(path, adata.obs_names, adata.var_names)
                if why is not None:
                    self._counts_note = why
                    large_mode.refuse(what, f"the counts sidecar cannot be used ({why})")
                self._counts_ok = stat
            f, m = large_mode.open_matrix(path, large_layout.COUNTS_KEY, self.lock, "the counts")
            self._counts, self._counts_note = (f, m), None
            return m

    def info(self, adata) -> dict:
        store = self.store(adata)
        if self._counts is None:
            try:
                self.counts(adata, "Counts")
            except large_mode.LargeDatasetError:
                pass
        progress = self._rebuild_progress
        rebuilding = self.rebuilding()
        return {
            "matrices_on_disk": True,
            "gene_store": "ready" if store is not None else ("rebuilding" if rebuilding else "missing"),
            "gene_store_note": self._store_note,
            "gene_store_progress": (round(progress[0] / max(progress[1], 1), 3)
                                    if rebuilding and progress else None),
            "counts": self._counts is not None,
            "counts_note": self._counts_note,
        }

    def close(self) -> None:
        self._rebuild_stop.set()
        with self._open_lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            if self._counts is not None:
                self._counts[0].close()
                self._counts = None
