"""The dataset in memory, for work that needs every value at hand.

The adaptor opens an h5ad larger than ``anndata_adaptor.BACKED_MIN_BYTES`` (2 GiB
by default; ``SCVIEW_BACKED_MIN_MB``) in anndata's backed mode: X and .raw's X stay
on disk and are read as they are used. That suits viewing, but processing (scanpy's
QC metrics, filtering, normalisation, variable genes, PCA, ...) needs the matrices in
memory. Handed the backed object, a pipeline run failed at its first step (``AxisError:
axis 1 is out of bounds for array of dimension 0``), every step after it failed in turn
except doublet detection, which ran for 20+ minutes on 500k cells, and the run then
saved.

This module is the one place that decides how such work gets its data: ``make_room``
before it (on the event loop: the memory budget), ``in_memory`` in the worker thread
that does it. Today a backed dataset is read into memory whole, once, within the
memory budget (``DatasetManager.reserve``: other open datasets closed first, least
recently used; a 507 when it cannot fit even then), and the adaptor serves that copy
from then on: its backed object and file handle are let go, so the work never holds
two copies. A chunked path (QC..PCA in blocks) would replace the read here, not in the
callers.

Work that needs only some of a backed dataset's values (a test on two groups, the counts of
a joint embedding) reads those: ``on_disk`` / ``read_rows`` / ``read_matrix``, without
closing the file others read (``AnnData.to_memory`` closes it, and a request reading it at
that moment fails). It takes ``reading``: room for what it reads, a 507 naming the dataset
when that cannot fit, and a reservation until the work has ended, so requests running at
the same time count each other. It also pins the datasets it reads (``AnnDataAdaptor.pin``):
a run or an edit that reads one into memory meanwhile leaves the backed file open until the
read has ended, so a test that took the backed matrix before the switch finishes on it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

import numpy as np
import scipy.sparse as sp

from scview.core import memory_budget, preflight

logger = logging.getLogger(__name__)

DENSE_ROWS = 4096  # rows of an on-disk dense matrix read at a time

# A held read of at least this much gives its memory back to the system when it ends
# (``memory_budget.release_memory``: the cycle collector, then glibc's trim), BEFORE its
# reservation is dropped. What it read sits in reference cycles (an AnnData and its .raw) and
# glibc keeps freed pages: the re-filter preview of a 73,260-cell dataset left 1.6 GB held for
# good after its response, and the next request, admitted on the budget's word, took a 3 GB
# backend past its limit. The collection holds the GIL for ~0.2 s, so small reads skip it.
RELEASE_AFTER_BYTES = 256 * 1024**2
_releasing: set = set()  # the running give-backs (kept from the garbage collector)


def _give_back_then(need: int, release, always: bool = False):
    """End a held read of ``need`` bytes: ``release`` (its reservation and pins) at once for a
    small one, after the memory has been given back in a worker thread for a large one (or any,
    ``always``), whose future is returned (``release`` has run by the time an await of it
    resumes). Call on the event loop."""
    if need < RELEASE_AFTER_BYTES and not always:
        release()
        return None
    task = asyncio.get_running_loop().run_in_executor(None, memory_budget.release_memory)
    _releasing.add(task)

    def _done(t) -> None:
        _releasing.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.warning("Giving memory back failed: %s", t.exception())
        release()

    task.add_done_callback(_done)
    return task


def give_back(need: int, release, always: bool = False) -> None:
    """End a held read of ``need`` bytes with its memory given back first (``_give_back_then``),
    for holds taken with ``dm.hold_read`` directly (a stream's ``finish``); released at once if no
    event loop runs here, so the hold never outlives its work. ``always``: whatever its size."""
    try:
        _give_back_then(need, release, always=always)
    except RuntimeError:
        release()


def _end_read_in(need: int, release):
    """End an edit's held read-in: given back whatever its size: an edit takes seconds, so the
    collection's ~0.2 s is nothing there, and the header estimate can sit under
    ``RELEASE_AFTER_BYTES`` while the read-in is not (160,675 x 313 Xenium: rose 389 MiB, 428
    kept). Returns the give-back's future (None when no event loop runs: released at once).
    ``DatasetEdit._end`` swallows errors."""
    try:
        return _give_back_then(need, release, always=True)
    except RuntimeError:
        release()
        return None


async def reopen_backed(dm, dataset_id: str, adaptor):
    """After an edit of a backed dataset has saved (``make_room`` read it in): open the saved
    file backed again. The adaptor's in-memory copy is let go first (``drop_read_in``) and its
    memory given back and its hold released (``DatasetEdit.give_back_read_ins``), so the
    reopen is not weighed against the copy it replaces. QA round 10 (100,064 x 28,523 at
    6 GB): a merge and a copy-number run saved, then the reopen beside the 3.7-4.8 GB copy was
    refused (507 / "Copy number failed") and the copy stayed held until the next request.

    The edit is saved whatever happens here: a reopen that does not fit now is logged and
    left to the next request that opens the dataset (``get_or_load_dataset``), never raised.
    Returns the new adaptor, or None then. Call it inside the ``dataset_edit``.

    An edit saved into the backed object's own file (``obs_writes.save_edit`` in place, the
    adaptor still serving that object: ``saved_backed_in_place``) opens nothing: the adaptor's
    tables are the saved ones, so it stays (QA round 13: each reopen of the 647k-cell atlas left
    the server answering nobody for about half a minute)."""
    from scview.core import obs_writes, request_pins
    from scview.core.dataset_manager import DatasetMemoryError

    if (adaptor is not None and getattr(adaptor, "saved_backed_in_place", False) and _backed(adaptor)
            and hasattr(dm, "refresh_metadata") and dm.get_dataset(dataset_id) is adaptor):
        adaptor.saved_backed_in_place = False
        await dm.refresh_metadata(dataset_id, adaptor)
        return adaptor
    request_pins.give_back_after()  # the old adaptor is freed only once the request has ended
    dm.evict(dataset_id)
    if adaptor is not None:
        adaptor.drop_read_in()
    edit = obs_writes.current_edit(dataset_id)
    if edit is not None:
        await edit.give_back_read_ins()
    try:
        return await dm.load_dataset(dataset_id)
    except DatasetMemoryError as e:
        logger.info("Saved %s; opening it again waits for the next request: %s", dataset_id, e)
        return None


def _backed(adaptor) -> bool:
    return bool(getattr(adaptor.adata, "isbacked", False))


def copy_bytes(adaptor) -> int:
    """Memory reading the adaptor's dataset into memory adds: its on-disk matrices
    (X, .raw's X) from the file header; 0 when it is in memory already."""
    if not _backed(adaptor):
        return 0
    h = preflight.read_header(adaptor.h5ad_path, "h5ad")
    if hasattr(h, "backed"):
        h.backed = True  # open backed, whatever its size (the manager may have chosen it)
    return int(preflight.backed_bytes(h) * COPY_FACTOR + COPY_EXTRA)


# A read-in also takes obs / obsm / uns / var and h5py's buffers beside the matrices: measured
# 1-5% over ``backed_bytes`` (PSC liver 2,840-2,847 MiB vs 2,771 said, Kang 200-215 vs 192, both
# layouts, n = 2 fresh processes; research/v097/est-refit section 4.9, markers-refit item 7).
COPY_FACTOR = 1.03
COPY_EXTRA = 32 * 1024**2


# What a request reading a backed dataset holds at least: its matrix read in spans of about
# ROW_BLOCK_VALUES stored values, each span's arrays as h5py reads them. Deep 23,578 x 34,209
# file opened backed (CSC): the sex check +280 MB, QC report +284, ambient +223, pseudobulk
# +255, mean-variance +490 (its own estimate is higher).
BACKED_READ_BYTES = 384 * 1024**2


def backed_read_bytes(adaptor) -> int:
    """The least a request that reads a backed dataset's matrix holds (``BACKED_READ_BYTES``);
    0 for a dataset in memory. Rows of a backed CSC are never read (anndata would read all of
    it: 250 rows of the deep file, +1.58 GB): ``sparse_sums.csc_on_disk`` callers read columns."""
    return BACKED_READ_BYTES if adaptor is not None and _backed(adaptor) else 0


class UnheldReadIn(RuntimeError):
    """``make_room`` for a backed dataset outside ``dataset_edit``: nothing would hold the
    room it frees. A programming error; use ``read_in`` (or ``reading``) there."""


async def make_room(dm, dataset_id: str, adaptor, then: int = 0, hold: bool = True,
                    alternative: str = "") -> bool:
    """Before work on ``adaptor``'s dataset that needs it in memory: room for reading a
    backed dataset in, and ``then`` bytes the work needs beyond the in-memory copy (a
    run's estimated peak, ``preflight.run_need``). Refused with ``DatasetMemoryError``
    (a 507) only when the copy itself cannot fit with every other dataset closed; what
    the work needs beyond it is asked for, never refused (a run's pre-step check stops
    a step that cannot fit). Returns whether the dataset is backed: ``in_memory``, in
    the worker thread, then reads it in.

    The copy's room is also HELD (``DatasetManager.hold_read``) until the ``dataset_edit``
    the caller is in has ended, so requests running beside the read count it. Freed but
    unheld, that room went to a page's other requests while the worker read the file in
    (v0.84.0: a 3 GB backend OOM-killed). Outside ``dataset_edit`` it raises ``UnheldReadIn``:
    such work takes ``read_in``. ``hold=False`` only where the caller reserves the copy
    itself (a pipeline run's reservation). ``alternative``: what does the work without the
    read-in, said in the 507 after the advice's "or" (QA round 12: a backed atlas was told
    only to raise the memory limit to 28 GB)."""
    try:
        copy = await asyncio.to_thread(copy_bytes, adaptor)
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # never block the work on the estimate itself
        logger.warning("No in-memory estimate for %s: %s", dataset_id, e)
        copy = -1 if _backed(adaptor) else 0
    backed = copy != 0
    edit = None
    if copy > 0 and hold:
        from scview.core import obs_writes

        edit = obs_writes.current_edit(dataset_id)
        if edit is None:
            raise UnheldReadIn(f"make_room for backed dataset {dataset_id} outside dataset_edit")
    if copy > 0:
        from scview.core.dataset_manager import DatasetMemoryError

        try:
            await dm.reserve(dataset_id, copy, extra=max(0, then),
                             what="Reading this dataset into memory")
        except DatasetMemoryError as e:
            if alternative and type(e) is DatasetMemoryError:  # not a run's "wait for it"
                raise e.offering(alternative) from None
            raise
        if edit is not None:  # no await between the reserve and the hold
            release = dm.hold_read(dataset_id, copy, "Reading this dataset into memory")
            # Once the saved file is opened again the copy read in is garbage, in reference
            # cycles and pages glibc keeps. Given back as ``reading`` does: two merges on a
            # 44,721 x 24,505 file left 0 and 731 MiB held. ``reopen_backed`` ends it before
            # the reopen; the edit's end does if nothing did.
            ended = False

            def end_read_in():
                nonlocal ended
                if ended:
                    return None
                ended = True
                # An edit that failed after the read-in (a refused label, a save error) never
                # reaches ``reopen_backed``: the cached adaptor kept the copy and the give-back
                # freed nothing (a 50,000-cell file at 3 GB: 1.67 GB held after a 400). The
                # file is the dataset as saved, so the adaptor opens it backed again.
                adaptor.drop_read_in()
                return _end_read_in(copy, release)

            edit.on_read_in_end(end_read_in)
    elif then > 0:
        await dm.free_memory_for(then, keep=dataset_id)
    return backed


def in_memory(adaptor):
    """``adaptor``'s AnnData in memory: a backed dataset read whole, after
    ``make_room``, which the adaptor serves from now on. Call it in the worker thread
    that does the work (reading a large file takes seconds to minutes)."""
    return adaptor.to_memory()


def on_disk(M) -> bool:
    """Whether ``M`` is a backed dataset's matrix on disk, read only when indexed."""
    return M is not None and not sp.issparse(M) and not isinstance(M, np.ndarray)


def read_matrix(M):
    """``M`` in memory: an on-disk matrix read whole, one in memory as it is."""
    if not on_disk(M):
        return M
    return M.to_memory() if hasattr(M, "to_memory") else np.asarray(M)


def read_rows(M, keep: np.ndarray):
    """The rows of on-disk ``M`` where the mask ``keep`` is True, in memory: what
    ``read_matrix(M)[keep]`` gives, with only those rows held."""
    if keep.all():
        return read_matrix(M)
    if hasattr(M, "to_memory"):
        if getattr(M, "format", "csr") != "csr":  # rows of a CSC cost a pass over all of it
            return M.to_memory()[keep]
        return M[keep]  # a mask: anndata reads runs of rows as slices
    out = np.empty((int(keep.sum()), *M.shape[1:]), dtype=M.dtype)
    at = 0
    for start in range(0, M.shape[0], DENSE_ROWS):
        part = keep[start:start + DENSE_ROWS]
        if part.any():
            block = M[start:start + part.size][part]
            out[at:at + len(block)] = block
            at += len(block)
    return out


# Stored values read from the file at a time by ``read_rows_in_blocks`` (their values, their
# indices as stored, often int64, and a mask of them: ~14 bytes a value, 2M: ~28 MB).
BLOCK_VALUES = 2_000_000


def _stored_sparse(M) -> str | None:
    """"csr" / "csc" for a backed dataset's sparse matrix whose h5 group can be read
    directly (anndata's sparse dataset), else None (dense, or a large dataset's guarded one)."""
    fmt = getattr(M, "format", None)
    if fmt in ("csr", "csc") and getattr(M, "group", None) is not None and not hasattr(M, "row_blocks"):
        return fmt
    return None


def _index_dtype(n_values: int, n_minor: int):
    """scipy's own choice for a matrix of that size (int32 unless it cannot hold it)."""
    return np.int32 if max(n_values, n_minor) <= np.iinfo(np.int32).max else np.int64


def _csr_rows_in_blocks(M, keep: np.ndarray) -> sp.csr_matrix:
    group = M.group
    data, indices = group["data"], group["indices"]
    indptr = np.asarray(group["indptr"][:], dtype=np.int64)
    rows = np.flatnonzero(keep)
    starts, stops = indptr[rows], indptr[rows + 1]
    del indptr
    out_ptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(stops - starts, out=out_ptr[1:])
    total = int(out_ptr[-1])
    out_data = np.empty(total, dtype=data.dtype)
    out_idx = np.empty(total, dtype=_index_dtype(total, int(M.shape[1])))
    # Rows whose values lie within one chunk of each other are read in one call: that
    # chunk is decompressed either way, and a call per row is slow (a cell type's cells
    # lie scattered over an atlas). A read never spans more than a block of values.
    gap = max(1024, int((data.chunks or (0,))[0]))
    breaks = np.flatnonzero(starts[1:] - stops[:-1] > gap) + 1
    for r0, r1 in zip(np.concatenate(([0], breaks)), np.concatenate((breaks, [rows.size]))):
        while r0 < r1:
            # as many of the run's rows as a block holds (one row alone, however long)
            r = int(np.searchsorted(stops[r0:r1], starts[r0] + BLOCK_VALUES, side="right")) + r0
            r = min(max(r, r0 + 1), r1)
            a, b = int(starts[r0]), int(stops[r - 1])
            o0, o1 = int(out_ptr[r0]), int(out_ptr[r])
            if b > a:
                if o1 - o0 == b - a:  # consecutive rows: the span as it is
                    out_data[o0:o1] = data[a:b]
                    out_idx[o0:o1] = indices[a:b]
                else:
                    edge = np.zeros(b - a + 1, dtype=np.int8)
                    np.add.at(edge, starts[r0:r] - a, 1)
                    np.add.at(edge, stops[r0:r] - a, -1)
                    take = np.cumsum(edge[:-1], dtype=np.int8).astype(bool)
                    del edge
                    out_data[o0:o1] = data[a:b][take]
                    out_idx[o0:o1] = indices[a:b][take]
                    del take
            r0 = r
    ptr = out_ptr.astype(out_idx.dtype, copy=False)
    return sp.csr_matrix((out_data, out_idx, ptr), shape=(rows.size, int(M.shape[1])), copy=False)


def _csc_rows_in_blocks(M, keep: np.ndarray) -> sp.csc_matrix:
    group = M.group
    data, indices = group["data"], group["indices"]
    indptr = np.asarray(group["indptr"][:], dtype=np.int64)
    n_cols = int(M.shape[1])
    n_rows = int(keep.sum())
    new_row = np.cumsum(keep, dtype=np.int64) - 1  # a kept row's place among the kept ones
    idx_dtype = _index_dtype(int(indptr[-1]), n_rows)
    out_ptr = np.zeros(n_cols + 1, dtype=np.int64)
    parts_data, parts_idx = [], []
    j0 = 0
    while j0 < n_cols:
        # columns of about a block of values (one column alone, however long)
        j1 = int(np.searchsorted(indptr, indptr[j0] + BLOCK_VALUES, side="right")) - 1
        j1 = min(max(j1, j0 + 1), n_cols)
        a, b = int(indptr[j0]), int(indptr[j1])
        if b > a:
            idx = indices[a:b]
            take = keep[idx]
            kept = np.zeros(b - a + 1, dtype=np.int64)
            np.cumsum(take, out=kept[1:])
            out_ptr[j0 + 1:j1 + 1] = out_ptr[j0] + kept[indptr[j0 + 1:j1 + 1] - a]
            del kept
            parts_idx.append(new_row[idx[take]].astype(idx_dtype, copy=False))
            del idx
            parts_data.append(data[a:b][take])
            del take
        else:
            out_ptr[j0 + 1:j1 + 1] = out_ptr[j0]
        j0 = j1
    out_data = np.concatenate(parts_data) if parts_data else np.empty(0, dtype=data.dtype)
    del parts_data
    out_idx = np.concatenate(parts_idx) if parts_idx else np.empty(0, dtype=idx_dtype)
    del parts_idx
    ptr = out_ptr.astype(_index_dtype(int(out_ptr[-1]), n_rows), copy=False)
    out_idx = out_idx.astype(ptr.dtype, copy=False)
    return sp.csc_matrix((out_data, out_idx, ptr), shape=(n_rows, n_cols), copy=False)


def read_rows_in_blocks(M, keep: np.ndarray):
    """``read_rows`` in bounded memory, for a group of cells of a dataset too large to read:
    the rows of on-disk ``M`` where ``keep`` is True, equal to ``read_matrix(M)[keep]`` (same
    format, values and stored order), holding the rows and one block of the file at a time
    (``read_rows`` holds a CSR's rows 1.85 times while it joins them, and a whole CSC).
    A CSR is read row run by row run straight into the result; a CSC column block by column
    block, keeping the rows' values (every stored value passes through, never all at once).
    ``rows_in_blocks_bytes`` says what it takes."""
    kind = _stored_sparse(M) if on_disk(M) else None
    if kind is None or keep.all():
        return read_rows(M, keep) if on_disk(M) else M[keep]
    return _csr_rows_in_blocks(M, keep) if kind == "csr" else _csc_rows_in_blocks(M, keep)


def rows_stored_values(M, keep: np.ndarray) -> int:
    """Stored values of the rows ``keep`` of ``M``, in memory or on disk, without reading a
    value: a CSR from its ``indptr``; a CSC by a pass over its row indices in blocks (on disk
    that reads the index array, about half the matrix's bytes); dense: every cell x gene.
    A group's share of the matrix would be wrong by its cells' richness: on a liver dataset
    the cell types differ 4-fold in genes detected per cell."""
    n = int(keep.sum())
    if sp.issparse(M) and M.format == "csr":
        return int(np.diff(M.indptr)[keep].sum())
    kind = _stored_sparse(M) if on_disk(M) else None
    if kind == "csr":
        return int(np.diff(np.asarray(M.group["indptr"][:], dtype=np.int64))[keep].sum())
    if kind == "csc" or (sp.issparse(M) and M.format == "csc"):
        indices = M.group["indices"] if kind else M.indices
        return sum(int(np.count_nonzero(keep[indices[a:a + BLOCK_VALUES]]))
                   for a in range(0, int(indices.shape[0]), BLOCK_VALUES))
    if sp.issparse(M):  # another sparse format: its share
        return int(M.nnz * n / max(1, M.shape[0]))
    return n * int(M.shape[1])


def rows_in_blocks_bytes(M, keep: np.ndarray, values: int | None = None) -> int:
    """Memory ``read_rows_in_blocks(M, keep)`` takes BEYOND the rows it returns (0 for a
    matrix in memory): a block of the file, the index arrays it walks and h5py's buffers;
    for a CSC also the rows a second time (the blocks' pieces while they are joined).
    ``values``: the rows' stored values when the caller has them (``rows_stored_values``)."""
    if not on_disk(M):
        return 0
    n_all, n_genes = int(M.shape[0]), int(M.shape[1])
    n = int(keep.sum())
    kind = _stored_sparse(M)
    if kind is None:  # dense: read_rows reads DENSE_ROWS rows at a time
        return int(DENSE_ROWS * n_genes * np.dtype(M.dtype).itemsize + preflight.READ_FIXED)
    group = M.group
    item, idx = group["data"].dtype.itemsize, group["indices"].dtype.itemsize
    if kind == "csr":  # a block: its values and indices, each beside the part taken, and the mask
        return int(BLOCK_VALUES * (2 * max(item, idx) + 3) + (n_all + 1) * 8 + n * 32 + preflight.READ_FIXED)
    if values is None:
        values = rows_stored_values(M, keep)
    # a block: its indices, the running count of the kept ones (8 B), the mask, its values;
    # then the pieces beside the joined rows
    return int(BLOCK_VALUES * (idx + 9 + item) + values * (item + 4) + (n_all + 2 * n_genes) * 8
               + preflight.READ_FIXED)


def rows_bytes(adaptor, wheres: tuple[str, ...] | list[str], n_rows: int) -> int:
    """Memory ``n_rows`` rows of the on-disk matrices ``wheres`` ("X", "raw/X") take, from
    the file header (``preflight``); 0 when the dataset is in memory."""
    if not _backed(adaptor):
        return 0
    h = preflight.read_header(adaptor.h5ad_path, "h5ad")
    return sum(preflight.rows_bytes(h.matrix(w), n_rows) for w in wheres)


def counts_bytes(adaptor) -> int:
    """Memory that copying a backed dataset's counts and log-normalising them adds
    (``preflight.label_transfer_need``'s share of one dataset); 0 when it is in memory."""
    if not _backed(adaptor):
        return 0
    return int(preflight.LT_COUNTS_COPIES * preflight._lt_counts_bytes(
        preflight.read_header(adaptor.h5ad_path, "h5ad")))


def file_bytes(path: str) -> int:
    """The peak of reading the h5ad ``path`` whole, whatever its size (``estimate_load``:
    its header would say an open of a big file leaves its matrices on disk)."""
    h = preflight.read_header(path, "h5ad")
    if hasattr(h, "backed"):
        h.backed = False
    return int(preflight.estimate_load(h, ingest=False).peak_bytes)


class HeldRead:
    """Work inside ``reading``: each ``run`` is a worker thread the reservation waits for,
    even when the request is cancelled (as ``obs_writes.DatasetEdit``)."""

    def __init__(self) -> None:
        self.tasks: list[asyncio.Future] = []
        # Called once the hold has ended (after its give-back), however the block ended;
        # ``failed``: it ended with an error or its request was cancelled (the client went away).
        self.on_end: list[Callable[[], None]] = []
        self.failed = False

    async def run(self, fn, *args):
        return await self.run_with(None, fn, *args)

    async def run_with(self, edit, fn, *args):
        """``run``, the thread also waited for by ``edit`` (``obs_writes.dataset_edit``'s):
        work that reads a backed dataset and saves an edit of it."""
        task = asyncio.ensure_future(asyncio.to_thread(fn, *args))
        self.tasks.append(task)
        if edit is not None:
            edit.tasks.append(task)
        return await asyncio.shield(task)


_settling: set = set()  # settles started after a hold ended (kept from the garbage collector)


def settle_when_cut(dm, dataset_id: str, held: HeldRead) -> None:
    """For work that read a backed dataset in (``read_in``) and settles the copy after it ends
    (``DatasetManager.settle_read_in``): when the block ends early (its request cancelled because
    the client went away, or an error), settle once the work's threads have ended and the hold
    is let go, as the request would have. Without it the copy stayed on the adaptor until the
    next such call (QA round 13, bug 6: a scoring call cut by the client left 3.8 GB held for
    minutes with nothing running). The caller still awaits ``settle_read_in`` after a block
    that ended normally."""

    def _settle() -> None:
        if not held.failed:
            return
        task = asyncio.ensure_future(dm.settle_read_in(dataset_id))
        _settling.add(task)

        def _done(t) -> None:
            _settling.discard(t)
            if not t.cancelled() and t.exception() is not None:
                logger.warning("Settling the read-in of %s failed: %s", dataset_id, t.exception())

        task.add_done_callback(_done)

    held.on_end.append(_settle)


def _pin(dm, ids: tuple[str, ...]):
    """Pin the cached adaptors of ``ids`` (``AnnDataAdaptor.pin``): a backed object one of
    them lets go of while the read works (a run or an edit reading it into memory) keeps
    its file open until the read ends. Returns the unpin of all of them."""
    from scview.core import anndata_adaptor

    get = getattr(dm, "get_dataset", None)
    unpins = []
    for i in dict.fromkeys(ids):
        adaptor = get(i) if get is not None else None
        # ... and an adaptor still closing a backed file of this dataset: the caller may hold
        # that object, taken before a wait in which an edit read the dataset in and the
        # manager dropped the adaptor (``anndata_adaptor.closing``).
        late = [a for a in anndata_adaptor.closing(i) if a is not adaptor] if isinstance(i, str) else []
        for a in ([adaptor] if adaptor is not None and hasattr(adaptor, "pin") else []) + late:
            unpins.append(a.pin())

    def unpin() -> None:
        for u in unpins:
            u()

    return unpin


def subject(dm, dataset_id: str, need: int, what: str) -> str:
    """A refusal's subject naming the dataset (looked up only when there is a read to refuse)."""
    return f"{what} on {dm.dataset_name(dataset_id)}" if need else what


def hold(dm, dataset_id: str, need: int, what: str):
    """``reading`` for a stream: after ``dm.reserve(dataset_id, need, what=what, strict=True)``
    before the response (its 507), the read is held and the dataset pinned once the stream
    starts, until the release this returns (safe to call twice) when its work has ended.
    A large read gives its memory back first, as ``reading`` does (``_give_back_then``)."""
    unpin = _pin(dm, (dataset_id,))
    release_read = dm.hold_read(dataset_id, need, what) if need > 0 else (lambda: None)
    ended = False

    def end() -> None:
        release_read()
        unpin()

    def release() -> None:
        nonlocal ended
        if ended:
            return
        ended = True
        try:
            _give_back_then(need, end)
        except RuntimeError:  # no running event loop (called from a thread): let go at once
            end()

    return release


@asynccontextmanager
async def reading(dm, dataset_id: str, need: int, what: str, also: tuple[str, ...] | list[str] = (),
                  wait: float = 0, read_in: int = 0, instead: str = "", alternative: str = "",
                  kind: str | None = None):
    """Hold room for a read of ``need`` bytes (0: nothing to read, nothing is checked) until
    the block and the threads it started with ``held.run`` have ended, however they end.
    ``DatasetManager.reserve`` first: other open datasets closed, least recently used (never
    ``dataset_id`` or ``also``, the datasets read), and ``DatasetMemoryError`` (a 507) with
    ``what`` as the sentence's subject when it cannot fit. The datasets read are pinned
    (``_pin``) for as long, whatever ``need``: their backed files stay open under the read.
    ``wait``: seconds it may also wait while only other requests' reads keep it out
    (``DatasetManager.reserve``'s ``read_wait``), queued behind them instead of refused.
    ``read_in``: the bytes of ``need`` that read a backed dataset in, and ``instead``, what does
    the work without that: both said in the refusal (``DatasetMemoryError.explained``);
    ``alternative``, a clause after the memory advice's "or", whatever the read. ``kind``: the
    work is listed in ``GET /datasets/{id}/activity`` (``activity_registry``) until the hold ends,
    so also while its threads finish after the request is gone."""
    held = HeldRead()
    ids = (dataset_id, *also)
    release = unpin = _pin(dm, ids)
    if kind is not None:
        from scview.core import activity_registry

        leave = activity_registry.enter(dataset_id, kind)

        def unpin_and_leave(_unpin=unpin) -> None:
            _unpin()
            leave()

        release = unpin = unpin_and_leave
    if need > 0:
        try:
            guard = dm.hold_read(ids, 0)  # not dropped to make the room
            try:
                from scview.core.dataset_manager import DatasetMemoryError

                try:
                    await dm.reserve(dataset_id, need, what=what, strict=True, read_wait=wait)
                except DatasetMemoryError as e:
                    if type(e) is DatasetMemoryError:  # not a run's refusal
                        if read_in > 0:
                            raise e.explained(read_in, instead, alternative) from None
                        if alternative:
                            raise e.offering(alternative) from None
                    raise
                hold = dm.hold_read(ids, need, what)
                logger.info("Holding %.2f GB for %s (%s)", need / 1024**3, kind or "a read", dataset_id)
            finally:
                guard()
        except BaseException:
            unpin()
            raise

        def release() -> None:
            hold()
            unpin()

    let_go = release

    def release() -> None:
        let_go()
        for fn in held.on_end:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - the hold has ended whatever a follow-up does
                logger.warning("After a held read of %s: %s", dataset_id, e)

    try:
        yield held
    except BaseException as exc:
        held.failed = True
        # As ``dataset_edit``: work that failed holding what it read must not keep it alive
        # through the error's traceback while the memory is given back.
        from scview.core.obs_writes import clear_frames

        clear_frames(exc)
        raise
    finally:
        running = [t for t in held.tasks if not t.done()]
        if not running:
            giving_back = _give_back_then(need, release)
            if giving_back is not None:  # the block ends with the room given back and let go
                await asyncio.shield(giving_back)
        else:
            left = len(running)

            def _done(_t) -> None:
                nonlocal left
                left -= 1
                if left == 0:
                    _give_back_then(need, release)

            for t in running:
                t.add_done_callback(_done)


@asynccontextmanager
async def read_in(dm, dataset_id: str, adaptor, what: str, then: int = 0, instead: str = ""):
    """``reading`` for work that reads ``adaptor``'s dataset into memory whole (``in_memory``
    in a ``held.run`` thread) outside ``dataset_edit``: the copy (``copy_bytes``) and ``then``
    bytes of work are reserved and held until it ends; nothing for a dataset in memory.
    ``instead``: what does the work without the read-in, said in a refusal."""
    try:
        copy = max(0, await asyncio.to_thread(copy_bytes, adaptor))
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # never block the work on the estimate itself
        logger.warning("No in-memory estimate for %s: %s", dataset_id, e)
        copy = 0
    need = copy + max(0, then) if copy else 0
    async with reading(dm, dataset_id, need, subject(dm, dataset_id, need, what), read_in=copy,
                       instead=instead) as held:
        yield held
