"""A large dataset in the viewer: a processed dataset whose matrices stay on disk.

The files are described in ``core/large_layout.py``: the h5ad holds X (log-normalised
CSR, every kept gene) beside obs, var, obsm, obsp, varm and uns; the counts and a
gene-major copy of X (the gene store) are sidecars. The adaptor opens the h5ad backed
whatever its size, so only the tables, embeddings, graphs and results are in memory,
and reads genes from the gene store (``core/anndata_adaptor.py``).

This module holds what the rest of the viewer needs for that:

- ``LargeDatasetError``: work that would read a whole matrix into memory is refused
  with a plain reason (a 422, ``main.py``), never attempted: at 1.3M cells X alone is
  20 GB.
- ``OnDiskMatrix``: the on-disk X (and counts) of a large dataset. Rows can be read,
  a bounded number at a time; a few of X's genes too, from the gene store (anndata's
  own column read of a CSR on disk loads the whole matrix); the whole matrix never.
  So an endpoint that was never taught about large datasets either works through it
  or fails with a reason, instead of taking the backend down.
- ``write_in_place``: an edit of obs or uns (labels, category order, colours, a kept
  clustering) written into the h5ad itself, without reading or copying its matrix, behind
  a rollback journal so a process killed mid-write leaves the file as it was (``recover``).
- ``export_h5ad``: one self-contained h5ad (X, ``layers['counts']``, optionally
  ``.raw``) copied from the files chunk by chunk, never through memory.
"""

from __future__ import annotations

import fcntl
import logging
import os
import shutil
import struct
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from anndata._core.file_backing import AnnDataFileManager
from anndata._core.sparse_dataset import _CSRDataset

from scview.core import large_layout

logger = logging.getLogger(__name__)

MiB = 1 << 20

# Values (plus their column indices, 8 bytes in all) one read of an on-disk matrix of a
# large dataset may bring into memory: a row sample, a block of a chunked pass. 512 MiB
# is ~33k cells of the 1.3M-cell brain; the whole of it is 20 GB.
MAX_READ_BYTES = int(float(os.environ.get("SCVIEW_LARGE_READ_MB", "512") or 512) * MiB)

# Genes one read of a large dataset's X may ask for (served by the gene store): a few
# for an overlay, a dot plot or a check; not a whole-matrix method.
MAX_COLUMNS = int(os.environ.get("SCVIEW_LARGE_READ_GENES", "256") or 256)

# Memory a large dataset holds beyond its tables (preflight counts those): the gene
# store's open file (16 MiB chunk cache, the gene pointer), the counts sidecar's and the
# h5ad's file handles, and the row pointer cached for read checks (8 bytes per cell).
HELD_FIXED = 48 * MiB
HELD_PER_CELL = 8 + 8

# What a dataset can no longer do once a run has put it in large-dataset layout (the
# refusals of ``check`` across the API; tests/test_light_run.py checks every one is named),
# said before a run that would convert it (preflight, the MCP ``run_pipeline`` opt-in).
OFF_IN_LARGE_MODE = (
    "cell-level differential expression and the DE audit (pseudobulk DE stays)",
    "comparing scoring methods (AUCell)",
    "TF and pathway activity",
    "upstream TF candidates",
    "ligand-receptor communication",
    "neighbourhood DE (miloDE)",
    "genes along pseudotime",
    "sub-clustering",
    "re-filtering from the original upload",
    "resetting to the cells as uploaded",
    "the ambient RNA estimate and ambient RNA correction",
    "copy-number inference",
    "gene programs (consensus NMF)",
    "reference mapping",
    "comparing batch-correction methods (Scanorama, BBKNN)",
)
# Its matrices afterwards (core/large_layout.py): what "expression layers" lists. Checked on
# Otero-Garcia 2022 (CELLxGENE: counts in .raw, log-normalised X): X kept as it was, .raw's
# 269.6M values moved to the counts file, no longer an expression layer.
LAYOUT_AFTER = ("X stays log-normalised; .raw is moved out of the dataset into a .counts.h5 file "
                "beside it (its counts are kept, but no longer offered as an expression layer, "
                "so the layers are [X]; the original upload is untouched)")


def conversion_note() -> str:
    """One sentence on what a run that puts a dataset in large-dataset layout turns off."""
    return ("Large-dataset mode converts the dataset for good: " + LAYOUT_AFTER + ", and these are "
            "no longer available on it: " + "; ".join(OFF_IN_LARGE_MODE) + ".")


class LargeDatasetError(Exception):
    """Work that is not done on a large dataset (its matrices stay on disk): a 422 with
    ``what`` is not available for large datasets yet, and why."""

    def __init__(self, what: str, why: str) -> None:
        self.what = what
        self.why = why.rstrip(".")
        super().__init__(f"{what} is not available for large datasets yet: {self.why}.")


def refuse(what: str, why: str):
    raise LargeDatasetError(what, why)


def is_large(obj: Any) -> bool:
    """Whether an adaptor, an AnnData or an uns dict is a large dataset."""
    flag = getattr(obj, "is_large", None)
    if isinstance(flag, bool):
        return flag
    return large_layout.is_large(obj)


def refusal_in(exc: BaseException | None) -> LargeDatasetError | None:
    """The ``LargeDatasetError`` an exception was raised while handling (its cause or
    context chain), if any: an endpoint that turns any failure into a 500 then still
    answers with the refusal."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, LargeDatasetError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def check(obj: Any, what: str, why: str) -> None:
    """Refuse ``what`` (``LargeDatasetError``) when ``obj`` is a large dataset."""
    if is_large(obj):
        refuse(what, why)


# The reasons most refusals give, so the messages read alike.
WHOLE_MATRIX = "it needs every cell's values for many genes in memory at once"
DENSE_MATRIX = "it works on a dense copy of the expression matrix"
COUNTS_MATRIX = "it needs the whole counts matrix in memory"
REPROCESS = "it reprocesses the dataset in memory; large datasets are processed in chunks by the pipeline"


def file_is_large(path: str | Path) -> bool:
    """Whether the h5ad at ``path`` is a large dataset (``uns['scview_large']``), read
    from its header alone. An in-place write a crash left unfinished is rolled back
    first (``recover``)."""
    try:
        recover(path)
    except (OSError, ValueError) as e:  # a broken journal: the open below says what is wrong
        logger.warning("Could not roll back an unfinished write of %s: %s", path, e)
    try:
        with h5py.File(path, "r") as f:
            uns = f.get("uns")
            return isinstance(uns, h5py.Group) and isinstance(uns.get(large_layout.KEY), h5py.Group)
    except (OSError, KeyError):
        return False


# ---------------------------------------------------------------------------
# The on-disk matrices


class _Guard:
    """Shared by every ``OnDiskMatrix`` of one file: the lock that orders reads against
    an in-place write (which closes and reopens the file), and the row pointer."""

    def __init__(self, lock: threading.RLock) -> None:
        self.lock = lock
        self.indptr: np.ndarray | None = None
        self.fm: AnnDataFileManager | None = None  # None: a sidecar
        self.h5: h5py.File | None = None
        self.key = "X"
        self.label = "the expression matrix"
        # X's genes, read from the gene store: (column positions, cell positions or None)
        # -> sparse cells x genes. None: columns cannot be read (the counts sidecar).
        self.columns: Callable[[np.ndarray, np.ndarray | None], Any] | None = None
        # The counts sidecar's matrix, for helpers that look for a dataset's counts.
        self.counts: Callable[[], Any] | None = None

    def group(self) -> h5py.Group:
        f = self.fm._file if self.fm is not None else self.h5
        return f[self.key]


def _unpack(index: Any) -> tuple[Any, Any]:
    if isinstance(index, tuple):
        if len(index) == 0:
            return slice(None), slice(None)
        if len(index) == 1:
            return index[0], slice(None)
        if len(index) == 2:
            return index
        raise IndexError("A matrix takes at most two indices")
    return index, slice(None)


def _positions(idx: Any, n: int) -> np.ndarray:
    """A 1-D index (slice, int, mask, list) as integer positions."""
    if isinstance(idx, slice):
        return np.arange(*idx.indices(n), dtype=np.int64)
    if isinstance(idx, (int, np.integer)):
        return np.array([int(idx) + (n if idx < 0 else 0)], dtype=np.int64)
    arr = np.asarray(idx).ravel()
    if arr.dtype == bool:
        return np.flatnonzero(arr)
    arr = arr.astype(np.int64)
    return np.where(arr < 0, arr + n, arr)


def _all_of(idx: Any, n: int) -> bool:
    """Whether a 1-D index selects every position 0..n-1 in order."""
    if isinstance(idx, slice):
        return range(*idx.indices(n)) == range(n)
    arr = np.asarray(idx)
    if arr.dtype == bool:
        return arr.size == n and bool(arr.all())
    arr = arr.ravel()
    return arr.size == n and bool(np.array_equal(arr, np.arange(n)))


class OnDiskMatrix(_CSRDataset):
    """A large dataset's cell-major matrix on disk (``X``, or the counts sidecar's).

    Reads of whole rows work, up to ``MAX_READ_BYTES`` of values at a time: a sample
    of cells, a block of a chunked pass. Up to ``MAX_COLUMNS`` of X's genes (of any
    cells) come from the gene store. Anything more, columns of the counts, and the
    whole matrix (``to_memory``) raise ``LargeDatasetError``: whole-matrix work is
    done in chunks or not at all."""

    _guard: _Guard

    @classmethod
    def made(cls, guard: _Guard) -> OnDiskMatrix:
        m = cls(guard.group())
        m._guard = guard
        return m

    # anndata's own reads go through ``_group``; after an in-place write reopened the
    # file the old group handle is closed, so it is looked up again.
    def _fresh(self) -> None:
        if not self._group.id.valid:
            self._group = self._guard.group()

    def _row_values(self, row: Any) -> int:
        g = self._guard
        if g.indptr is None:
            g.indptr = np.asarray(self._group["indptr"][:], dtype=np.int64)
        lengths = None
        n = self.shape[0]
        if isinstance(row, slice):
            start, stop, step = row.indices(n)
            if step == 1:
                return int(g.indptr[max(stop, start)] - g.indptr[start])
            lengths = np.diff(g.indptr)[start:stop:step]
        elif isinstance(row, (int, np.integer)):
            return int(g.indptr[int(row) + 1] - g.indptr[int(row)])
        else:
            arr = np.asarray(row)
            lengths = np.diff(g.indptr)[arr.ravel()] if arr.dtype != bool else np.diff(g.indptr)[arr]
        return int(lengths.sum())

    def __getitem__(self, index: Any):
        row, col = _unpack(index)
        if isinstance(row, Iterable) and not isinstance(row, (str, bytes)) and np.ndim(row) > 1:
            row = np.asarray(row).ravel()  # np.ix_ form
        if isinstance(col, Iterable) and np.ndim(col) > 1:
            col = np.asarray(col).ravel()
        n_cells, n_genes = self.shape
        every_gene = _all_of(col, n_genes)
        with self._guard.lock:
            self._fresh()
            values = self._row_values(row)
            fits = values * 8 <= MAX_READ_BYTES
            if every_gene or (fits and not _all_of(row, n_cells)):
                if not fits:
                    raise LargeDatasetError(
                        f"Reading this many cells of {self._guard.label} at once",
                        f"about {values * 8 / 2**30:.1f} GB would be read into memory "
                        f"(at most {MAX_READ_BYTES / 2**30:.2g} GB per read)")
                if every_gene:
                    return super().__getitem__(index)
                # A sample of cells (an assessment's first rows): read them, cut the
                # genes in memory.
                block = super().__getitem__((row, slice(None)))
                return block[:, col]
        return self._columns(row, col, n_cells, n_genes)

    def _columns(self, row: Any, col: Any, n_cells: int, n_genes: int):
        """Some genes (of some cells): from the gene store, never by reading every row
        (anndata's own column read loads the whole matrix)."""
        import scipy.sparse as sp

        source = self._guard.columns
        if source is None:
            raise LargeDatasetError(
                f"Reading genes from {self._guard.label}",
                "it is stored cell by cell, so every cell would be read into memory")
        pos = _positions(col, n_genes)
        if pos.size > MAX_COLUMNS:
            raise LargeDatasetError(
                f"Reading {pos.size:,} genes at once",
                f"genes come from the gene-major copy, at most {MAX_COLUMNS} at a time; "
                "this view needs them all in memory")
        cells = None if _all_of(row, n_cells) else _positions(row, n_cells)
        block = sp.csr_matrix(source(pos, cells))
        return block[0] if isinstance(row, (int, np.integer)) else block

    def columns(self, positions: np.ndarray):
        """The genes at ``positions`` over every cell, as a sparse CSR, from the gene store (at
        most ``MAX_COLUMNS``; ``[:, positions]`` takes a whole-gene list for the whole matrix)."""
        n_cells, n_genes = self.shape
        return self._columns(slice(None), np.asarray(positions), n_cells, n_genes)

    def to_memory(self):
        raise LargeDatasetError(
            f"Reading {self._guard.label} into memory",
            f"it holds {self.shape[0]:,} cells x {self.shape[1]:,} genes and stays on disk")

    def rows(self, start: int, stop: int):
        """Rows ``start:stop`` as a scipy CSR (one guarded read)."""
        return self[start:stop]

    def row_blocks(self, max_values: int | None = None):
        """(first row, CSR block) over every row in order, each block holding about
        ``max_values`` values (default a quarter of ``MAX_READ_BYTES``)."""
        limit = max(1, (max_values or MAX_READ_BYTES // 32))
        with self._guard.lock:
            self._fresh()
            self._row_values(0)  # the row pointer, cached
            indptr = self._guard.indptr
        n = self.shape[0]
        start = 0
        while start < n:
            stop = int(np.searchsorted(indptr, int(indptr[start]) + limit, side="right")) - 1
            stop = min(max(stop, start + 1), n)
            yield start, self[start:stop]
            start = stop

    def row_values(self, rows: np.ndarray) -> int:
        """Stored values of the rows at ``rows`` (positions), from the row pointer: nothing else read."""
        with self._guard.lock:
            self._fresh()
            return self._row_values(np.asarray(rows, dtype=np.int64))

    def take_rows(self, rows: np.ndarray, max_values: int | None = None):
        """The rows at ``rows`` (sorted ascending positions) as one scipy CSR, read in as
        few guarded reads as hold ``max_values`` values each (default the read cap): a
        sample of cells larger than one read, never the rows between them."""
        import scipy.sparse as sp

        limit = max(1, max_values or MAX_READ_BYTES // 8)
        rows = np.asarray(rows, dtype=np.int64)
        with self._guard.lock:
            self._fresh()
            self._row_values(0)  # the row pointer, cached
            indptr = self._guard.indptr
        ends = np.cumsum(indptr[rows + 1] - indptr[rows])
        parts, start = [], 0
        while start < rows.size:
            done = int(ends[start - 1]) if start else 0
            stop = min(max(int(np.searchsorted(ends, done + limit, side="right")), start + 1), rows.size)
            mask = np.zeros(self.shape[0], dtype=bool)  # a mask: anndata reads runs of rows as slices
            mask[rows[start:stop]] = True
            parts.append(sp.csr_matrix(self[mask]))
            start = stop
        if not parts:
            return sp.csr_matrix((0, self.shape[1]), dtype=self.dtype)
        return parts[0] if len(parts) == 1 else sp.vstack(parts, format="csr")


class _GuardedFileManager(AnnDataFileManager):
    """A large dataset's backing-file manager: X comes back as an ``OnDiskMatrix``,
    and every open or lookup waits for an in-place write that holds the lock."""

    _guard: _Guard

    def __getitem__(self, key: str):
        with self._guard.lock:
            if key == "X":
                return OnDiskMatrix.made(self._guard)
            return super().__getitem__(key)

    def open(self, file_name=None, filemode=None):
        with self._guard.lock:
            if self.is_open and file_name is None and filemode is None:
                return
            super().open(file_name, filemode)


def guard_backed(adata, lock: threading.RLock) -> None:
    """Make a backed AnnData of a large dataset hand out its X as an ``OnDiskMatrix``."""
    guard = _Guard(lock)
    fm = adata.file
    fm.__class__ = _GuardedFileManager
    fm._guard = guard
    guard.fm = fm


def counts_of(adata):
    """A large dataset's counts (the sidecar's ``OnDiskMatrix``, row reads only), for the
    helpers that look for a dataset's counts; None for any other AnnData. Raises
    ``LargeDatasetError`` when the sidecar is missing or holds other cells."""
    guard = getattr(getattr(adata, "file", None), "_guard", None)
    source = getattr(guard, "counts", None)
    return source() if source is not None else None


def open_matrix(path: str | Path, key: str, lock: threading.RLock, label: str):
    """(open h5py file, ``OnDiskMatrix``) of a CSR matrix in an h5 file (a sidecar)."""
    f = h5py.File(path, "r", rdcc_nbytes=8 * MiB)
    try:
        guard = _Guard(lock)
        guard.h5, guard.key, guard.label = f, key, label
        return f, OnDiskMatrix.made(guard)
    except BaseException:
        f.close()
        raise


def held_bytes(n_cells: int) -> int:
    """What a large dataset holds beyond what preflight counts for a backed open."""
    return HELD_FIXED + HELD_PER_CELL * int(n_cells)


# ---------------------------------------------------------------------------
# Edits written in place


# An in-place write is all or nothing. HDF5 edits a file where it is (its superblock, object
# headers and B-trees, anywhere in the file) and has no journal, so a process killed while it
# writes (an OOM kill) can leave a large dataset that no longer opens, and X (20 GB at 1.3M
# cells) is too big to copy first. Copying the touched groups aside would not help: the damage
# can be in HDF5's own structures, not in the groups. So HDF5 writes through ``_Journaled``:
# what it writes past the file's end goes to disk (nothing reads it until the end-of-file
# address points there), and what it writes over existing bytes stays in memory. At the end,
# the bytes about to be overwritten are saved to a journal beside the file (fsynced), the
# writes are applied, and the journal is removed. A journal found later means the write did
# not finish: ``recover`` puts the saved bytes back and cuts the file to its old length, which
# is the file exactly as it was. Only the overwritten bytes are copied (metadata, a few pages),
# never X. A reflink copy would need btrfs or XFS; Docker volumes here are mostly ext4.
JOURNAL_SUFFIX = ".scview-journal"
_JOURNAL_MAGIC = b"SCVIEWJ1"
_PAGE = 4096
# Test hook: called with the stage of a write ("writing", "written", "journaled", "applying").
_HOOK: Callable[[str], None] | None = None


def journal_path(path: str | Path) -> Path:
    return Path(str(path) + JOURNAL_SUFFIX)


# Files this process is writing in place now (``write_file``), by (device, inode): a header read
# of one waits for the write to end (``wait_written``). While ``_Journaled`` holds the file's
# lock, HDF5's own open fails at once (errno 11), and with HDF5 file locking off it would read
# the file half written; ``preflight.read_header`` then said "unknown" and every memory
# estimate from it came out near 0 (v1.01 review: 32 MiB for a multi-GB read-in).
_writes: dict[tuple[int, int], int] = {}
_writes_done = threading.Condition()


def _file_key(path: str | Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_dev, st.st_ino


class _Writing:
    """``write_file``'s mark on its file, for ``wait_written``."""

    def __init__(self, path: str | Path) -> None:
        self.key = _file_key(path)

    def __enter__(self) -> _Writing:
        if self.key is not None:
            with _writes_done:
                _writes[self.key] = _writes.get(self.key, 0) + 1
        return self

    def __exit__(self, *exc) -> None:
        if self.key is not None:
            with _writes_done:
                left = _writes.get(self.key, 0) - 1
                if left > 0:
                    _writes[self.key] = left
                else:
                    _writes.pop(self.key, None)
                _writes_done.notify_all()


def wait_written(path: str | Path, timeout: float) -> bool:
    """Wait until no in-place write of ``path`` by this process is under way; False when one
    still is after ``timeout`` seconds."""
    key = _file_key(path)
    if key is None:
        return True
    with _writes_done:
        return _writes_done.wait_for(lambda: key not in _writes, timeout=timeout)


def _hook(stage: str) -> None:
    if _HOOK is not None:
        _HOOK(stage)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_journal(path: Path, orig: int, records: list[tuple[int, bytes]]) -> None:
    """The journal: the file's length before the write and each (offset, old bytes), written
    to a temporary name, fsynced and renamed, so a journal on disk is always whole."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(_JOURNAL_MAGIC + struct.pack("<QQ", orig, len(records)))
        for off, data in records:
            f.write(struct.pack("<QQ", off, len(data)))
            f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path)


def _read_journal(path: Path) -> tuple[int, list[tuple[int, bytes]]]:
    with open(path, "rb") as f:
        head = f.read(len(_JOURNAL_MAGIC) + 16)
        if not head.startswith(_JOURNAL_MAGIC):
            raise ValueError(f"{path} is not a scView journal")
        orig, n = struct.unpack("<QQ", head[len(_JOURNAL_MAGIC):])
        records = []
        for _ in range(n):
            off, size = struct.unpack("<QQ", f.read(16))
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"{path} is cut short")
            records.append((off, data))
    return orig, records


class FileBusy(OSError):
    """The file's lock was not free after the tries (``_lock``): nothing was written."""


def _lock(fd: int, tries: int, wait: float) -> None:
    """An exclusive lock on the file (HDF5 locks the files it opens the same way, so a header
    read open at the moment makes this wait, as HDF5's own write open did)."""
    for i in range(tries):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as e:
            if i == tries - 1:
                raise FileBusy(e.errno, f"another handle holds the file's lock: {e.strerror}") from e
            time.sleep(wait)


def recover(path: str | Path) -> bool:
    """Roll back an in-place write a crash left unfinished: put back the bytes its journal
    saved and cut the file to its old length. False when there is nothing to do, or a write
    is still going (it holds the file's lock)."""
    journal = journal_path(path)
    if not journal.exists():
        return False
    fd = os.open(path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False  # a write in progress (this process or another) holds it
        if not journal.exists():
            return False  # that write finished meanwhile
        orig, records = _read_journal(journal)
        for off, data in records:
            os.pwrite(fd, data, off)
        os.ftruncate(fd, orig)
        os.fsync(fd)
        journal.unlink()
        _fsync_dir(journal)
        logger.warning("Rolled back an unfinished in-place write of %s (%d saved ranges)", path, len(records))
        return True
    finally:
        os.close(fd)


class _Journaled:
    """The file object HDF5 writes the h5ad through (h5py's fileobj driver); see the comment
    above. Bytes before ``orig`` (the length at open) are never changed on disk until
    ``commit``: writes to them are kept per page, reads see them."""

    def __init__(self, path: str | Path, tries: int = 20, wait: float = 0.25) -> None:
        self.path = Path(path)
        self.journal = journal_path(path)
        self.fd = os.open(self.path, os.O_RDWR)
        try:
            _lock(self.fd, tries, wait)
            self.orig = os.fstat(self.fd).st_size
            # An intent journal (no ranges yet): a crash from here on cuts the file back.
            _write_journal(self.journal, self.orig, [])
        except BaseException:
            os.close(self.fd)
            raise
        self.pos = 0
        self.pages: dict[int, bytearray] = {}
        self.cut: int | None = None  # a truncation below orig, applied at commit

    # -- the file-object interface h5py's fileobj driver uses

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self._size() + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _size(self) -> int:
        return self.cut if self.cut is not None else max(self.orig, os.fstat(self.fd).st_size)

    def _page(self, p: int) -> bytearray:
        page = self.pages.get(p)
        if page is None:
            start = p * _PAGE
            page = self.pages[p] = bytearray(os.pread(self.fd, min(_PAGE, self.orig - start), start))
        return page

    def readinto(self, buf) -> int:
        n = min(len(buf), max(0, self._size() - self.pos))
        data = bytearray(os.pread(self.fd, n, self.pos)) if n else bytearray()
        end = self.pos + len(data)
        for p in range(self.pos // _PAGE, (min(end, self.orig) - 1) // _PAGE + 1 if end else 0):
            page = self.pages.get(p)
            if page is None:
                continue
            start = p * _PAGE
            lo, hi = max(start, self.pos), min(start + len(page), end)
            if lo < hi:
                data[lo - self.pos:hi - self.pos] = page[lo - start:hi - start]
        memoryview(buf).cast("B")[:len(data)] = data
        self.pos = end
        return len(data)

    def read(self, n: int = -1) -> bytes:
        n = max(0, self._size() - self.pos) if n is None or n < 0 else n
        buf = bytearray(n)
        got = self.readinto(buf)
        return bytes(buf[:got])

    def write(self, data) -> int:
        data = memoryview(data).cast("B")
        off, end = self.pos, self.pos + len(data)
        if self.cut is not None and end > self.cut:
            self.cut = None if end >= self.orig else self.cut
        i = off
        while i < min(end, self.orig):  # over the old bytes: kept in memory
            p = i // _PAGE
            page = self._page(p)
            start = p * _PAGE
            hi = min(end, start + len(page))
            page[i - start:hi - start] = data[i - off:hi - off]
            i = hi
        if end > self.orig:  # past the old end: on disk
            lo = max(off, self.orig)
            os.pwrite(self.fd, data[lo - off:], lo)
        self.pos = end
        return len(data)

    def truncate(self, size: int | None = None) -> int:
        size = self.pos if size is None else size
        if size >= self.orig:
            os.ftruncate(self.fd, size)
            self.cut = None
        else:
            os.ftruncate(self.fd, self.orig)
            self.cut = size
        return size

    def flush(self) -> None:
        pass  # nothing is made durable before ``commit``

    # -- the end of the write

    def commit(self) -> None:
        """Make the write durable, all of it or none (the comment above)."""
        os.fsync(self.fd)  # what went past the old end
        _hook("written")
        records = [(p * _PAGE, os.pread(self.fd, len(page), p * _PAGE)) for p, page in sorted(self.pages.items())]
        if self.cut is not None:
            records.append((self.cut, os.pread(self.fd, self.orig - self.cut, self.cut)))
        _write_journal(self.journal, self.orig, records)
        _hook("journaled")
        for i, (p, page) in enumerate(sorted(self.pages.items())):
            os.pwrite(self.fd, page, p * _PAGE)
            if i == 0:
                _hook("applying")
        if self.cut is not None:
            os.ftruncate(self.fd, self.cut)
        os.fsync(self.fd)
        self.journal.unlink()
        _fsync_dir(self.journal)

    def close(self) -> None:
        """Release the file; a write not committed is rolled back (the journal says how)."""
        fd, self.fd = self.fd, -1
        if fd < 0:
            return
        os.close(fd)  # drops the lock
        if self.journal.exists():
            recover(self.path)


def _open_for_write(path: str | Path, tries: int = 20, wait: float = 0.25) -> tuple[h5py.File, _Journaled]:
    """The h5ad opened for writing through a journal (``_Journaled``): HDF5's writes are
    all or nothing. Another read handle open at the moment (a header read) makes it wait
    for a few seconds, as before."""
    recover(path)  # a write a crash left unfinished, first
    raw = _Journaled(path, tries, wait)
    try:
        return h5py.File(raw, "r+"), raw
    except BaseException:
        raw.close()
        raise


def _replace(group: h5py.Group, key: str, value: Any) -> None:
    """``group[key] = value`` as anndata writes it. The old entry is deleted FIRST: within
    one open of the file HDF5 hands a deleted entry's space to what is written next, so the
    new entry goes where the old one was (written after it, each replaced entry stayed in
    the file for good). The journal keeps the write all or nothing either way."""
    from anndata.io import write_elem

    from scview.core import h5_names

    h5_names.drop(group, key)  # a name holding "/" is one key (h5_names); an older nested entry too
    write_elem(group, h5_names.stored(key), value)


def _same_column(old, new) -> bool:
    """Whether a stored obs column equals the one in memory, category order included."""
    import pandas as pd

    old_cat, new_cat = isinstance(old.dtype, pd.CategoricalDtype), isinstance(new.dtype, pd.CategoricalDtype)
    if old_cat or new_cat:
        return bool(old_cat and new_cat and old.cat.ordered == new.cat.ordered
                    and len(old.cat.categories) == len(new.cat.categories)
                    and old.cat.categories.equals(new.cat.categories)
                    and np.array_equal(old.cat.codes.to_numpy(), new.cat.codes.to_numpy()))
    return old.dtype == new.dtype and bool(old.equals(new))


def _write_table(f: h5py.File, key: str, frame) -> None:
    """``f[key]`` (obs or var) brought to ``frame``: only the columns that differ from the
    stored ones are written (deleted first, ``_replace``), the cell names and every other
    column stay where they are. A label edit changes one column; writing the whole table
    for it left the old table in the file each time (8 MB per edit at 116k cells), and the
    cell names' space is never handed back even within one open of the file. A table not
    stored as anndata's current dataframe, or with other row names, is replaced whole."""
    from anndata.io import read_elem, write_elem

    group = f.get(key)
    index_key = frame.index.name if frame.index.name is not None else "_index"
    names = [str(c) for c in frame.columns]
    plain = (isinstance(group, h5py.Group) and group.attrs.get("encoding-type") == "dataframe"
             and group.attrs.get("encoding-version") == "0.2.0" and group.attrs.get("_index") == index_key
             and frame.columns.is_unique and "_index" not in names and index_key not in names)
    stored = None
    if plain:
        try:
            stored = read_elem(group)
        except Exception:  # noqa: BLE001 - a table anndata cannot read back is written whole
            stored = None
    if stored is None or not names or not stored.index.equals(frame.index):
        _replace(f, key, frame)
        return
    from scview.core import h5_names

    for name in [c for c in stored.columns if c not in frame.columns]:
        h5_names.drop(group, str(name))
    for name, column in frame.items():
        if name in stored.columns and _same_column(stored[name], column):
            continue
        h5_names.drop(group, str(name))
        write_elem(group, h5_names.stored(str(name)), column._values)  # a column named "A/B" is one key
    if [str(c) for c in stored.columns] != names:
        group.attrs["column-order"] = [h5_names.stored(n) for n in names]


# ---------------------------------------------------------------------------
# Compaction: the space in-place edits leave behind
#
# Deleting first and writing only what changed keeps most edits the size of the file, but
# not all: HDF5 never hands back the space of text (cell names, gene names in a marker
# table) and forgets every hole when the file is closed. So the file still creeps up, by a
# marker table's gene names per rename. Once it has grown by ``compaction_threshold`` since
# it was last whole, the edit that crossed it copies the file without the holes
# (``h5_copy.compact_copy``: stored chunks as they are, about 1 GB/s) and swaps the copy in.
# A kill during the copy leaves the dataset's own file untouched and a ``.part`` file that
# the next compaction or ``stray_sidecars`` removes.
COMPACT_SIZE_ATTR = "scview_compact_size"  # root attribute: the file's size when it last had no holes
COMPACT_SHARE = 0.2
COMPACT_MIN_BYTES = 64 * MiB
COMPACT_MAX_BYTES = 2048 * MiB


def compaction_threshold(base: int) -> int:
    """Growth past ``base`` (the size without holes) at which the file is compacted: a
    fifth of the file, at least 64 MB (a copy is not worth less), at most 2 GB."""
    return int(min(max(COMPACT_SHARE * base, COMPACT_MIN_BYTES), COMPACT_MAX_BYTES))


def reclaimable(path: str | Path) -> int:
    """Bytes the h5ad has grown by since it was last whole (an upper bound on its holes);
    0 for a file no in-place edit has stamped yet."""
    try:
        with h5py.File(path, "r") as f:
            base = f.attrs.get(COMPACT_SIZE_ATTR)
    except (OSError, ValueError):
        return 0
    return 0 if base is None else max(0, os.path.getsize(path) - int(base))


def _compact_partial(path: Path) -> Path:
    return path.with_name(f".{path.name}.compact.part")


def compact(path: str | Path, *, force: bool = False) -> dict | None:
    """Copy the h5ad without its holes and swap the copy in, when it has grown past
    ``compaction_threshold`` (or ``force``). The caller holds the dataset's file lock with
    the backing file closed (``write_in_place``). Returns what it did, or None when nothing
    was due. With too little free disk for the copy it does nothing and says so."""
    from scview.core import h5_copy

    path = Path(path)
    size = path.stat().st_size
    with h5py.File(path, "r") as f:
        base = f.attrs.get(COMPACT_SIZE_ATTR)
        strategy, persist, _ = f.id.get_create_plist().get_file_space_strategy()
    base = size if base is None else int(base)
    if not force and size - base < compaction_threshold(base):
        return None
    # A run makes the h5ad with its free-space manager kept in the file (large_run.H5AD_CREATE),
    # so a later edit finds the holes an earlier one left: the copy must be made the same way.
    create = {"fs_strategy": "fsm", "fs_persist": True} if (
        persist and strategy == h5py.h5f.FSPACE_STRATEGY_FSM_AGGR) else None
    partial = _compact_partial(path)
    partial.unlink(missing_ok=True)  # a copy a crash left unfinished
    free = shutil.disk_usage(path.parent).free
    if free < size:  # the copy is at most the file's size
        logger.warning("Not compacting %s (%.0f MB, about %.0f MB of it holes): %.0f MB of disk free, "
                       "the copy needs up to %.0f MB", path, size / MiB, (size - base) / MiB, free / MiB, size / MiB)
        return {"compacted": False, "reason": "disk", "size": size, "free": free}
    start = time.monotonic()
    try:
        h5_copy.compact_copy(path, partial, create=create)
        _hook("compacting")
        with h5py.File(partial, "r+") as f:
            f.attrs[COMPACT_SIZE_ATTR] = np.int64(partial.stat().st_size)
        with open(partial, "rb") as fh:
            os.fsync(fh.fileno())
        partial.chmod(path.stat().st_mode & 0o777)
        os.replace(partial, path)
        _fsync_dir(path)
    finally:
        partial.unlink(missing_ok=True)
    after = path.stat().st_size
    took = time.monotonic() - start
    logger.info("Compacted %s: %.0f -> %.0f MB in %.1f s", path, size / MiB, after / MiB, took)
    return {"compacted": True, "before": size, "after": after, "seconds": took}


def write_in_place(adata, path: str | Path, lock: threading.RLock, *, obs: bool = True,
                   uns_keys: Iterable[str] = (), uns_removed: Iterable[str] = (),
                   obsm_keys: Iterable[str] = (), obsp_keys: Iterable[str] = (), var: bool = False) -> None:
    """Write a backed large dataset's edited obs (``var``: var too), ``uns_keys`` (``uns_removed`` deleted),
    ``obsm_keys`` and ``obsp_keys`` (a graph) into its h5ad, leaving X alone. Holds ``lock`` throughout: the
    backing file is closed (HDF5 opens a file for writing only once nothing in the
    process reads it), written (``write_file``), and opened again; reads of X wait meanwhile."""
    fm = adata.file
    with lock:
        fm.close()
        try:
            write_file(adata, path, obs=obs, uns_keys=uns_keys, uns_removed=uns_removed,
                       obsm_keys=obsm_keys, obsp_keys=obsp_keys, var=var)
        finally:
            fm.open()


def write_file(adata, path: str | Path, *, obs: bool = True, uns_keys: Iterable[str] = (),
               uns_removed: Iterable[str] = (), obsm_keys: Iterable[str] = (), obsp_keys: Iterable[str] = (),
               var: bool = False, tries: int = 20) -> None:
    """``adata``'s obs (``var``: var too), ``uns_keys`` (``uns_removed`` deleted), ``obsm_keys`` and
    ``obsp_keys`` written into the h5ad at ``path`` where it is, its matrices neither read nor copied,
    behind the rollback journal (``_Journaled``). The caller has closed every handle of the file in
    this process (a large dataset's backing file; ``obs_writes`` for a derived file).

    Only the obs columns that changed are written (``_write_table``), each entry where
    the one it replaces was (``_replace``); what still accumulates is copied away once it
    passes ``compaction_threshold`` (``compact``), here, before the file is opened again.
    ``tries``: of the file's lock, a quarter second apart (``_lock``). Header reads of the
    file wait while it is written (``wait_written``)."""
    with _Writing(path):
        _write_journaled(adata, path, obs=obs, uns_keys=uns_keys, uns_removed=uns_removed,
                         obsm_keys=obsm_keys, obsp_keys=obsp_keys, var=var, tries=tries)
    try:
        compact(path)
    except Exception:  # noqa: BLE001 - the edit is saved; the file is only larger than it need be
        logger.warning("Could not compact %s", path, exc_info=True)


def _write_journaled(adata, path, *, obs, uns_keys, uns_removed, obsm_keys, obsp_keys, var, tries) -> None:
    f, raw = _open_for_write(path, tries=tries)
    try:
        if obs:
            frame = adata.obs
            if frame.index.name is not None and frame.index.name in frame.columns:
                frame.index.name = None
            _write_table(f, "obs", frame)
        if var:
            _write_table(f, "var", adata.var)
        if COMPACT_SIZE_ATTR not in f.attrs:  # first edit: the file as a run wrote it
            f.attrs[COMPACT_SIZE_ATTR] = np.int64(raw.orig)
        if "uns" not in f:
            from anndata.io import write_elem

            write_elem(f, "uns", {})
        group = f["uns"]
        from scview.core import h5_names

        for key in uns_removed:
            if key not in adata.uns:
                h5_names.drop(group, key)
        for key in uns_keys:
            if key in adata.uns:
                _replace(group, key, adata.uns[key])
            else:
                h5_names.drop(group, key)
        keys = list(obsm_keys)
        if keys and "obsm" not in f:
            from anndata.io import write_elem

            write_elem(f, "obsm", {})
        for key in keys:
            if key in adata.obsm:
                _replace(f["obsm"], key, adata.obsm[key])
            else:
                h5_names.drop(f["obsm"], key)
        graphs = list(obsp_keys)
        if graphs and "obsp" not in f:
            from anndata.io import write_elem

            write_elem(f, "obsp", {})
        for key in graphs:
            if key in adata.obsp:
                _replace(f["obsp"], key, adata.obsp[key])
            else:
                h5_names.drop(f["obsp"], key)
        _hook("writing")
        f.close()  # HDF5 writes out what it held: into the journaled file
        raw.commit()
    finally:
        if f.id.valid:
            f.close()
        raw.close()  # rolls back a write that did not commit


def changed_uns(adata, before: dict[str, int] | None) -> tuple[list[str], list[str]]:
    """(keys set or replaced, keys removed) since ``obs_writes.uns_snapshot``."""
    if before is None:
        return list(adata.uns.keys()), []
    changed = [k for k, v in adata.uns.items() if before.get(k) != id(v)]
    removed = [k for k in before if k not in adata.uns]
    return changed, removed


# ---------------------------------------------------------------------------
# Export


def _copy_matrix(src: h5py.Group, dst: h5py.Group, name: str) -> None:
    """Copy one stored matrix group chunk by chunk (HDF5's own object copy: the
    compressed chunks are copied as they are, nothing is decompressed)."""
    src.file.copy(src, dst, name=name)
    for attr in [a for a in dst[name].attrs if str(a).startswith("scview_")]:
        del dst[name].attrs[attr]


def export_h5ad(adata, h5ad_path: str | Path, counts_path: str | Path | None, out_path: str | Path,
                *, raw: bool = False) -> Path:
    """One self-contained h5ad of a large dataset at ``out_path``: obs, var, obsm, obsp,
    varm and uns from the open dataset (``uns['scview_large']`` dropped: the copy has no
    sidecars), X copied from the h5ad, ``layers['counts']`` from the counts sidecar
    (when given) and, with ``raw``, ``.raw`` = X. Written beside ``out_path`` and moved
    into place."""
    import anndata as ad

    out_path = Path(out_path)
    tmp = out_path.with_name(f".{out_path.name}.part")
    uns = {k: v for k, v in adata.uns.items() if k != large_layout.KEY}
    meta = ad.AnnData(obs=adata.obs, var=adata.var, obsm=dict(adata.obsm), varm=dict(adata.varm),
                      obsp=dict(adata.obsp), uns=uns)
    try:
        meta.write_h5ad(tmp, compression="gzip")
        with h5py.File(tmp, "r+") as out, h5py.File(h5ad_path, "r") as src:
            if "X" in out:
                del out["X"]
            _copy_matrix(src["X"], out, "X")
            if counts_path is not None:
                with h5py.File(counts_path, "r") as cf:
                    layers = out.require_group("layers")
                    if "counts" in layers:
                        del layers["counts"]
                    _copy_matrix(cf[large_layout.COUNTS_KEY], layers, "counts")
            if raw:
                from anndata.io import write_elem

                if "raw" in out:
                    del out["raw"]
                grp = out.create_group("raw")  # as anndata writes a Raw
                grp.attrs["encoding-type"] = "raw"
                grp.attrs["encoding-version"] = "0.1.0"
                _copy_matrix(src["X"], grp, "X")
                write_elem(grp, "var", adata.var.iloc[:, :0])
                write_elem(grp, "varm", {})
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def export_bytes(h5ad_path: str | Path, counts_path: str | Path | None, raw: bool) -> int:
    """About how big ``export_h5ad``'s file is: the h5ad, the counts and X again for raw."""
    size = Path(h5ad_path).stat().st_size
    if counts_path is not None and Path(counts_path).exists():
        size += Path(counts_path).stat().st_size
    if raw:
        with h5py.File(h5ad_path, "r") as f:
            x = f["X"]
            size += sum(x[k].id.get_storage_size() for k in x if isinstance(x[k], h5py.Dataset))
    return int(size)


# ---------------------------------------------------------------------------
# Sidecars left behind


def stray_sidecars(folder: str | Path) -> list[Path]:
    """Sidecar files in ``folder`` that no large dataset there names: left by a run that
    stopped before writing its h5ad, or by an h5ad since replaced by one processed in
    memory. Gene-store build folders of a process that is gone are removed on the way."""
    from scview.core import gene_store

    folder = Path(folder)
    if not folder.is_dir():
        return []
    from anndata.io import read_elem

    keep: set[str] = set()
    for h5ad in folder.glob("*.h5ad"):
        if file_is_large(h5ad):
            try:
                with h5py.File(h5ad, "r") as f:
                    info = read_elem(f["uns"][large_layout.KEY])
            except (OSError, KeyError):
                continue
            keep.update(str(info[w]) for w in ("counts", "genes") if info.get(w))
    stray = []
    stores: set[str] = set()
    for entry in folder.iterdir():
        name = entry.name
        if not entry.is_file():
            build = f"{large_layout.GENES_SUFFIX}.build-"
            if name.startswith(".") and build in name:
                stores.add(name[1:name.index(".build-")])
            continue
        if name.endswith((large_layout.COUNTS_SUFFIX, large_layout.GENES_SUFFIX)) and name not in keep:
            stray.append(entry)
        elif name.startswith(".") and name.endswith(".part"):  # an unfinished h5ad or counts write
            stray.append(entry)
    for name in stores:
        gene_store.remove_stale_builds(folder / name)
    return stray


def remove_paths(paths: Iterable[Path]) -> int:
    n = 0
    for p in paths:
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            n += 1
        except OSError as e:
            logger.warning("Could not remove %s: %s", p, e)
    return n
