"""DatasetManager – load, cache (LRU), and manage single-cell datasets."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
import dataclasses
import itertools
import unicodedata
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scview.core import (
    cell_outlines,
    large_layout,
    large_mode,
    memory_budget,
    modality_store,
    request_pins,
    results_store,
    transcripts,
    uns_history,
)
from scview.core.anndata_adaptor import AnnDataAdaptor
from scview.core.obs_writes import is_locked

logger = logging.getLogger(__name__)

# Dataset and ingest-session ids are generated here (uuid4, hex or with dashes).
# Anything else, e.g. ".." arriving as %2E%2E in a URL, must never become a path.
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def is_safe_id(value: str) -> bool:
    """True for an id that is safe to use as one path component."""
    return bool(_ID_RE.fullmatch(value or ""))


DATASET_NAME_MAX = 120
# Control characters, invisible format characters (bidi overrides, zero-width
# spaces) and line/paragraph separators: none belong in a one-line display name.
_BAD_NAME_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def clean_dataset_name(value: object) -> str:
    """Return a user-supplied dataset name trimmed, or raise ValueError saying why
    it can't be used."""
    if not isinstance(value, str):
        raise ValueError("Name must be text.")
    name = value.strip()
    if not name:
        raise ValueError("Name must not be empty.")
    if len(name) > DATASET_NAME_MAX:
        raise ValueError(f"Name is too long (max {DATASET_NAME_MAX} characters).")
    if any(unicodedata.category(ch) in _BAD_NAME_CATEGORIES for ch in name):
        raise ValueError("Name must not contain control or invisible characters.")
    return name


# How long a request waits for a pipeline run on its dataset: under nginx's
# proxy_read_timeout (300 s), so the client gets a 503 it can retry, not a 504.
BUSY_WAIT_SECONDS = 240.0


class DatasetBusyError(Exception):
    """A pipeline run kept the dataset busy for longer than a request waits."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(f"Dataset {dataset_id} is being processed.")
        self.dataset_id = dataset_id


class DatasetInUseError(Exception):
    """A dataset cannot be closed now: a run, an edit or a request's read holds it (a 409)."""

    def __init__(self, dataset_id: str, why: str) -> None:
        super().__init__(f"This dataset cannot be closed now: {why}. Close it once that has ended.")
        self.dataset_id = dataset_id


def _gb_pair(need: int, available: int) -> tuple[str, str]:
    """Need and free memory in GB, to one decimal unless that shows them equal: "needs about
    4.3 GB; 4.3 GB free" and refused read as a contradiction (QA round 10: 4.33 vs 4.27)."""
    gb = 1024**3
    for digits in (1, 2, 3):
        a, b = f"{need / gb:.{digits}f}", f"{available / gb:.{digits}f}"
        if a != b:
            break
    return a, b


def _current_task() -> object:
    """The asyncio task running now, or None outside one (a worker thread)."""
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def _own(r: "RunReservation", dataset_id: str | None) -> bool:
    """Whether ``r`` is a read of ``dataset_id`` held by the request asking now
    (``RunReservation.owner``): a merge's read-in, asked about by the merge's markers."""
    return r.owner is not None and r.dataset_id == dataset_id and r.owner is _current_task()


def read_in_bytes(adaptor: AnnDataAdaptor) -> int:
    """Memory an adaptor's dataset takes read into memory: its file's matrices, as
    ``working_copy.copy_bytes`` estimates them for the same file opened backed."""
    from scview.core import preflight

    h = preflight.read_header(adaptor.h5ad_path, "h5ad")
    if hasattr(h, "backed"):
        h.backed = True
    return int(preflight.backed_bytes(h))


# Said in a memory refusal for a dataset open from its file and stored by columns (v0.96).
BY_COLUMNS_NOTE = (" This dataset is stored by columns, so reading any of its cells reads its whole "
                   "matrix. Data Assessment offers to store it by rows once (a few minutes, no value "
                   "changes); reads like this one then take far less.")


class DatasetMemoryError(Exception):
    """Opening a dataset would need more memory than scView has, even with every
    other dataset closed: refused, instead of the system stopping the backend."""

    def __init__(self, dataset_id: str, need: int, available: int, limit: int,
                 what: str = "Opening this dataset", read_in: int = 0, instead: str = "",
                 put_back: int = 0, by_columns: bool = False, alternative: str = "") -> None:
        gb = 1024**3
        need_gb, free_gb = _gb_pair(need, available)
        # ``read_in``: the bytes of that need that read a backed dataset into memory (said when
        # they are most of it); ``instead``: a sentence on what does the work without the read.
        cost = (f" Most of that is reading the dataset into memory ({read_in / gb:.1f} GB): it "
                "opened from its file because it does not fit in memory as a whole."
                if read_in and read_in * 2 >= need else "")
        # ``put_back``: the bytes of this dataset's copy read into memory by earlier work, put
        # back on its file by this refusal (``DatasetManager.put_back_on_disk``): asked again,
        # the work fits, so no advice on more memory. ``alternative``: what does the work
        # without this memory, said after the advice's "or" (``more_memory_advice``).
        tail = (f" This dataset's copy read into memory by earlier work ({put_back / gb:.1f} GB) is "
                "now put back on its file, which makes the room: ask again." if put_back
                else f" {memory_budget.more_memory_advice(alternative, limit_bytes=limit)}")
        # ``by_columns``: the dataset is open from its file and stored by columns (CSC), where
        # reading any cells reads the whole matrix (PSC liver: DE 2.9x, pseudobulk 9.7x the rows).
        rows = BY_COLUMNS_NOTE if by_columns else ""
        super().__init__(
            f"{what} needs about {need_gb} GB at its peak; scView has "
            f"{free_gb} GB free of its {limit / gb:.1f} GB limit, even with the other "
            f"datasets closed.{cost}{' ' + instead if instead else ''}{rows}{tail}")
        self.dataset_id = dataset_id
        self.args_ = (dataset_id, need, available, limit, what)
        self.put_back = put_back
        self.by_columns = by_columns
        self.alternative = alternative
        self.read_in = read_in
        self.instead = instead

    def explained(self, read_in: int, instead: str = "", alternative: str = "") -> "DatasetMemoryError":
        """The same refusal, saying the read-in is the cost and what works without it
        (``instead``, a sentence; ``alternative``, a clause after the advice's "or")."""
        return DatasetMemoryError(*self.args_, read_in=read_in, instead=instead, put_back=self.put_back,
                                  by_columns=getattr(self, "by_columns", False),
                                  alternative=alternative or getattr(self, "alternative", ""))

    def offering(self, alternative: str) -> "DatasetMemoryError":
        """The same refusal, with what does the work without this memory after the advice."""
        return DatasetMemoryError(*self.args_, read_in=getattr(self, "read_in", 0),
                                  instead=getattr(self, "instead", ""), put_back=self.put_back,
                                  by_columns=getattr(self, "by_columns", False), alternative=alternative)


class RunMemoryError(DatasetMemoryError):
    """A pipeline run on another dataset is still expected to grow to its estimated
    peak (``RunReservation``), and this request would take that room: refused, naming
    the run. Fits once the run ends, so the sentence says to wait or cancel, not to
    raise the limit."""

    def __init__(self, dataset_id: str, name: str, run_name: str, run_need: int,
                 available: int, limit: int, what: str = "Opening this dataset",
                 holder: str = "") -> None:
        gb = 1024**3
        doing = what.replace("this dataset", name)
        doing = doing[:1].lower() + doing[1:]
        # ``holder``: a request reading a dataset (``DatasetManager.hold_read``), which ends
        # by itself and has no Cancel; otherwise a pipeline run.
        Exception.__init__(
            self,
            f"{holder or f'A run on {run_name}'} needs about {run_need / gb:.1f} GB more at its "
            f"peak and scView has {available / gb:.1f} GB free of its {limit / gb:.1f} GB limit: "
            f"wait for it to finish, {'' if holder else 'or cancel it, '}before {doing}.")
        self.dataset_id = dataset_id
        self.run_name = run_name


@dataclass
class RunReservation:
    """A pipeline run's expected growth, kept while it runs (``DatasetManager.reserve_run``):
    it was let in at ``base_used`` bytes with ``need`` bytes to grow by (its estimated
    peak), so until it ends a load of another dataset counts what it has still to grow by
    as used. ``remaining`` (optional) gives the need of the steps still to run, so the
    reservation shrinks as the big steps complete; it is called on the event loop and
    must never wait on the run."""

    dataset_id: str
    base_used: int
    need: int
    remaining: Callable[[], int] | None = None
    label: str = ""  # a request's read (``DatasetManager.hold_read``): what it is doing
    # A run's place in the queue (runs started earlier have lower numbers), and whether it
    # is waiting before a step for other work's growth (``run_watchdog.room_for_step``):
    # paused between steps, it does not grow, so an earlier run's pre-step check leaves
    # it out (``DatasetManager.outstanding(pre_step=True)``).
    seq: int = 0
    waiting: bool = False
    # A run on a dataset not in the library yet (a joint embedding): its name in sentences.
    name: str = ""
    # A request's read: the asyncio task that holds it (``hold_read``). Its own growth to come
    # is counted against its later asks on the same dataset, but never named as work to wait
    # for (``_own``).
    owner: object = None

    def outstanding(self, used_now: int) -> int:
        """Bytes the run is still expected to grow by from ``used_now``."""
        need = self.need
        if self.remaining is not None:
            try:
                need = min(need, max(0, int(self.remaining())))
            except Exception:  # noqa: BLE001 - the whole need then
                pass
        # Never more than the need itself: the copy dropped for the run, freed after
        # the reservation was taken, is not growth still to come.
        return max(0, min(need, self.base_used + need - used_now))


# Room to leave beside a dataset's estimated load peak before opening it.
LOAD_MARGIN = 1.1
# Memory kept free beyond a load or run's own need, for the requests that follow it:
# opening Kang beside a cached ovary (3.2 GB) left 0.4 GB of a 6 GB limit, and the
# page's first requests (QC, cluster QC, the co-pilot insight) got the backend killed.
# ``SCVIEW_MEMORY_RESERVE`` (a share of the limit, 0.05-0.5) sets it for a server with one
# client and no browser, a batch job: the 1,000-dataset pilot's two largest datasets were
# refused in memory by this reserve on 66/69 GB jobs.
RESERVE_SHARE = 0.25
RESERVE_RANGE = (0.05, 0.5)
RESERVE_MIN = 1024**3
# How long a load that does not fit waits for memory a finished run is still freeing.
REFUSAL_WAIT_SECONDS = 10
_RUN_SEQ = itertools.count(1)  # the order runs reserved in (``RunReservation.seq``)


def reserve_share() -> float:
    """The working reserve's share of the limit: ``SCVIEW_MEMORY_RESERVE``, else 0.25."""
    raw = os.environ.get("SCVIEW_MEMORY_RESERVE", "").strip()
    if not raw:
        return RESERVE_SHARE
    try:
        share = float(raw)
    except ValueError:
        share = float("nan")
    lo, hi = RESERVE_RANGE
    if not lo <= share <= hi:
        logger.warning("SCVIEW_MEMORY_RESERVE=%r is not a share from %s to %s; using %s",
                       raw, lo, hi, RESERVE_SHARE)
        return RESERVE_SHARE
    return share


def working_reserve(limit_bytes: int) -> int:
    return max(RESERVE_MIN, int(reserve_share() * limit_bytes))


# Memory a gene-store rebuild of a large dataset takes while it runs: one staged row chunk
# and its CSC copy, then one gene block (core/gene_store.py: 0.80 GB peak RSS for the whole
# process at 100k cells, 0.93 GB at 1.3M).
GENE_STORE_BUILD_BYTES = 768 * 1024**2


@dataclass
class LoadPlan:
    """How a dataset opens: its load peak in memory (None when it opens backed whatever
    happens: a large dataset, a file over ``BACKED_MIN_BYTES``) and backed."""

    in_memory: int | None
    backed: int


def load_plan(path: str) -> LoadPlan:
    """Memory opening ``path`` peaks at, in memory and backed (``preflight.estimate_load``
    from its header). A large dataset opens backed at any size: its X and sidecars stay
    on disk, so it holds its tables, embeddings, graphs and results, plus its open files
    (``large_mode``)."""
    from scview.core import preflight

    h = preflight.read_header(path)
    h5ad = getattr(h, "format", None) == "h5ad"
    return plan_of_header(h, h5ad and large_mode.file_is_large(path))


def plan_of_header(h, large: bool = False) -> LoadPlan:
    """``load_plan`` from a header already read (a remote file's, before it is downloaded:
    ``public_import.remote_header``); ``large``: the file is a large dataset."""
    from scview.core import preflight

    h5ad = getattr(h, "format", None) == "h5ad"
    in_memory = None
    if not (large or getattr(h, "backed", False)):
        in_memory = int(preflight.estimate_load(h, ingest=False).peak_bytes)
    if h5ad:
        h = dataclasses.replace(h, backed=True)
    backed = int(preflight.estimate_load(h, ingest=False).peak_bytes)
    held = large_mode.held_bytes(getattr(h, "n_cells", 0) or 0) if large else 0
    return LoadPlan(in_memory, backed + held)


def load_peak_bytes(path: str) -> int:
    """The load peak of ``path`` as it would open with memory to spare (``load_plan``)."""
    plan = load_plan(path)
    return plan.backed if plan.in_memory is None else plan.in_memory


def large_derived(adaptor: AnnDataAdaptor, target: str | Path) -> None:
    """Before an in-place edit of a large dataset opened from somewhere other than its
    derived file (an uploaded large layout): the h5ad is copied to ``target`` (once; X is
    copied, never rewritten) and the sidecars linked beside it, and the adaptor reads the
    copy from then on. Originals are never written."""
    target = Path(target)
    source = Path(adaptor.h5ad_path)
    if source == target:
        return
    adata = adaptor.adata
    sidecars = (large_layout.counts_path(source, adata.uns), large_layout.genes_path(source, adata.uns))
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.part")
    shutil.copyfile(source, partial)
    partial.chmod(0o644)
    os.replace(partial, target)
    for side in sidecars:
        dest = target.with_name(side.name)
        if side.exists() and not dest.exists():
            try:
                os.link(side, dest)  # the same volume: no second copy
            except OSError:
                shutil.copyfile(side, dest)
    with adaptor._large.lock:
        adata.file.close()
        adata.file.open(str(target), "r")
    adaptor.h5ad_path = str(target)
    adaptor._large.opened(str(target), True)


class DatasetManager:
    """Manages the lifecycle of dataset adaptors with LRU eviction."""

    def __init__(self, data_dir: str, max_datasets: int = 3) -> None:
        self.data_dir = Path(data_dir)
        results_store.configure(self.data_dir)
        self.max_datasets = max_datasets
        self._datasets: dict[str, AnnDataAdaptor] = {}
        self._load_order: list[str] = []
        # Loads in progress, so concurrent requests for one dataset share a read.
        self._loading: dict[str, asyncio.Future] = {}
        # Bumped by evict/remove: a load that started before must not be cached.
        self._generation: dict[str, int] = {}
        # Datasets a pipeline run is changing in a worker thread (see core/processing.py).
        self._busy: dict[str, asyncio.Event] = {}
        # Busy datasets that requests still read meanwhile (``mark_busy(readable=True)``).
        self._readable: set[str] = set()
        # The running runs' expected growth (``reserve_run``), counted as used by
        # ``free_memory_for``: a load let in on the memory free at that moment got the
        # backend killed when the run reached its peak (HD 8 um clustering + opening HD
        # 16 um on 8 GB: exit 137; the run alone fits).
        self._runs: dict[str, RunReservation] = {}
        # Requests reading a backed dataset or a file into memory (``hold_read``): counted
        # like a run's growth, and the datasets they read are not dropped under them.
        self._reads: dict[object, RunReservation] = {}
        self._reading: Counter[str] = Counter()
        # When a run last ended (``release_run`` / ``mark_idle``, monotonic seconds): a refusal
        # waits for the memory it may still be freeing only shortly after (``_may_free_soon``).
        self._run_ended_at = float("-inf")

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    async def load_dataset(self, dataset_id: str) -> AnnDataAdaptor | None:
        """Load (or promote in LRU) a dataset and return its adaptor.

        The file is read in a worker thread (seconds for a large dataset), so the
        server keeps answering other requests meanwhile.
        """
        if dataset_id in self._datasets:
            self._load_order.remove(dataset_id)
            self._load_order.append(dataset_id)
            return self._handed(self._datasets[dataset_id])

        pending = self._loading.get(dataset_id)
        if pending is None:
            pending = asyncio.ensure_future(self._load(dataset_id))
            self._loading[dataset_id] = pending

            def _forget(fut: asyncio.Future, did: str = dataset_id) -> None:
                if self._loading.get(did) is fut:
                    del self._loading[did]

            pending.add_done_callback(_forget)
        # Shielded: one caller giving up must not cancel the read the others wait on.
        return self._handed(await asyncio.shield(pending))

    @staticmethod
    def _handed(adaptor: AnnDataAdaptor | None) -> AnnDataAdaptor | None:
        """Every adaptor handed to a request is pinned until the request ends
        (``core/request_pins.py``): its backed file stays open under the request's reads."""
        request_pins.hold(adaptor)
        return adaptor

    async def _load(self, dataset_id: str) -> AnnDataAdaptor | None:
        h5ad_path = self._resolve_h5ad(dataset_id)
        if h5ad_path is None:
            return None
        generation = self._generation.get(dataset_id, 0)

        # Make room first, so the new dataset never sits beside a full cache.
        if self._evict_lru(keep=dataset_id, room_for_one=True):
            await asyncio.to_thread(memory_budget.release_memory)
        backed = await self._make_memory_room(dataset_id, h5ad_path)

        adaptor = AnnDataAdaptor(h5ad_path, backed=backed)
        adaptor.dataset_id = dataset_id  # ``anndata_adaptor.closing``
        updates = await asyncio.to_thread(self._metadata_updates, dataset_id, adaptor)
        if self._generation.get(dataset_id, 0) != generation:
            # Evicted while reading (its file was rewritten or removed): this copy
            # may be stale, so hand it to the requests waiting on it but don't cache it.
            return adaptor
        if updates:
            # Update metadata sidecar with actual cell/gene counts and embeddings
            self.update_dataset_metadata(dataset_id, updates)
        self._datasets[dataset_id] = adaptor
        self._load_order.append(dataset_id)
        self._evict_lru(keep=dataset_id)  # two loads may have finished at once
        await self._rebuild_gene_store(dataset_id, adaptor)
        return adaptor

    async def _rebuild_gene_store(self, dataset_id: str, adaptor: AnnDataAdaptor) -> None:
        """A large dataset whose gene store is missing or stale gets it rebuilt in the
        background (gene views read the on-disk rows meanwhile, slowly), once there is
        room for the build (``GENE_STORE_BUILD_BYTES``); never blocks the open."""
        try:
            if not await asyncio.to_thread(adaptor.store_rebuild_needed):
                return
            free = await self.free_memory_for(GENE_STORE_BUILD_BYTES, keep=dataset_id)
            if free is not None and free < GENE_STORE_BUILD_BYTES:
                logger.warning("No room to rebuild the gene store of %s", dataset_id)
                return
            if await asyncio.to_thread(adaptor.start_store_rebuild):
                logger.info("Rebuilding the gene store of %s in the background", dataset_id)
        except Exception as e:  # noqa: BLE001 - the dataset still opens; its note says why
            logger.warning("Gene store rebuild of %s not started: %s", dataset_id, e)

    def _evictable(self, keep: str) -> list[str]:
        """Cached datasets that may be dropped, least recently used first: never
        ``keep`` or one a request is working on (its adaptor would re-read the file
        and lose what the request computed: markers, a pipeline run)."""
        return [d for d in self._load_order
                if d != keep and d not in self._busy and d not in self._reading
                and not is_locked(d)]

    def _drop(self, dataset_id: str) -> None:
        self._load_order.remove(dataset_id)
        adaptor = self._datasets.pop(dataset_id, None)
        uns_history.forget(dataset_id)  # see evict
        if adaptor:
            adaptor.close()
            logger.info("Evicted dataset %s from cache", dataset_id)

    def _evict_lru(self, keep: str, room_for_one: bool = False) -> int:
        """Drop least-recently-used datasets beyond capacity (see ``_evictable``);
        how many were dropped."""
        limit = self.max_datasets - 1 if room_for_one else self.max_datasets
        dropped = 0
        for evict_id in self._evictable(keep):
            if len(self._datasets) <= limit:
                break
            self._drop(evict_id)
            dropped += 1
        return dropped

    # -- running runs' reservations ------------------------------------------------

    def reserve_run(self, dataset_id: str, need: int,
                    remaining: Callable[[], int] | None = None,
                    name: str = "") -> RunReservation | None:
        """Record that the run starting on ``dataset_id`` is expected to grow by ``need``
        bytes from what is used now (``RunReservation``); ``release_run`` when it ends.
        None (nothing recorded) for no need or no reading of what is used. It starts above
        what the others are still expected to grow by, so their growth is not taken for
        its own. ``name``: what sentences call the run's dataset when the library does not
        know it yet (``RunReservation.name``)."""
        budget = memory_budget.read_budget()
        if need <= 0 or budget.used_bytes is None:
            return None
        base = budget.used_bytes + self.outstanding(budget.used_bytes, dataset_id)
        self._runs[dataset_id] = r = RunReservation(dataset_id, base, int(need), remaining,
                                                    seq=next(_RUN_SEQ), name=name)
        logger.info("Run on %s reserves %.1f GB over the %.1f GB used", dataset_id,
                    need / 1024**3, budget.used_bytes / 1024**3)
        return r

    def release_run(self, dataset_id: str) -> None:
        """The run on ``dataset_id`` ended (saved, failed or cancelled): its growth is over."""
        self._runs.pop(dataset_id, None)
        self._run_ended_at = time.monotonic()

    def _may_free_soon(self, keep: str | None = None) -> bool:
        """Whether memory may come free by itself within ``REFUSAL_WAIT_SECONDS``: a run is
        running or ended that recently (its copy is let go a moment after), a request's read is
        held, or a read's memory is being given back (``working_copy._releasing``). Otherwise a
        refusal is said at once: waiting changes nothing (QA round 10: every gene-set score on
        an idle backend refused after the full wait, 14.5 s)."""
        from scview.core import working_copy

        others = any(not _own(r, keep) for r in list(self._reads.values()))
        return bool(self._runs or self._busy or others or working_copy._releasing
                    or time.monotonic() - self._run_ended_at < REFUSAL_WAIT_SECONDS)

    def run_reservations(self) -> dict[str, RunReservation]:
        return dict(self._runs)

    def hold_read(self, dataset_ids: str | tuple[str, ...] | list[str], need: int,
                  label: str = "") -> Callable[[], None]:
        """Record that a request is reading ``need`` bytes into memory for ``dataset_ids``
        (``working_copy.reading``, or a stream once it starts, after ``reserve``): counted
        by ``outstanding`` for every other request, these datasets not dropped meanwhile.
        Returns the release (safe to call twice); call it when the work has ended, errors
        included."""
        ids = (dataset_ids,) if isinstance(dataset_ids, str) else tuple(dataset_ids)
        token = object()
        used = memory_budget.read_budget().used_bytes
        self._reading.update(ids)
        if need > 0 and used is not None:
            self._reads[token] = RunReservation(ids[0], used + self.outstanding(used), int(need),
                                                label=label, owner=_current_task())
        released = False

        def release() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._reads.pop(token, None)
            self._reading.subtract(ids)
            self._reading += Counter()  # drops the ones at zero

        return release

    def outstanding(self, used_now: int, keep: str | None = None, pre_step: bool = False) -> int:
        """Bytes the running runs (other than the one on ``keep``) and the requests reading
        a dataset (``hold_read``, on any dataset: each reads its own copy) are still
        expected to grow by from ``used_now``: counted as used by ``free_memory_for`` and
        by a run's pre-step check, which calls this from the run's thread (``pre_step``:
        without the runs that started after ``keep``'s and wait before a step for it)."""
        return sum(r.outstanding(used_now) for r in self._growing(keep, pre_step))

    def _growing(self, keep: str | None, pre_step: bool) -> list[RunReservation]:
        mine = self._runs.get(keep) if pre_step and keep is not None else None
        runs = [r for d, r in list(self._runs.items()) if d != keep
                and not (mine is not None and r.waiting and r.seq > mine.seq)]
        return runs + list(self._reads.values())

    def waits_for(self, used_now: int, keep: str) -> list[str]:
        """What a pre-step wait of the run on ``keep`` waits for, in words: each run or read
        still expected to grow (``outstanding(pre_step=True)``), largest first."""
        held = sorted(((r.outstanding(used_now), r) for r in self._growing(keep, True)),
                      key=lambda x: -x[0])
        return [r.label or f"the run on {self._run_name(r)}" for b, r in held if b > 0]

    def set_waiting(self, dataset_id: str, waiting: bool) -> None:
        """The run on ``dataset_id`` waits before a step (or goes on): ``RunReservation.waiting``."""
        r = self._runs.get(dataset_id)
        if r is not None:
            r.waiting = bool(waiting)

    def _run_holding(self, keep: str, need: int, free: int | None) -> tuple[RunReservation, int, int] | None:
        """When ``need`` bytes are refused only because of the running runs' and other
        requests' reads' outstanding growth: (the reservation growing most, its outstanding
        bytes, bytes free now); None when the need would not fit even without them. The
        asking request's own reads (``_own``) are not among them: nothing to wait for."""
        from scview.core import preflight

        budget = memory_budget.read_budget()
        if free is None or budget.limit_bytes is None or budget.used_bytes is None:
            return None
        used = budget.used_bytes
        others = ([r for d, r in self._runs.items() if d != keep]
                  + [r for r in list(self._reads.values()) if not _own(r, keep)])
        held = sum(r.outstanding(used) for r in others)
        if held <= 0 or need * (1 - preflight.ERROR_BAND) > free + held:
            return None
        r = max(others, key=lambda x: x.outstanding(used))
        return r, r.outstanding(used), max(0, budget.limit_bytes - used)

    def _reads_hold(self, need: float, free: int | None, keep: str | None = None) -> bool:
        """Whether ``need`` (bytes, its error band applied) fits once the growth other
        requests' reads still hold (``hold_read``) is over: it is refused only for them."""
        used = memory_budget.read_budget().used_bytes
        if free is None or used is None:
            return False
        reads = sum(r.outstanding(used) for r in list(self._reads.values()) if not _own(r, keep))
        return reads > 0 and need <= free + reads

    def _own_growth(self, dataset_id: str) -> int:
        """Bytes the asking request's own reads of ``dataset_id`` (``_own``: a merge's read-in,
        held by ``working_copy.make_room``) are still expected to grow by: part of its need."""
        used = memory_budget.read_budget().used_bytes
        if used is None:
            return 0
        return sum(r.outstanding(used) for r in list(self._reads.values()) if _own(r, dataset_id))

    def _run_name(self, r: RunReservation) -> str:
        return r.name or self.dataset_name(r.dataset_id)

    def dataset_name(self, dataset_id: str) -> str:
        info = self.get_dataset_info(dataset_id)
        return str((info or {}).get("name") or dataset_id)

    async def free_memory_for(self, need: int, keep: str) -> int | None:
        """Drop cached datasets other than ``keep``, least recently used first, freeing
        each for real, until ``need`` bytes (with ``LOAD_MARGIN``) and the working
        reserve fit in the memory left under the container limit. What the running runs
        are still expected to grow by (``outstanding``) counts as used: the run's own
        dataset is never dropped (``_evictable``), so dropping the others is all that
        helps. Returns the bytes free after, or None when there is no container limit
        (nothing is dropped)."""
        budget = memory_budget.read_budget()
        if not budget.limited or budget.limit_bytes is None or budget.used_bytes is None:
            return None
        target = max(0, need) * LOAD_MARGIN + working_reserve(budget.limit_bytes)

        def free() -> int:
            return budget.limit_bytes - budget.used_bytes - self.outstanding(budget.used_bytes, keep)

        if free() >= target:
            return free()
        await asyncio.to_thread(memory_budget.release_memory)  # earlier drops may await collection
        budget = memory_budget.read_budget()
        for victim in self._evictable(keep):
            if free() >= target:
                break
            if victim not in self._evictable(keep):
                continue  # dropped, or taken up by a request, during the wait above
            self._drop(victim)
            await asyncio.to_thread(memory_budget.release_memory)
            budget = memory_budget.read_budget()
        return free()

    async def _make_memory_room(self, dataset_id: str, path: str) -> bool:
        """Before opening ``path``: make room for its estimated load peak
        (``preflight``, from the file header) with ``free_memory_for``. Returns whether
        it must open backed although it is under the size threshold (its in-memory
        peak does not fit).

        Three cached datasets fit on a big machine and not under a small limit: on
        a 6 GB backend holding ovary (3.2 GB, dense counts) and pbmc, opening Kang
        got the backend killed. Refused (``DatasetMemoryError``) only when even the
        low end of the estimate's error band is more than what is free with every
        other dataset closed; without a container limit nothing is checked."""
        try:
            plan = await asyncio.to_thread(load_plan, path)
        except Exception as e:  # never block opening on the estimate itself
            logger.warning("No load estimate for %s: %s", path, e)
            return False
        if plan.in_memory is not None:
            # A file under the backed threshold can still be too big to read in (a
            # streamed ingest of a million cells): it opens backed when its in-memory
            # peak does not fit with the working reserve, even with the others closed.
            free = await self.free_memory_for(plan.in_memory, keep=dataset_id)
            budget = memory_budget.read_budget()
            if (free is None or budget.limit_bytes is None
                    or free >= plan.in_memory * LOAD_MARGIN + working_reserve(budget.limit_bytes)):
                await self.reserve(dataset_id, plan.in_memory)
                return False
            logger.info("Opening %s backed: about %.1f GB in memory, %.1f GB free",
                        dataset_id, plan.in_memory / 1024**3, free / 1024**3)
        await self.reserve(dataset_id, plan.backed)
        return plan.in_memory is not None

    async def reserve(self, dataset_id: str, need: int, extra: int = 0,
                      what: str = "Opening this dataset", strict: bool = False,
                      read_wait: float = 0) -> None:
        """Make room for ``need`` bytes (and ``extra`` the work needs beyond them) with
        ``free_memory_for``; ``DatasetMemoryError`` (a 507) when even the low end of
        ``need``'s error band is more than what is free with every other dataset closed.
        ``extra`` is room asked for, never a reason to refuse (a run's pre-step check
        stops a step that cannot fit). ``strict``: refused unless all of ``need`` fits. A read a
        request makes in one go has no pre-step check after this one, and its estimate is close
        (Kang: 207 MiB said, 210 read; admitted on the low end at a 430 MiB limit, it killed the
        backend). Without a container limit nothing is checked."""
        from scview.core import preflight

        band = 0.0 if strict else preflight.ERROR_BAND

        def refused(free: int | None) -> bool:
            return free is not None and need * (1 - band) > free

        def run_refusal(free: int | None, last: bool = False) -> RunMemoryError | None:
            # A run on another dataset holds the room until it ends: said at once,
            # naming the run, when the need would fit without it. A read ends soon by
            # itself, so it is said only once the wait below is over.
            held = self._run_holding(dataset_id, need, free) if refused(free) else None
            if held is None or (held[0].label and not last):
                return None
            r, run_need, available = held
            return RunMemoryError(dataset_id, self.dataset_name(dataset_id), self._run_name(r),
                                  run_need, available, memory_budget.read_budget().limit_bytes, what, r.label)

        free = await self.free_memory_for(need + extra, keep=dataset_id)
        # A run that just ended may still hold its copy for a moment (the request that
        # follows a stopped ovary run got a 507): give it a few seconds to let go. Past
        # those, ``read_wait`` seconds more while only other requests' reads keep it out:
        # it then fits once they end (a page's requests queue rather than refuse each other).
        i = 0
        limit = memory_budget.read_budget().limit_bytes
        never = bool(limit) and need * (1 - band) > limit  # more than the whole limit: no wait helps
        while True:
            if not refused(free):
                return
            if never:
                break
            if (err := run_refusal(free)) is not None:
                raise err
            if i >= REFUSAL_WAIT_SECONDS and (i >= REFUSAL_WAIT_SECONDS + read_wait
                                              or not self._reads_hold(need * (1 - band), free, dataset_id)):
                break
            if i == 0 and not self._may_free_soon(dataset_id):
                break
            if i == 0:
                logger.info("%s (%s) needs about %.1f GB; %.1f GB free: waiting up to %d s for the "
                            "memory a run that ended, or other requests' reads, may still free",
                            what, dataset_id, need / 1024**3, max(0, free or 0) / 1024**3,
                            REFUSAL_WAIT_SECONDS + read_wait)
            await asyncio.sleep(1)
            i += 1
            free = await self.free_memory_for(need + extra, keep=dataset_id)
        if refused(free):
            if (err := run_refusal(free, last=True)) is not None:
                raise err
            limit = memory_budget.read_budget().limit_bytes
            # The request's own read still to come (a merge's read-in, then its markers) is
            # part of what it needs, said as such: never "wait for it to finish" (QA round 11).
            own = self._own_growth(dataset_id)
            cols = self.stored_by_columns(dataset_id)
            if own <= 0 and (put_back := await self._put_back_for(dataset_id, need * (1 - band), free)):
                raise DatasetMemoryError(dataset_id, need, max(0, free), limit, what, put_back=put_back,
                                         by_columns=cols)
            raise DatasetMemoryError(dataset_id, need + own, max(0, free) + own, limit, what, read_in=own,
                                     by_columns=cols)

    def stored_by_columns(self, dataset_id: str) -> bool:
        """Whether this dataset is open from its file (backed) with X or ``.raw`` stored by
        columns: reading any of its cells then reads the whole matrix. False when it is not
        open, or on any doubt. Reads no matrix."""
        from scview.core.sparse_sums import csc_on_disk

        try:
            adaptor = self._datasets.get(dataset_id)
            adata = getattr(adaptor, "adata", None) if adaptor is not None else None
            if adata is None or not getattr(adata, "isbacked", False):
                return False
            return csc_on_disk(adata.X) or (adata.raw is not None and csc_on_disk(adata.raw.X))
        except Exception:  # noqa: BLE001 - a note, never a reason to fail the refusal
            return False

    def get_dataset(self, dataset_id: str) -> AnnDataAdaptor | None:
        return self._handed(self._datasets.get(dataset_id))

    def cached_ids(self) -> list[str]:
        """The datasets held in memory, least recently used first."""
        return list(self._load_order)

    # -- a backed dataset's copy read into memory ------------------------------------
    #
    # Work that needs a whole matrix (marker genes, some scoring) reads a dataset opened
    # backed into memory, and the adaptor serves that copy from then on. QA round 11 (89,637
    # x 32,596 at 6 GB): one marker request left 4.9 GB in memory for good, and copy number
    # was then refused "raise the memory limit" although putting that copy back on its file
    # made the room; the only way out was opening another dataset.

    def _in_use(self, dataset_id: str) -> str:
        """What keeps the dataset from being let go of now, in words; "" when nothing does."""
        if dataset_id in self._busy or dataset_id in self._runs:
            return "a run is working on it"
        if is_locked(dataset_id):
            return "an edit is saving it"
        if dataset_id in self._reading:
            from scview.core import activity_registry

            computes = activity_registry.running(dataset_id)  # a long compute names itself
            return f"{computes[0]['label']} is running on it" if computes else "a request is reading it"
        if dataset_id in self._loading:
            return "it is being opened"
        return ""

    def _read_in_copy(self, dataset_id: str) -> bool:
        """Whether the cached adaptor of ``dataset_id`` serves a copy read into memory from a
        file that opens backed (``AnnDataAdaptor.holds_read_in``) and nothing uses it now."""
        adaptor = self._datasets.get(dataset_id)
        return bool(adaptor is not None and not self._in_use(dataset_id) and adaptor.holds_read_in())

    def put_back_on_disk(self, dataset_id: str) -> bool:
        """Let go of ``dataset_id``'s copy read into memory (``_read_in_copy``): the next
        request opens it backed again, as it opened before the read-in. Whether it was let
        go of (the memory comes back with ``memory_budget.release_memory``)."""
        if not self._read_in_copy(dataset_id):
            return False
        adaptor = self._datasets[dataset_id]
        self.evict(dataset_id)
        adaptor.drop_read_in()  # requests still holding the adaptor read the file again
        logger.info("Put dataset %s back on disk (its copy read into memory let go)", dataset_id)
        return True

    async def _put_back_for(self, dataset_id: str, need: float, free: int | None) -> int:
        """Before refusing ``need`` bytes (its error band applied) for work on ``dataset_id``:
        when the dataset's own copy read into memory is what keeps the work out, put it back
        on disk (``put_back_on_disk``) and return its size; 0 otherwise. The work's estimate
        was made on the copy, so the request is still refused, saying to ask again."""
        if free is None or not self._read_in_copy(dataset_id):
            return 0
        adaptor = self._datasets[dataset_id]
        try:
            size = await asyncio.to_thread(read_in_bytes, adaptor)
        except Exception as e:  # noqa: BLE001 - refused as before
            logger.warning("No read-in estimate for %s: %s", dataset_id, e)
            return 0
        if need > max(0, free) + size or not self.put_back_on_disk(dataset_id):
            return 0
        await asyncio.to_thread(memory_budget.release_memory)
        return size

    async def settle_read_in(self, dataset_id: str) -> bool:
        """After work that read ``dataset_id`` into memory from its backed file (marker
        genes, scoring) and has ended: keep the copy for the next request only while the
        working reserve stays free beside it, else put it back on disk. Whether it was put
        back. Without a container limit nothing is checked."""
        budget = memory_budget.read_budget()
        if not budget.limited or budget.limit_bytes is None or budget.used_bytes is None:
            return False
        if not self._read_in_copy(dataset_id):
            return False
        free = budget.limit_bytes - budget.used_bytes - self.outstanding(budget.used_bytes)
        if free >= working_reserve(budget.limit_bytes) or not self.put_back_on_disk(dataset_id):
            return False
        await asyncio.to_thread(memory_budget.release_memory)
        return True

    async def close_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Drop ``dataset_id`` from memory; it stays in the library and the next request opens
        it again. ``DatasetInUseError`` while a run, an edit or a request's read holds it.
        Returns whether it was open, and the memory in use before and after (bytes)."""
        why = self._in_use(dataset_id)
        if why:
            raise DatasetInUseError(dataset_id, why)
        before = memory_budget.read_budget().used_bytes
        adaptor = self._datasets.get(dataset_id)
        if adaptor is None:
            return {"was_open": False, "used_before": before, "used_after": before}
        self.evict(dataset_id)
        adaptor.drop_read_in()
        # Let go before the give-back: while this local refers to the adaptor, gc cannot
        # free its AnnData and the close gave back nothing (Kang: 65 of 388 MB, v0.98).
        del adaptor
        await asyncio.to_thread(memory_budget.release_memory)
        return {"was_open": True, "used_before": before,
                "used_after": memory_budget.read_budget().used_bytes}

    async def get_or_load_dataset(self, dataset_id: str) -> AnnDataAdaptor | None:
        """Get from cache or load from disk.

        While a pipeline run is changing the dataset this waits for it to finish,
        so no request reads a half-processed dataset; after BUSY_WAIT_SECONDS it
        raises DatasetBusyError (a 503), before a proxy gives up on the request.
        Work marked readable (PAGA, pseudotime) does not hold requests up.
        """
        if dataset_id in self._busy and dataset_id not in self._readable:
            try:
                await asyncio.wait_for(self.wait_until_idle(dataset_id), BUSY_WAIT_SECONDS)
            except TimeoutError:
                raise DatasetBusyError(dataset_id) from None
        # load_dataset also marks a cached dataset as recently used.
        return await self.load_dataset(dataset_id)

    # ------------------------------------------------------------------
    # Processing state
    # ------------------------------------------------------------------

    def is_busy(self, dataset_id: str) -> bool:
        """True while a pipeline run is changing this dataset."""
        return dataset_id in self._busy

    def mark_busy(self, dataset_id: str, readable: bool = False) -> None:
        """``readable``: the work changes nothing a request reads until its last moment
        (PAGA and pseudotime add a column and a uns entry at the end), so requests are
        served the dataset as it is meanwhile; it stays busy for everything else (never
        evicted, edits and runs still wait for its lock). QA round 13: /provenance,
        /embeddings and /metadata waited over 40 s while a pseudotime ran on the atlas."""
        self._busy.setdefault(dataset_id, asyncio.Event())
        if readable:
            self._readable.add(dataset_id)

    def mark_idle(self, dataset_id: str) -> None:
        if dataset_id in self._busy:
            self._run_ended_at = time.monotonic()
        event = self._busy.pop(dataset_id, None)
        self._readable.discard(dataset_id)
        if event is not None:
            event.set()

    async def wait_until_idle(self, dataset_id: str) -> None:
        while (event := self._busy.get(dataset_id)) is not None:
            await event.wait()

    # ------------------------------------------------------------------
    # Listing / info
    # ------------------------------------------------------------------

    # Statuses for datasets still being prepared (no data file yet is expected).
    _IN_PROGRESS_STATUSES = ("converting", "pending")

    def _is_openable(self, dataset_id: str, status: str) -> bool:
        """A dataset is openable if it's still being prepared, or has a data file."""
        if status in self._IN_PROGRESS_STATUSES:
            return True
        return self._resolve_h5ad(dataset_id) is not None

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return only openable datasets — those with a resolvable data file (or
        still converting). Orphaned entries (failed conversions, missing files)
        are skipped so the picker never shows a dataset that can't be opened.
        """
        results: list[dict[str, Any]] = []
        uploads_dir = self.data_dir / "uploads"
        if not uploads_dir.exists():
            return results
        for entry in sorted(uploads_dir.iterdir()):
            if entry.is_dir():
                meta_path = entry / "metadata.json"
                if meta_path.exists():
                    with open(meta_path) as fh:
                        meta = json.load(fh)
                    if not self._is_openable(entry.name, meta.get("status", "")):
                        continue
                    # The picker only needs id/name/counts/embeddings and obs
                    # column names — never the inlined category `values`, which
                    # can be tens of MB per dataset for high-cardinality columns.
                    # Full values are served per-dataset by GET /datasets/{id}.
                    for col in meta.get("obs_columns") or []:
                        if isinstance(col, dict):
                            col.pop("values", None)
                    results.append(meta)
        return results

    def prune_orphans(self) -> list[dict[str, str]]:
        """Delete dataset dirs that can't be opened (failed conversions, missing
        data). Returns the removed [{id, name}] so the caller can report them."""
        removed: list[dict[str, str]] = []
        uploads_dir = self.data_dir / "uploads"
        if not uploads_dir.exists():
            return removed
        for entry in sorted(uploads_dir.iterdir()):
            meta_path = entry / "metadata.json"
            if not (entry.is_dir() and meta_path.exists()):
                continue
            with open(meta_path) as fh:
                meta = json.load(fh)
            if not self._is_openable(entry.name, meta.get("status", "")):
                if self.remove_dataset(entry.name):
                    removed.append({"id": entry.name, "name": meta.get("name", entry.name)})
            else:
                self.prune_sidecars(entry.name)
        return removed

    def prune_sidecars(self, dataset_id: str) -> int:
        """Delete large-dataset sidecars in the dataset's derived folder that no h5ad there
        names (a run that stopped before saving its h5ad, an h5ad since processed in
        memory) and gene-store builds of a process that is gone. Never while a run or an
        edit works on the dataset: a run writes its sidecars before its h5ad."""
        if not is_safe_id(dataset_id) or self.is_busy(dataset_id) or is_locked(dataset_id):
            return 0
        d = self.data_dir / "derived" / dataset_id
        stray = large_mode.stray_sidecars(d)
        if stray:
            logger.info("Removing sidecars no dataset names in %s: %s", d, [p.name for p in stray])
        return large_mode.remove_paths(stray)

    def get_dataset_info(self, dataset_id: str) -> dict[str, Any] | None:
        if not is_safe_id(dataset_id):
            return None
        meta_path = self.data_dir / "uploads" / dataset_id / "metadata.json"
        if not meta_path.exists():
            return None
        with open(meta_path) as fh:
            return json.load(fh)

    def update_dataset_metadata(self, dataset_id: str, updates: dict[str, Any]) -> None:
        """Merge updates into the metadata sidecar JSON."""
        if not is_safe_id(dataset_id):
            return
        meta_path = self.data_dir / "uploads" / dataset_id / "metadata.json"
        if not meta_path.exists():
            return
        with open(meta_path) as fh:
            meta = json.load(fh)
        meta.update(updates)
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)

    def rename_dataset(self, dataset_id: str, name: object) -> str | None:
        """Change a dataset's display name. Returns the stored name, or None if the
        dataset doesn't exist; raises ValueError for a name that can't be used.

        The name lives only in the metadata sidecar (never in the .h5ad), so this
        doesn't touch the data or the cached adaptor."""
        if self.get_dataset_info(dataset_id) is None:
            return None
        clean = clean_dataset_name(name)
        self.update_dataset_metadata(dataset_id, {"name": clean})
        return clean

    # ------------------------------------------------------------------
    # Removal
    # ------------------------------------------------------------------

    def evict(self, dataset_id: str) -> None:
        """Drop the cached adaptor so the next access reloads from disk.

        Pipeline steps change the cached AnnData in place and only write the file
        at the end, so after a failed or abandoned run the cache can hold changes
        that were never saved; re-running steps on it would apply them twice.
        """
        self._generation[dataset_id] = self._generation.get(dataset_id, 0) + 1
        in_flight = self._loading.pop(dataset_id, None)  # the next access reads the file again
        adaptor = self._datasets.pop(dataset_id, None)
        # The saved markers / enrichment it remembers would outlive the dataset (an atlas's
        # marker tables, per label column); the next open notes them again from the file.
        uns_history.forget(dataset_id)
        if adaptor:
            request_pins.let_go(adaptor)  # the request that drops it reads it no more
            adaptor.close()
        if dataset_id in self._load_order:
            self._load_order.remove(dataset_id)
        logger.info("Dropped dataset %s (%s)", dataset_id,
                    "a read was in progress" if in_flight is not None and not in_flight.done() else "cached copy")

    def remove_dataset(self, dataset_id: str) -> bool:
        if not is_safe_id(dataset_id):
            return False
        self._generation[dataset_id] = self._generation.get(dataset_id, 0) + 1
        self._loading.pop(dataset_id, None)
        adaptor = self._datasets.pop(dataset_id, None)
        if adaptor:
            adaptor.close()
        if dataset_id in self._load_order:
            self._load_order.remove(dataset_id)

        # A large dataset's sidecars sit beside its h5ad and go with the folder below;
        # named here too, so sidecars beside an h5ad elsewhere cannot be left behind.
        for h5ad in self.h5ad_candidates(dataset_id):
            if large_mode.file_is_large(h5ad):
                large_layout.remove_sidecars(h5ad)
        found = False
        for subdir in ("uploads", "ingested", "converted", "cache", "derived", modality_store.SUBDIR, cell_outlines.SUBDIR,
                       transcripts.SUBDIR):
            d = self.data_dir / subdir / dataset_id
            if d.exists():
                shutil.rmtree(d)
                found = True
        results_store.delete_dataset(dataset_id)
        uns_history.forget(dataset_id)
        return found

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    # Subdirectory precedence for resolving a dataset's active .h5ad.
    # `derived` holds pipeline output and is preferred so processing results
    # are seen; `ingested` holds the canonical h5ad produced by the ingestion
    # engine (10x/CSV/loom → h5ad); `converted` holds RDS→h5ad output; `uploads`
    # holds the user's original file(s). Originals, ingests and conversions are
    # NEVER written to after the initial ingest — all processing writes to
    # `derived` (see derived_h5ad_path).
    _H5AD_SUBDIRS = ("derived", "ingested", "converted", "uploads")

    def _resolve_h5ad(self, dataset_id: str) -> str | None:
        """Find the active .h5ad (derived > ingested > converted > uploaded)."""
        if not is_safe_id(dataset_id):
            return None
        for subdir in self._H5AD_SUBDIRS:
            d = self.data_dir / subdir / dataset_id
            if d.exists():
                for f in sorted(d.iterdir()):
                    if f.suffix == ".h5ad":
                        return str(f)
        return None

    def h5ad_candidates(self, dataset_id: str) -> list[str]:
        """Every .h5ad stored for a dataset, in the same precedence as
        :meth:`_resolve_h5ad` (active file first, then its sources)."""
        if not is_safe_id(dataset_id):
            return []
        found: list[str] = []
        for subdir in self._H5AD_SUBDIRS:
            d = self.data_dir / subdir / dataset_id
            if d.exists():
                found.extend(str(f) for f in sorted(d.iterdir()) if f.suffix == ".h5ad")
        return found

    def derived_h5ad_path(self, dataset_id: str, source_path: str) -> Path:
        """Return the output path for pipeline/processing results.

        Processing output always lands under ``derived/{id}/`` so the user's
        original upload (``uploads/``) and any RDS→h5ad conversion
        (``converted/``) remain untouched — an interrupted or buggy pipeline
        run can never clobber an irreplaceable source file. Re-running the
        pipeline overwrites only the (regenerable) derived file.
        """
        if not is_safe_id(dataset_id):
            raise ValueError(f"Invalid dataset id: {dataset_id!r}")
        stem = Path(source_path).stem
        d = self.data_dir / "derived" / dataset_id
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{stem}.h5ad"

    def persist_uns(self, dataset_id: str, adaptor: AnnDataAdaptor, keys: list[str]) -> bool:
        """Save ``uns`` entries the cached dataset gained since it was loaded.

        When the loaded file is already the derived one, only those entries are
        rewritten in place, far cheaper than writing the whole file again;
        otherwise the dataset is written to ``derived/`` like any processing
        result, so originals stay untouched. A backed dataset's file is open
        read-only, so its entries stay in memory. Returns whether it saved.
        """
        adata = adaptor.adata
        if adaptor.is_large:  # into its h5ad, X untouched
            large_derived(adaptor, self.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
            adaptor.write_in_place(obs=False, uns_keys=keys)
            return True
        if getattr(adata, "isbacked", False):
            logger.info("Dataset %s is backed; not saving %s", dataset_id, keys)
            return False
        target = self.derived_h5ad_path(dataset_id, adaptor.h5ad_path)
        uns_history.before_save(dataset_id, adata)
        # Edited on a copy and swapped in: a kill mid-write (an OOM) must not leave the only
        # copy of the dataset as a broken HDF5 file. Copying is a plain file copy, far cheaper
        # than writing the whole AnnData again.
        partial = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.part")  # one per writer
        try:
            if Path(adaptor.h5ad_path) == target and target.exists():
                import h5py
                from anndata.io import write_elem

                from scview.core import h5_copy, h5_names, uns_left_out

                # Large uns entries scView never read stay out of the new file, with its record.
                unread = uns_left_out.dropped(target, adata)
                if unread and uns_left_out.RECORD_KEY in adata.uns and uns_left_out.RECORD_KEY not in keys:
                    keys = [*keys, uns_left_out.RECORD_KEY]
                # not a file copy and ``del``: that leaves each replaced entry in the file
                h5_copy.compact_copy(target, partial, [*(("uns", k) for k in keys), *unread])
                with h5py.File(partial, "a") as f:
                    if "uns" not in f:
                        write_elem(f, "uns", {})
                    for key in keys:
                        h5_names.write_elem(f["uns"], key, adata.uns[key])  # a key may hold "/"
                os.replace(partial, target)
            else:
                adata.write_h5ad(partial, compression="gzip")
                os.replace(partial, target)
                adaptor.h5ad_path = str(target)
        finally:
            partial.unlink(missing_ok=True)
        return True

    def saved_in_place(self, dataset_id: str, adaptor: AnnDataAdaptor, path: str) -> None:
        """Record that the cached ``adaptor`` was edited and saved to ``path``, so
        it stays cached (no reload) and the library sees its new columns."""
        adaptor.h5ad_path = str(path)
        self._update_metadata_from_adaptor(dataset_id, adaptor)

    async def refresh_metadata(self, dataset_id: str, adaptor: AnnDataAdaptor) -> None:
        """``saved_in_place`` for a cached adaptor whose file a save wrote in place
        (``working_copy.reopen_backed``): the sidecar fields are read in a worker thread, as a
        load reads them (the 647k-cell atlas's obs columns took the event loop ~0.3 s)."""
        updates = await asyncio.to_thread(self._metadata_updates, dataset_id, adaptor)
        if updates:
            self.update_dataset_metadata(dataset_id, updates)

    def _update_metadata_from_adaptor(
        self, dataset_id: str, adaptor: AnnDataAdaptor
    ) -> None:
        """Update the metadata JSON with info extracted from the loaded AnnData."""
        updates = self._metadata_updates(dataset_id, adaptor)
        if updates:
            self.update_dataset_metadata(dataset_id, updates)

    @staticmethod
    def _metadata_updates(dataset_id: str, adaptor: AnnDataAdaptor) -> dict[str, Any] | None:
        """The sidecar fields read from the AnnData (reading the file on first use),
        or None when it can't be read."""
        try:
            embeddings = adaptor.available_embeddings()
            return {
                "n_cells": adaptor.n_cells(),
                "n_genes": adaptor.n_genes(),
                "available_embeddings": [e["name"] for e in embeddings],
                "embedding_dimensions": {e["name"]: e["dimensions"] for e in embeddings},
                "obs_columns": adaptor.obs_columns_info(),
                "active_clustering": adaptor.active_clustering_column(),
                "user_annotation_columns": adaptor.user_annotation_columns(),
                # Kept so the dataset can be described while a run works on it.
                "expression_layers": adaptor.available_expression_layers(),
                "default_expression_layer": adaptor.default_expression_layer(),
                "protein": adaptor.protein_info(),
                # Large uns entries of the file scView does not read (core/uns_left_out.py).
                "uns_left_out": adaptor.uns_left_out(),
                # A large dataset: matrices on disk, and how its gene store and counts are.
                "large": adaptor.large_info(),
                "status": "ready",
            }
        except Exception as e:
            logger.error("Failed to update metadata for %s: %s", dataset_id, e)
            return None
