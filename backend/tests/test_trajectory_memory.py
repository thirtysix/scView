"""PAGA and pseudotime reserve their memory and say themselves while they run (v0.99).

QA round 13 (Stephenson 2021, 647,366 cells opened from disk at 16 GB): a pseudotime rose
8.2 -> 9.9 GB for over 100 s with nothing reserved, ``/activity`` named nothing, and the MCP
tool kept its one call open until the client gave up and lost the answer.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from scview.core import activity_registry, memory_budget, processing
from scview.core import trajectory as tr
from scview.mcp import jobs
from tests.test_mcp import _call, _finish, msigdb_dir, test_settings  # noqa: F401 - fixtures
from tests.test_trajectory_dpt import N_ISLAND, N_PATH, _path_adata, _register

API = "/api/v1"
GB = 1024**3
MIB = 1024**2


def _graphed():
    import scanpy as sc

    a, _ = _path_adata()
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca")
    return a


# -- the estimates ------------------------------------------------------------------------


def test_the_need_follows_the_cells_and_the_graphs_stored_links(tmp_path):
    a = _graphed()
    g = tr.graph_size(a)
    conn, dist = a.obsp["connectivities"], a.obsp["distances"]
    assert g == tr.GraphSize(a.n_obs, conn.nnz, dist.nnz, g.stored_bytes) and not g.built
    assert g.stored_bytes == sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in (conn, dist))
    # ... and the same from the file alone (a large dataset: nothing of it is in hand)
    a.write_h5ad(tmp_path / "g.h5ad")
    assert tr.graph_size_of_file(tmp_path / "g.h5ad") == g
    big = tr.GraphSize(10 * g.n_cells, 10 * g.conn_links, 10 * g.dist_links, 10 * g.stored_bytes)
    for need, fixed in ((tr.dpt_need, tr.DPT_FIXED_BYTES), (tr.paga_need, tr.PAGA_FIXED_BYTES)):
        assert need(g) > fixed + g.stored_bytes
        # ten times the cells and links: ten times what is not fixed
        once = need(g) - need(tr.GraphSize(0, 0, 0, 0))
        assert need(big) - need(tr.GraphSize(0, 0, 0, 0)) == pytest.approx(10 * once, rel=1e-6)
    # QA round 13's atlas (647,366 cells, a 15-neighbour graph): gigabytes, not megabytes
    atlas = tr.GraphSize(647_366, 647_366 * 22, 647_366 * 14, 647_366 * 36 * 8)
    assert 1.0 * GB < tr.dpt_need(atlas) < 2 * GB and 2 * GB < tr.paga_need(atlas) < 4 * GB


# (cells, connectivity links, distance links, bytes as stored), then the largest rise of the work
# measured on Roihu in MiB (anon of the job's cgroup; in memory and opened from disk, first request
# of a process and later ones; research/v099/dpt/notes.md): PAGA, pseudotime.
MEASURED = {
    "Kang 2018 PBMC": ((13_836, 333_294, 221_376, 4_548_056), 33, 16),
    "PSC liver": ((89_637, 1_987_100, 1_434_192, 28_087_440), 333, 119),
    "a made-up path of 650,000 cells": ((650_000, 15_063_252, 10_400_000, 208_906_024), 2_458, 996),
}


# Built graphs (no obsp; research/v100/graph/runs.jsonl, Roihu, 4 CPUs): cells, then the largest
# rise in MiB of PAGA and pseudotime, first request of a process (nothing compiled) and a later one.
MEASURED_BUILT = {
    50_000: ((559, 186), (518, 116)),
    150_000: ((906, 627), (701, 336)),
    400_000: ((1_680, 1_328), (1_424, 1_002)),
    650_000: ((2_242, 2_078), (2_194, 1_664)),
}


@pytest.mark.parametrize("n", MEASURED_BUILT)
def test_the_estimates_cover_a_graph_built_first(n, monkeypatch):
    """v0.99 charged 12,000 B per cell for the building: QA round 13's atlas reserved 9.2 GB and
    rose 2.0; at 650k cells the estimate said 9.9 GB for a measured 2.2 (first request)."""
    import sys

    from scview.core import numba_warm

    monkeypatch.setitem(sys.modules, "scanpy", sys.modules.get("scanpy") or object())
    g = tr._built_size(n)
    (paga_cold, paga_warm), (dpt_cold, dpt_warm) = MEASURED_BUILT[n]
    for compiled, (paga_mib, dpt_mib) in ((False, (paga_cold, dpt_cold)), (True, (paga_warm, dpt_warm))):
        monkeypatch.setattr(numba_warm, "library_bytes",
                            lambda metric=None, c=compiled: 0 if c else 650 * MIB)  # 450 + 200 when cold
        for need, rise in ((tr.paga_need(g), paga_mib), (tr.dpt_need(g), dpt_mib)):
            assert 1.2 * rise * MIB <= need <= max(2.0 * rise * MIB, 120 * MIB), (n, compiled, need / MIB, rise)


@pytest.mark.parametrize("name", MEASURED)
def test_the_estimates_cover_what_was_measured(name, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "scanpy", sys.modules.get("scanpy") or object())  # imported, as in a server
    size, paga_mib, dpt_mib = MEASURED[name]
    g = tr.GraphSize(*size)
    for need, rise in ((tr.paga_need(g), paga_mib), (tr.dpt_need(g), dpt_mib)):
        assert need >= 1.2 * rise * MIB  # never under, with room
        assert need <= max(2.0 * rise * MIB, 120 * MIB)  # ... and no more than twice it past the fixed part


def test_a_graph_to_build_counts_its_building(tmp_path, monkeypatch):
    from scview.core import numba_warm

    monkeypatch.setattr(numba_warm, "library_bytes", lambda metric=None: 450 * MIB)
    a, _ = _path_adata()  # a PCA, no graph: built first
    g = tr.graph_size(a)
    n = a.n_obs
    assert g.built and g.conn_links == n * 2 * tr.N_NEIGHBORS and g.dist_links == n * (tr.N_NEIGHBORS + 1)
    stored = tr.GraphSize(n, g.conn_links, g.dist_links, g.stored_bytes)
    assert tr.dpt_need(g) - tr.dpt_need(stored) == 450 * MIB + n * tr.DPT_BUILT_BYTES_PER_CELL
    assert tr.paga_need(g) - tr.paga_need(stored) == 450 * MIB  # PAGA's own terms exceed the search's peak
    a.write_h5ad(tmp_path / "p.h5ad")
    assert tr.graph_size_of_file(tmp_path / "p.h5ad") == g
    del a.obsm["X_pca"]
    a.write_h5ad(tmp_path / "none.h5ad")
    for read in (lambda: tr.graph_size(a), lambda: tr.graph_size_of_file(tmp_path / "none.h5ad")):
        with pytest.raises(tr.TrajectoryError, match="neither"):
            read()


def test_the_root_checks_count_rows_are_in_the_estimate(tmp_path):
    import anndata as ad
    import numpy as np

    from tests.test_trajectory_dpt import _specialising_path

    a = _specialising_path()  # sparse counts in X
    assert tr.potency_read_bytes(a) == 0  # no PAGA graph saved: the checks read no rows
    tr.compute_paga(a, "stage")
    per_cell = a.X.nnz / a.n_obs * (a.X.data.itemsize + a.X.indices.itemsize)
    rows = tr.potency_read_bytes(a)
    assert rows == int(tr.POTENCY_ROW_COPIES * a.n_obs * per_cell)  # fewer cells than the sample
    # the read comes after the diffusion gave its matrices back: the larger of the two counts
    g = tr.graph_size(a)
    assert tr.dpt_need(g, 1) == tr.dpt_need(g) <= tr.dpt_need(g, rows)
    assert tr.dpt_need(g, 10 * GB) - tr.dpt_need(g) > 9 * GB
    dense = a.copy()
    dense.X = np.asarray(a.X.todense())
    assert tr.potency_read_bytes(dense) == a.n_obs * a.n_vars * tr.POTENCY_DENSE_BYTES
    # opened from its file: the same from the file's own sizes, nothing read
    a.write_h5ad(tmp_path / "rows.h5ad")
    on_disk = ad.read_h5ad(tmp_path / "rows.h5ad", backed="r")
    assert tr.potency_read_bytes(on_disk) == tr.potency_read_bytes(a)
    assert set(tr.specialisation(on_disk, "stage", ["early", "late"])) == {"early", "late"}
    on_disk.file.close()


def test_counts_stored_by_columns_on_disk_are_not_read_for_the_root_checks(tmp_path):
    # Any rows cut from a CSC on disk read all of it: a root check must not read a whole matrix
    # the request reserved nothing for. The check is left out, and its record says why.
    import anndata as ad

    from tests.test_trajectory_dpt import _specialising_path

    a = _specialising_path()
    tr.compute_paga(a, "stage")
    a.X = a.X.tocsc()
    a.write_h5ad(tmp_path / "cols.h5ad")
    on_disk = ad.read_h5ad(tmp_path / "cols.h5ad", backed="r")
    read = []
    real = type(on_disk.X).__getitem__
    type(on_disk.X).__getitem__ = lambda self, idx: read.append(idx) or real(self, idx)
    try:
        assert tr.potency_read_bytes(on_disk) == 0
        assert tr.specialisation(on_disk, "stage", ["early", "late"]) is None
        assert tr.why_no_specialisation(on_disk) == tr.COUNTS_BY_COLUMNS
        assert "stored by columns" in tr.COUNTS_BY_COLUMNS and "by rows" in tr.COUNTS_BY_COLUMNS
        # only the sample that tells counts from other values (its first rows), never the cells' rows
        assert all(isinstance(i, slice) or (isinstance(i, tuple) and isinstance(i[0], slice)) for i in read)
    finally:
        type(on_disk.X).__getitem__ = real
        on_disk.file.close()
    assert tr.why_no_specialisation(ad.AnnData(obs=a.obs.copy())) == tr.NO_COUNTS
    # ... nor a .raw on disk that holds more genes than X: cutting it to X's genes reads it whole
    b = _specialising_path()
    b.raw = b
    b = b[:, : b.n_vars - 3].copy()
    import numpy as np

    b.X = np.log1p(np.asarray(b.X.todense()))  # the counts are in .raw alone
    assert set(tr.specialisation(b, "stage", ["early", "late"])) == {"early", "late"}  # in memory: read
    b.write_h5ad(tmp_path / "raw.h5ad")
    on_disk = ad.read_h5ad(tmp_path / "raw.h5ad", backed="r")
    try:
        assert tr.specialisation(on_disk, "stage", ["early", "late"]) is None
        assert tr.why_no_specialisation(on_disk) == tr.COUNTS_OTHER_GENES
    finally:
        on_disk.file.close()


# -- the routes ---------------------------------------------------------------------------


def _budget(monkeypatch, limit_gb: float = 8, used_gb: float = 1) -> None:
    monkeypatch.setattr(memory_budget, "read_budget", lambda *a, **k: memory_budget.MemoryBudget(
        int(limit_gb * GB), int(used_gb * GB), True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)


ROUTES = {
    "pseudotime": ("dpt", {"root_column": "stage", "root_value": "early"}, "dpt_need", "compute_dpt", "Pseudotime"),
    "paga": ("paga", {"groupby": "stage"}, "paga_need", "compute_paga", "PAGA"),
}


@pytest.mark.parametrize("kind", ["pseudotime", "paga"])
async def test_work_that_does_not_fit_is_refused_before_anything_is_done(client, dataset_manager, monkeypatch, kind):
    path, body, need_of, _, label = ROUTES[kind]
    did, original = _register(dataset_manager, _graphed())
    assert (await client.get(f"{API}/datasets/{did}")).status_code == 200  # open, as a page has it
    _budget(monkeypatch)
    monkeypatch.setattr(f"scview.api.v1.trajectory.{need_of}", lambda g, rows=0: 10 * GB)
    dropped = []
    monkeypatch.setattr(dataset_manager, "evict", lambda d: dropped.append(d))
    r = await client.post(f"{API}/datasets/{did}/trajectory/{path}", json=body)
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert detail.startswith(f"{label} on traj needs about 10.0 GB at its peak; scView has ")
    assert "Raise SCVIEW_MEMORY_GB" in detail
    # nothing was run, held, listed or dropped for it, and the file is as it was
    from scview.core import obs_writes

    assert dropped == [] and not dataset_manager.is_busy(did) and not obs_writes.is_locked(did)
    assert activity_registry.running(did) == [] and dataset_manager._reads == {}
    assert not (Path(dataset_manager.data_dir) / "derived" / did).exists()


@pytest.mark.parametrize("kind", ["pseudotime", "paga"])
async def test_the_work_holds_its_estimate_and_says_itself_until_it_ends(client, dataset_manager, monkeypatch, kind):
    path, body, need_of, compute, label = ROUTES[kind]
    did, _ = _register(dataset_manager, _graphed())
    _budget(monkeypatch)
    asked, seen = [], []
    real_reserve = dataset_manager.reserve

    async def reserve(dataset_id, need, *args, **kw):
        if str(kw.get("what", "")).startswith(label):  # not the dataset's own opening
            asked.append((need, kw.get("strict"), kw.get("what")))
        return await real_reserve(dataset_id, need, *args, **kw)

    monkeypatch.setattr(dataset_manager, "reserve", reserve)
    real_need = getattr(tr, need_of)
    monkeypatch.setattr(f"scview.api.v1.trajectory.{need_of}", lambda g, *rows: seen.append(g) or real_need(g, *rows))
    reached, gate = threading.Event(), threading.Event()
    real = getattr(tr, compute)

    def held(*args, **kw):
        reached.set()
        gate.wait(30)
        return real(*args, **kw)

    monkeypatch.setattr(f"scview.api.v1.trajectory.{compute}", held)
    url = f"{API}/datasets/{did}/activity"
    assert (await client.get(url)).json()["compute"] == []
    task = asyncio.ensure_future(client.post(f"{API}/datasets/{did}/trajectory/{path}", json=body))
    try:
        assert await asyncio.to_thread(reached.wait, 30)
        # the estimate of this dataset's own graph, all of it, asked for before the work
        (g,) = seen
        assert g.n_cells == N_PATH + N_ISLAND and g.conn_links > 0 and not g.built
        need = real_need(g)
        assert asked == [(need, True, f"{label} on traj")]
        # held: a load of another dataset counts it as used
        assert [(r.need, r.label) for r in dataset_manager._reads.values()] == [(need, f"{label} on traj")]
        assert dataset_manager.outstanding(1 * GB) == need
        now = (await asyncio.wait_for(client.get(url), 5)).json()
        assert [(c["kind"], c["label"]) for c in now["compute"]] == [(kind, label)]
    finally:
        gate.set()
    r = await task
    assert r.status_code == 200, r.text
    assert (await client.get(url)).json() == {"dataset_id": did, "run": None, "edit": False, "compute": []}
    assert dataset_manager._reads == {} and dataset_manager.outstanding(1 * GB) == 0


async def test_a_client_that_goes_away_leaves_the_work_held_and_listed_until_its_thread_ends(
        client, dataset_manager, monkeypatch):
    did, _ = _register(dataset_manager, _graphed())
    _budget(monkeypatch)
    reached, gate = threading.Event(), threading.Event()
    real = tr.compute_dpt

    def held(*args, **kw):
        reached.set()
        gate.wait(30)
        return real(*args, **kw)

    monkeypatch.setattr("scview.api.v1.trajectory.compute_dpt", held)
    task = asyncio.ensure_future(client.post(f"{API}/datasets/{did}/trajectory/dpt",
                                             json={"root_column": "stage", "root_value": "early"}))
    assert await asyncio.to_thread(reached.wait, 30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        assert [c["kind"] for c in activity_registry.running(did)] == ["pseudotime"]
        assert len(dataset_manager._reads) == 1 and dataset_manager.is_busy(did)
    finally:
        gate.set()
    for _ in range(300):
        if not dataset_manager.is_busy(did):
            break
        await asyncio.sleep(0.05)
    assert activity_registry.running(did) == [] and dataset_manager._reads == {}
    # ... and the work was saved all the same
    listed = (await client.get(f"{API}/datasets/{did}/trajectory")).json()
    assert tr.DPT_COLUMN in listed["pseudotime_columns"]


async def test_a_request_waiting_for_a_run_holds_nothing_the_run_would_wait_for(client, dataset_manager, monkeypatch):
    """A run takes the dataset just after a pseudotime request has opened it (the request is
    between its checks and the dataset's lock). The request used to reserve before it had the
    dataset: waiting for the run, it held its bytes and was listed as running, and the run's
    pre-step check counted that reservation as memory still to be taken. A step that fits
    alone then waited (``QUEUE_WAIT_SECONDS``, 30 minutes) for a request that was itself
    waiting for the run, and stopped."""
    import anndata as ad
    import numpy as np

    from scview.core import obs_writes, preflight, run_watchdog
    from scview.core.run_watchdog import RunControl, RunWatchdog

    did, _ = _register(dataset_manager, _graphed())
    assert (await client.get(f"{API}/datasets/{did}")).status_code == 200
    _budget(monkeypatch)  # 8 GB limit, 1 GB used
    monkeypatch.setattr("scview.api.v1.trajectory.dpt_need", lambda g, rows=0: 4 * GB)
    # The run's next step needs 5 GB (4 at the low end): fits in the 7 free, not beside 4 more.
    monkeypatch.setattr(preflight, "step_peak_for", lambda *a, **k: 5 * GB)
    monkeypatch.setattr(run_watchdog, "QUEUE_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_watchdog, "QUEUE_WAIT_SECONDS", 0.5)
    asked = []
    real_reserve = dataset_manager.reserve

    async def reserve(dataset_id, need, *args, **kw):
        if str(kw.get("what", "")).startswith("Pseudotime"):
            asked.append(obs_writes.is_locked(did))
        return await real_reserve(dataset_id, need, *args, **kw)

    monkeypatch.setattr(dataset_manager, "reserve", reserve)
    lock = obs_writes.dataset_lock(did)
    events: list[dict] = []
    control = RunControl(RunWatchdog(read=lambda: run_watchdog.Memory(None, None, False)))
    control.watchdog.emit = events.append
    real_open = dataset_manager.get_or_load_dataset
    opened = []

    async def open_then_the_run_starts(dataset_id):
        adaptor = await real_open(dataset_id)
        if not opened:  # the request has the dataset open; now the run claims it, as processing does
            opened.append(dataset_id)
            await lock.acquire()
            dataset_manager.mark_busy(did)
            dataset_manager.reserve_run(did, 1 * GB)
            processing._queue(dataset_manager, did, control)
        return adaptor

    monkeypatch.setattr(dataset_manager, "get_or_load_dataset", open_then_the_run_starts)
    task = asyncio.ensure_future(client.post(f"{API}/datasets/{did}/trajectory/dpt",
                                             json={"root_column": "stage", "root_value": "early"}))
    try:
        for _ in range(1000):  # until the request waits for the dataset
            if lock._waiters:
                break
            await asyncio.sleep(0.01)
        assert lock._waiters, ("the request never asked for the dataset", task.done())
        # Waiting, it holds no memory and is not said to be running ...
        assert asked == [] and dataset_manager._reads == {}
        assert activity_registry.running(did) == []
        assert control.others_growth(1 * GB) == 0
        # ... so the run's step goes on at once: nothing to wait for.
        step = ad.AnnData(np.ones((3, 2), dtype=np.float32))
        stop = await asyncio.wait_for(asyncio.to_thread(control.halt_before, "pca", step, None), 20)
        assert stop is None and events == []
    finally:
        dataset_manager.release_run(did)
        dataset_manager.mark_idle(did)
        lock.release()
    r = await task
    assert r.status_code == 200, r.text
    assert asked == [True]  # reserved once the dataset was the request's own
    assert dataset_manager._reads == {} and activity_registry.running(did) == []


async def test_work_that_never_starts_ends_at_once(dataset_manager):
    from fastapi import HTTPException

    ended = []
    with pytest.raises(HTTPException) as e:
        await processing.run_exclusive(dataset_manager, "no-such-dataset", lambda a: a, light=True,
                                       on_end=lambda: ended.append(1))
    assert e.value.status_code == 404 and ended == [1]


async def test_a_failed_computation_gives_its_reservation_back(client, dataset_manager, monkeypatch):
    did, _ = _register(dataset_manager, _graphed())
    _budget(monkeypatch)

    def boom(*args, **kw):
        raise RuntimeError("no eigenvectors today")

    monkeypatch.setattr("scview.api.v1.trajectory.compute_dpt", boom)
    r = await client.post(f"{API}/datasets/{did}/trajectory/dpt", json={"root_column": "stage", "root_value": "early"})
    assert r.status_code == 500 and "no eigenvectors today" in r.json()["detail"]
    assert activity_registry.running(did) == [] and dataset_manager._reads == {}
    assert not dataset_manager.is_busy(did)


# -- the MCP tools: a job when the work takes long ----------------------------------------


async def test_a_long_pseudotime_or_paga_call_answers_with_a_job(client, dataset_manager, monkeypatch):
    from scview.mcp import trajectory as mt
    from tests.test_hvg_sensitivity import _register as register

    did = register(dataset_manager, _graphed(), "mjob")
    root = {"dataset_id": did, "root_column": "stage", "root_value": "early"}
    quick = await _call("pseudotime", root)  # within the wait: the reply itself, as before
    assert quick["root_named_column"] == "scview_dpt_early" and "job_id" not in quick
    monkeypatch.setattr(mt, "WAIT_SECONDS", 0.0)
    reached, gate = threading.Event(), threading.Event()
    real = tr.compute_dpt

    def held(*args, **kw):
        reached.set()
        gate.wait(30)
        return real(*args, **kw)

    monkeypatch.setattr("scview.api.v1.trajectory.compute_dpt", held)
    r = await _call("pseudotime", root)
    try:
        assert r["status"] == "running" and r["kind"] == "pseudotime" and r["dataset_id"] == did
        assert "job_status" in r["next"] and "saves its result" in r["note"]
        assert await asyncio.to_thread(reached.wait, 30)
        # a second call does not queue behind it, and it cannot be stopped half-way
        assert "still running on this dataset" in await _call("pseudotime", root, error=True)
        assert "cannot be stopped" in await _call("cancel_job", {"job_id": r["job_id"]}, error=True)
        assert jobs.get(r["job_id"]).status == "running"
    finally:
        gate.set()
    done = await _finish(r["job_id"])
    assert done["status"] == "complete", done
    assert {k: v for k, v in done["result"].items() if k != "warnings"} == {
        k: v for k, v in quick.items() if k != "warnings"}
    p = await _call("paga", {"dataset_id": did, "groupby": "stage"})
    done = await _finish(p["job_id"])
    assert done["status"] == "complete" and done["result"]["groupby"] == "stage" and done["result"]["tree"]
    # an error is the job's error past the wait, the tool's error within it
    bad = await _call("pseudotime", {**root, "root_value": "nope"})
    assert (await _finish(bad["job_id"]))["status"] == "error"
    monkeypatch.setattr(mt, "WAIT_SECONDS", 20.0)
    assert "No cells have stage = 'nope'" in await _call("pseudotime", {**root, "root_value": "nope"}, error=True)
