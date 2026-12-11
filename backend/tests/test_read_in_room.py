"""A backed dataset's copy read into memory counts as room, and a dataset can be closed.

QA round 11 (89,637 x 32,596 at 6 GB): one marker request read the backed dataset in and it
stayed in memory (4.9 of 6 GB); copy number was then refused "raise the memory limit" although
putting that copy back on its file made the room, and nothing could close the dataset. A merge
by rename was refused "wait for it to finish" with nothing running: the merge's own read-in.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from mcp import Client

from scview.core import memory_budget, preflight, working_copy
from scview.core.dataset_manager import DatasetMemoryError, RunMemoryError
from scview.core.obs_writes import dataset_edit
from scview.mcp.server import SERVER
from tests.test_working_copy import API, GB, _copy_is_the_matrices, _register, backed  # noqa: F401 - the fixtures


def _budget(monkeypatch, limit: float, used: float) -> None:
    monkeypatch.setattr(memory_budget, "read_budget", lambda *a, **k: memory_budget.MemoryBudget(
        int(limit * GB), int(used * GB), True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)


async def _read_in(dm, did: str):
    """The dataset read into memory, as marker genes leave it."""
    adaptor = await dm.get_or_load_dataset(did)
    await asyncio.to_thread(working_copy.in_memory, adaptor)
    assert not adaptor.adata.isbacked and adaptor.holds_read_in()
    return adaptor


# -- marker genes keep the copy only while the working reserve stays free ------------------


async def test_markers_put_the_copy_back_when_it_leaves_less_than_the_reserve(
        client, dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    _budget(monkeypatch, 6, 4.9)  # 1.1 GB free after the read-in: under the 1.5 GB reserve
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 1)  # the read-in itself fits
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 200, r.text
    assert set(r.json()["groups"]) == {"a", "b", "c"}
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked and adaptor.has_markers(column="grp")  # saved, then put back


async def test_markers_keep_the_copy_when_the_reserve_stays_free(client, dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    _budget(monkeypatch, 16, 5)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 1)
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 200, r.text
    assert not (await dataset_manager.get_or_load_dataset(did)).adata.isbacked


async def test_scoring_that_read_the_dataset_in_puts_it_back_when_short(
        client, dataset_manager, backed, monkeypatch):
    from scview.api.v1 import genesets

    did = _register(Path(dataset_manager.data_dir))
    _budget(monkeypatch, 6, 4.9)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 1)
    monkeypatch.setattr(genesets, "_ranks_on_disk", lambda adaptor: False)  # AUCell reads it in
    r = await client.post(f"{API}/datasets/{did}/genesets/score",
                          json={"gene_set": ["G5", "G6", "G7"], "method": "aucell", "max_rank": 20})
    assert r.status_code == 200, r.text
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked


# -- a refusal puts the dataset's own copy back first ------------------------------------------


async def test_a_refusal_puts_the_copy_back_and_says_to_ask_again(dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    await _read_in(dataset_manager, did)
    _budget(monkeypatch, 6, 4.7)  # 1.3 GB free beside the 4.1 GB copy
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: int(4.1 * GB))
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)
    with pytest.raises(DatasetMemoryError) as e:
        await dataset_manager.reserve(did, int(1.5 * GB), what="Copy number inference", strict=True)
    text = str(e.value)
    assert "needs about 1.5 GB" in text and "(4.1 GB) is now put back on its file" in text
    assert "ask again" in text and "SCVIEW_MEMORY_GB" not in text
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked
    _budget(monkeypatch, 6, 0.6)  # the copy is gone: asked again, it fits
    await dataset_manager.reserve(did, int(1.5 * GB), what="Copy number inference", strict=True)


async def test_no_put_back_when_even_that_would_not_make_the_room(dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    await _read_in(dataset_manager, did)
    _budget(monkeypatch, 6, 4.7)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: int(0.5 * GB))
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)
    with pytest.raises(DatasetMemoryError, match="SCVIEW_MEMORY_GB"):
        await dataset_manager.reserve(did, 4 * GB, what="Copy number inference", strict=True)
    assert not (await dataset_manager.get_or_load_dataset(did)).adata.isbacked  # left as it was


async def test_a_copy_a_request_is_reading_is_never_put_back(dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    await _read_in(dataset_manager, did)
    _budget(monkeypatch, 6, 4.7)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: int(4.1 * GB))
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)
    with pytest.raises(DatasetMemoryError, match="SCVIEW_MEMORY_GB"):  # its estimate counted the copy
        async with working_copy.reading(dataset_manager, did, int(1.5 * GB), "Scoring"):
            pass
    assert not (await dataset_manager.get_or_load_dataset(did)).adata.isbacked


# -- a request's own read-in is part of its need, never something to wait for ----------------


async def test_a_merge_s_own_read_in_is_said_as_its_need(dataset_manager, backed, monkeypatch):
    # The merge holds its read-in (make_room), then asks for its markers: refused "needs 4.1 GB
    # more ... wait for it to finish" with nothing running, after 10 s of waiting (QA round 11).
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    _budget(monkeypatch, 6, 1.6)  # 4.4 GB free
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: int(4.1 * GB))
    t = time.monotonic()
    async with dataset_edit(did):
        assert await working_copy.make_room(dataset_manager, did, adaptor) is True
        with pytest.raises(DatasetMemoryError) as e:
            async with working_copy.reading(dataset_manager, did, int(0.4 * GB),
                                            "Marker genes for 'grp' after the merge"):
                pass
    assert time.monotonic() - t < 5  # nothing to wait for
    text = str(e.value)
    assert not isinstance(e.value, RunMemoryError) and "wait for it" not in text
    assert "after the merge needs about 4.5 GB at its peak; scView has 4.4 GB free" in text
    assert "Most of that is reading the dataset into memory (4.1 GB)" in text


async def test_another_request_s_read_in_is_still_one_to_wait_for(dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    other = _register(Path(dataset_manager.data_dir), "other")
    _budget(monkeypatch, 6, 1.6)
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)
    async def elsewhere():  # another request's task holds it
        return dataset_manager.hold_read(other, int(4.1 * GB), "Reading other into memory")

    release = await asyncio.create_task(elsewhere())
    try:
        with pytest.raises(RunMemoryError, match="wait for it to finish"):
            await dataset_manager.reserve(did, int(0.4 * GB), what="Marker genes", strict=True)
    finally:
        release()


# -- closing a dataset -------------------------------------------------------------------------


async def test_close_drops_the_dataset_and_its_read_in(client, dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await _read_in(dataset_manager, did)
    r = await client.post(f"{API}/datasets/{did}/close")
    assert r.status_code == 200, r.text
    assert r.json()["was_open"] is True and did not in dataset_manager.cached_ids()
    assert adaptor._adata is None  # a request still holding it reads the file again
    r = await client.post(f"{API}/datasets/{did}/close")
    assert r.status_code == 200 and r.json()["was_open"] is False
    r = await client.get(f"{API}/datasets/{did}")
    assert r.status_code == 200  # still in the library, opens again
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked


async def test_close_is_refused_while_a_run_an_edit_or_a_read_holds_it(client, dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    await dataset_manager.get_or_load_dataset(did)
    dataset_manager.mark_busy(did)
    r = await client.post(f"{API}/datasets/{did}/close")
    assert r.status_code == 409 and "a run is working on it" in r.json()["detail"]
    dataset_manager.mark_idle(did)
    async with dataset_edit(did):
        r = await client.post(f"{API}/datasets/{did}/close")
        assert r.status_code == 409 and "an edit" in r.json()["detail"]
    release = dataset_manager.hold_read(did, 0)
    r = await client.post(f"{API}/datasets/{did}/close")
    assert r.status_code == 409 and "reading it" in r.json()["detail"]
    # A long compute names itself (live: close during copy number said "a request is reading it")
    from scview.core import activity_registry

    leave = activity_registry.enter(did, "cnv")
    try:
        r = await client.post(f"{API}/datasets/{did}/close")
        assert r.status_code == 409 and "Copy number is running on it" in r.json()["detail"]
    finally:
        leave()
    release()
    assert did in dataset_manager.cached_ids()
    r = await client.post(f"{API}/datasets/nosuch/close")
    assert r.status_code == 404


async def test_close_dataset_tool(client, dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    await _read_in(dataset_manager, did)
    async with Client(SERVER) as c:
        r = await c.call_tool("close_dataset", {"dataset_id": did})
    assert not r.is_error, r.content
    out = json.loads("".join(getattr(b, "text", "") for b in r.content))
    assert out["dataset_id"] == did and out["was_open"] is True
    assert did not in dataset_manager.cached_ids()


@pytest.mark.parametrize("on_disk", [False, True], ids=["in_memory", "read_in"])
async def test_close_gives_back_the_dataset_it_closed(dataset_manager, monkeypatch, on_disk):
    """The give-back inside close must find the closed dataset free: a local reference to the
    adaptor kept it alive through the gc, and Kang gave back 65 of the 388 MB it took (v0.98)."""
    import gc
    import weakref

    if on_disk:
        monkeypatch.setattr("scview.core.anndata_adaptor.BACKED_MIN_BYTES", 0)
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    if on_disk:
        # read in without handing the copy back through to_thread: the executor's work item
        # holds a thread's result until its worker thread moves on, which can be after the
        # close below has run its gc (failed on CI main, 0.98.0)
        def read_in(a) -> None:
            working_copy.in_memory(a)

        await asyncio.to_thread(read_in, adaptor)
        assert adaptor.holds_read_in()
    assert not adaptor.adata.isbacked
    ref = weakref.ref(adaptor.adata)
    del adaptor
    seen = []

    def release():
        # a thread that handed the dataset over (the load's executor work item) lets go of it a
        # moment after its result is read; a reference close itself holds lasts the whole call
        for _ in range(100):
            gc.collect()
            if ref() is None:
                break
            time.sleep(0.01)
        seen.append(ref() is None)

    monkeypatch.setattr(memory_budget, "release_memory", release)
    from scview.core import uns_history

    assert did in uns_history._baseline  # noted on open
    out = await dataset_manager.close_dataset(did)
    assert out["was_open"] is True
    assert seen == [True]
    assert did not in uns_history._baseline  # its saved marker tables go with it

