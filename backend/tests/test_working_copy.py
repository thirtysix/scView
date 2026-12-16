"""Processing a dataset the adaptor opened backed (core/working_copy.py).

A file over ``SCVIEW_BACKED_MIN_MB`` (2 GiB by default) opens in anndata's backed
mode. The run endpoints handed that object to the pipeline: QC metrics failed at
once (``AxisError: axis 1 is out of bounds for array of dimension 0``) and every
later step but doublet detection failed with it. The threshold is set to 0 here, so
every test file opens backed.
"""

from __future__ import annotations

import asyncio
import gc
import json
import threading
import weakref
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import anndata_adaptor, memory_budget, preflight, working_copy
from scview.core.anndata_adaptor import AnnDataAdaptor

API = "/api/v1"
GB = 1024**3


@pytest.fixture(autouse=True)
def _copy_is_the_matrices(monkeypatch):
    """These tests stub ``preflight.backed_bytes`` and follow that number exactly; the read-in's
    measured extra (``COPY_FACTOR``, ``COPY_EXTRA``) has its own test."""
    monkeypatch.setattr(working_copy, "COPY_FACTOR", 1.0)
    monkeypatch.setattr(working_copy, "COPY_EXTRA", 0)
STEPS = ["qc_metrics", "filtering", "normalization", "log_transform",
         "highly_variable_genes", "scaling", "pca"]
PARAMS = {"qc_threshold_mode": "fixed", "min_genes": 1, "min_cells": 1, "max_pct_mt": 100.0,
          "n_top_genes": 30, "n_comps": 10}


def _counts(n: int = 300, g: int = 60) -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(rng.gamma(1.0, 1.0, g), (n, g)).astype(np.float32))
    a = ad.AnnData(X)
    a.var_names = [f"MT-{i}" if i < 3 else f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["grp"] = pd.Categorical(np.where(np.arange(n) % 3 == 0, "a", np.where(np.arange(n) % 3 == 1, "b", "c")))
    a.raw = a.copy()  # counts in .raw too: its X stays on disk as well
    return a


def _register(data_dir: Path, did: str = "big") -> str:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    _counts().write_h5ad(d / "data.h5ad")
    return did


@pytest.fixture()
def backed(monkeypatch):
    """Every file opens backed."""
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)


async def _is_backed(dm, did: str) -> bool:
    return bool((await dm.get_or_load_dataset(did)).adata.isbacked)


# -- the threshold ---------------------------------------------------------------


@pytest.mark.parametrize("value, expected", [
    ("", 2048 * 1024**2), ("100", 100 * 1024**2), ("0.5", 512 * 1024), ("lots", 2048 * 1024**2),
])
def test_the_backed_threshold_comes_from_the_environment(monkeypatch, value, expected):
    monkeypatch.setenv("SCVIEW_BACKED_MIN_MB", value)
    assert anndata_adaptor._backed_min_bytes() == expected


def test_the_header_and_the_adaptor_agree_on_backed(tmp_path, monkeypatch):
    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    size = p.stat().st_size
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", size)  # not over: in memory
    assert not preflight.read_header(p).backed and not AnnDataAdaptor(str(p)).adata.isbacked
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", size - 1)
    h = preflight.read_header(p)
    assert h.backed and AnnDataAdaptor(str(p)).adata.isbacked
    # X and .raw's X stay on disk: they are what reading the dataset in adds.
    x, raw = h.matrix("X"), h.matrix("raw/X")
    assert preflight.backed_bytes(h) == x.nbytes + raw.nbytes
    h.backed = False
    assert preflight.backed_bytes(h) == 0
    assert preflight.resident_bytes(h) - x.nbytes - raw.nbytes == preflight.resident_bytes(
        preflight.read_header(p))


def test_a_backed_dataset_s_run_is_costed_as_read_in(tmp_path, backed):
    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    on_disk = ad.read_h5ad(p, backed="r")
    in_memory = ad.read_h5ad(p)
    # header_from_adata would take the on-disk X for a dense matrix of every value.
    assert preflight.run_need(on_disk, STEPS) == preflight.run_need(in_memory, STEPS)


# -- the run endpoints -----------------------------------------------------------


@pytest.mark.parametrize("path", ["assessment/run", "assessment/run-stream"])
async def test_a_backed_dataset_runs_every_step(client, dataset_manager, backed, path):
    did = _register(Path(dataset_manager.data_dir))
    assert await _is_backed(dataset_manager, did)
    r = await client.post(f"{API}/datasets/{did}/{path}", json={"steps": STEPS, "params": PARAMS})
    assert r.status_code == 200, r.text
    if path.endswith("stream"):
        events = [line for line in r.text.splitlines() if line.startswith("data: ")]
        result = json.loads(events[-1][len("data: "):])
    else:
        result = r.json()
    assert result["errors"] == {} and result["steps_run"] == STEPS
    # Saved, and the result opens backed again (it is over the threshold too).
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked and "X_pca" in adaptor.adata.obsm


async def test_a_run_lets_go_of_the_backed_object_and_its_copy_before_the_reload(
        client, dataset_manager, backed, monkeypatch):
    # The copy read into memory replaces the backed object in the adaptor; the run's
    # reload must find both gone (lesson 2026-10-22: a frame still holding the old
    # object kept two copies through the reload).
    did = _register(Path(dataset_manager.data_dir))

    async def refs():
        a = (await dataset_manager.get_or_load_dataset(did)).adata
        return weakref.ref(a), a.file._file

    old, h5 = await refs()
    assert old().isbacked and h5.id.valid
    copies = []
    to_memory = AnnDataAdaptor.to_memory

    def spy(self):
        out = to_memory(self)
        copies.append(weakref.ref(out))
        return out

    monkeypatch.setattr(AnnDataAdaptor, "to_memory", spy)
    at_reload = []
    load = dataset_manager.load_dataset

    async def watched(dataset_id, *a, **k):
        gc.collect()
        at_reload.append((old() is not None, any(c() is not None for c in copies), bool(h5.id.valid)))
        return await load(dataset_id, *a, **k)

    monkeypatch.setattr(dataset_manager, "load_dataset", watched)
    r = await client.post(f"{API}/datasets/{did}/assessment/run", json={"steps": STEPS, "params": PARAMS})
    assert r.status_code == 200 and r.json()["errors"] == {}, r.text
    assert copies, "the run never read the dataset into memory"
    # The endpoint's own lookups come first (the backed object is still the dataset
    # then); the reload after the run is the last call.
    assert at_reload[0] == (True, False, True)
    assert at_reload[-1] == (False, False, False)


async def test_a_copy_that_cannot_fit_is_refused_with_507_and_frees_the_dataset(
        client, dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    assert await _is_backed(dataset_manager, did)
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 100 * GB)
    # In memory by choice: by default ("auto") such a run goes to large-dataset mode
    # (tests/test_large_run.py).
    off = {**PARAMS, "chunked": "off"}
    r = await client.post(f"{API}/datasets/{did}/assessment/run", json={"steps": STEPS, "params": off})
    assert r.status_code == 507, r.text
    assert "Reading this dataset into memory needs about 100.0 GB" in r.json()["detail"]
    # Nothing ran, and the dataset is neither locked nor busy: the next run works.
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 1)
    r = await client.post(f"{API}/datasets/{did}/assessment/run", json={"steps": STEPS, "params": PARAMS})
    assert r.status_code == 200 and r.json()["errors"] == {}, r.text


async def test_make_room_asks_for_the_copy_and_the_run_together(monkeypatch):
    asked = []

    class FakeDM:
        async def reserve(self, did, need, extra=0, what=""):
            asked.append(("reserve", need, extra, what))

        async def free_memory_for(self, need, keep):
            asked.append(("free", need, keep))

    class FakeAdaptor:
        def __init__(self, on_disk: bool):
            self.adata = type("A", (), {"isbacked": on_disk})()
            self.h5ad_path = "x.h5ad"

    monkeypatch.setattr(preflight, "read_header", lambda path, fmt=None: "header")
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 500)
    assert await working_copy.make_room(FakeDM(), "d", FakeAdaptor(True), then=70, hold=False) is True
    assert await working_copy.make_room(FakeDM(), "d", FakeAdaptor(False), then=70) is False
    assert await working_copy.make_room(FakeDM(), "d", FakeAdaptor(False)) is False
    assert asked == [("reserve", 500, 70, "Reading this dataset into memory"), ("free", 70, "d")]


# -- the endpoints that edit and save --------------------------------------------


async def test_an_edit_of_a_backed_dataset_is_saved_and_it_reopens_backed(client, dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    assert await _is_backed(dataset_manager, did)
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/order", json={"order": ["c", "b", "a"]})
    assert r.status_code == 200, r.text
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked and list(adaptor.adata.obs["grp"].cat.categories) == ["c", "b", "a"]


async def test_markers_on_a_backed_dataset_are_computed_in_memory_and_kept(client, dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 200, r.text
    assert set(r.json()["groups"]) == {"a", "b", "c"}
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert not adaptor.adata.isbacked  # read in for the markers, and served from memory since
    assert adaptor.has_markers(column="grp")


async def test_markers_on_a_backed_dataset_hold_the_read_in_too(client, dataset_manager, backed, monkeypatch):
    # make_room only frees the copy's room: the markers' own hold must count it, or the page's
    # other requests take that room while the worker reads the file in (deep 1.6 GB file opened
    # backed after an upload, Data Assessment beside its markers: a 3 GB backend OOM-killed).
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    from scview.api.v1 import markers

    copy = working_copy.copy_bytes(adaptor)
    work = markers._markers_need(adaptor, "grp")
    assert copy > 0 and work > 0
    held: list[int] = []
    real = dataset_manager.hold_read

    def spy(ids, need, *a, **k):
        held.append(need)
        return real(ids, need, *a, **k)

    monkeypatch.setattr(dataset_manager, "hold_read", spy)
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 200, r.text
    assert held and max(held) >= copy + work


async def test_reading_a_backed_dataset_in_during_a_run_on_another_gets_the_run_sentence(
        client, dataset_manager, backed, monkeypatch):
    # Light work on a second dataset (markers, scoring, a PAGA) reads it in through the
    # same path as a load: a run's expected growth is counted, and the refusal names the run.
    from scview.core.dataset_manager import RunMemoryError

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)  # 2.2 + 2 reserve: fits in 7
    assert await working_copy.make_room(dataset_manager, did, adaptor, hold=False) is True
    dataset_manager.mark_busy("run")
    dataset_manager.reserve_run("run", 6 * GB)  # 1 used + 6 to come: 1 GB left
    with pytest.raises(RunMemoryError, match="A run on run needs about 6.0 GB more .* before reading big into memory"):
        await working_copy.make_room(dataset_manager, did, adaptor, hold=False)
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 507 and "A run on run needs about 6.0 GB" in r.json()["detail"]
    dataset_manager.release_run("run")
    assert await working_copy.make_room(dataset_manager, did, adaptor, hold=False) is True


async def _no_read_in(monkeypatch):
    async def refuse(*a, **k):
        raise AssertionError("a labels-only edit asked for a read-in")
    monkeypatch.setattr(working_copy, "make_room", refuse)
    monkeypatch.setattr(AnnDataAdaptor, "to_memory", lambda self: (_ for _ in ()).throw(
        AssertionError("a labels-only edit read the dataset in")))


async def test_a_labels_only_edit_of_a_backed_dataset_reads_nothing_in(client, dataset_manager, backed, monkeypatch):
    # A category reorder read the whole file in (16 s on a 1.6 GB file, the page's cards
    # waiting on the held room). obs and uns go into a copy of the file; X is never read.
    did = _register(Path(dataset_manager.data_dir))
    assert await _is_backed(dataset_manager, did)
    await _no_read_in(monkeypatch)
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/order", json={"order": ["c", "b", "a"]})
    assert r.status_code == 200, r.text
    r = await client.post(f"{API}/datasets/{did}/labels",
                          json={"column": "mine", "label": "picked", "indices": [0, 1, 2], "new_column": True})
    assert r.status_code == 200, r.text
    assert dataset_manager.outstanding(1 * GB) == 0  # nothing held
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    saved = ad.read_h5ad(adaptor.h5ad_path)
    assert list(saved.obs["grp"].cat.categories) == ["c", "b", "a"]
    assert (saved.obs["mine"].astype(str).iloc[:3] == "picked").all()
    want = _counts()
    assert (saved.X != want.X).nnz == 0 and (saved.raw.X != want.X).nnz == 0  # the matrices as uploaded


async def test_an_edit_that_needs_the_matrix_still_reads_a_backed_dataset_in(client, dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    assert await _is_backed(dataset_manager, did)
    # two categories made one: their markers are worked out again, from the matrix
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "b"})
    assert r.status_code == 200, r.text
    saved = ad.read_h5ad((await dataset_manager.get_or_load_dataset(did)).h5ad_path)
    assert list(saved.obs["grp"].cat.categories) == ["b", "c"]


async def test_a_new_name_for_a_category_of_a_backed_dataset_reads_nothing_in(
        client, dataset_manager, backed, monkeypatch):
    # The rename wrote the whole file again after reading it in. A new name changes obs, the
    # group names of the column's markers and its enrichment keys: all written into a copy.
    import scanpy as sc

    from scview.core.uns_keys import markers_key

    did = _register(Path(dataset_manager.data_dir))
    a = _counts()  # with stored markers by group name, to be carried along
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sc.tl.rank_genes_groups(a, "grp", key_added=markers_key("grp"), use_raw=False)
    a.write_h5ad(Path(dataset_manager.data_dir) / "uploads" / did / "data.h5ad")
    assert await _is_backed(dataset_manager, did)
    await _no_read_in(monkeypatch)
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "A"})
    assert r.status_code == 200, r.text
    assert dataset_manager.outstanding(1 * GB) == 0  # nothing held
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    saved = ad.read_h5ad(adaptor.h5ad_path)
    assert list(saved.obs["grp"].cat.categories) == ["A", "b", "c"]
    stored = [v for k, v in saved.uns.items() if isinstance(v, dict) and "names" in v]
    assert stored and all("A" in v["names"].dtype.names and "a" not in v["names"].dtype.names for v in stored)
    assert abs(saved.X - a.X).max() < 1e-6 and (saved.raw.X != _counts().X).nnz == 0


async def test_a_new_name_in_a_column_with_label_qualifiers_reads_nothing_in(
        client, dataset_manager, backed, monkeypatch):
    # v1.04: every rename in a column with label qualifiers read the dataset in to work them out
    # again (30 s on 66,833 cells on disk). A new name they cannot change follows their record.
    import scanpy as sc

    from scview.core import label_qualifiers
    from scview.core.uns_keys import markers_key

    did = _register(Path(dataset_manager.data_dir))
    a = _counts()
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sc.tl.rank_genes_groups(a, "grp", key_added=markers_key("grp"), use_raw=False)
    a.obs["ct"] = a.obs["grp"].map({"a": "Mono", "b": "Mono", "c": "T cells"}).astype("category")
    label_qualifiers.apply(a, "grp", "ct", notes={"c": {"note": "weak marker match", "label": "T cells"}})
    assert label_qualifiers.read(a, "ct") is not None
    a.write_h5ad(Path(dataset_manager.data_dir) / "uploads" / did / "data.h5ad")
    assert await _is_backed(dataset_manager, did)

    with monkeypatch.context() as m:
        await _no_read_in(m)
        r = await client.post(f"{API}/datasets/{did}/metadata/ct/rename", json={"old": "Mono", "new": "Monocytes"})
        assert r.status_code == 200, r.text
    assert dataset_manager.outstanding(1 * GB) == 0  # nothing held
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    saved = ad.read_h5ad(adaptor.h5ad_path)
    shown = dict(zip(saved.obs["grp"].astype(str), saved.obs["ct_qualified"].astype(str)))
    assert shown["a"].startswith("Monocytes") and shown["c"] == "T cells (weak marker match)"
    rec = label_qualifiers.read(saved, "ct")
    assert {g: e["label"] for g, e in rec["clusters"].items() if "versus" in e} == {"a": "Monocytes",
                                                                                    "b": "Monocytes"}

    # A one-cluster label renamed to a no-type name joins the comparisons: the matrix again
    reads, make_room = [], working_copy.make_room

    async def counted(*args, **kwargs):
        reads.append(1)
        return await make_room(*args, **kwargs)
    monkeypatch.setattr(working_copy, "make_room", counted)
    r = await client.post(f"{API}/datasets/{did}/metadata/ct/rename", json={"old": "T cells", "new": "Unknown"})
    assert r.status_code == 200, r.text
    assert reads == [1]
    saved = ad.read_h5ad((await dataset_manager.get_or_load_dataset(did)).h5ad_path)
    assert set(saved.obs["ct"].cat.categories) == {"Monocytes", "Unknown"}
    rec = label_qualifiers.read(saved, "ct")  # the note went with its label; random counts: no genes
    assert rec is None or "note" not in rec["clusters"].get("c", {})


def test_a_labels_only_edit_of_an_old_format_file_is_read_in(tmp_path, backed):
    import h5py
    from scview.core import obs_writes

    p = tmp_path / "old.h5ad"
    _counts().write_h5ad(p)
    adaptor = AnnDataAdaptor(str(p))
    assert adaptor.adata.isbacked and obs_writes.skips_read_in(adaptor, True)
    assert not obs_writes.skips_read_in(adaptor, False)
    adaptor.close()
    with h5py.File(p, "a") as f:
        del f.attrs["encoding-type"]  # as anndata < 0.8 wrote it
    old = AnnDataAdaptor(str(p))
    assert old.adata.isbacked and not obs_writes.skips_read_in(old, True)


# -- the read-in is held, wherever it is asked for --------------------------------


async def test_make_room_holds_the_copy_until_the_edit_ends(dataset_manager, backed, monkeypatch):
    # v0.84.0: make_room freed the copy's room and held none, so requests beside the worker's
    # read took it (a 3 GB backend OOM-killed). The hold now lasts as long as the edit.
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)
    assert dataset_manager.outstanding(1 * GB) == 0
    async with dataset_edit(did) as held:
        assert await working_copy.make_room(dataset_manager, did, adaptor) is True
        assert dataset_manager.outstanding(1 * GB) == 2 * GB
        await held.run(lambda: None)
        assert dataset_manager.outstanding(1 * GB) == 2 * GB  # until the edit ends, not the thread
    await _given_back()
    assert dataset_manager.outstanding(1 * GB) == 0


async def _given_back():
    for _ in range(200):
        if not working_copy._releasing:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the give-back never ended")


async def test_an_edits_read_in_is_given_back_before_its_hold_ends(dataset_manager, backed, monkeypatch):
    # v0.90: the edit ended with the copy read in left as garbage (the caller reloads the
    # dataset backed); two merges on a 44,721 x 24,505 file kept 0 and 731 MiB afterwards.
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    order: list[str] = []
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory",
                        lambda: order.append(f"given back, held {dataset_manager.outstanding(1 * GB)}"))
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)
    async with dataset_edit(did):
        await working_copy.make_room(dataset_manager, did, adaptor)
        assert order == []
    await _given_back()
    assert order == [f"given back, held {2 * GB}"]  # collected before the hold is let go
    assert dataset_manager.outstanding(1 * GB) == 0

    order.clear()  # a small copy too: its header estimate can be well under what it read in
    small = working_copy.RELEASE_AFTER_BYTES - 1
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: small)
    async with dataset_edit(did):
        await working_copy.make_room(dataset_manager, did, adaptor)
    await _given_back()
    assert order == [f"given back, held {small}"] and dataset_manager.outstanding(1 * GB) == 0


async def test_the_hold_is_let_go_when_the_edit_fails(dataset_manager, backed, monkeypatch):
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)
    with pytest.raises(ValueError):
        async with dataset_edit(did):
            await working_copy.make_room(dataset_manager, did, adaptor)
            raise ValueError("the work failed")
    await _given_back()
    assert dataset_manager.outstanding(1 * GB) == 0


async def test_a_failed_edit_lets_go_of_the_copy_it_read_in(dataset_manager, backed):
    # The error path never reached ``reopen_backed``: the cached adaptor kept the in-memory
    # copy after the hold was let go (v0.93 live check: 1.67 GB held after a refused label).
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    refs = []
    with pytest.raises(ValueError):
        async with dataset_edit(did) as held:
            await working_copy.make_room(dataset_manager, did, adaptor)
            await held.run(lambda: refs.append(weakref.ref(working_copy.in_memory(adaptor))))
            assert not adaptor.adata.isbacked
            raise ValueError("refused")
    await _given_back()
    gc.collect()
    assert refs[0]() is None
    cached = await dataset_manager.get_or_load_dataset(did)
    assert cached.adata.isbacked and cached.adata.n_obs == 300


async def test_a_failed_edit_frees_its_copy_before_the_hold_ends(dataset_manager, backed, monkeypatch):
    # v0.94 (QA round 11): the work raised in its worker thread while it held the copy as a
    # local; the error's traceback kept that frame, so the give-back's collection, which runs
    # while the error still propagates, freed nothing. The hold ended anyway, 5.6 GB stayed
    # in use, and the next request's load was OOM-killed at 6 GB.
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    refs: list = []
    seen: list[bool] = []

    def collect():
        gc.collect()
        seen.append(refs[0]() is None)

    monkeypatch.setattr(memory_budget, "release_memory", collect)

    def work():
        adata = working_copy.in_memory(adaptor)
        refs.append(weakref.ref(adata))
        raise LookupError(f"'NoSuchLabel' is not a category ({adata.n_obs} cells)")

    with pytest.raises(LookupError):
        async with dataset_edit(did) as held:
            await working_copy.make_room(dataset_manager, did, adaptor)
            await held.run(work)
    await _given_back()
    assert seen == [True]  # unreachable when the memory is given back, not only later


async def test_a_failed_held_read_frees_its_work_before_the_hold_ends(dataset_manager, monkeypatch):
    # The same for ``reading`` outside an edit: what the failed work held as locals (a block
    # of scores, a dense copy) is unreachable when the memory is given back.
    did = _register(Path(dataset_manager.data_dir))
    await dataset_manager.get_or_load_dataset(did)
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))

    class Block:
        pass

    refs: list = []
    seen: list[bool] = []

    def collect():
        gc.collect()
        seen.append(refs[0]() is None)

    monkeypatch.setattr(memory_budget, "release_memory", collect)

    def work():
        block = Block()
        block.self = block  # a cycle, as an AnnData has: only the collection frees it
        refs.append(weakref.ref(block))
        raise LookupError("no such gene set")

    with pytest.raises(LookupError):
        async with working_copy.reading(dataset_manager, did, 2 * GB, "Scoring") as held:
            await held.run(work)
    await _given_back()
    assert seen == [True]


async def test_a_rename_of_a_missing_label_reads_nothing_in(client, dataset_manager, backed, monkeypatch):
    # v0.94 (QA round 11): "NoSuchLabel" -> an existing label counted as a merge, so the route
    # read the whole backed dataset in (5.6 GB of 6) before it found the label missing.
    did = _register(Path(dataset_manager.data_dir))
    await dataset_manager.get_or_load_dataset(did)
    reads: list[str] = []
    real = working_copy.make_room

    async def counting(*a, **k):
        reads.append("make_room")
        return await real(*a, **k)

    monkeypatch.setattr(working_copy, "make_room", counting)
    for body, code in (({"old": "NoSuchLabel", "new": "a"}, 404), ({"old": "a", "new": "b"}, None)):
        r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json=body)
        if code:
            assert r.status_code == code and "NoSuchLabel" in r.json()["detail"]
            assert reads == [] and await _is_backed(dataset_manager, did)
    r = await client.post(f"{API}/datasets/{did}/metadata/nosuchcolumn/rename", json={"old": "a", "new": "b"})
    assert r.status_code == 404 and reads == ["make_room"]  # only the real merge read in


async def test_make_room_outside_an_edit_is_an_error_for_a_backed_dataset(dataset_manager, backed):
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    with pytest.raises(working_copy.UnheldReadIn):
        await working_copy.make_room(dataset_manager, did, adaptor)


async def test_read_in_holds_the_copy_and_the_work(dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)
    async with working_copy.read_in(dataset_manager, did, adaptor, "Scoring", then=GB) as held:
        assert dataset_manager.outstanding(1 * GB) == 3 * GB
        await held.run(working_copy.in_memory, adaptor)
    assert dataset_manager.outstanding(1 * GB) == 0
    # In memory now: nothing to read, nothing held.
    async with working_copy.read_in(dataset_manager, did, adaptor, "Scoring", then=GB):
        assert dataset_manager.outstanding(1 * GB) == 0


# score_genes and AUCell read a backed dataset from its file since v0.92
# (tests/test_score_genes_on_disk.py); the method comparison (ssGSEA, GSVA) still reads it in.
@pytest.mark.parametrize("path, body", [
    ("genesets/score/compare", {"gene_set": ["G5", "G6", "G7"], "groupby": "grp"}),
])
async def test_scoring_a_backed_dataset_holds_its_read_in(client, dataset_manager, backed, monkeypatch,
                                                          path, body):
    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    copy = working_copy.copy_bytes(adaptor)
    assert copy > 0
    held: list[int] = []
    real = dataset_manager.hold_read

    def spy(ids, need, *a, **k):
        held.append(need)
        return real(ids, need, *a, **k)

    monkeypatch.setattr(dataset_manager, "hold_read", spy)
    r = await client.post(f"{API}/datasets/{did}/{path}", json=body)
    assert r.status_code == 200, r.text
    assert held and max(held) >= copy
    assert not (await dataset_manager.get_or_load_dataset(did)).adata.isbacked


def test_every_make_room_call_sits_inside_dataset_edit():
    """A backed read-in outside ``dataset_edit`` has nothing to hold its room (it raises
    ``UnheldReadIn`` at run time, on backed datasets only): caught here for every caller."""
    import re

    src = Path(working_copy.__file__).resolve().parents[1]
    allowed = {("core/obs_writes.py", "edit_room"),  # itself checked at each of its callers
               ("core/processing.py", "_make_run_room")}  # hold=False: the run reserves the copy
    bad = []
    for f in sorted(src.rglob("*.py")):
        lines = f.read_text().split("\n")
        for i, line in enumerate(lines):
            if not re.search(r"\b(edit_room|make_room)\(", line) or re.match(r"\s*(async )?def ", line):
                continue
            if line.lstrip().startswith(("#", '"')) or "``" in line:
                continue
            indent = len(line) - len(line.lstrip())
            where = None
            for prev in reversed(lines[:i]):
                if not prev.strip() or len(prev) - len(prev.lstrip()) >= indent:
                    continue
                if "dataset_edit(" in prev:
                    where = "edit"
                    break
                m = re.match(r"\s*(?:async )?def (\w+)", prev)
                if m:
                    where = m.group(1)
                    break
            rel = str(f.relative_to(src))
            if where != "edit" and (rel, where) not in allowed:
                bad.append(f"{rel}:{i + 1} (in {where})")
    assert not bad, f"make_room / edit_room outside dataset_edit: {bad}"


async def test_a_read_pins_the_backed_object_of_a_dropped_adaptor(tmp_path, monkeypatch):
    # The class of the mean-variance 500 (test_assessment_gate), for every ``reading``: the
    # route takes the backed object, waits, and an edit reads the dataset in and the manager
    # drops the adaptor; its file stays open only for the OTHER readers. Looked up by id the
    # late read pinned nothing (or a new adaptor), and the last other unpin closed the file
    # under it. ``_pin`` also pins the adaptors still closing a file of the dataset.
    import asyncio
    import threading

    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    a = ad.AnnData(sp.random(50, 20, density=0.3, format="csr", dtype=np.float32, random_state=0))
    a.write_h5ad(tmp_path / "d.h5ad")
    adaptor = AnnDataAdaptor(str(tmp_path / "d.h5ad"))
    adaptor.dataset_id = "d"
    backed = adaptor.adata  # taken before the wait
    assert backed.isbacked

    class DM:  # the manager after the drop
        def get_dataset(self, _id):
            return None

    other = adaptor.pin()  # another request, reading
    await asyncio.to_thread(adaptor.to_memory)  # the edit's read-in
    assert anndata_adaptor.closing("d") == [adaptor] and anndata_adaptor.closing("e") == []
    started, mid = threading.Event(), threading.Event()

    def read(x):
        counts = x.X
        started.set()
        mid.wait(10)
        return float(counts[np.arange(5)].sum())

    async with working_copy.reading(DM(), "d", 0, "The read") as held:
        task = asyncio.ensure_future(held.run(read, backed))
        assert await asyncio.to_thread(started.wait, 10)
        other()  # the other request ends while this one reads
        mid.set()
        assert await task == pytest.approx(float(a.X[:5].sum()))
    assert adaptor._pins == 0 and not adaptor._retired and anndata_adaptor.closing("d") == []


async def test_a_large_read_gives_its_memory_back_before_its_reservation_ends(dataset_manager, monkeypatch):
    """What a read held sits in reference cycles and in glibc's freed pages: the budget's next
    answer counts it as used, or a request admitted meanwhile meets memory that is not there."""
    from scview.core import memory_budget

    order: list[str] = []
    monkeypatch.setattr(memory_budget, "release_memory", lambda: order.append("given back"))

    async def reserve(*_a, **_k):
        return None

    monkeypatch.setattr(dataset_manager, "reserve", reserve)
    monkeypatch.setattr(dataset_manager, "hold_read",
                        lambda _ids, need, *_a: (lambda: order.append(f"released {need}")) if need else (lambda: None))

    async def settle():
        for _ in range(200):
            if not working_copy._releasing:
                return
            await asyncio.sleep(0.01)

    big = working_copy.RELEASE_AFTER_BYTES
    async with working_copy.reading(dataset_manager, "x", big, "A read") as held:
        await held.run(lambda: None)
        assert order == []
    assert order == ["given back", f"released {big}"], "both done when the block has ended"

    order.clear()
    async with working_copy.reading(dataset_manager, "x", big - 1, "A small read"):
        pass
    assert order == [f"released {big - 1}"], "a small read ends at once, nothing collected"

    order.clear()  # a request that was cancelled: the thread still runs, the end waits for it
    go = threading.Event()
    async with working_copy.reading(dataset_manager, "x", big, "A read") as held:
        task = asyncio.ensure_future(held.run(go.wait, 10))
        await asyncio.sleep(0.05)
    assert order == []
    go.set()
    await task
    await settle()
    assert order == ["given back", f"released {big}"]


async def test_a_stream_hold_gives_its_memory_back_before_it_lets_go(dataset_manager, monkeypatch):
    """``hold`` (communication, Mixscape streams) ends as ``reading`` does: a large read's
    memory is given back first, and a second call of the release does nothing."""
    from scview.core import memory_budget

    order: list[str] = []
    monkeypatch.setattr(memory_budget, "release_memory", lambda: order.append("given back"))
    monkeypatch.setattr(dataset_manager, "hold_read",
                        lambda _ids, need, *_a: (lambda: order.append(f"released {need}")))

    async def settle():
        for _ in range(200):
            if not working_copy._releasing:
                return
            await asyncio.sleep(0.01)

    big = working_copy.RELEASE_AFTER_BYTES
    release = working_copy.hold(dataset_manager, "x", big, "A stream")
    release()
    release()
    assert f"released {big}" not in order, "still held while the memory is given back"
    await settle()
    await asyncio.sleep(0)
    assert order == ["given back", f"released {big}"]

    order.clear()
    working_copy.hold(dataset_manager, "x", big - 1, "A small stream")()
    assert order == [f"released {big - 1}"]

    order.clear()  # released from a worker thread: no event loop there, let go at once
    await asyncio.to_thread(working_copy.hold(dataset_manager, "x", big, "A stream"))
    assert order == [f"released {big}"]


# -- the reopen after a backed edit (v0.92, QA round 10) ---------------------------


async def test_a_saved_merge_is_a_success_when_the_reopen_must_wait(client, dataset_manager, backed, monkeypatch):
    # QA round 10, 100,064 x 28,523 at 6 GB: a merging rename saved, then the reopen beside the
    # 3.7 GB copy read in was refused and the reply was a 507; a retry found the old name gone.
    from scview.core.dataset_manager import DatasetMemoryError

    did = _register(Path(dataset_manager.data_dir))
    assert await _is_backed(dataset_manager, did)
    real = dataset_manager.load_dataset
    refused = []

    async def no_room(dataset_id):
        if dataset_manager.get_dataset(dataset_id) is None and not refused:
            refused.append(dataset_id)
            raise DatasetMemoryError(dataset_id, int(0.6 * GB), int(0.2 * GB), 6 * GB)
        return await real(dataset_id)

    monkeypatch.setattr(dataset_manager, "load_dataset", no_room)
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "b"})
    assert r.status_code == 200, r.text
    assert refused == [did]  # the reopen was the refused open
    adaptor = await dataset_manager.get_or_load_dataset(did)  # the next request opens it
    assert adaptor.adata.isbacked
    assert sorted(adaptor.adata.obs["grp"].unique()) == ["b", "c"]


async def test_the_reopen_comes_after_the_read_in_is_given_back(dataset_manager, backed, monkeypatch):
    # The copy's hold (and its memory) went only when the edit ended, after the reopen: the
    # reopen was weighed against the copy it replaces (QA round 10: 0.2 GB free of 6).
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    order: list[str] = []
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: order.append("given back"))
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)
    real = dataset_manager.load_dataset

    async def load(dataset_id):
        order.append(f"reopen, held {dataset_manager.outstanding(1 * GB)}")
        return await real(dataset_id)

    monkeypatch.setattr(dataset_manager, "load_dataset", load)
    async with dataset_edit(did) as held:
        assert await working_copy.make_room(dataset_manager, did, adaptor) is True
        await held.run(working_copy.in_memory, adaptor)
        fresh = await working_copy.reopen_backed(dataset_manager, did, adaptor)
    await _given_back()
    assert order == ["given back", "reopen, held 0"]
    assert fresh is not None and fresh is not adaptor and fresh.adata.isbacked
    assert dataset_manager.outstanding(1 * GB) == 0


async def test_the_reopen_lets_go_of_the_copy_the_route_still_holds(dataset_manager, backed):
    # The route keeps its adaptor to the end of the request (a stream: minutes); the dropped
    # adaptor kept its in-memory copy, so the give-back freed nothing (QA: 5.86 of 6 GB held).
    from scview.core.obs_writes import dataset_edit

    did = _register(Path(dataset_manager.data_dir))
    adaptor = await dataset_manager.get_or_load_dataset(did)
    async with dataset_edit(did) as held:
        await working_copy.make_room(dataset_manager, did, adaptor)
        refs = []
        await held.run(lambda: refs.append(weakref.ref(working_copy.in_memory(adaptor))))
        copy = refs[0]
        assert copy() is not None
        await working_copy.reopen_backed(dataset_manager, did, adaptor)
    await _given_back()
    gc.collect()
    assert copy() is None  # freed although `adaptor` is still referenced here
    assert adaptor.adata.isbacked  # a late reader of the old adaptor opens the file again


def test_drop_read_in_keeps_a_dataset_that_opens_in_memory(tmp_path):
    # ``close`` keeps an in-memory dataset for the requests holding it: re-reading it whole
    # outside the manager took a backend past its limit (v0.63). Only a read-in copy goes.
    p = tmp_path / "small.h5ad"
    _counts().write_h5ad(p)
    adaptor = AnnDataAdaptor(str(p))
    data = adaptor.adata
    assert not data.isbacked
    adaptor.drop_read_in()
    assert adaptor.adata is data


def test_no_route_reopens_a_saved_backed_dataset_by_hand():
    """``dm.evict`` then ``dm.load_dataset`` after a backed edit reopened beside the copy read
    in and turned a saved edit into an error when that did not fit: ``reopen_backed`` only."""
    import re

    api = Path(working_copy.__file__).resolve().parents[1] / "api"
    pat = re.compile(r"dm\.evict\(dataset_id\)\n\s*(?:\w+ = )?await dm\.load_dataset\(")
    bad = [str(f.relative_to(api)) for f in sorted(api.rglob("*.py")) if pat.search(f.read_text())]
    assert not bad, f"evict + load_dataset by hand (use working_copy.reopen_backed): {bad}"


def test_a_read_in_counts_its_tables_and_buffers_beside_the_matrices(monkeypatch, tmp_path, backed):
    """obs / obsm / uns / var and h5py's buffers came to 1-5% over the matrices (PSC liver
    2,840-2,847 MiB vs 2,771, Kang 200-215 vs 192; both layouts)."""
    monkeypatch.setattr(working_copy, "COPY_FACTOR", 1.03)
    monkeypatch.setattr(working_copy, "COPY_EXTRA", 32 * 1024**2)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 2 * GB)
    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    adaptor = AnnDataAdaptor(str(p))
    assert adaptor.adata.isbacked
    try:
        assert working_copy.copy_bytes(adaptor) == int(2 * GB * 1.03 + 32 * 1024**2)
    finally:
        adaptor.close()
