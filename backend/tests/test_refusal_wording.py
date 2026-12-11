"""Refusals that point somewhere (v0.97).

QA round 12 (Velmeshev 2023, 709k cells opened backed at 16 GB): sub-clustering and a merging
rename were refused "needs about 27.6 GB ... Raise SCVIEW_MEMORY_GB" with no word of the routes
that work (a new dataset of the group; labels written alone); a group that does not exist got
that same memory refusal; DE with ``group_b "OPC"`` (not a value) said "OPC: 0" cells; and a
close during pseudobulk DE said "a request is reading it".
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from scview.core import activity_registry, memory_budget, preflight
from scview.core import pseudobulk as pb
from tests.test_pseudobulk_backed_stream import BODY, _cellxgene_like
from tests.test_pseudobulk_backed_stream import _register as _register_pb
from tests.test_working_copy import API, GB, _copy_is_the_matrices, _register, backed  # noqa: F401 - fixtures


def _too_big(monkeypatch, hosted: bool = False) -> None:
    """A backed dataset whose read-in (100 GB) cannot fit in 8 GB."""
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(8 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(memory_budget, "hosted", lambda: hosted)
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 100 * GB)


# -- A: the memory refusal names the route that works -------------------------------------


@pytest.mark.parametrize("hosted", [False, True])
async def test_backed_subcluster_507_offers_a_new_dataset_of_the_group(
        client, dataset_manager, backed, monkeypatch, hosted):
    """A file from before anndata 0.8 is still read in whole (a current one gives up the
    group's rows alone, v0.99: tests/test_subcluster_backed.py); its refusal names the route."""
    from scview.core import obs_writes

    did = _register(Path(dataset_manager.data_dir))
    _too_big(monkeypatch, hosted)
    monkeypatch.setattr(obs_writes, "_current_h5ad", lambda path: False)
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster", json={"column": "grp", "group": "a"})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert "Reading this dataset into memory needs about 100.0 GB" in detail
    advice = "Ask the site admin for more memory" if hosted else "Raise SCVIEW_MEMORY_GB"
    assert (", or make a dataset of that group first (Unified View > New dataset…, or the MCP tool "
            "subset_dataset) and cluster it there.") in detail and advice in detail
    assert detail.count("SCVIEW_MEMORY_GB") == (0 if hosted else 1)


async def test_backed_merging_rename_507_offers_labels(client, dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    _too_big(monkeypatch)
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "b"})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert detail.endswith("Raise SCVIEW_MEMORY_GB in .env (then restart scView), or label the cells in a "
                           "user column instead, which reads no matrix (select them in Unified View, then "
                           "Label selection…, or the MCP tool set_labels with a filter).")
    # A new name alone never reads the dataset in, so it is not refused.
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "a2"})
    assert r.status_code == 200, r.text


async def test_the_merge_s_markers_507_offers_labels_too(client, dataset_manager, monkeypatch):
    """In memory: the read-in is free, the markers' own memory is what cannot fit."""
    from scview.api.v1 import metadata

    did = _register(Path(dataset_manager.data_dir))
    _too_big(monkeypatch)
    monkeypatch.setattr(metadata, "_merge_markers_need", lambda *a: 100 * GB)
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "b"})
    assert r.status_code == 507, r.text
    assert "or label the cells in a user column instead" in r.json()["detail"]


async def test_subcluster_reserves_the_group_s_own_work(client, dataset_manager, monkeypatch):
    """In memory there is no read-in: the group's HVG / PCA / graph / Leiden child is what
    cannot fit (before v0.97 it was reserved nowhere: a 620 MB backend OOM-killed on Kang NK)."""
    from scview.core import subcluster

    did = _register(Path(dataset_manager.data_dir))
    _too_big(monkeypatch)
    monkeypatch.setattr(subcluster, "need_bytes", lambda adata, n, values=None: 100 * GB)
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster", json={"column": "grp", "group": "a"})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert detail.startswith("Sub-clustering on ") and "make a dataset of that group first" in detail


async def test_subcluster_holds_its_estimate_while_it_runs(client, dataset_manager, monkeypatch):
    from scview.core import subcluster

    did = _register(Path(dataset_manager.data_dir))
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(64 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(subcluster, "need_bytes", lambda adata, n, values=None: 3 * GB)
    seen = []
    real = subcluster.subcluster

    def spy(*a, **k):
        seen.extend((r.need, r.label) for r in dataset_manager._reads.values())
        return real(*a, **k)

    monkeypatch.setattr(subcluster, "subcluster", spy)
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster", json={"column": "grp", "group": "a"})
    assert r.status_code in (200, 400), r.text  # the fixture's group may be too small: the hold came first
    assert (3 * GB, "Sub-clustering on big") in seen
    from scview.core import working_copy

    await asyncio.gather(*list(working_copy._releasing))  # a large hold ends after its give-back
    assert not dataset_manager._reads  # given back when the work ended


async def test_the_alternative_keeps_the_refusal_and_skips_a_run_s_wait(monkeypatch):
    from scview.core import working_copy
    from scview.core.dataset_manager import DatasetMemoryError, RunMemoryError

    e = DatasetMemoryError("d", 3 * GB, 1 * GB, 4 * GB, read_in=2 * GB)
    offered = e.offering("do the other thing")
    assert str(offered).endswith(", or do the other thing.")
    assert "Most of that is reading the dataset into memory (2.0 GB)" in str(offered)  # kept

    class FakeDM:  # a run's refusal: it fits once the run ends, so no alternative
        async def reserve(self, *a, **k):
            raise RunMemoryError("d", "d", "other", GB, GB, 4 * GB, what="Reading this dataset into memory")

    monkeypatch.setattr(working_copy, "copy_bytes", lambda adaptor: GB)
    with pytest.raises(RunMemoryError) as got:
        await working_copy.make_room(FakeDM(), "d", object(), hold=False, alternative="do the other thing")
    assert "wait for it to finish" in str(got.value) and "other thing" not in str(got.value)


# -- B: a value that is not there is said before any memory check --------------------------


async def test_subcluster_of_a_missing_group_is_a_400_before_the_memory_check(
        client, dataset_manager, backed, monkeypatch):
    did = _register(Path(dataset_manager.data_dir))
    _too_big(monkeypatch)
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster",
                          json={"column": "grp", "group": "no_such"})
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "'no_such' is not a value of 'grp'. Its values: a, b, c."
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster", json={"column": "nope", "group": "a"})
    assert r.status_code == 400 and "Column 'nope' not found" in r.json()["detail"]
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster",
                          json={"column": "grp", "group": "a", "resolution": 50})
    assert r.status_code == 400 and "Resolution" in r.json()["detail"]


async def test_de_compare_names_a_group_that_is_not_a_value(client, dataset_manager, tmp_data_dir):
    _register_pb(Path(tmp_data_dir), "x", _cellxgene_like())
    body = {"split_by": "cell_type", "group_a": "glia", "group_b": "OPC", "method": "wilcoxon"}
    r = await client.post(f"{API}/datasets/x/de/compare", json=body)
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == "'OPC' is not a value of 'cell_type'. Its values: glia, neuron."
    r = await client.post(f"{API}/datasets/x/de/compare", json={**body, "group_b": "Neurons"})
    assert r.status_code == 400 and "Closest: neuron." in r.json()["detail"]
    r = await client.post(f"{API}/datasets/x/de/compare", json={**BODY, "within_value": "astro"})
    assert r.status_code == 400
    assert r.json()["detail"].startswith("'astro' is not a value of 'cell_type'.")
    # A value that is there but has too few cells in the subgroup keeps the cell counts.
    r = await client.post(f"{API}/datasets/x/de/compare",  # d0 is all "young"
                          json={"split_by": "age_bin", "group_a": "young", "group_b": "old",
                                "within_column": "donor_id", "within_value": "d0"})
    assert r.status_code == 400 and "Each group needs at least 3 cells" in r.json()["detail"]


def test_missing_value_wording():
    from scview.core import column_values

    many = [f"type_{i}" for i in range(30)]
    msg = column_values.missing_value("type_7x", "cell_type", many)
    assert msg.startswith("'type_7x' is not a value of 'cell_type'. Closest: type_7")
    assert msg.endswith("It has 30 values.")
    assert column_values.missing_value("OPC", "ct", ["oligodendrocyte precursor cell", "astrocyte"]) == (
        "'OPC' is not a value of 'ct'. Its values: oligodendrocyte precursor cell, astrocyte.")


# -- C: a close refused during DE names the DE ----------------------------------------------


async def test_close_during_pseudobulk_de_names_it(client, dataset_manager, tmp_data_dir, monkeypatch):
    _register_pb(Path(tmp_data_dir), "x", _cellxgene_like())
    # Pseudobulk holds its read only under a memory limit (none: nothing is checked); a CI
    # runner has none, so the close went through there.
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(64 * GB, 1 * GB, True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    reached, gate = threading.Event(), threading.Event()
    real = pb.pseudobulk_de

    def held(*a, **k):
        reached.set()
        gate.wait(30)
        return real(*a, **k)

    monkeypatch.setattr(pb, "pseudobulk_de", held)
    task = asyncio.ensure_future(client.post(f"{API}/datasets/x/de/compare", json=BODY))
    try:
        assert await asyncio.to_thread(reached.wait, 30)
        r = await asyncio.wait_for(client.post(f"{API}/datasets/x/close"), 5)
        assert r.status_code == 409, r.text
        assert "Pseudobulk DE is running on it" in r.json()["detail"]
        now = (await client.get(f"{API}/datasets/x/activity")).json()
        assert [c["label"] for c in now["compute"]] == ["Pseudobulk DE"]
    finally:
        gate.set()
    r = await task
    assert r.status_code == 200, r.text
    assert activity_registry.running("x") == []


async def test_cell_level_de_compare_says_itself_while_it_runs(client, dataset_manager, tmp_data_dir,
                                                               monkeypatch):
    from scview.api.v1 import de as de_api

    _register_pb(Path(tmp_data_dir), "x", _cellxgene_like())
    reached, gate = threading.Event(), threading.Event()
    real = de_api._cell_test

    def held(*a, **k):
        reached.set()
        gate.wait(30)
        return real(*a, **k)

    monkeypatch.setattr(de_api, "_cell_test", held)
    body = {"split_by": "sex", "group_a": "female", "group_b": "male", "method": "wilcoxon"}
    task = asyncio.ensure_future(client.post(f"{API}/datasets/x/de/compare", json=body))
    try:
        assert await asyncio.to_thread(reached.wait, 30)
        now = (await client.get(f"{API}/datasets/x/activity")).json()
        assert [c["label"] for c in now["compute"]] == ["Differential expression"]
    finally:
        gate.set()
    assert (await task).status_code == 200
    assert activity_registry.running("x") == []
