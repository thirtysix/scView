"""Refusals that point somewhere (v0.97).

QA round 12 (Velmeshev 2023, 709k cells opened backed at 16 GB): sub-clustering and a merging
rename were refused "needs about 27.6 GB ... Raise SCVIEW_MEMORY_GB" with no word of the routes
that work (a new dataset of the group; labels written alone); a group that does not exist got
that same memory refusal; DE with ``group_b "OPC"`` (not a value) said "OPC: 0" cells; and a
close during pseudobulk DE said "a request is reading it".
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scview.core import memory_budget, preflight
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
    did = _register(Path(dataset_manager.data_dir))
    _too_big(monkeypatch, hosted)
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
