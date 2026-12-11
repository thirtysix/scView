"""Requests read a dataset while a PAGA graph or a pseudotime computes on it (v1.00).

QA round 13 (Stephenson 2021, 647,366 cells): ``/provenance``, ``/embeddings`` and ``/metadata``
waited over 40 s while a pseudotime ran, because the work marked the dataset busy and every
read waits for a busy dataset (``DatasetManager.get_or_load_dataset``). Both add their column
and uns entry at the very end, so reads are served the dataset as it is meanwhile; edits and
runs still wait for the lock.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import anndata as ad
import pytest

from scview.core import obs_writes
from scview.core import trajectory as tr
from tests.test_trajectory_dpt import _register
from tests.test_trajectory_memory import _graphed

API = "/api/v1"


def _held(monkeypatch, name: str):
    """Make ``scview.api.v1.trajectory.<name>`` wait in its worker thread until released."""
    import scview.api.v1.trajectory as api

    started, go = threading.Event(), threading.Event()
    real = getattr(api, name)

    def held(*args, **kw):
        started.set()
        assert go.wait(30), "never released"
        return real(*args, **kw)

    monkeypatch.setattr(api, name, held)
    return started, go


@pytest.mark.parametrize(("kind", "name", "body"), [
    ("dpt", "compute_dpt", {"root_column": "stage", "root_value": "early"}),
    ("paga", "compute_paga", {"groupby": "stage"}),
])
async def test_reads_are_served_while_the_work_runs(client, dataset_manager, monkeypatch, kind, name, body):
    did, _ = _register(dataset_manager, _graphed())
    assert (await client.get(f"{API}/datasets/{did}")).status_code == 200
    started, go = _held(monkeypatch, name)
    task = asyncio.ensure_future(client.post(f"{API}/datasets/{did}/trajectory/{kind}", json=body))
    try:
        assert await asyncio.to_thread(started.wait, 20), task.done() and (await task).text
        assert dataset_manager.is_busy(did) and obs_writes.is_locked(did)
        for path in ("provenance", "metadata", "trajectory"):
            r = await asyncio.wait_for(client.get(f"{API}/datasets/{did}/{path}"), 10)
            assert r.status_code == 200, (path, r.text)
        assert not task.done()  # ... answered while the work still waits
    finally:
        go.set()
    r = await task
    assert r.status_code == 200, r.text
    assert not dataset_manager.is_busy(did) and did not in dataset_manager._readable


async def test_a_pipeline_run_still_holds_reads_back(dataset_manager, monkeypatch):
    from scview.core import dataset_manager as dm_mod

    did, _ = _register(dataset_manager, _graphed())
    monkeypatch.setattr(dm_mod, "BUSY_WAIT_SECONDS", 0.2)
    dataset_manager.mark_busy(did)  # as a run does: no request reads a half-processed dataset
    try:
        with pytest.raises(dm_mod.DatasetBusyError):
            await dataset_manager.get_or_load_dataset(did)
    finally:
        dataset_manager.mark_idle(did)
    dataset_manager.mark_busy(did, readable=True)
    try:
        assert await asyncio.wait_for(dataset_manager.get_or_load_dataset(did), 10) is not None
    finally:
        dataset_manager.mark_idle(did)
    assert did not in dataset_manager._readable


async def test_a_pseudotime_on_a_derived_file_rewrites_obs_and_uns_alone(client, dataset_manager, monkeypatch):
    """The in-memory save copies the file and rewrites obs and the replaced uns entries (as
    PAGA's does), never the whole file: 80 of 95 s on 647k cells in QA round 13."""
    did, _ = _register(dataset_manager, _graphed())
    body = {"root_column": "stage", "root_value": "early"}
    assert (await client.post(f"{API}/datasets/{did}/trajectory/dpt", json=body)).status_code == 200
    derived = Path(dataset_manager.data_dir) / "derived" / did / "data.h5ad"
    assert derived.exists()  # the next one is opened from it
    whole = []
    real_write = ad.AnnData.write_h5ad
    monkeypatch.setattr(ad.AnnData, "write_h5ad", lambda self, *a, **k: (whole.append(1), real_write(self, *a, **k)))
    r = await client.post(f"{API}/datasets/{did}/trajectory/dpt", json={"root_cell": "c0"})
    assert r.status_code == 200, r.text
    assert whole == []
    saved = ad.read_h5ad(derived)
    assert tr.DPT_COLUMN in saved.obs.columns and saved.n_obs == _graphed().n_obs
    assert "connectivities" in saved.obsp  # the graph came with the copy
