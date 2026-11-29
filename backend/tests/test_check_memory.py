"""The count-split check, the merge check and the variable-gene check hold their memory.

Each re-clusters the dataset from its counts in a stream and reserved nothing: on a
39,934-cell dataset (102M stored values) the count-split check took 6.2 GB beside the
dataset and an 8 GB backend was killed by that one request (POST sweep, 2026-11-29).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from scview.core import hvg_sensitivity as hs
from scview.core import merge_check as mc
from scview.core import split_markers as sm
from tests.test_first_open_memory import GB, _budget, _spy
from tests.test_hvg_sensitivity import _events, _processed, _register

API = "/api/v1"
ROUTES = [
    ("markers/count-split", "The count-split check"),
    ("clustering/merge-check", "The merge check"),
    ("clustering/hvg-sensitivity", "The variable-gene check"),
]


def test_the_estimate_follows_values_cells_and_variable_genes():
    a = _processed()
    counts, _ = hs.normalization.find_counts(a, read_only=True)
    nnz = counts.nnz if sp.issparse(counts) else int(np.prod(counts.shape))
    top = min(2000, a.n_vars)
    assert hs.recluster_need(a, 2000) == (nnz * hs.RECLUSTER_BYTES_PER_VALUE
                                          + a.n_obs * top * hs.RECLUSTER_BYTES_PER_CELL_GENE)
    assert hs.recluster_need(a, 10) < hs.recluster_need(a, 20)
    p = sm.plan(a, None)
    assert sm.memory_need(a, p) - mc.memory_need(a, mc.plan(a, None, None, None, True)) == nnz * 2


def test_the_estimate_covers_the_measured_datasets_within_a_quarter():
    """emont 2022 fat and wilson 2022 kidney in memory, GiB over the dataset (notes section 6)."""
    emont, wilson = (102_234_829, 39_934), (77_308_175, 39_176)
    for per_value, rows in ((hs.RECLUSTER_BYTES_PER_VALUE, ((emont, 2.93), (wilson, 2.53),  # merge check
                                                            (emont, 3.12), (wilson, 2.72))),  # variable genes
                            (sm.SPLIT_MARKERS_BYTES_PER_VALUE, ((emont, 3.02), (wilson, 2.81)))):
        for (nnz, cells), measured in rows:
            said = (nnz * per_value + cells * 2000 * hs.RECLUSTER_BYTES_PER_CELL_GENE) / 1024**3
            assert measured <= said <= measured * 1.25, (said, measured)


@pytest.mark.parametrize("route,what", ROUTES)
async def test_a_check_holds_its_estimate_while_it_runs(client, dataset_manager, monkeypatch, route, what):
    did = _register(dataset_manager, _processed(), "cm")
    _budget(monkeypatch, free_gb=6.0)
    held = _spy(monkeypatch, dataset_manager)
    r = await client.post(f"{API}/datasets/{did}/{route}", json={})
    assert r.status_code == 200, r.text
    assert [e for e, _ in _events(r.text)][-1] == "complete"
    mine = [(n, label) for n, label in held if label.startswith(what)]
    assert len(mine) == 1 and mine[0][0] > 0, held
    assert dataset_manager._reads == {}


@pytest.mark.parametrize("route,what", ROUTES)
async def test_a_check_that_cannot_fit_is_refused_before_it_starts(client, dataset_manager, monkeypatch,
                                                                    route, what):
    did = _register(dataset_manager, _processed(), "cm")
    _budget(monkeypatch, free_gb=6.0)  # the dataset stays in memory; the check asks for more
    mc._stages.clear()  # a kept result needs no memory: nothing kept from the tests above
    sm._stages.clear()
    monkeypatch.setattr(hs, "recluster_need", lambda *_a, **_k: 30 * GB)

    def never(*_a, **_k):
        raise AssertionError("the check ran")

    monkeypatch.setattr(sm, "iter_split_markers", never)
    monkeypatch.setattr(mc, "iter_merge_check", never)
    monkeypatch.setattr(hs, "iter_sensitivity", never)
    r = await client.post(f"{API}/datasets/{did}/{route}", json={})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert detail.startswith(what) and "30.0 GB" in detail
    assert dataset_manager._reads == {}
