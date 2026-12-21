"""Merge check on a sample of the cells: a large-dataset-mode dataset (matrices on disk) and one
over hvg_sensitivity.MAX_CELLS cells (core/merge_check.py ``needs_sample`` / ``sample_rows``).

QA round 14: on a 355k-cell dataset in large mode the merge check was refused, so the 11 clusters
cluster QC now flags as led by one gene (``one_gene``) could not be checked."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import hvg_sensitivity as hs
from scview.core import merge_check as mc
from tests.large_fixture import register
from tests.test_hvg_sensitivity import _events
from tests.test_merge_check import _processed

API = "/api/v1"


@pytest.fixture(autouse=True)
def _empty_cache():
    mc._stages.clear()
    yield
    mc._stages.clear()


def test_sample_rows_keeps_up_to_the_same_number_from_each_cluster():
    codes = np.concatenate([np.full(5000, 0), np.full(300, 1), np.full(20, 2), np.full(1000, 3),
                            np.full(50, -1)])
    rows, cap = mc.sample_rows(codes, n=1000)
    # 20 and 300 keep all their cells; the two larger share the 680 left
    assert cap == 340 and rows.size == 1000
    assert np.bincount(codes[rows]).tolist() == [340, 300, 20, 340]
    assert np.all(np.diff(rows) > 0) and not np.any(codes[rows] == -1)
    again, _ = mc.sample_rows(codes, n=1000)
    assert np.array_equal(rows, again)  # the same cells every time: a second run re-reads the tests
    every, cap_all = mc.sample_rows(codes, n=10_000)
    assert every.size == codes.size - 50 and cap_all == 5000


def _type_of(a, p) -> dict[str, str]:
    return pd.crosstab(a.obs[p.reference], a.obs["type"]).idxmax(axis=1).astype(str).to_dict()


def test_a_dataset_over_the_cell_limit_is_checked_on_a_sample(monkeypatch):
    a = _processed()
    assert not mc.needs_sample(a)
    monkeypatch.setattr(hs, "MAX_CELLS", 500)
    monkeypatch.setattr(mc, "SAMPLE_CELLS", 400)
    with pytest.raises(hs.SensitivityError, match="at most 500 cells"):
        hs.check(a)  # the other checks still refuse it
    assert mc.needs_sample(a)
    p = mc.plan(a)
    n = p.n_cells  # up to 400: the same number from each larger cluster
    assert p.sample is not None and 400 - len(p.names) < n <= 400 and p.codes.size == a.n_obs
    assert p.sample_of["of"] == a.n_obs and f"sample of {n} of the 600 cells" in p.sample_of["text"]
    obs_before = list(a.obs.columns)
    steps = list(mc.iter_merge_check(a, p))
    assert steps[0]["n_cells"] == n and steps[0]["n_cells_dataset"] == a.n_obs
    assert steps[1]["step"] == "sample"
    r = steps[-1]
    assert list(a.obs.columns) == obs_before
    assert r["sample"]["n_cells"] == n and sum(c["n_cells"] for c in r["train"]["clusters"]) == n
    type_of = _type_of(a, p)
    assert sorted(sorted({type_of[c] for c in g}) for g in r["groups"] if g) == [["T0"], ["T1"], ["T2"]]
    cands = [x for x in r["pairs"] if x["candidate"]]
    assert cands and all(type_of[x["a"]] == type_of[x["b"]] for x in cands)
    again = list(mc.iter_merge_check(a, mc.plan(a), max_genes=1))
    assert again[0]["cached"] is True and again[-1]["sample"]["n_cells"] == n


def _large_counts(a: ad.AnnData) -> ad.AnnData:
    """``a`` as a large dataset is written: its counts in X, the rest as it is."""
    c = ad.AnnData(X=sp.csr_matrix(a.layers["counts"]), obs=a.obs.copy(), var=a.var.copy(),
                   obsm=dict(a.obsm), uns=dict(a.uns))
    for k, v in a.obsp.items():
        c.obsp[k] = v
    return c


async def test_a_large_dataset_is_checked_on_a_sample_read_from_its_counts_file(client, dataset_manager,
                                                                               tmp_data_dir, monkeypatch):
    monkeypatch.setattr(mc, "SAMPLE_CELLS", 450)
    a = _processed()
    register(tmp_data_dir, "mcl", _large_counts(a))
    adaptor = await dataset_manager.get_or_load_dataset("mcl")
    assert adaptor.is_large
    info = (await client.get(f"{API}/datasets/mcl/clustering/merge-check")).json()
    assert info["available"] is True, info
    n = info["sample"]["n_cells"]
    assert 450 - info["n_clusters"] < n <= 450 and info["sample"]["of"] == 600
    assert info["reference"] == "scview_leiden_r2.0" and info["estimate_seconds"] > 0

    # The estimate counts the sample's stored values, read from the counts file's row pointer.
    p = mc.plan(adaptor.adata)
    counts = sp.csr_matrix(a.layers["counts"])
    values = int(counts[p.sample].nnz)
    assert mc._sample_values(adaptor.adata, p) == values
    assert mc.sample_need(adaptor.adata, p) >= values * hs.RECLUSTER_BYTES_PER_VALUE

    # The sample's counts as they are in the file
    sub, q = mc.sampled(adaptor.adata, p)
    assert (sp.csr_matrix(sub.X) != counts[p.sample]).nnz == 0
    assert q.sample is None and q.codes.size == n and list(sub.var_names) == list(a.var_names)

    r = await client.post(f"{API}/datasets/mcl/clustering/merge-check", json={})
    assert r.status_code == 200, r.text
    events = _events(r.text)
    assert [e for e, _ in events][-2:] == ["result", "complete"], events[-1]
    result = events[-2][1]
    assert result["sample"]["n_cells"] == n
    type_of = _type_of(a, p)
    cands = [x for x in result["pairs"] if x["candidate"]]
    assert cands and all(type_of[x["a"]] == type_of[x["b"]] for x in cands)

    # The merged clustering is saved into the large dataset (labels only).
    pair = cands[0]
    r = await client.post(f"{API}/datasets/mcl/clustering/merge-check/save", json={"pairs": [[pair["a"], pair["b"]]]})
    assert r.status_code == 200, r.text
    ds = (await client.get(f"{API}/datasets/mcl")).json()
    assert "scview_leiden_r2.0_merged" in [c["name"] for c in ds["obs_columns"]]


def test_the_sampled_estimates_follow_the_measured_run(monkeypatch):
    """QA-14 in large mode (354,958 cells, Leiden 0.5 with 2 passes, 24 clusters; 2 CPUs, 2 BLAS threads): a sample of
    29,984 cells with 22.58M stored values took 66.9 s warm and raised RssAnon by 1.47 GB (1.54 GB in a first run)."""
    from tests.test_hvg_sensitivity import _rec

    rec = _rec(resolution=0.5, leiden_iterations=2)
    codes = np.repeat(np.arange(24), 354_958 // 24 + 1)[:354_958]
    p = mc.Plan("scview_leiden_r0.5", True, codes, [str(i) for i in range(24)], rec)
    p.sample = np.arange(29_984)
    monkeypatch.setattr(mc, "_sample_values", lambda adata, plan: 22_576_012)

    class Big:  # what sample_need reads of a large dataset
        n_vars, n_obs = 35_476, 354_958
        uns = {"scview_large": {}}

    monkeypatch.setattr("scview.core.large_mode.is_large", lambda obj: True)
    gb = mc.sample_need(Big(), p) / 2**30
    assert 1.54 * 1.1 <= gb <= 1.54 * 1.4, gb  # above the measured peak, with room, not far above
    est = mc.plan_seconds(Big(), p)
    assert abs(est - 66.9) <= 0.2 * 66.9, est


def test_a_sweep_resolution_of_a_dataset_over_the_cell_limit_is_sampled_too(monkeypatch):
    # The resolution-sweep panel and MCP send {resolution}: that plan ran on every cell (review of v1.05).
    a = _processed()
    monkeypatch.setattr(hs, "MAX_CELLS", 500)
    monkeypatch.setattr(mc, "SAMPLE_CELLS", 400)
    p = mc.plan(a, resolution=0.7)
    assert not p.exists and p.sample is not None and p.n_cells <= 400 and p.codes.size == a.n_obs
    assert mc.plan(a, resolution=0.7, for_save=True).sample is None  # a save merges labels only


async def test_a_sweep_resolution_of_a_large_dataset_is_checked_on_a_sample(client, dataset_manager, tmp_data_dir,
                                                                            monkeypatch):
    monkeypatch.setattr(mc, "SAMPLE_CELLS", 450)
    register(tmp_data_dir, "mcs", _large_counts(_processed()))
    info = (await client.get(f"{API}/datasets/mcs/clustering/merge-check", params={"resolution": 0.7})).json()
    assert info["available"] is True and info["reference_exists"] is False
    assert info["sample"] is not None and info["sample"]["n_cells"] <= 450
    r = await client.post(f"{API}/datasets/mcs/clustering/merge-check", json={"resolution": 0.7})
    assert r.status_code == 200, r.text
    events = _events(r.text)
    assert [e for e, _ in events][-2:] == ["result", "complete"], events[-1]
    assert events[0][1]["sample"] == info["sample"] and events[-2][1]["sample"]["n_cells"] == info["sample"]["n_cells"]
