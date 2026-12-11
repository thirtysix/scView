"""Copy-number endpoints (api/v1/cnv.py): info, streamed run + save, heatmap."""

from __future__ import annotations

import base64

import numpy as np

from scview.core import cnv, provenance
from tests.test_cnv import STEP, WINDOW, _tumour
from tests.test_hvg_sensitivity import _events, _register

API = "/api/v1"


async def _run(client, did, **body):
    body = {"reference_column": "cell_type", "reference_groups": ["T", "B"], "window": WINDOW,
            "step": STEP, **body}
    r = await client.post(f"{API}/datasets/{did}/cnv/run", json=body)
    return r


async def test_run_saves_the_profile_and_it_is_served(client, dataset_manager):
    a = _tumour()
    did = _register(dataset_manager, a, "cn")
    info = (await client.get(f"{API}/datasets/{did}/cnv")).json()
    assert info["available"] is False and info["running"] is False
    assert info["runnable"]["ok"] is True and info["runnable"]["genome"] == "human"
    assert info["runnable"]["n_placed"] == a.n_vars  # chrX kept; none of its genes on Y or MT
    assert info["defaults"]["window"] == cnv.DEFAULT_WINDOW and info["estimate"]["need_bytes"] > 0
    assert info["estimate"]["level"] in ("fits", "tight", "wont_fit", "unknown")

    r = await _run(client, did)
    assert r.status_code == 200, r.text
    events = _events(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and kinds[-2:] == ["result", "complete"] and "progress" in kinds
    start = events[0][1]
    assert start["n_cells"] == a.n_obs and start["reference_groups"] == ["T", "B"]
    assert start["n_reference_cells"] == 240 and start["source"] == "log-normalised .raw"
    result = events[-2][1]
    assert result["available"] is True and any(c["rule"] == "ratio" for c in result["clusters"])

    # Saved: the dataset reopens with the result; X_cnv is not offered as an embedding.
    dataset_manager.evict(did)
    ds = (await client.get(f"{API}/datasets/{did}")).json()
    assert cnv.OBSM_KEY not in ds["available_embeddings"]
    adata = (await dataset_manager.get_or_load_dataset(did)).adata
    assert adata.obsm[cnv.OBSM_KEY].shape[0] == a.n_obs
    assert {cnv.SCORE_COL, cnv.CLUSTER_COL} <= set(adata.obs.columns)
    assert provenance.read_provenance(adata)["history"][-1]["step"] == "cnv"

    info = (await client.get(f"{API}/datasets/{did}/cnv?groupby=cell_type")).json()
    rows = {g["group"]: g for g in info["by_group"]["groups"]}
    assert rows["Epi"]["ratio"] > 3 and rows["B"]["reference"] is True

    h = (await client.get(f"{API}/datasets/{did}/cnv/heatmap?max_cells=150")).json()
    codes = np.frombuffer(base64.b64decode(h["values"]), dtype=np.int8)
    assert codes.size == h["n_rows"] * h["n_cols"] and h["n_rows"] <= 170
    assert h["column"] == "cell_type"


async def test_bad_requests_and_heatmap_before_a_run(client, dataset_manager):
    did = _register(dataset_manager, _tumour(n_t=40, n_b=40, n_epi=40), "cb")
    r = await _run(client, did, reference_groups=["nope"])
    assert r.status_code == 400 and "Not in 'cell_type'" in r.json()["detail"]
    r = await client.post(f"{API}/datasets/{did}/cnv/run", json={"reference_column": "cell_type",
                                                                  "reference_groups": []})
    assert r.status_code == 422
    r = await client.get(f"{API}/datasets/{did}/cnv/heatmap")
    assert r.status_code == 404 and "run it first" in r.json()["detail"]
    r = await client.get(f"{API}/datasets/missing/cnv")
    assert r.status_code == 404


async def test_a_run_already_streaming_is_refused(client, dataset_manager):
    from scview.api.v1 import cnv as cnv_api

    did = _register(dataset_manager, _tumour(n_t=40, n_b=40, n_epi=40), "cr")
    cnv_api._running.add(did)
    try:
        assert (await client.get(f"{API}/datasets/{did}/cnv")).json()["running"] is True
        r = await _run(client, did)
        assert r.status_code == 409
    finally:
        cnv_api._running.discard(did)


async def test_a_backed_dataset_s_result_is_saved_without_reading_it_in(client, dataset_manager, monkeypatch):
    # QA round 10 (100,064 x 28,523 at 6 GB): the save read the whole dataset in for a result
    # that goes to obs, obsm and uns only, 2.7 -> 5.4 GB at the save, and its reopen was refused.
    import anndata as ad

    from scview.core import anndata_adaptor

    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    a = _tumour()
    did = _register(dataset_manager, a, "cnb")
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked

    def no_read_in(self):
        raise AssertionError("the dataset was read into memory")

    monkeypatch.setattr(anndata_adaptor.AnnDataAdaptor, "to_memory", no_read_in)
    r = await _run(client, did)
    assert r.status_code == 200, r.text
    kinds = [e for e, _ in _events(r.text)]
    assert kinds[-2:] == ["result", "complete"], r.text[-400:]

    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    assert adaptor.adata.obsm[cnv.OBSM_KEY].shape[0] == a.n_obs and cnv.SCORE_COL in adaptor.adata.obs
    saved = ad.read_h5ad(adaptor.h5ad_path)
    dense = getattr(saved.X, "toarray", lambda: saved.X)()
    assert np.array_equal(dense, getattr(a.X, "toarray", lambda: a.X)())  # the matrix copied as it was


async def test_the_call_needs_tumour_context_and_the_user_can_give_it(client, dataset_manager):
    # QA round 11 (v0.94): a liver with no cancer had 25,386 cells called CNV-high.
    a = _tumour()  # no disease metadata
    did = _register(dataset_manager, a, "cnt")
    r = await _run(client, did)
    result = _events(r.text)[-2][1]
    assert result["call"]["tumour"] is False and result["call"]["clusters"] == []
    assert result["tumour"]["why"] == "the dataset's metadata names no tumour"
    assert {c["status"] for c in result["clusters"]} == {"candidate", "none"}
    adata = (await dataset_manager.get_or_load_dataset(did)).adata
    assert cnv.CALL_COL not in adata.obs.columns

    # Said: the cells come from a tumour. Called without a rerun, and saved
    r = await client.post(f"{API}/datasets/{did}/cnv/call", json={"tumour": True})
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["tumour"] == {"tumour": True, "said": True, "why": "you said these cells come from a tumour"}
    assert {c["cluster"] for c in s["clusters"] if c["status"] == "called"} == set(s["call"]["candidates"])
    dataset_manager.evict(did)
    adata = (await dataset_manager.get_or_load_dataset(did)).adata
    epi = (adata.obs["cell_type"] == "Epi").to_numpy()
    assert (adata.obs[cnv.CALL_COL].astype(str).to_numpy()[epi] == cnv.CALL_HIGH).all()
    assert provenance.read_provenance(adata)["history"][-1]["step"] == "cnv_call"
    info = (await client.get(f"{API}/datasets/{did}/cnv")).json()
    assert info["tumour"]["said"] is True and info["call"]["n_cells"] == int(epi.sum())

    # A run told up front
    did2 = _register(dataset_manager, _tumour(n_t=40, n_b=40, n_epi=40), "cnt2")
    result = _events((await _run(client, did2, tumour=True)).text)[-2][1]
    assert result["call"]["tumour"] is True and result["call"]["clusters"]

    r = await client.post(f"{API}/datasets/{_register(dataset_manager, _tumour(n_t=40, n_b=40, n_epi=40), 'cnt3')}"
                          "/cnv/call", json={"tumour": True})
    assert r.status_code == 404 and "run it first" in r.json()["detail"]


async def test_the_card_shows_the_estimate_the_run_reserves(client, dataset_manager, monkeypatch):
    # QA round 11: the card counted every placed gene (4.29 GB), the run its kept genes and
    # their windows (1.5 GB): two numbers for one run. Both now come from cnv.need_estimate.
    a = _tumour()
    did = _register(dataset_manager, a, "cn_est")
    est = (await client.get(f"{API}/datasets/{did}/cnv")).json()["estimate"]
    asked = []
    real = dataset_manager.reserve

    async def spy(dataset_id, need, *args, **kw):
        if str(kw.get("what", "")).startswith("Copy number"):
            asked.append(need)
        return await real(dataset_id, need, *args, **kw)

    monkeypatch.setattr(dataset_manager, "reserve", spy)
    r = await client.post(f"{API}/datasets/{did}/cnv/run",
                          json={"reference_column": "cell_type", "reference_groups": ["T", "B"]})
    assert r.status_code == 200, r.text
    start = _events(r.text)[0][1]
    assert asked == [est["need_bytes"]]
    assert est["n_windows"] == start["n_windows"] and est["n_genes"] == start["n_genes"]


async def test_a_long_clustering_part_keeps_reporting(client, dataset_manager, monkeypatch):
    """QA round 12: the stream sent nothing for 400 s while the profiles were clustered. While a
    part runs, its progress event is sent again with the time so far, and watchdog warnings are
    sent when they are made, not when the part ends."""
    import time

    from scview.api.v1 import cnv as cnv_api
    from scview.core import leiden

    real = leiden.labels

    def slow(*args, **kwargs):
        time.sleep(0.6)
        return real(*args, **kwargs)

    monkeypatch.setattr(leiden, "labels", slow)
    monkeypatch.setattr(cnv_api, "TICK_SECONDS", 0.1)
    did = _register(dataset_manager, _tumour(), "cnp")
    r = await _run(client, did)
    assert r.status_code == 200, r.text
    events = _events(r.text)
    assert [e for e, _ in events][-2:] == ["result", "complete"]
    progress = [d for e, d in events if e == "progress"]
    parts = [d.get("part") for d in progress if d["stage"] == "clusters"]
    assert [p for i, p in enumerate(parts) if i == 0 or parts[i - 1] != p] == ["pca", "neighbours", "leiden"]
    waiting = [d for d in progress if d.get("part") == "leiden"]
    assert len(waiting) >= 3  # the part's own event, then one per tick while it ran
    secs = [d["elapsed_s"] for d in waiting]
    assert secs == sorted(secs) and secs[-1] - secs[0] >= 0.3
    assert all((d["part_index"], d["parts"], d["done"]) == (3, 3, d["total"]) for d in waiting)
    all_secs = [d["elapsed_s"] for d in progress]
    assert all_secs == sorted(all_secs)  # a repeated event never runs behind the one after it
