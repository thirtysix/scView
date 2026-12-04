"""Spot composition endpoints (api/v1/spot_deconvolution.py): info, reference check,
streamed fit + save, the tissue overlay values, the self-check."""

from __future__ import annotations

import numpy as np

from scview.core import provenance, results_store
from scview.core import spot_deconvolution as sd
from tests.test_hvg_sensitivity import _events, _register
from tests.test_spot_deconvolution import TYPES, _profiles, _reference, _spots, _thin_rows

API = "/api/v1"


def _pair(dm, tag: str = "") -> tuple[str, str]:
    prof = _profiles()
    ref = _reference(prof)
    ref.obs["n_counts"] = np.asarray(ref.X.sum(axis=1)).ravel()
    spots, _ = _spots(prof, n=100)
    spots.obs["leiden"] = np.where(np.arange(spots.n_obs) < 50, "0", "1")
    spots.uns["scview_active_clustering"] = "leiden"
    return _register(dm, ref, f"sref{tag}"), _register(dm, spots, f"spots{tag}")


async def _post(client, did, path, **body):
    r = await client.post(f"{API}/datasets/{did}/spot-deconvolution/{path}", json=body)
    assert r.status_code == 200, r.text
    return _events(r.text)


async def test_reference_check_counts_genes_the_fit_matches_through_ids(client, dataset_manager):
    """A reference indexed by Ensembl ids with a dataset of symbols: none by name, all by the fit's own match."""
    prof = _profiles()
    spots, _ = _spots(prof, n=100)
    ref = _reference(prof, names=list(spots.var_names))
    spots.var["gene_ids"] = [f"ENSG{i:011d}" for i in range(spots.n_vars)]
    ref.var_names = spots.var["gene_ids"].to_numpy()
    ref.obs["n_counts"] = np.asarray(ref.X.sum(axis=1)).ravel()
    rid, did = _register(dataset_manager, ref, "sref_ids"), _register(dataset_manager, spots, "spots_ids")
    chk = (await client.get(f"{API}/datasets/{did}/spot-deconvolution/reference/{rid}")).json()
    assert chk["shared_genes_by_name"] == 0
    assert chk["shared_genes"] == spots.n_vars and chk["shared_genes_via"] == "this dataset by its var 'gene_ids'"


async def test_reference_check_then_run_saves_and_serves_the_shares(client, dataset_manager):
    ref, did = _pair(dataset_manager)
    info = (await client.get(f"{API}/datasets/{did}/spot-deconvolution")).json()
    assert info["available"] is True and info["saved"] is None and info["running"] is False
    assert info["methods"] == list(sd.METHODS) and info["min_type_cells"] == sd.MIN_TYPE_CELLS

    chk = (await client.get(f"{API}/datasets/{did}/spot-deconvolution/reference/{ref}")).json()
    assert chk["ok"] is True and chk["n_cells"] == 240 and chk["celltype_column"] == "cell_type"
    assert {t["type"] for t in chk["types"]} == set(TYPES) and chk["n_small"] == 0
    assert chk["shared_genes_by_name"] == 400 and chk["estimate"]["peak_bytes"] > 0
    assert chk["shared_genes"] == 400 and chk["shared_genes_via"] is None
    assert chk["estimate"]["seconds"] > 0 and chk["estimate"]["note"].startswith("about")

    events = await _post(client, did, "run-stream", reference_id=ref, celltype_column="cell_type")
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and kinds[-2:] == ["result", "complete"], events[-1]
    steps = {d.get("step") for e, d in events if e == "progress"}
    assert steps >= {"read", "prepared", "genes", "platform", "baseline", "sigma", "table", "fit"}
    res = events[-2][1]
    assert res["types"] == sorted(TYPES, key=str.lower) and res["method"] == "rctd"
    assert res["cluster_column"] == "leiden" and set(res["clusters"]["rna"]) == {"0", "1"}
    assert res["n_fitted"] == 100 and res["reference"]["id"] == ref and 0.1 <= res["s_e"] <= 0.5

    # Saved: the dataset reopens with the arrays, the columns, the summary and the step.
    dataset_manager.evict(did)
    adata = (await dataset_manager.get_or_load_dataset(did)).adata
    assert adata.obsm[sd.OBSM_RNA].shape == (100, 4) and sd.OBS_TOP in adata.obs.columns
    step = provenance.read_provenance(adata)["history"][-1]
    assert step["step"] == sd.STEP and step["params"]["reference_id"] == ref
    assert sd.STEP in results_store.ADDITIVE_STEPS
    info = (await client.get(f"{API}/datasets/{did}/spot-deconvolution")).json()
    assert info["saved"]["result_id"] == res["result_id"]
    assert [e["kind"] for e in results_store.entries(did)].count(sd.KIND) == 1

    r = await client.get(f"{API}/datasets/{did}/spot-deconvolution/share", params={"type": "B"})
    assert r.status_code == 200
    vals = r.json()["values"]
    assert len(vals) == 100 and all(0 <= v <= 1 for v in vals)
    k = res["types"].index("B")
    assert np.allclose(vals, adata.obsm[sd.OBSM_RNA][:, k], atol=1e-4)
    r = await client.get(f"{API}/datasets/{did}/spot-deconvolution/share", params={"type": "B", "kind": "cell"})
    assert np.allclose(r.json()["values"], adata.obsm[sd.OBSM_CELLS][:, k], atol=1e-4)
    r = await client.get(f"{API}/datasets/{did}/spot-deconvolution/share", params={"type": "Nope"})
    assert r.status_code == 404
    # The reference is untouched.
    ref_adata = (await dataset_manager.get_or_load_dataset(ref)).adata
    assert sd.STEP not in [h["step"] for h in provenance.read_provenance(ref_adata)["history"]]


async def test_refusals(client, dataset_manager):
    ref, did = _pair(dataset_manager, "x")
    path = f"{API}/datasets/{did}/spot-deconvolution"
    r = await client.post(f"{path}/run-stream", json={"reference_id": did, "celltype_column": "cell_type"})
    assert r.status_code == 400
    r = await client.post(f"{path}/run-stream", json={"reference_id": "missing", "celltype_column": "x"})
    assert r.status_code == 404
    r = await client.post(f"{path}/run-stream", json={"reference_id": ref, "celltype_column": "cell_type",
                                                      "method": "magic"})
    assert r.status_code == 422
    events = await _post(client, did, "run-stream", reference_id=ref, celltype_column="n_counts")
    assert events[-1][0] == "error" and "numbers" in events[-1][1]["error"]
    assert (await client.get(f"{path}/reference/{did}")).status_code == 400
    assert (await client.get(f"{path}/reference/missing")).status_code == 404
    assert (await client.get(f"{path}/share", params={"type": "B"})).status_code == 404
    assert (await client.get(f"{path}/check")).status_code == 404
    # A dataset of cells, not spots: explained, and the run refused.
    prof = _profiles()
    cells = _reference(prof, seed=3)
    cid = _register(dataset_manager, cells, "cellsx")
    info = (await client.get(f"{API}/datasets/{cid}/spot-deconvolution")).json()
    assert info["available"] is False and "needs Visium spots" in info["reason"]
    r = await client.post(f"{API}/datasets/{cid}/spot-deconvolution/run-stream",
                          json={"reference_id": ref, "celltype_column": "cell_type"})
    assert r.status_code == 422 and "needs Visium spots" in r.json()["detail"]


async def test_a_reference_with_small_types_flags_them(client, dataset_manager):
    prof = _profiles()
    ref = _reference(prof)
    ref = ref[np.r_[0:180, 180:190]].copy()  # Stroma: 10 cells
    rid = _register(dataset_manager, ref, "srefsmall")
    spots, _ = _spots(prof, n=60)
    did = _register(dataset_manager, spots, "spotssmall")
    chk = (await client.get(f"{API}/datasets/{did}/spot-deconvolution/reference/{rid}",
                            params={"celltype_column": "cell_type"})).json()
    small = [t for t in chk["types"] if t["small"]]
    assert chk["n_small"] == 1 and small == [{"type": "Stroma", "n_cells": 10, "small": True}]


async def test_self_check_streams_and_is_kept(client, dataset_manager, monkeypatch):
    monkeypatch.setattr(sd, "CHECK_SPOTS", 80)
    monkeypatch.setattr(sd, "CHECK_DEPTHS", (5000,))
    ref, did = _pair(dataset_manager, "c")
    url = f"{API}/datasets/{did}/spot-deconvolution/check"
    assert (await client.get(url)).status_code == 404
    got = await client.get(url, params={"allow_empty": True})
    assert got.status_code == 200 and got.json() is None
    events = await _post(client, did, "check-stream", reference_id=ref, celltype_column="cell_type")
    assert events[-2][0] == "result" and events[-1][0] == "complete", events[-1]
    res = events[-2][1]
    assert {r["method"] for r in res["runs"]} == set(sd.METHODS) and res["n_spots"] == 80
    got = (await client.get(f"{API}/datasets/{did}/spot-deconvolution/check")).json()
    assert got["id"] == res["id"]
    # Nothing saved in the dataset.
    adata = (await dataset_manager.get_or_load_dataset(did)).adata
    assert sd.OBSM_RNA not in adata.obsm


def test_the_guessed_column_is_one_the_fit_accepts():
    import pandas as pd

    from scview.api.v1.spot_deconvolution import _guess_column
    from scview.core import spot_deconvolution as sd

    n_fine = sd.MAX_TYPES + 4  # a lymphoid atlas: 'PrelimCellType' 54 types, 'Subset' 34
    fine = [f"t{i}" for i in range(n_fine) for _ in range(sd.MIN_TYPE_CELLS)]
    coarse = [f"c{i % 4}" for i in range(len(fine))]
    obs = pd.DataFrame({"Donor": [f"d{i % 3}" for i in range(len(fine))], "PrelimCellType": fine, "Subset": coarse})
    cols = [{"column": c, "n_labels": int(obs[c].nunique())} for c in obs.columns]
    assert _guess_column(obs, cols) == "Subset"
    assert _guess_column(obs[["Donor", "PrelimCellType"]], cols[:2]) == "PrelimCellType"  # refused later, named so
    assert _guess_column(obs[["Donor"]], cols[:1]) == "Donor"


async def test_the_floor_is_a_run_parameter_with_its_default_and_counts_in_the_info(client, dataset_manager):
    prof = _profiles()
    ref = _reference(prof)
    spots, _ = _spots(prof, n=60)
    _thin_rows(spots, range(5))  # about 55 counts: under the spot default of 100
    rid = _register(dataset_manager, ref, "sreffloor")
    did = _register(dataset_manager, spots, "spotsfloor")
    info = (await client.get(f"{API}/datasets/{did}/spot-deconvolution")).json()
    assert info["min_umi_default"] == sd.MIN_SPOT_UMI and info["min_umi_range"] == [1, 10_000]
    counts = info["counts"]
    assert counts["n"] == 60 and counts["below"][100] == 5 and counts["below"][71] == 5 and counts["below"][40] == 0
    assert counts["median"] > 100 and counts["limit"] == 1000 and len(counts["below"]) == 1001

    res = await _post(client, did, "run-stream", reference_id=rid, celltype_column="cell_type", min_umi=40)
    assert res[0][1]["min_umi"] == 40
    body = res[-2][1]
    assert body["min_umi"] == 40 and body["n_skipped"] == 0 and body["n_fitted"] == 60
    res = await _post(client, did, "run-stream", reference_id=rid, celltype_column="cell_type", method="nnls")
    body = res[-2][1]
    assert body["min_umi"] == 100 and body["n_skipped"] == 5
    assert any("5 spots with fewer than 100 counts were not fitted" in n for n in body["notes"])
    for bad in (0, 10_001, "x"):
        r = await client.post(f"{API}/datasets/{did}/spot-deconvolution/run-stream",
                              json={"reference_id": rid, "celltype_column": "cell_type", "min_umi": bad})
        assert r.status_code == 422
    # Bins of 8 um take the smaller default.
    bins, _ = _spots(prof, n=20)
    for lib in bins.uns["spatial"]:
        bins.uns["spatial"][lib]["scalefactors"]["bin_size_um"] = 8.0
    bins.uns["scview_spatial"] = {"technology": "visium_hd", "unit": "bin", "bin_size_um": 8.0}
    bid = _register(dataset_manager, bins, "binsfloor")
    info = (await client.get(f"{API}/datasets/{bid}/spot-deconvolution")).json()
    assert info["min_umi_default"] == sd.bin_min_umi(8.0) == 25
    # A dataset of cells has no default and no counts (it cannot be fitted).
    cid = _register(dataset_manager, _reference(prof, seed=4), "cellsfloor")
    info = (await client.get(f"{API}/datasets/{cid}/spot-deconvolution")).json()
    assert info["available"] is False and info["min_umi_default"] is None and info["counts"] is None


async def test_a_backed_dataset_s_shares_are_saved_without_reading_it_in(client, dataset_manager, monkeypatch):
    # The fit goes to obs, obsm and uns only: the save copies a backed dataset's matrices as they
    # are (v0.93; it read the whole dataset in before).
    from tests.backed_saves import forbid_read_in, open_backed, saved_backed

    open_backed(monkeypatch)
    prof = _profiles()
    ref = _reference(prof)
    ref.obs["n_counts"] = np.asarray(ref.X.sum(axis=1)).ravel()
    spots, _ = _spots(prof, n=100)
    rid, did = _register(dataset_manager, ref, "srefb"), _register(dataset_manager, spots, "spotsb")
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked
    forbid_read_in(monkeypatch)
    events = await _post(client, did, "run-stream", reference_id=rid, celltype_column="cell_type")
    assert [e for e, _ in events][-2:] == ["result", "complete"], events[-1]
    saved = await saved_backed(dataset_manager, did, spots, obs=[sd.OBS_TOP, sd.OBS_TOP_SHARE],
                               obsm=[sd.OBSM_RNA, sd.OBSM_CELLS], uns=[sd.UNS_KEY])
    assert provenance.read_provenance(saved)["history"][-1]["step"] == sd.STEP
