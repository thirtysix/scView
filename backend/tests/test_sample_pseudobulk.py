"""Sample-level pseudobulk QC (core/sample_pseudobulk.py, GET /qc/pseudobulk): the
profiles, what drives each PC, outlier profiles, and the datasets it cannot serve."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import sample_pseudobulk as spb

API = "/api/v1"
N_GENES = 200


def _adata(n_donors: int = 6, cells: int = 30, outlier: str | None = "D4",
           tiny: str | None = "D5", seed: int = 0) -> ad.AnnData:
    """Donors x CTRL/STIM x two cell types, ``cells`` per donor x condition x type.
    STIM raises genes 0-19 fourfold; ``outlier``'s CTRL profile has genes 100-139
    raised tenfold; ``tiny``'s STIM profile has only 3 cells per type."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 1.0, N_GENES)
    donor_fx = {f"D{i}": rng.normal(0, 0.15, N_GENES) for i in range(n_donors)}
    rows, obs = [], []
    for i in range(n_donors):
        d = f"D{i}"
        for cond in ("CTRL", "STIM"):
            for typ in ("T", "Mono"):
                lam = base * np.exp(donor_fx[d])
                if cond == "STIM":
                    lam[:20] *= 4
                if d == outlier and cond == "CTRL":
                    lam[100:140] *= 10
                if typ == "Mono":
                    lam[40:60] *= 3
                n = 3 if (d == tiny and cond == "STIM") else cells
                for _ in range(n):
                    rows.append(rng.poisson(lam * rng.uniform(0.7, 1.3)))
                    obs.append({"donor": d, "stim": cond, "orig_ident": cond, "cell_type": typ,
                                "age": 30 + 5 * i, "site": "A" if i % 2 else "B"})
    counts = np.array(rows, dtype=np.float32)
    a = ad.AnnData(sp.csr_matrix(np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)),
                   obs=pd.DataFrame(obs))
    a.layers["counts"] = sp.csr_matrix(counts)
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = [f"G{i}" for i in range(N_GENES)]
    return a


def _assoc(r: dict, name: str) -> dict:
    return next(a for a in r["association"] if a["covariate"] == name)


def test_profiles_split_by_the_condition_the_donors_cross():
    r = spb.pseudobulk_qc(_adata())
    assert r["sample_column"] == "donor" and r["split_by"] == "stim"
    assert r["message"] is None and r["counts_source"] == "layers['counts']"
    assert len(r["profiles"]) == 11  # 12 donor x condition, minus the tiny one
    assert r["dropped"] == [{"sample": "D5", "split": "STIM", "n_cells": 6}]
    assert any("fewer than 10 cells" in n for n in r["notes"])
    assert r["n_genes"] == N_GENES or r["n_genes"] <= spb.N_TOP
    assert len(r["explained_variance"]) == spb.N_PCS


def test_the_condition_drives_pc1_and_duplicates_are_merged():
    r = spb.pseudobulk_qc(_adata(outlier=None))
    assert r["drivers"]["PC1"]["covariate"] == "stim"
    stim = _assoc(r, "stim")
    assert stim["same_as"] == ["orig_ident"]  # the same split under another name
    assert stim["pcs"][0]["r2"] > 0.9 and stim["pcs"][0]["p"] < 1e-4
    assert stim["pcs"][0]["p_rank"] is not None
    assert not any(a["covariate"] == "orig_ident" for a in r["association"])
    assert set(r["loadings"]["PC1"]["positive"]) <= {f"G{i}" for i in range(20)}
    # Donor-level covariates: a numeric age (Spearman), a categorical site, the donor.
    assert _assoc(r, "age")["kind"] == "numeric" and _assoc(r, "age")["test"] == "Spearman"
    assert _assoc(r, "site")["kind"] == "categorical"
    assert _assoc(r, "donor")["kind"] == "categorical"
    for name in ("n_cells", "log10 total counts", "median genes per cell"):
        assert _assoc(r, name)["kind"] == "numeric"
    assert not any(a["covariate"] == "cell_type" for a in r["association"])  # varies within


def _site_cohort(n_samples: int = 40, cells: int = 12, seed: int = 0) -> ad.AnnData:
    """``n_samples`` samples, one profile each, half from each of two sites (the site moves
    genes 0-59 threefold: PC1). Columns beside ``site``: ``stage_id`` with a value per pair
    of samples and ``visit_code`` with one per four, both nested in the site and saying
    nothing more."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(2.0, 1.0, N_GENES) + 1.0
    rows, obs = [], []
    for i in range(n_samples):
        site = "north" if i < n_samples // 2 else "south"
        lam = base * np.exp(rng.normal(0, 0.1, N_GENES))
        if site == "south":
            lam[:60] *= 3
        for _ in range(cells):
            rows.append(rng.poisson(lam))
            obs.append({"sample_id": f"S{i:02d}", "site": site, "stage_id": f"HsapDv:{i // 2:04d}",
                        "visit_code": f"V{i // 4:02d}"})
    counts = np.array(rows, dtype=np.float32)
    a = ad.AnnData(sp.csr_matrix(counts), obs=pd.DataFrame(obs))
    a.layers["counts"] = sp.csr_matrix(counts)
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.var_names = [f"G{i}" for i in range(N_GENES)]
    return a


def test_a_column_with_nearly_a_value_per_sample_is_not_what_a_pc_follows():
    """QA round 13 (143 samples of 3 sites): PC1's driver was a 46-level ontology-id column
    (R2 0.66, p 2e-9) over Site (R2 0.51, p 1e-22), because the highest raw R2 won and R2
    rises with the number of levels."""
    r = spb.pseudobulk_qc(_site_cohort(), sample_column="sample_id")
    assert len(r["profiles"]) == 40 and r["split_by"] is None
    site, stage, visit = (_assoc(r, n) for n in ("site", "stage_id", "visit_code"))
    s1, g1, v1 = site["pcs"][0], stage["pcs"][0], visit["pcs"][0]
    # Both finer columns contain the site, so their raw R2 is at least the site's, and both pass p < 0.05.
    assert g1["r2"] >= v1["r2"] >= s1["r2"] > 0.9 and g1["p"] < 0.05 and v1["p"] < 0.05
    # 20 levels over 40 profiles: an id. Shown with its numbers, never the driver.
    assert stage["id_like"] and not site["id_like"] and not visit["id_like"]
    # 10 levels: not an id, but its F-test p allows for the levels, and the site's is far smaller.
    assert s1["p"] < v1["p"]
    assert r["drivers"]["PC1"]["covariate"] == "site"
    assert r["drivers"]["PC1"]["r2"] == s1["r2"] and r["drivers"]["PC1"]["r2_adj"] == s1["r2_adj"]
    assert s1["r2_adj"] <= s1["r2"] and g1["r2_adj"] < g1["r2"]
    # Nearly as good as the driver: named beside it, the id-like column never.
    also = [a["covariate"] for a in r["drivers"]["PC1"]["also"]]
    assert "stage_id" not in also and len(also) <= spb.MAX_ALSO
    for d in r["drivers"].values():
        assert d is None or d["covariate"] != "stage_id"


def test_the_samples_of_paired_profiles_are_not_taken_for_an_id():
    # Donor x condition profiles: the donor column has a level per two profiles by design.
    r = spb.pseudobulk_qc(_adata(outlier=None, tiny=None))
    assert len(r["profiles"]) == 12 and not _assoc(r, "donor")["id_like"]
    assert r["drivers"]["PC1"]["covariate"] == "stim" and "also" in r["drivers"]["PC1"]


def test_adjusted_r2_takes_off_what_the_levels_reach_by_chance():
    assert spb._adjusted(0.6579, 143, 45) == pytest.approx(0.4992, abs=1e-3)  # the 46-level column of QA round 13
    assert spb._adjusted(0.5125, 143, 2) == pytest.approx(0.5055, abs=1e-3)  # Site, 3 levels
    assert spb._adjusted(0.9, 10, 9) is None  # no residual degrees of freedom


def test_an_outlier_profile_is_flagged_alone():
    r = spb.pseudobulk_qc(_adata())
    assert [o["id"] for o in r["outliers"]] == ["D4 | CTRL"]
    o = r["outliers"][0]
    assert o["distance"] > o["cutoff"] and "SDs from the others" in o["reason"]
    assert "condition's profiles" in r["outlier_rule"]
    flagged = {p["id"] for p in r["profiles"] if p["outlier"]}
    assert flagged == {"D4 | CTRL"}
    clean = spb.pseudobulk_qc(_adata(outlier=None))
    assert clean["outliers"] == []


def test_per_sample_profiles_and_one_cell_type():
    r = spb.pseudobulk_qc(_adata(tiny=None), split_by="")
    assert r["split_by"] is None and len(r["profiles"]) == 6
    assert not any(a["covariate"] == "donor" for a in r["association"])  # one profile each
    mono = spb.pseudobulk_qc(_adata(tiny=None), celltype_column="cell_type", celltype="Mono")
    assert mono["celltype"] == "Mono" and mono["n_cells_used"] == 6 * 2 * 30
    assert {lv["name"] for lv in mono["celltype_levels"]} == {"T", "Mono"}
    with pytest.raises(spb.SampleQcError, match="not a value"):
        spb.pseudobulk_qc(_adata(), celltype_column="cell_type", celltype="B")
    with pytest.raises(spb.SampleQcError, match="not found"):
        spb.pseudobulk_qc(_adata(), sample_column="nope")


def test_the_inferred_sex_is_a_covariate():
    calls = {f"D{i}": ("female" if i < 3 else "male") for i in range(6)}
    calls["D5"] = "ambiguous"
    r = spb.pseudobulk_qc(_adata(), sex_calls=calls)
    sex = next(c for c in r["covariates"] if c["name"] == "inferred sex")
    assert sex["derived"] and "unknown" in sex["values"]
    # One sex only: nothing to compare, so no covariate.
    r = spb.pseudobulk_qc(_adata(), sex_calls={f"D{i}": "female" for i in range(6)})
    assert not any(c["name"] == "inferred sex" for c in r["covariates"])


def test_what_it_cannot_serve_is_said_not_raised():
    a = _adata()
    no_samples = a.copy()
    no_samples.obs = no_samples.obs[["cell_type"]]
    r = spb.pseudobulk_qc(no_samples)
    assert r["sample_column"] is None and "No sample" in r["message"]
    no_counts = a.copy()
    del no_counts.layers["counts"]
    r = spb.pseudobulk_qc(no_counts)
    assert "raw counts" in r["message"] and r["profiles"] == []
    few = spb.pseudobulk_qc(_adata(n_donors=2, tiny=None))
    assert "a PCA needs" not in (few["message"] or "")  # 4 profiles: enough for a PCA
    assert any("Outliers need" in n for n in few["notes"])
    small = spb.pseudobulk_qc(_adata(n_donors=2, tiny=None), celltype_column="cell_type",
                              celltype="T", split_by="")
    assert small["message"] and "a PCA needs" in small["message"]


def test_a_categorical_covariate_with_nearly_a_level_per_profile_is_not_tested():
    cov = {"kind": "categorical", "values": ["a", "b", "c", "c"]}
    tests = spb._association(np.array([[1.0], [2.0], [3.0], [3.5]]), cov)
    assert tests[0]["r2"] is None and tests[0]["p"] is None


def _register(dm, adata, did: str = "ds") -> str:
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    adata.write_h5ad(d / "data.h5ad")
    return did


async def test_endpoint(client, dataset_manager):
    did = _register(dataset_manager, _adata(outlier=None))
    url = f"{API}/datasets/{did}/qc/pseudobulk"
    r = await client.get(url)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["split_by"] == "stim" and body["drivers"]["PC1"]["covariate"] == "stim"
    r = await client.get(url, params={"split_by": "", "celltype_column": "cell_type",
                                      "celltype": "T"})
    assert r.status_code == 200 and r.json()["split_by"] is None
    assert (await client.get(url, params={"celltype_column": "cell_type",
                                          "celltype": "B"})).status_code == 400
    assert (await client.get(url, params={"sample_column": "nope"})).status_code == 400
