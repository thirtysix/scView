"""Annotation cross-check (core/annotation_crosscheck.py): labellings small enough
that every ARI, mapping and agreement below is worked out by hand."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.core import annotation_crosscheck as xc


def _adata(**cols) -> ad.AnnData:
    n = len(next(iter(cols.values())))
    a = ad.AnnData(X=np.zeros((n, 2), dtype=np.float32))
    a.obs_names = [f"c{i}" for i in range(n)]
    for k, v in cols.items():
        a.obs[k] = pd.Categorical(v) if not isinstance(v, pd.Categorical) else v
    return a


REF = ["A"] * 4 + ["B"] * 4 + ["C"] * 2


def test_identical_columns_agree_on_everything():
    a = _adata(ref=REF, same=REF)
    out = xc.crosscheck(a, ["ref", "same"], "ref")
    assert out["pairwise"]["ari"]["ref"]["same"] == 1.0
    assert out["pairwise"]["ami"]["same"]["ref"] == 1.0
    assert out["mean_agreement"] == 1.0 and out["exact_name_agreement"] == 1.0
    assert out["agreement_counts"] == {"1": 10}
    assert out["consensus_counts"] == {"A": 4, "B": 4, "C": 2} and out["n_unresolved"] == 0
    assert out["reference_labels"] == ["A", "B", "C"]
    cmp = out["comparisons"]["same"]
    assert {k: v["status"] for k, v in cmp["best_match"].items()} == {"A": "stable", "B": "stable", "C": "stable"}
    assert cmp["best_match"]["C"]["jaccard"] == 1.0 and cmp["best_match"]["C"]["match"] == "C"
    assert cmp["exact_name"]["n_shared_labels"] == 3


def test_renamed_labels_agree_by_overlap_but_not_by_name():
    names = {"A": "Classical monocytes", "B": "Naive B", "C": "pDC"}
    a = _adata(ref=REF, other=[names[x] for x in REF])
    out = xc.crosscheck(a, ["ref", "other"], "ref")
    cmp = out["comparisons"]["other"]
    assert cmp["ari"] == 1.0 and out["pairwise"]["ari"]["other"]["ref"] == 1.0
    assert cmp["mapping"] == {v: {"to": k, "share": 1.0} for k, v in names.items()}
    assert out["mean_agreement"] == 1.0 and cmp["mapped_agreement"] == 1.0
    # No name in common: exact-name agreement is zero, however well they agree.
    assert out["exact_name_agreement"] == 0.0
    assert cmp["exact_name"] == {"n_shared_labels": 0, "shared_labels": [], "agreement": 0.0}
    assert out["labels"]["A"]["annotators"]["other"]["calls"] == [
        {"label": "Classical monocytes", "share": 1.0, "maps_to": "A"}]


def test_one_split_cluster():
    # Reference A (4 cells) and B (4); the other column splits A in two halves.
    a = _adata(ref=["A"] * 4 + ["B"] * 4, split=["A1", "A1", "A2", "A2"] + ["B"] * 4)
    out = xc.crosscheck(a, ["ref", "split"], "ref")
    cmp = out["comparisons"]["split"]
    # Pairs together in both: 1 + 1 + 6 = 8; rows 6 + 6 = 12, columns 1 + 1 + 6 = 8,
    # all pairs 28: ARI = (8 - 12*8/28) / ((12 + 8)/2 - 12*8/28) = 16/23.
    assert cmp["ari"] == pytest.approx(16 / 23, abs=1e-4)
    # Both halves map to A, so every cell agrees once mapped...
    assert cmp["mapping"]["A1"]["to"] == "A" and cmp["mapping"]["A2"]["to"] == "A"
    assert out["mean_agreement"] == 1.0
    # ...but only B's 4 of 8 cells carry the same name.
    assert cmp["exact_name"]["agreement"] == 0.5 and cmp["exact_name"]["shared_labels"] == ["B"]
    # A's best match holds 2 of its 4 cells (Jaccard 2/4) and is pure: it splits.
    assert cmp["best_match"]["A"]["jaccard"] == 0.5 and cmp["best_match"]["A"]["status"] == "splits"
    assert cmp["best_match"]["B"]["status"] == "stable"
    assert cmp["contingency"]["counts"]["A"] == {"A1": 2, "A2": 2}
    assert cmp["contingency"]["row_fraction"]["A"] == {"A1": 0.5, "A2": 0.5}
    assert "B" not in cmp["contingency"]["counts"]["A"]  # zeros are left out


def _three_way() -> ad.AnnData:
    """30 cells, 10 per reference label. Cell 0 (A): o1 says y (-> B), o2 says r (-> C):
    a three-way tie. Cell 1 (A): both say B's label: the consensus overrules A."""
    ref = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    o1 = ["x"] * 10 + ["y"] * 10 + ["z"] * 10
    o2 = ["p"] * 10 + ["q"] * 10 + ["r"] * 10
    o1[0], o2[0] = "y", "r"
    o1[1], o2[1] = "y", "q"
    return _adata(ref=ref, o1=o1, o2=o2)


def test_three_way_tie_is_unresolved_and_two_votes_overrule_the_reference():
    a = _three_way()
    out = xc.crosscheck(a, ["ref", "o1", "o2"], "ref")
    # y has 12 cells, 10 in B; r 11, 10 in C; q 11, 10 in B: majority mapping holds.
    assert out["comparisons"]["o1"]["mapping"]["y"] == {"to": "B", "share": round(10 / 12, 4)}
    assert out["comparisons"]["o2"]["mapping"]["r"]["to"] == "C"
    # Cells 0 and 1 agree with nobody; the other 28 fully.
    assert out["mean_agreement"] == round(28 / 30, 4)
    assert out["agreement_counts"] == {"0": 2, "1": 28}
    assert out["n_unresolved"] == 1
    assert out["consensus_counts"] == {"A": 8, "B": 11, "C": 10, "Unresolved": 1}
    lab = out["labels"]["A"]
    assert lab["n_cells"] == 10 and lab["mean_agreement"] == 0.8
    assert lab["annotators"]["o1"]["agreement"] == 0.8 and lab["disagreeing"] == []
    assert lab["annotators"]["o1"]["calls"][:2] == [
        {"label": "x", "share": 0.8, "maps_to": "A"}, {"label": "y", "share": 0.2, "maps_to": "B"}]
    assert out["labels"]["B"]["mean_agreement"] == 1.0
    # Every pair is in the matrix, both ways, keyed by name.
    assert set(out["pairwise"]["ari"]) == {"ref", "o1", "o2"}
    assert out["pairwise"]["ari"]["o1"]["o2"] == out["pairwise"]["ari"]["o2"]["o1"]


def test_two_columns_that_disagree_tie():
    # One cell where the other column's label maps elsewhere: 1 vote each.
    a = _adata(ref=["A"] * 3 + ["B"] * 3, other=["a", "a", "b", "b", "b", "b"])
    out = xc.crosscheck(a, ["ref", "other"])
    assert out["reference"] == "ref"  # the first column by default
    assert out["n_unresolved"] == 1 and out["consensus_counts"]["Unresolved"] == 1
    lab = out["labels"]["A"]
    assert lab["mean_agreement"] == round(2 / 3, 4)


def test_a_coarser_column_disagrees_on_the_smaller_part():
    # "T" covers CD4 (6) and CD8 (2): it maps to CD4, so CD8 cells disagree.
    a = _adata(ref=["CD4"] * 6 + ["CD8"] * 2 + ["B"] * 2, other=["T"] * 8 + ["B"] * 2)
    out = xc.crosscheck(a, ["ref", "other"], "ref")
    assert out["comparisons"]["other"]["mapping"]["T"] == {"to": "CD4", "share": 0.75}
    assert out["labels"]["CD8"]["mean_agreement"] == 0.0
    assert out["labels"]["CD8"]["disagreeing"] == ["other"]
    assert out["comparisons"]["other"]["best_match"]["CD8"]["status"] == "merges"


def test_missing_labels_are_left_out():
    ref = pd.Categorical(["A", "A", None, "B", "B", "B"])
    other = pd.Categorical(["a", None, "a", "b", "b", "b"])
    out = xc.crosscheck(_adata(ref=ref, other=other), ["ref", "other"], "ref")
    # Cell 1 has no other label, cell 2 no reference: 4 cells compared, all agree.
    assert out["n_compared"] == 4 and out["mean_agreement"] == 1.0
    assert out["comparisons"]["other"]["n_cells"] == 4


def test_label_names_normalise_case_spaces_plus_and_plural():
    n = xc.normalise_label
    assert n("CD4+ T cells") == n("cd4 T cell") == n("CD4_T_Cell")
    assert n("NK cells") == n("NK cell") and n("Classical monocytes") == n("classical Monocyte")
    assert n("Mast") != n("Mas") and n("glass") == "glass"
    assert n("B cells") != n("T cells")
    a = _adata(ref=["CD4+ T cells"] * 2 + ["B cells"] * 2, other=["cd4 T cell"] * 2 + ["B_cell"] * 2)
    assert xc.crosscheck(a, ["ref", "other"])["exact_name_agreement"] == 1.0


def test_requests_that_cannot_be_served_say_why():
    a = _adata(ref=REF, other=REF)
    a.obs["score"] = np.linspace(0, 1, a.n_obs)
    big = _adata(ref=[f"g{i}" for i in range(201)] + ["g0"], other=["x"] * 202)
    with pytest.raises(xc.CrosscheckError, match="numbers") as e:
        xc.crosscheck(a, ["ref", "score"])
    assert e.value.status == 400
    with pytest.raises(xc.CrosscheckError, match="201 labels"):
        xc.crosscheck(big, ["ref", "other"])
    with pytest.raises(xc.CrosscheckError, match="2 to 6"):
        xc.crosscheck(a, ["ref"])
    with pytest.raises(xc.CrosscheckError, match="2 to 6"):
        xc.crosscheck(a, ["ref", "ref"])
    with pytest.raises(xc.CrosscheckError, match="reference"):
        xc.crosscheck(a, ["ref", "other"], "nope")
    with pytest.raises(xc.CrosscheckError) as e:
        xc.crosscheck(a, ["ref", "missing"])
    assert e.value.status == 404


def test_string_and_bool_columns_count_as_labels():
    a = _adata(ref=REF)
    a.obs["text"] = np.array(REF, dtype=object)
    a.obs["flag"] = np.array([x == "A" for x in REF])
    out = xc.crosscheck(a, ["ref", "text", "flag"], "ref")
    assert out["comparisons"]["text"]["ari"] == 1.0
    assert out["comparisons"]["flag"]["mapping"]["True"]["to"] == "A"


def test_save_writes_consensus_and_agreement():
    a = _three_way()
    res = xc.save(a, ["ref", "o1", "o2"], "ref", "xc")
    assert res["columns"] == {"consensus": "xc_consensus", "agreement": "xc_agreement"}
    cons = a.obs["xc_consensus"]
    assert isinstance(cons.dtype, pd.CategoricalDtype)
    assert cons.iloc[0] == "Unresolved" and cons.iloc[1] == "B" and cons.iloc[2] == "A"
    assert list(cons.cat.categories) == ["A", "B", "C", "Unresolved"]
    agree = a.obs["xc_agreement"].to_numpy()
    assert agree.dtype == np.float32 and agree[0] == 0 and agree[1] == 0 and (agree[2:] == 1).all()
    assert json.loads(a.uns[xc.REGISTRY_KEY])["xc"]["reference"] == "ref"
    # Saving again under the same name replaces its own columns.
    xc.save(a, ["ref", "o1"], "ref", "xc")
    assert set(xc.info(a, None)["saved"]) == {"xc"}


def test_save_never_overwrites_a_column_it_did_not_write():
    a = _three_way()
    a.obs["mine_consensus"] = pd.Categorical(["x"] * a.n_obs)
    with pytest.raises(xc.CrosscheckError) as e:
        xc.save(a, ["ref", "o1"], "ref", "mine")
    assert e.value.status == 409 and "mine_agreement" not in a.obs.columns
    with pytest.raises(xc.CrosscheckError, match="letters"):
        xc.save(a, ["ref", "o1"], "ref", "bad name!")
    xc.save(a, ["ref", "o1"], "ref", "first")
    with pytest.raises(xc.CrosscheckError, match="compared"):
        xc.save(a, ["ref", "first_consensus"], "ref", "first")


def test_annotation_columns_are_found_by_what_made_them():
    a = _adata(cell_type_llm=REF, cell_type_ms=REF, cell_type_ct=REF, leiden=REF, other=REF)
    a.uns["cell_type_llm_llm_mapping"] = {"0": "A"}
    a.uns["cell_type_ms_markerscore_mapping"] = {"0": "A"}
    a.uns["gone_llm_mapping"] = {"0": "A"}  # its column was deleted
    a.uns["scview_celltypist"] = json.dumps({"cell_type_ct": {"model": "Immune_All_Low.pkl"}})
    found = xc.annotation_columns(a, "leiden")
    assert found == {"cell_type_ct": "CellTypist", "cell_type_llm": "LLM",
                     "cell_type_ms": "marker score", "leiden": "clustering"}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _save(dataset_manager, a: ad.AnnData) -> None:
    d = Path(dataset_manager.data_dir) / "uploads" / "ds"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": "ds", "name": "ds", "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")


async def test_endpoints_check_save_and_list(client, dataset_manager):
    a = _three_way()
    a.uns["o1_llm_mapping"] = {"0": "x"}
    _save(dataset_manager, a)
    url = "/api/v1/datasets/ds/annotation/crosscheck"
    info = (await client.get(url)).json()
    assert info["suggested"]["o1"] == "LLM" and info["max_columns"] == 6 and info["saved"] == {}

    r = await client.post(url, json={"columns": ["ref", "o1", "o2"], "reference": "ref"})
    assert r.status_code == 200, r.text
    assert r.json()["n_unresolved"] == 1 and r.json()["mean_agreement"] == round(28 / 30, 4)

    s = await client.post(f"{url}/save", json={"columns": ["ref", "o1", "o2"], "reference": "ref", "name": "xc"})
    assert s.status_code == 200, s.text
    saved = ad.read_h5ad(dataset_manager.derived_h5ad_path("ds", "data.h5ad"))
    assert saved.obs["xc_consensus"].iloc[0] == "Unresolved"
    assert float(saved.obs["xc_agreement"].iloc[2]) == 1.0
    obs = {c["name"]: c for c in (await client.get("/api/v1/datasets/ds")).json()["obs_columns"]}
    assert obs["xc_consensus"]["dtype"] == "category" and "xc_agreement" in obs
    assert set((await client.get(url)).json()["saved"]) == {"xc"}


async def test_endpoint_errors(client, dataset_manager):
    a = _three_way()
    a.obs["score"] = np.linspace(0, 1, a.n_obs)
    _save(dataset_manager, a)
    url = "/api/v1/datasets/ds/annotation/crosscheck"
    assert (await client.post(url, json={"columns": ["ref", "score"]})).status_code == 400
    assert (await client.post(url, json={"columns": ["ref"]})).status_code == 400
    assert (await client.post(url, json={"columns": ["ref", "nope"]})).status_code == 404
    assert (await client.post(f"{url}/save", json={"columns": ["ref", "o1"], "name": "a b"})).status_code == 400
    assert (await client.post("/api/v1/datasets/missing/annotation/crosscheck",
                              json={"columns": ["ref", "o1"]})).status_code == 404


def test_agreement_through_a_no_type_label_is_flagged():
    """QA round 10: the AI's "Low-quality cells" mapped onto Cancer Epithelial (most of its cells are
    cancer), so Cancer Epithelial read near-full agreement with nobody disagreeing."""
    ref = ["Cancer"] * 100 + ["Normal"] * 50
    ai = ["Low-quality cells"] * 68 + ["Luminal"] * 2 + ["Malignant"] * 30 + ["Luminal"] * 50
    ct = ["Lum"] * 100 + ["Lum2"] * 50
    out = xc.crosscheck(_adata(ref=ref, ai=ai, ct=ct), ["ref", "ai", "ct"], "ref")
    cancer = out["labels"]["Cancer"]
    assert cancer["annotators"]["ai"]["agreement"] == 0.98 and cancer["disagreeing"] == []
    assert cancer["annotators"]["ai"]["no_type_share"] == 0.68 and cancer["no_type"] == ["ai"]
    assert cancer["annotators"]["ct"]["no_type_share"] == 0.0
    calls = cancer["annotators"]["ai"]["calls"]
    assert calls[0] == {"label": "Low-quality cells", "share": 0.68, "maps_to": "Cancer", "no_type": True}
    assert "no_type" not in calls[1]
    assert out["labels"]["Normal"]["no_type"] == []
    assert "Low-quality cells" in out["no_type_note"]
    assert xc.is_no_type(" Unknown ") and not xc.is_no_type("Luminal")


def test_agreement_through_a_label_of_another_lineage_is_marked(monkeypatch):
    """QA round 13: the marker-score annotator's "T memory cells" mapped onto the authors' B_malignant (a
    one-donor B-cell clone) and read 0.998 agreement, as if it supported the label."""
    monkeypatch.setattr(xc, "_ontology", lambda: None)  # lineage from the words of the names
    ref = ["B_malignant"] * 100 + ["CD14_mono"] * 50 + ["T_CD4"] * 50
    ms = ["T memory cells"] * 100 + ["Monocytes"] * 50 + ["T cells"] * 50
    out = xc.crosscheck(_adata(ref=ref, ms=ms), ["ref", "ms"], "ref")
    mal = out["labels"]["B_malignant"]
    assert mal["annotators"]["ms"]["agreement"] == 1.0 and mal["lineage"] == "B cell"
    assert mal["other_lineage"] == ["ms"] and mal["annotators"]["ms"]["other_lineage_share"] == 1.0
    assert mal["annotators"]["ms"]["calls"][0]["other_lineage"] == "T cell"
    for same in ("CD14_mono", "T_CD4"):
        assert out["labels"][same]["other_lineage"] == []
        assert "other_lineage" not in out["labels"][same]["annotators"]["ms"]["calls"][0]
    assert "one of the two labels is wrong" in out["lineage_note"]


def test_a_label_s_lineage_from_the_ontology_else_from_its_words():
    from scview.core import cell_ontology as co

    for label, want in (("B_malignant", "B cell"), ("Plasma_cell_IgG", "B cell"), ("CD14_mono", "myeloid cell"),
                        ("pDC", "myeloid cell"), ("NK_16hi", "NK cell"), ("gdT", "T cell"), ("CD8.EM", "T cell"),
                        ("RBC", "erythroid cell"), ("Platelets", "megakaryocyte or platelet"),
                        ("T/NK cells", None), ("HSC", None), ("Unknown", None), ("Hepatocytes", None)):
        assert xc.lineage(label) == want, label
    index = co.Index({"CL:0000000": co.Term("CL:0000000", "cell", [], None, []),
                      "CL:0000084": co.Term("CL:0000084", "T cell", [], None, ["CL:0000000"]),
                      "CL:0000813": co.Term("CL:0000813", "memory T cell", [], None, ["CL:0000084"]),
                      "CL:0000182": co.Term("CL:0000182", "hepatocyte", [], None, ["CL:0000066"]),
                      "CL:0000066": co.Term("CL:0000066", "epithelial cell", [], None, ["CL:0000000"])})
    assert xc.lineage("memory T cell", index) == "T cell"
    assert xc.lineage("hepatocyte", index) == "epithelial cell"  # the ontology reaches past the words
    assert xc.lineage("B_malignant", index) == "B cell"  # no term: the words


async def test_a_backed_dataset_s_consensus_is_saved_without_reading_it_in(client, dataset_manager, monkeypatch):
    # The consensus goes to obs and uns only: the save copies a backed dataset's matrices as
    # they are (v0.93; it read the whole dataset in before).
    from tests.backed_saves import forbid_read_in, open_backed, saved_backed

    open_backed(monkeypatch)
    a = _three_way()
    a.X = np.arange(a.n_obs * a.n_vars, dtype=np.float32).reshape(a.n_obs, -1)
    _save(dataset_manager, a)
    assert (await dataset_manager.get_or_load_dataset("ds")).adata.isbacked
    forbid_read_in(monkeypatch)
    s = await client.post("/api/v1/datasets/ds/annotation/crosscheck/save",
                          json={"columns": ["ref", "o1", "o2"], "reference": "ref", "name": "xc"})
    assert s.status_code == 200, s.text
    saved = await saved_backed(dataset_manager, "ds", a, obs=["xc_consensus", "xc_agreement"])
    assert saved.obs["xc_consensus"].iloc[0] == "Unresolved"
