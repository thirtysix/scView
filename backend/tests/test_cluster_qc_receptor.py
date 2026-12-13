"""Clusters led by immune receptor V genes (core/cluster_qc.py ``receptor_split`` / ``receptor_clone``).

QA round 13: default clustering of a B-cell subset split naive B cells by IG V gene and nothing
flagged it. A split when the clustering's variable genes held V genes; a clone when they did not,
or when the cluster is mostly one donor (QA-13's malignant B clone, 82.6% one donor)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.core import cluster_evidence, cluster_qc, marker_selection, provenance, receptor_genes
from scview.core.pipeline import PipelineParams, decide_clusters, run_pipeline

N = 120
GROUPS = ("0", "1", "2", "3", "4")
V = ["IGHV3-23", "IGKV3-15", "IGHV1-69", "TRBV20-1", "IGLV2-14"]


def _data(hv_v: bool, column: str = "scview_leiden_r0.5", donors: bool = False) -> ad.AnnData:
    """QC numbers in obs that flag nothing, genes G0..G9 plus the V genes, ``highly_variable`` holding
    the V genes or not, the grouping as scView's active clustering."""
    rng = np.random.default_rng(0)
    names = [f"G{i}" for i in range(10)] + V
    a = ad.AnnData(np.zeros((N * len(GROUPS), len(names)), dtype="float32"))
    a.var_names = names
    a.var["highly_variable"] = [True] * 10 + [hv_v] * len(V)
    lab = np.repeat(GROUPS, N)
    a.obs[column] = pd.Categorical(lab, categories=list(GROUPS))
    a.obs["n_genes_by_counts"] = rng.normal(2000, 100, a.n_obs)
    a.obs["total_counts"] = rng.normal(5000, 250, a.n_obs)
    a.obs["pct_counts_mt"] = rng.gamma(2.0, 1.5, a.n_obs)
    if donors:  # 6 donors; cluster 1 is 90% d0, who holds about a fifth of the cells
        d = rng.integers(1, 6, a.n_obs).astype(object)
        d[:] = [f"d{k}" for k in d]
        one = np.flatnonzero(lab == "1")
        d[one[: int(0.9 * N)]] = "d0"
        a.obs["donor_id"] = pd.Categorical(d)
    a.uns["scview_active_clustering"] = column
    return a


def _stub(monkeypatch, markers: dict[str, list[str]]):
    def fake(adata, column, *, n=25, **_k):
        return {g: v[:n] for g, v in markers.items()}
    monkeypatch.setattr(marker_selection, "group_markers", fake)


def _markers() -> dict[str, list[str]]:
    m = {g: [f"G{i}" for i in range(10)] for g in GROUPS}
    m["1"] = ["IGHV3-23", "G1", "IGKV3-15", "G2", "G3"]  # two V genes in the top 5: flagged
    m["2"] = ["IGHV1-69", "G1", "G2", "G3", "G4"]  # one: not
    m["3"] = ["G0", "G1", "G2", "G3", "G4", "TRBV20-1", "IGLV2-14"]  # 6th and 7th: not
    return m


def _rows(a, column="scview_leiden_r0.5"):
    return {c.group: c for c in cluster_qc.cluster_qc(a, column).clusters}


def test_v_genes_among_the_variable_genes_make_a_split(monkeypatch):
    _stub(monkeypatch, _markers())
    rows = _rows(_data(hv_v=True))
    assert rows["1"].flags == ["receptor_split"] and rows["1"].receptor_markers == ["IGHV3-23", "IGKV3-15"]
    assert rows["1"].reasons[0].startswith("Split by immune receptor V genes: receptor V genes lead its markers "
                                           "(IGHV3-23, IGKV3-15)")
    # One V gene leads cluster 2: a split too when V genes were variable genes (IGHV3-23 alone led a split
    # cluster of naive B cells in the Stephenson B-cell subset).
    assert rows["2"].flags == ["receptor_split"] and rows["2"].receptor_markers == ["IGHV1-69"]
    for g in "034":
        assert not {"receptor_split", "receptor_clone"} & set(rows[g].flags), g
    line = cluster_evidence.makeup_line(rows["1"])
    assert line is not None and line.fired and "Consider re-running with V genes left out" in line.text


def test_v_genes_left_out_of_the_variable_genes_make_a_clone(monkeypatch):
    _stub(monkeypatch, _markers())
    rows = _rows(_data(hv_v=False))
    assert rows["1"].flags == ["receptor_clone"]
    assert rows["1"].reasons[0].startswith("Clonal: receptor V genes lead its markers (IGHV3-23, IGKV3-15) "
                                           "although they were not among the variable genes")
    assert "expanded clone or clonal family" in cluster_evidence.makeup_line(rows["1"]).text
    # One V gene is not enough here: with V genes left out, a lambda cluster led by IGLC genes carries
    # one IGLV gene among its top markers.
    assert not {"receptor_split", "receptor_clone"} & set(rows["2"].flags)


def test_a_one_donor_cluster_led_by_v_genes_is_that_donors_clone(monkeypatch):
    # QA round 13 cluster 5: the author's B_malignant, 82.6% one donor; a split reading would be wrong.
    _stub(monkeypatch, _markers())
    rows = _rows(_data(hv_v=True, donors=True))
    assert "one_donor" in rows["1"].flags and "receptor_clone" in rows["1"].flags
    assert "receptor_split" not in rows["1"].flags
    assert any(r.startswith("Likely one donor's clone: receptor V genes lead its markers (IGHV3-23, IGKV3-15) "
                            "and 90% of its cells are from d0") for r in rows["1"].reasons)
    assert "likely that donor's expanded clone" in cluster_evidence.makeup_line(rows["1"]).text


def test_one_v_gene_marks_a_one_donor_cluster_as_a_clone(monkeypatch):
    # Stephenson B cells: the malignant clone (one donor) has one V gene in its top 5 (IGKV1D-8), in every arm.
    m = _markers()
    m["1"] = ["G5", "G6", "G7", "G8", "IGKV3-15"]
    _stub(monkeypatch, m)
    rows = _rows(_data(hv_v=False, donors=True))
    assert "one_donor" in rows["1"].flags and "receptor_clone" in rows["1"].flags
    assert rows["1"].receptor_markers == ["IGKV3-15"]
    assert any(r.startswith("Likely one donor's clone: a receptor V gene leads its markers (IGKV3-15)")
               for r in rows["1"].reasons)


def test_an_authors_grouping_is_read_as_clonal_not_as_a_split(monkeypatch):
    _stub(monkeypatch, _markers())
    a = _data(hv_v=True, column="author_cell_type")
    a.uns["scview_active_clustering"] = "scview_leiden_r0.5"
    rows = _rows(a, "author_cell_type")
    assert rows["1"].flags == ["receptor_clone"]
    assert rows["1"].reasons[0] == ("Clonal: receptor V genes lead its markers (IGHV3-23, IGKV3-15): many of its "
                                    "cells share a receptor, an expanded clone or clonal family.")


def test_ensembl_id_names_are_shown_by_symbol(monkeypatch):
    a = _data(hv_v=True)
    a.var["feature_name"] = list(a.var_names)
    ids = [f"ENSG{i:011d}" for i in range(a.n_vars)]
    a.var_names = ids
    m = _markers()
    m["1"] = [ids[10], "x", ids[11], "y", "z"]
    _stub(monkeypatch, m)
    rows = _rows(a)
    assert rows["1"].flags == ["receptor_split"] and rows["1"].receptor_markers == ["IGHV3-23", "IGKV3-15"]


def test_a_sub_clustering_reads_its_own_record(monkeypatch):
    _stub(monkeypatch, _markers())
    a = _data(hv_v=True, column="cl_sub")
    a.uns["scview_active_clustering"] = "scview_leiden_r0.5"
    provenance.record_step(a, step="subcluster", tool="t",
                           params={"column": "cl", "group": "B", "target": "cl_sub", "hvg_exclude_receptor": "vdj"})
    assert receptor_genes.clustered_on(a, "cl_sub") == "no"
    assert _rows(a, "cl_sub")["1"].flags == ["receptor_clone"]
    provenance.record_step(a, step="subcluster", tool="t", params={"column": "cl", "group": "B", "target": "cl_sub"})
    assert receptor_genes.clustered_on(a, "cl_sub") == "yes"  # recorded before the rule: V genes may be in
    assert _rows(a, "cl_sub")["1"].flags == ["receptor_split"]


def test_clustered_on_without_a_variable_gene_column_reads_the_record():
    a = _data(hv_v=True)
    del a.var["highly_variable"]
    assert receptor_genes.clustered_on(a, "scview_leiden_r0.5") == "unknown"
    provenance.record_step(a, step="highly_variable_genes", tool="t",
                           params={"hvg_exclude_receptor": "off", "receptor_genes_variable": 0})
    assert receptor_genes.clustered_on(a, "scview_leiden_r0.5") == "no"
    provenance.record_step(a, step="highly_variable_genes", tool="t", params={"n_top_genes": 2000})
    assert receptor_genes.clustered_on(a, "scview_leiden_r0.5") == "yes"


@pytest.mark.parametrize("flag", ["receptor_split", "receptor_clone"])
def test_receptor_flags_have_help_words_and_no_damage(flag):
    from scview.core import pipeline

    assert flag in cluster_qc.FLAG_HELP and flag in cluster_evidence.FLAG_WORDS
    assert flag not in pipeline._DAMAGE_FLAGS and flag not in pipeline._QC_NOTE_FLAGS


def test_the_annotator_still_asks_about_a_receptor_led_cluster(monkeypatch):
    _stub(monkeypatch, _markers())
    report = cluster_qc.cluster_qc(_data(hv_v=True), "scview_leiden_r0.5")
    decided, _ = decide_clusters(type("C", (), {"best": {}, "flagged": []})(), report, {g: ["X"] for g in GROUPS})
    assert decided == {}


def test_real_markers_of_a_v_gene_split(tmp_path):
    """End to end on stored markers: two groups of one type that differ only in V genes."""
    rng = np.random.default_rng(2)
    n = 150
    names = V + [f"G{i}" for i in range(60)]
    X = rng.poisson(1.0, (4 * n, len(names))).astype("float32")
    lab = np.repeat(["a", "b", "c", "d"], n)
    X[lab == "a", 0:2] += rng.poisson(20, ((lab == "a").sum(), 2))  # IGHV3-23 + IGKV3-15
    X[lab == "b", 2:4] += rng.poisson(20, ((lab == "b").sum(), 2))  # IGHV1-69 + TRBV20-1
    X[lab == "c", 10:20] += rng.poisson(8, ((lab == "c").sum(), 10))
    X[lab == "d", 30:40] += rng.poisson(8, ((lab == "d").sum(), 10))
    a = ad.AnnData(X)
    a.var_names = names
    a.obs["scview_leiden_r0.5"] = pd.Categorical(lab)
    a, res = run_pipeline(a, ["qc_metrics", "normalization", "log_transform", "highly_variable_genes",
                              "marker_genes"],
                          PipelineParams(n_top_genes=30, hvg_exclude_receptor="off",
                                         marker_columns=["scview_leiden_r0.5"]))
    assert res.errors == {}
    a.uns["scview_active_clustering"] = "scview_leiden_r0.5"
    rows = _rows(a)
    assert "receptor_split" in rows["a"].flags and "receptor_split" in rows["b"].flags
    assert not {"receptor_split", "receptor_clone"} & (set(rows["c"].flags) | set(rows["d"].flags))


@pytest.mark.parametrize("q", ["Are my B cell clusters split by V gene?", "why is cluster 4 led by IGHV3-23?",
                               "Is cluster 5 an expanded clone?", "which clusters are clonal",
                               "TRBV genes in the T cell clusters"])
def test_receptor_questions_route_to_the_qc_facet(q):
    from scview.core.rag.router import named_result_facets

    assert "qc" in named_result_facets(q), q
