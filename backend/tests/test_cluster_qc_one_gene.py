"""Clusters set apart by one gene alone (core/cluster_qc.py ``one_gene``).

QA round 14 (355k-cell DOGMA-seq PBMC, nuclei-like, Leiden 0.5 in large mode): 11 of 24 clusters were T
cells each led by one gene detected in ~100% of the cluster and ~2% of the rest (DIRC3 100% / 1.6%), the
T-cell genes all T clusters share next (runner-up / leader 0.18-0.36). Cluster QC flagged none of them.
A plasma-cell cluster led by JCHAIN (97% / 1.6%) has TXNDC5 and MZB1 close behind it: not flagged."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from scview.core import cluster_evidence, cluster_qc
from scview.core.uns_keys import markers_key

N = 120
GROUPS = ("0", "1", "2", "3", "4", "5")
GENES = [f"G{i}" for i in range(8)] + ["GENE1", "JCHAIN", "MZB1", "TXNDC5", "GENE3", "GENE4", "GENE5"]

# (in, out) per group for the genes that lead it; every other gene 0.3 / 0.3
DETECTION = {
    "1": {"GENE1": (1.0, 0.016), "G1": (0.65, 0.36), "G2": (0.62, 0.34)},  # QA-14 cluster 12
    "2": {"JCHAIN": (0.97, 0.016), "TXNDC5": (0.96, 0.015), "MZB1": (0.89, 0.005)},  # plasma cells
    "3": {"GENE3": (0.52, 0.037), "G3": (0.53, 0.058)},  # in half its cells: not near-universal
    "4": {"GENE4": (1.0, 0.25), "G4": (0.7, 0.3)},  # common elsewhere too
    "5": {"GENE5": (0.95, 0.05), "G5": (0.75, 0.1)},  # a runner-up more than half the leader's gap
}


def _data(column: str = "scview_leiden_r0.5", markers: bool = True) -> ad.AnnData:
    """QC numbers in obs that flag nothing; stored markers with pts / pts_rest as scanpy writes them."""
    rng = np.random.default_rng(0)
    a = ad.AnnData(np.zeros((N * len(GROUPS), len(GENES)), dtype="float32"))
    a.var_names = GENES
    a.var["highly_variable"] = [g != "JCHAIN" for g in GENES]
    a.obs[column] = pd.Categorical(np.repeat(GROUPS, N), categories=list(GROUPS))
    a.obs["n_genes_by_counts"] = rng.normal(2000, 100, a.n_obs)
    a.obs["total_counts"] = rng.normal(5000, 250, a.n_obs)
    a.obs["pct_counts_mt"] = rng.gamma(2.0, 1.5, a.n_obs)
    a.uns["scview_active_clustering"] = column
    if not markers:
        return a
    pts = pd.DataFrame(0.3, index=GENES, columns=list(GROUPS))
    rest = pts.copy()
    for g, genes in DETECTION.items():
        for gene, (i, o) in genes.items():
            pts.loc[gene, g], rest.loc[gene, g] = i, o
    order = {g: sorted(GENES, key=lambda x: -(pts.loc[x, g] - rest.loc[x, g])) for g in GROUPS}

    def rec(values):
        return np.rec.fromarrays([np.asarray(values[g]) for g in GROUPS], names=list(GROUPS))

    a.uns[markers_key(column)] = {
        "params": {"groupby": column, "method": "wilcoxon"},
        "names": rec({g: np.array(order[g], dtype=object) for g in GROUPS}),
        "logfoldchanges": rec({g: np.full(len(GENES), 1.0, dtype="float32") for g in GROUPS}),
        "pvals_adj": rec({g: np.full(len(GENES), 1e-5) for g in GROUPS}),
        "pts": pts, "pts_rest": rest,
    }
    return a


def _rows(a, column="scview_leiden_r0.5"):
    return {c.group: c for c in cluster_qc.cluster_qc(a, column).clusters}


def test_a_cluster_set_apart_by_one_gene_is_flagged_and_a_plasma_cluster_is_not():
    rows = _rows(_data())
    one = rows["1"]
    assert one.flags == ["one_gene"]
    assert one.one_gene == "GENE1" and one.one_gene_detection == [1.0, 0.016]
    assert one.one_gene_next == "G1" and one.one_gene_next_detection == [0.65, 0.36]
    assert one.reasons[0].startswith(
        "One gene sets it apart: GENE1 is detected in 100% of its cells and 1.6% of the other cells, and no other "
        "gene comes close (next: G1, 65% vs 36%). GENE1 was one of the variable genes the clustering used.")
    assert "merge check" in one.reasons[0]
    for g in "02345":
        assert "one_gene" not in rows[g].flags, (g, rows[g].reasons)
    line = cluster_evidence.makeup_line(one)
    assert line is not None and line.fired and "GENE1: 100% of its cells, 1.6% of the others" in line.text
    assert "merge check" in cluster_qc.FLAG_HELP["one_gene"]


def test_the_reason_leaves_out_the_variable_genes_when_the_gene_was_not_one():
    a = _data()
    a.var["highly_variable"] = False
    assert "variable genes" not in _rows(a)["1"].reasons[0]
    del a.var["highly_variable"]
    assert _rows(a)["1"].flags == ["one_gene"]


def test_no_markers_no_flag():
    rows = _rows(_data(markers=False))
    assert not any("one_gene" in r.flags for r in rows.values())


def test_share_text_keeps_a_decimal_where_it_matters():
    assert [cluster_qc.share_text(v) for v in (0.016, 0.099, 0.52, 0.997, 1.0)] == \
        ["1.6%", "9.9%", "52%", "99.7%", "100%"]
