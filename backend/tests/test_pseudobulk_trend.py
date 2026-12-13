"""Pseudobulk DE over ordered levels: a linear trend (core/pseudobulk.py ``pseudobulk_trend``,
``POST /de/trend``).

Reference numbers from ``fixtures/pseudobulk_trend/trend.R`` (R limma 3.68.1 voom + eBayes,
edgeR 4.x glmQLFit legacy=FALSE + glmQLFTest) on the same 20 pseudobulk samples: 5 ordered
levels x 4 donors, a site per donor, the genes scView's filter keeps; the ``.L`` term of an
ordered factor (``contr.poly``, with scores where given)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import trend
from scview.core.pseudobulk import PseudobulkError, pseudobulk_de, pseudobulk_trend

FIX = Path(__file__).parent / "fixtures" / "pseudobulk_trend"
LEVELS = ["L1", "L2", "L3", "L4", "L5"]
CELLS = 10  # per sample: the first holds the sample's counts, so the sums are the table's


def _adata() -> ad.AnnData:
    counts = pd.read_csv(FIX / "counts.tsv", sep="\t", index_col=0)
    meta = pd.read_csv(FIX / "samples.tsv", sep="\t").set_index("sample")
    X = np.zeros((len(counts) * CELLS, counts.shape[1]))
    X[::CELLS] = counts.to_numpy()
    obs = meta.loc[np.repeat(counts.index, CELLS)].reset_index()
    obs.index = [f"c{i}" for i in range(len(obs))]
    a = ad.AnnData(X=sp.csr_matrix(X), obs=obs.astype("category"))
    a.var_names = list(counts.columns)
    return a


def _levels(a, order=LEVELS):
    at = {lv: i for i, lv in enumerate(order)}
    return a.obs["level"].astype(str).map(lambda v: at.get(v, -1)).to_numpy()


def _ref(method, scores, cov):
    ref = pd.read_csv(FIX / "trend.tsv", sep="\t")
    ref = ref[(ref.method == method) & (ref.scores == scores) & (ref["cov"] == cov)]
    return ref.set_index("gene")


@pytest.mark.parametrize("method", ["voom", "edger_ql"])
@pytest.mark.parametrize("scores", [None, [0, 1, 2, 4, 8]])
@pytest.mark.parametrize("cov", [False, True])
def test_trend_matches_r(method, scores, cov):
    a = _adata()
    ref = _ref(method, "rank" if scores is None else ",".join(map(str, scores)), cov)
    res = pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"], scores=scores, method=method,
                           donor_key="donor", covariates=a.obs[["site"]] if cov else None)
    assert res.n_genes_tested == len(ref) == len(res.genes)
    assert res.n_samples == {lv: 4 for lv in LEVELS} and not res.paired
    got = pd.DataFrame(res.genes, columns=["gene", "lfc", "p", "padj"]).set_index("gene").loc[ref.index]
    # R's logFC is the .L coefficient; scView's is per level step: x / ||scores - mean||.
    x = trend.level_scores(5, scores)
    unit = 1 / np.sqrt(((x - x.mean()) ** 2).sum())
    stat = np.array([res.stats[g] for g in ref.index])
    if method == "voom":
        assert got["lfc"].to_numpy() == pytest.approx(ref.logFC.to_numpy() * unit, rel=1e-6, abs=1e-9)
        assert got["p"].to_numpy() == pytest.approx(ref.p.to_numpy(), rel=1e-6, abs=1e-14)
        assert got["padj"].to_numpy() == pytest.approx(ref.padj.to_numpy(), rel=1e-6, abs=1e-14)
        assert stat == pytest.approx(ref.stat.to_numpy(), rel=1e-6)
    else:  # edgeR QL: to the precision of R's own moment approximation, as test_edger_ql.py
        assert got["lfc"].to_numpy() == pytest.approx(ref.logFC.to_numpy() * unit, abs=2e-4)
        for mine, theirs in ((got["p"], ref.p), (got["padj"], ref.padj)):
            d = np.abs(np.log10(mine.to_numpy()) - np.log10(theirs.to_numpy()))
            assert np.median(d) < 1e-4 and d.max() < 0.02
        assert stat == pytest.approx(ref.stat.to_numpy(), rel=2e-3, abs=1e-6)
    assert res.design == ("~site + " if cov else "~") + "L1 < L2 < L3 < L4 < L5 (ordered)"


def test_planted_genes_and_order():
    a = _adata()
    res = pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"])
    by = {g: (lfc, q) for g, lfc, _p, q in res.genes}
    assert all(by[f"G{i}"][0] > 0.2 and by[f"G{i}"][1] < 0.05 for i in range(10))  # planted rise
    assert all(by[f"G{i}"][0] < -0.2 and by[f"G{i}"][1] < 0.05 for i in range(20, 30))  # planted fall
    rev = pseudobulk_trend(a, _levels(a, LEVELS[::-1]), LEVELS[::-1], a.obs["donor"])
    back = {g: lfc for g, lfc, _p, _q in rev.genes}
    assert back["G0"] == pytest.approx(-by["G0"][0], rel=1e-9)


def test_filter_uses_the_smallest_level_and_names_it():
    a = _adata()
    res = pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"], genes=["G0", "nope"])
    assert "smallest level" in res.gene_filter["rule"] and "at least 4 of the 20" in res.gene_filter["rule"]
    asked = {r["gene"]: r for r in res.asked_genes}
    assert asked["G0"]["status"] == "tested" and set(asked["G0"]["counts"]) == set(LEVELS)
    assert asked["nope"]["status"] == "not_found"


@pytest.mark.parametrize("kw,msg", [
    ({"method": "deseq2"}, "DESeq2 does not take it"),
    ({"method": "voombygroup"}, "voomByGroup does not take it"),
    ({"scores": [1, 2]}, "one score per level"),
])
def test_refusals(kw, msg):
    a = _adata()
    with pytest.raises(PseudobulkError, match=msg):
        pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"], **kw)


def test_a_short_level_is_named():
    a = _adata()
    lv = _levels(a)
    lv[(a.obs["donor"].astype(str).isin(["donor1", "donor2", "donor3"])).to_numpy()] = -1
    with pytest.raises(PseudobulkError, match="at least 2 donors on every level.*L1: 1"):
        pseudobulk_trend(a, lv, LEVELS, a.obs["donor"])
    with pytest.raises(PseudobulkError, match="at least 3 ordered levels"):
        pseudobulk_trend(a, _levels(a, LEVELS[:2]), LEVELS[:2], a.obs["donor"])


def test_two_group_test_unchanged_by_the_generalised_helpers():
    """pseudobulk_de shares the covariate design and gene fates with the trend: L1 vs L5 as before."""
    a = _adata()
    keep = a.obs["level"].astype(str).isin(["L1", "L5"]).to_numpy()
    sub = a[keep].copy()
    res = pseudobulk_de(sub, (sub.obs["level"] == "L5").to_numpy(), sub.obs["donor"], label_a="L5",
                        label_b="L1", genes=["G0"])
    assert res.asked_genes[0]["status"] == "tested" and set(res.asked_genes[0]["counts"]) == {"L5", "L1"}
    assert "smaller side" in res.gene_filter["rule"]
    with pytest.raises(PseudobulkError, match="confounded with the condition.*L5: siteA"):
        sub.obs["batch"] = pd.Categorical(np.where(sub.obs["level"] == "L5", "siteA", "siteB"))
        pseudobulk_de(sub, (sub.obs["level"] == "L5").to_numpy(), sub.obs["donor"], label_a="L5",
                      label_b="L1", covariates=sub.obs[["batch"]])
