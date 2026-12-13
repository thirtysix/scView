"""Pseudobulk DE over ordered levels: the bend (quadratic) test beside the linear trend
(core/pseudobulk.py ``pseudobulk_trend(bend=True)``).

Reference numbers from ``fixtures/pseudobulk_trend/trend.R`` (bend.tsv: R limma 3.68.1 voom +
eBayes, edgeR 4.10.0 glmQLFit legacy=FALSE + glmQLFTest, coef "lev.Q") on the trend fixture's
20 pseudobulk samples (5 levels x 4 donors, a site per donor), and on its first three levels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scview.core import trend
from scview.core.pseudobulk import pseudobulk_trend
from tests.test_pseudobulk_trend import FIX, LEVELS, _adata, _levels


def _ref(method, scores, cov, k, coef):
    ref = pd.read_csv(FIX / "bend.tsv", sep="\t")
    ref = ref[(ref.method == method) & (ref.scores == scores) & (ref["cov"] == cov) & (ref.k == k)
              & (ref.coef == coef)]
    return ref.set_index("gene")


def _close(method, mine, theirs, *, stat=False):
    mine, theirs = np.asarray(mine, dtype=float), np.asarray(theirs, dtype=float)
    if method == "voom":
        assert mine == pytest.approx(theirs, rel=1e-6, abs=1e-9 if stat else 1e-14)
    elif stat:  # edgeR QL: to the precision of R's own moment approximation (test_pseudobulk_trend)
        assert mine == pytest.approx(theirs, rel=2e-3, abs=1e-6)
    else:
        d = np.abs(np.log10(mine) - np.log10(theirs))
        assert np.median(d) < 1e-4 and d.max() < 0.02


@pytest.mark.parametrize("method", ["voom", "edger_ql"])
@pytest.mark.parametrize("scores,cov,k", [
    (None, False, 5), (None, True, 5), ([0, 1, 2, 4, 8], False, 5), ([0, 1, 2, 4, 8], True, 5),
    (None, False, 3), (None, True, 3),
])
def test_bend_matches_r(method, scores, cov, k):
    a = _adata()
    levels = LEVELS[:k]
    ref = _ref(method, "rank" if scores is None else ",".join(map(str, scores)), cov, k, "lev.Q")
    res = pseudobulk_trend(a, _levels(a, levels), levels, a.obs["donor"], scores=scores, method=method,
                           donor_key="donor", covariates=a.obs[["site"]] if cov else None, bend=True)
    assert res.n_genes_tested == len(ref) == len(res.bend)
    got = pd.DataFrame([(g, *v) for g, v in res.bend.items()],
                       columns=["gene", "bend", "stat", "p", "padj"]).set_index("gene").loc[ref.index]
    # R's logFC is the .Q coefficient; scView's bend is the mid-range height over the end line.
    unit = trend.bend_unit(trend.level_scores(k, scores))
    tol = dict(rel=1e-6, abs=1e-9) if method == "voom" else dict(abs=2e-4)
    assert got["bend"].to_numpy() == pytest.approx(ref.logFC.to_numpy() * unit, **tol)
    _close(method, got["stat"], -ref.stat, stat=True)  # + = a peak: R's sign turned
    _close(method, got["p"], ref.p)
    _close(method, got["padj"], ref.padj)
    if k == 3:  # three levels: the linear term against R too (k = 5 is test_pseudobulk_trend's)
        lin = _ref(method, "rank", cov, 3, "lev.L")
        rows = pd.DataFrame(res.genes, columns=["gene", "lfc", "p", "padj"]).set_index("gene").loc[lin.index]
        x = trend.level_scores(3)
        tol = dict(rel=1e-6, abs=1e-9) if method == "voom" else dict(abs=2e-4)
        assert rows["lfc"].to_numpy() == pytest.approx(lin.logFC.to_numpy() / np.sqrt(((x - x.mean()) ** 2).sum()),
                                                       **tol)
        _close(method, rows["p"], lin.p)


@pytest.mark.parametrize("method", ["voom", "edger_ql"])
def test_linear_results_do_not_change(method):
    """The bend is a second test on the same fit: the linear rows, statistics, order and gene
    fates are exactly those of a linear-only run (1.1.0)."""
    a = _adata()
    kw = dict(scores=[0, 1, 2, 4, 8], method=method, covariates=a.obs[["site"]], genes=["G0", "G5"])
    lin = pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"], **kw)
    both = pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"], bend=True, **kw)
    assert lin.bend is None and both.bend is not None
    assert both.genes == lin.genes and both.stats == lin.stats
    assert both.design == lin.design and both.gene_filter == lin.gene_filter
    for x, y in zip(lin.asked_genes, both.asked_genes):
        assert {k: v for k, v in y.items() if not k.startswith("bend")} == x
    assert "bend" not in lin.asked_genes[0] and both.asked_genes[0]["bend_pval_adj"] == both.bend["G0"][3]


def test_bend_unit_is_the_mid_range_height_over_the_end_line():
    # three equal steps, means 0, 1, 0: the middle sits 1 above the line joining the ends
    x = trend.level_scores(3)
    q = trend.contr_poly(x)[:, 1]
    assert float(q @ np.array([0.0, 1.0, 0.0])) * trend.bend_unit(x) == pytest.approx(1.0)
    # any scores: level means x^2 put the mid-range (x_first + x_last) / 2 at (x_last - x_first)^2 / 4
    # below the chord, whatever the linear part
    for scores in ([0, 1, 2, 4, 8], [1, 2, 3, 4, 5, 6], [0.5, 1, 4]):
        x = trend.level_scores(len(scores), scores)
        Z = trend.contr_poly(x)
        means = x**2 + 3 * x - 2
        assert float(Z[:, 1] @ means) * trend.bend_unit(x) == pytest.approx(-((x[-1] - x[0]) ** 2) / 4)


@pytest.mark.parametrize("method", ["voom", "edger_ql"])
def test_planted_peak_is_a_positive_bend(method):
    a = _adata()
    X = a.X.toarray()
    mid = a.obs["level"].astype(str).isin(["L2", "L3", "L4"]).to_numpy()
    peak = [list(a.var_names).index(f"G{i}") for i in range(100, 110)]
    for j in peak:  # rise, then fall back: three times the counts on the middle levels
        X[mid, j] *= 3
    a.X = type(a.X)(X)
    res = pseudobulk_trend(a, _levels(a), LEVELS, a.obs["donor"], method=method, bend=True,
                           genes=["G100", "G0"])
    for i in range(100, 110):
        eff, stat, _p, q = res.bend[f"G{i}"]
        assert eff > 0.5 and stat > 0 and q < 0.05
    asked = {r["gene"]: r for r in res.asked_genes}
    assert asked["G100"]["bend"] == pytest.approx(res.bend["G100"][0])
    assert asked["G100"]["bend_pval_adj"] < 0.05
