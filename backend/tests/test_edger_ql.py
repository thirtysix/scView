"""edgeR v4 quasi-likelihood (core/edger_ql.py) against R edgeR 5.0.0 / limma 4.0.1.

The reference numbers in ``fixtures/edger_ql/`` come from ``fixtures/edger_ql/edger_ql.R``
(glmQLFit legacy=FALSE + glmQLFTest on simulated counts): two groups 4 v 4 with genes silent in
one group, very low counts 3 v 3, a paired design (4 donors x 2 conditions) and a group +
continuous covariate design testing the covariate; robust=TRUE fits of three of them and of a
case with hypervariable and nearly constant genes; a Milo-like case (neighbourhood counts, 117 of
400 with no cell of one condition, plain and robust). Regenerated with edgeR 5.0.0 / limma 4.0.1, whose
robust prior takes each gene's outlier chance from the robust fit (limma 3.68 used the plain one).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, special

from scview.core import edger_ql as eq
from scview.core import voom

FIX = Path(__file__).parent / "fixtures" / "edger_ql"
CASES = ("two_group", "low", "paired", "covariate", "outliers", "milo_like", "milo_paired")
# milo_paired: 1e-4, the width of Brent's tolerance (1e-5 on psi^(1/4)). Its likelihood has steps where a
# diverging row takes one more iteration, so rounding moves the last trial points. 5.7e-2 before v1.07.
PSI_RTOL = {"milo_paired": 1e-4}


def _case(name: str):
    data = name.replace("_robust", "")
    C = np.loadtxt(FIX / f"{data}.counts.tsv").T  # samples x genes
    X = np.loadtxt(FIX / f"{data}.design.tsv")
    genes = np.genfromtxt(FIX / f"{name}.genes.tsv", names=True, delimiter="\t")
    with open(FIX / f"{name}.fit.tsv") as f:
        keys = f.readline().rstrip("\n").split("\t")
        vals = f.readline().rstrip("\n").split("\t")
    fit = dict(zip(keys, vals))
    return C, X, genes, fit


@pytest.fixture(scope="module", params=CASES)
def case(request):
    C, X, genes, fit = _case(request.param)
    res = eq.glm_ql(C, X, int(fit["coef"]) - 1)
    return request.param, res, genes, fit


def _dlog10p(a, b):
    return np.abs(np.log10(np.maximum(a, 1e-300)) - np.log10(np.maximum(b, 1e-300)))


def test_matches_r_hyperparameters(case):
    name, res, genes, fit = case
    nf = np.array([float(v) for v in fit["norm_factors"].split(",")])
    np.testing.assert_allclose(res.norm_factors, nf, rtol=1e-12)
    np.testing.assert_allclose(res.AveLogCPM, genes["AveLogCPM"], rtol=0, atol=1e-9)
    assert res.dispersion == pytest.approx(float(fit["dispersion"]), rel=PSI_RTOL.get(name, 1e-7))
    assert res.average_ql_dispersion == pytest.approx(float(fit["average_ql"]), rel=1e-3)
    assert res.df_prior == pytest.approx(genes["df_prior"][0], rel=5e-3)
    np.testing.assert_allclose(res.s2_prior, genes["s2_prior"], rtol=2e-3)


def test_matches_r_tests(case):
    name, res, genes, fit = case
    reg = genes["df_residual_adj"] > 0.5  # leaves out genes fitted by diverging coefficients
    np.testing.assert_allclose(res.df_resid[reg], genes["df_residual_adj"][reg], rtol=2e-3)
    np.testing.assert_allclose(res.deviance_adj[reg], genes["deviance_adj"][reg], rtol=5e-3, atol=1e-6)
    np.testing.assert_allclose(res.logFC[reg], genes["logFC"][reg], rtol=0, atol=2e-4)
    d = _dlog10p(res.pvalue, genes["PValue"])
    assert np.median(d) < 1e-4
    assert np.max(d) < 0.02
    assert np.mean((res.pvalue < 0.05) == (genes["PValue"] < 0.05)) > 0.99
    assert np.mean((res.padj < 0.05) == (genes["FDR"] < 0.05)) > 0.99


def test_two_group_close_to_r():
    """The one-way case agrees to the precision of R's own moment approximation."""
    C, X, genes, fit = _case("two_group")
    res = eq.glm_ql(C, X, 1)
    d = _dlog10p(res.pvalue, genes["PValue"])
    assert np.median(d) < 5e-5
    assert np.max(d) < 1e-2
    np.testing.assert_allclose(res.F, genes["F"], rtol=2e-3, atol=1e-6)


ROBUST = ("two_group_robust", "paired_robust", "covariate_robust", "outliers_robust", "milo_like_robust",
          "milo_paired_robust")


@pytest.mark.parametrize("name", ROBUST)
def test_robust_matches_r(name):
    """glmQLFit(robust = TRUE): the robust prior, a smaller prior df for the same outlier genes as
    R's, and the tests."""
    C, X, genes, fit = _case(name)
    res = eq.glm_ql(C, X, int(fit["coef"]) - 1, robust=True)
    assert np.shape(res.df_prior) == (C.shape[1],)
    # 6e-3, was 5e-3: limma 4.0.1 takes the outlier chance from the robust fit, which makes an outlier's
    # df more sensitive to its s2. Measured: two_group_robust gene 126 at 5.45e-3 from an s2 7.8e-4 off
    # R's (the adjusted deviance); fed R's own s2 the prior matches to 1e-10 (test below).
    np.testing.assert_allclose(res.df_prior, genes["df_prior"], rtol=6e-3)
    np.testing.assert_allclose(res.s2_prior, genes["s2_prior"], rtol=2e-3)
    np.testing.assert_allclose(res.s2_post, genes["s2_post"], rtol=5e-3)
    top = genes["df_prior"].max()
    r_out = genes["df_prior"] < top * (1 - 1e-6)
    assert ((res.df_prior < res.df_prior.max() * (1 - 1e-6)) == r_out).all()
    d = _dlog10p(res.pvalue, genes["PValue"])
    assert np.median(d) < 1e-4
    assert np.max(d) < 0.02
    assert np.mean((res.padj < 0.05) == (genes["FDR"] < 0.05)) > 0.99


@pytest.mark.parametrize("name", [*CASES, "paired_robust", "milo_paired_robust"])
def test_prior_trend_on_r_inputs(name):
    """Fed edgeR 5.0.0's own adjusted deviances and df, the prior's trend is limma's (1e-5: the
    fixture's digits). milo_paired was 1e-2 off, by an amount that changed with the CPU: with span 1
    the lowess window reached the rows of no weight or not by the rounding of a sum."""
    _C, _X, genes, _fit = _case(name)
    df = genes["df_residual_adj"]
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.where(df < eq._EB_MIN_DF, 0.0, genes["deviance_adj"] / df)
    f = eq.fit_f_dist_robust_unequal_df if name.endswith("_robust") else eq.fit_f_dist_unequal_df
    np.testing.assert_allclose(f(s2, df, genes["AveLogCPM"])[0], genes["s2_prior"], rtol=1e-5)


def _cap_cases() -> dict[str, np.ndarray]:
    t = np.genfromtxt(FIX / "unequal_df_cap.tsv", names=True, dtype=None, encoding="utf-8")
    return {str(c): t[t["case"] == c] for c in np.unique(t["case"])}


@pytest.mark.parametrize("case", ["cov_60_0.76", "nocov_60_0.76", "pwwide_60_0", "robust_60_0.76", "robust_60_0.9"])
def test_prior_with_most_values_without_df(case):
    """The trend's weights stay within 1e-8 to 100 times their 75% quantile, so with over 75% of the values
    left out (Milo, most neighbourhoods in one condition) the rest weigh the same: limma 4.0.1's scale and
    df. The scale was up to 2.4 times limma's here before v1.09. Without a covariate nothing is bounded."""
    t = _cap_cases()[case]
    cov = None if case.startswith("nocov") else t["cov"]
    if case.startswith("robust"):
        scale, d0, each = eq.fit_f_dist_robust_unequal_df(t["x"], t["df"], cov)
        if np.isfinite(t["shr"]).all():
            np.testing.assert_allclose(each, t["shr"], rtol=1e-4)
    else:
        scale, d0 = eq.fit_f_dist_unequal_df(t["x"], t["df"], cov, prior_weights=t["pw"])
    np.testing.assert_allclose(scale, t["scale"], rtol=1e-4)
    assert d0 == pytest.approx(t["df2"][0], rel=1e-4)


def test_weighted_lowess_span_1_takes_every_point(monkeypatch):
    """Zero-weight points beyond the last weighted one widen the window, whatever the weights' sum rounds to."""
    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(0, 10, 60))
    y = np.sin(x) + rng.normal(0, 0.1, 60)
    for scale in (1.0, 0.1, 1 / 3, 1e-3):
        w = np.where(x > 7, 0.0, rng.uniform(0.1, 1, 60)) * scale
        h = np.maximum(x - x[0], x[-1] - x)[:, None]
        tw = (1 - (np.abs(x[None] - x[:, None]) / h) ** 3).clip(0) ** 3 * w
        want = []
        for i in range(60):
            b = np.polyfit(x, y, 1, w=np.sqrt(tw[i]))
            want.append(np.polyval(b, x[i]))
        np.testing.assert_allclose(eq.weighted_lowess(x, y, w, 1.0, 0.0), want, rtol=1e-7, atol=1e-8)
        with monkeypatch.context() as m:
            m.setattr(eq, "_KERNELS", {})
            np.testing.assert_allclose(eq.weighted_lowess(x, y, w, 1.0, 0.0), want, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("name", ["two_group_robust", "outliers_robust", "milo_like_robust"])
def test_robust_prior_on_r_inputs(name):
    """Fed edgeR 5.0.0's own adjusted deviances and df (one-way designs), the robust prior is limma
    4.0.1's to round-off: any wider gap in test_robust_matches_r comes from the deviances."""
    _C, _X, genes, _fit = _case(name)
    s2 = genes["deviance_adj"] / genes["df_residual_adj"]
    scale, _df2, each = eq.fit_f_dist_robust_unequal_df(s2, genes["df_residual_adj"], genes["AveLogCPM"])
    np.testing.assert_allclose(scale, genes["s2_prior"], rtol=1e-9)
    np.testing.assert_allclose(each, genes["df_prior"], rtol=1e-9)


def test_diverging_rows_stop_where_edger_stops():
    """A neighbourhood with no cell of one condition: its coefficient diverges, and the ~1e-7 fitted cells
    left in that condition depend only on the path of the iterations. They are the ones edgeR's
    mglmLevenberg leaves (the Cox-Reid common dispersion takes the log of this number)."""
    C, X, _g, _f = _case("milo_paired")
    left = np.genfromtxt(FIX / "milo_paired.left.tsv", names=True)["left"]
    b = X[:, -1] == 1
    _beta, mu = eq.glm_fit(C, X, np.log(C.sum(axis=1)), 0.05)
    ours = np.where(C[~b].sum(axis=0) == 0, mu[~b].sum(axis=0), mu[b].sum(axis=0))
    empty = np.isfinite(left)
    assert empty.sum() == 72 and left[empty].max() < 1e-6
    np.testing.assert_allclose(ours[empty], left[empty], rtol=1e-4)


@pytest.mark.parametrize("maxit", [1, 2, 3, 4, 5, 6, 200])
def test_retried_steps_follow_edger(maxit):
    """Counts whose first Fisher steps overshoot: mglmLevenberg's fitted means after each iteration, which pin
    how fast the damping grows on a retry and that it is kept, not cut, after an iteration that needed one."""
    t = np.genfromtxt(FIX / "levenberg.tsv", names=True)
    t = t[t["maxit"] == maxit]
    Y = np.array([[r[f"y{i}"] for i in range(1, 9)] for r in t]).T
    R = np.array([[r[f"mu{i}"] for i in range(1, 9)] for r in t]).T
    X = np.loadtxt(FIX / "milo_paired.design.tsv")  # the same 4 donors x 2 conditions
    lib = np.array([300, 2000, 900, 5000, 1500, 400, 7000, 1000.0])
    _beta, mu = eq.glm_fit(Y, X, np.log(lib), 0.05, maxit=maxit)
    np.testing.assert_allclose(mu, R, rtol=1e-4)


def test_robust_changes_the_outlier_case():
    """On the case with hypervariable genes the robust prior df is larger for the bulk of genes and
    smaller for the outliers than the plain one."""
    C, X, _g, _f = _case("outliers")
    plain = eq.glm_ql(C, X, 1)
    rob = eq.glm_ql(C, X, 1, robust=True)
    assert np.median(rob.df_prior) > plain.df_prior
    assert rob.df_prior.min() < plain.df_prior


def test_fit_f_dist_robust_matches_limma():
    """limma's fitFDistUnequalDF1(robust = TRUE) on scaled F draws (fixtures/edger_ql/fitf_robust.tsv):
    outliers on both sides, df below 0.01, and a case with no outlier (the plain fit back)."""
    t = np.genfromtxt(FIX / "fitf_robust.tsv", names=True, delimiter="\t")
    for c in np.unique(t["case"]):
        g = t[t["case"] == c]
        scale, df2, shrunk = eq.fit_f_dist_robust_unequal_df(g["x"], g["df1"], g["cov"])
        np.testing.assert_allclose(scale, g["scale"], rtol=1e-7)
        assert df2 == pytest.approx(g["df2"][0], rel=1e-7)
        np.testing.assert_allclose(shrunk, g["shrunk"], rtol=1e-7)
    plain = t[t["case"] == 3]
    s0, d0 = eq.fit_f_dist_unequal_df(plain["x"], plain["df1"], plain["cov"])
    _s, _d, shrunk = eq.fit_f_dist_robust_unequal_df(plain["x"], plain["df1"], plain["cov"])
    assert (shrunk == d0).all()


def test_prior_weights_of_one_change_nothing():
    rng = np.random.default_rng(3)
    x = rng.f(4, 20, 200)
    d = rng.uniform(1, 8, 200)
    cov = rng.normal(size=200)
    a = eq.fit_f_dist_unequal_df(x, d, cov)
    b = eq.fit_f_dist_unequal_df(x, d, cov, prior_weights=np.ones(200))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_rejects_bad_designs():
    C, X, _g, _f = _case("two_group")
    with pytest.raises(ValueError):
        eq.glm_ql(C, X[:, :1], 0)
    with pytest.raises(ValueError):
        eq.glm_ql(C, np.column_stack([X, X[:, 1]]), 1)
    with pytest.raises(ValueError):
        eq.glm_ql(C[:5], X, 1)


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


def test_brent_min_finds_the_minimum():
    f = lambda x: (x - 0.3141) ** 2 + 0.1 * np.cos(5 * x)  # noqa: E731
    x = eq.brent_min(f, 0.0, 1.0, 1e-10)
    ref = optimize.minimize_scalar(f, bounds=(0, 1), method="bounded", options={"xatol": 1e-12}).x
    assert x == pytest.approx(ref, abs=1e-8)


def test_tmm_factors_equal_voom():
    rng = np.random.default_rng(3)
    for _ in range(5):
        C = np.round(rng.negative_binomial(5, 0.3, (6, 500)) * rng.uniform(0.5, 2, (6, 1)))
        lib = C.sum(axis=1)
        np.testing.assert_allclose(eq.tmm_factors(C, lib), voom.norm_factors(C, "TMM", lib), rtol=1e-14)


def _brute_moments(m, phi):
    r = 1 / phi
    y = np.arange(0, int(m + 40 * np.sqrt(m * (1 + phi * m)) + 60 * (1 + phi * m) + 50), dtype=float)
    p = np.exp(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
               + r * np.log(r / (r + m)) + y * np.log(m / (r + m)))
    d = eq.unit_deviance(y, m, phi)
    E = (p * d).sum() / p.sum()
    return E, (p * (d - E) ** 2).sum() / p.sum()


@pytest.mark.parametrize("phi", [0.01, 0.2, 2.0])
def test_deviance_moments_against_brute_force(phi):
    ms = np.array([1e-4, 0.03, 0.7, 4.0, 60.0, 900.0, 7000.0])
    E, V = eq.deviance_moments(ms, phi)
    for i, m in enumerate(ms):
        Eb, Vb = _brute_moments(m, phi)
        assert E[i] == pytest.approx(Eb, rel=2e-5)
        assert V[i] == pytest.approx(Vb, rel=2e-5)
    k, s = eq.UnitMoments(phi)(ms)
    np.testing.assert_allclose(k, 2 * E**2 / V, rtol=2e-4)
    np.testing.assert_allclose(s, V / (2 * E), rtol=2e-4)


def test_lowess_delta_is_the_fixed_point():
    x = np.random.default_rng(1).normal(size=3000)
    d = eq.lowess_delta(x, 200)
    gaps = np.diff(np.unique(x))
    assert d * 200 == pytest.approx(np.minimum(gaps, d).sum(), rel=1e-12)
    assert eq.lowess_delta(np.repeat(np.arange(50.0), 3), 200) == 0.0


def test_kernels_fall_back_when_compiling_fails(monkeypatch):
    """No writable numba cache: compile without one; numba unusable: the numpy paths ({})."""
    tried = []

    def fake(cache):
        tried.append(cache)
        if cache:
            raise RuntimeError("no locator available")
        return {"ok": True}

    monkeypatch.setattr(eq, "_compile", fake)
    monkeypatch.setattr(eq, "_KERNELS", None)
    assert eq._kernels() == {"ok": True} and tried == [True, False]
    monkeypatch.setattr(eq, "_compile", lambda cache: (_ for _ in ()).throw(ImportError("numba")))
    monkeypatch.setattr(eq, "_KERNELS", None)
    assert eq._kernels() == {}


def test_compiled_kernels_match_numpy_paths(monkeypatch):
    """numba kernels and the numpy fallbacks give the same smoothers, fits and adjusted deviances."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=800)
    y = np.sin(x) + rng.normal(scale=0.3, size=800)
    w = rng.gamma(2.0, size=800)
    C, X, _g, _f = _case("low")
    off = np.log(C.sum(axis=1))
    groups = eq.design_groups(X)
    with_k = (eq.weighted_lowess(x, y, w, 0.6, eq.lowess_delta(x)), eq.r_lowess(x, y, 0.5, 3),
              eq.glm_fit(C, X, off, 0.2, groups)[1], eq.adjusted_deviance(C, eq.glm_fit(C, X, off, 0.2, groups)[1], X,
                                                                          0.25, 1.2, groups)[:2],
              eq.common_dispersion(C, X, off, groups))
    monkeypatch.setattr(eq, "_KERNELS", {})
    without = (eq.weighted_lowess(x, y, w, 0.6, eq.lowess_delta(x)), eq.r_lowess(x, y, 0.5, 3),
               eq.glm_fit(C, X, off, 0.2, groups)[1], eq.adjusted_deviance(C, eq.glm_fit(C, X, off, 0.2, groups)[1], X,
                                                                           0.25, 1.2, groups)[:2],
               eq.common_dispersion(C, X, off, groups))
    np.testing.assert_allclose(with_k[0], without[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(with_k[1], without[1], rtol=1e-12, atol=1e-12)  # same rules, numba or numpy
    np.testing.assert_allclose(with_k[2], without[2], rtol=1e-8)
    np.testing.assert_allclose(with_k[3][0], without[3][0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(with_k[3][1], without[3][1], rtol=1e-10, atol=1e-12)
    assert with_k[4] == pytest.approx(without[4], rel=1e-6)


def test_weighted_lowess_with_no_weight_left_after_tricube(monkeypatch):
    """Milo (v0.81.0): rows with no residual df get weight 0; a zero-weight anchor whose weighted
    neighbours all sat at the window's edge divided by zero in the compiled loop (NaN in numpy).
    Both now give the window's prior-weighted mean."""
    x = np.array([0.0, 0.0, 0.0, 1.0, 1.5, 2.0])
    y = np.array([5.0, 5.0, 5.0, 1.0, 3.0, 9.0])
    w = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    with_k = eq.weighted_lowess(x, y, w, 0.3, 0.0)
    monkeypatch.setattr(eq, "_KERNELS", {})
    without = eq.weighted_lowess(x, y, w, 0.3, 0.0)
    assert np.isfinite(with_k).all() and np.allclose(with_k, without)
    assert np.allclose(with_k[:3], 1.0)  # the anchor at 0: the weighted point at its window's edge
