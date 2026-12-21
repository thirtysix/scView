"""Details of the empirical Bayes variance prior (core/composition.py, core/edger_ql.py) that the papers
leave open and that were matched to limma by running it as a black box on these inputs (limma 4.0.1;
the robust unequal-df case: 3.68.5). Each number below is limma's output for the input shown."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import special, stats

from scview.core import composition as comp
from scview.core import edger_ql as eq


@pytest.mark.parametrize("x, y", [(1e-8, 1e8), (0.5, 2.4599529483523077), (10, 0.33508104437803565),
                                  (1e7, 0.00031622779201351698), (1e8, 1e-4)])
def test_trigamma_inverse(x, y):
    assert comp._trigamma_inverse(x) == pytest.approx(y, rel=1e-12)
    if 1e-6 <= x <= 1e7:
        assert special.polygamma(1, comp._trigamma_inverse(x)) == pytest.approx(x, rel=1e-10)


@pytest.mark.parametrize("s2, df, scale, df2", [
    ([2.5, 1], 3, 1.75, np.inf),  # no excess spread: the MEAN of the variances
    ([10, 1], 3, 2.5195849509521322, 1.9430317696319768),
    ([1, 10, 100], 1, 30.214504822722319, 6.3883569254062991),
    ([0, 0, 0, 0, 0], 4, 1e-5, np.inf),  # a median of 0 floors at 1e-5 itself
    ([2.5, np.nan], 3, 2.5, 0.0),  # one usable value
])
def test_fit_f_dist_matches_limma(s2, df, scale, df2):
    s, d = comp.fit_f_dist(np.array(s2, dtype=float), df)
    assert s == pytest.approx(scale, rel=1e-10)
    assert d == pytest.approx(df2, rel=1e-10) if np.isfinite(df2) else np.isinf(d)


def _grid(v: float) -> np.ndarray:
    return np.r_[v, stats.chi2.ppf((np.arange(1, 20) - 0.5) / 19, 2) / 2 * 0.8]


def test_robust_prior_df_is_never_below_the_plain_one():
    """The winsorized root (37.81) is below the plain d0 (38.48): limma keeps the plain d0 and recomputes
    the scale at it."""
    s0, each = comp.fit_f_dist_robust(_grid(4.0), 2)
    assert s0 == pytest.approx(0.87244875829598612, rel=1e-9)
    assert each.max() == pytest.approx(38.4784332914591, rel=1e-9)
    assert each[0] == pytest.approx(25.009737596987005, rel=1e-8)


def test_robust_prior_with_an_outlier():
    s0, each = comp.fit_f_dist_robust(_grid(10.0), 2)
    assert s0 == pytest.approx(0.87208028795826642, rel=1e-8)
    assert each.max() == pytest.approx(37.805371658621, rel=1e-8)  # limma's own root error is ~1e-9


def test_robust_falls_back_to_the_plain_fit_when_that_is_infinite():
    s0, each = comp.fit_f_dist_robust(_grid(2.0), 2)
    assert s0 == pytest.approx(0.846224761525039, rel=1e-12)
    assert np.isinf(each).all()


def test_robust_needs_ten_values():
    x = _grid(10.0)[:9]
    assert comp.fit_f_dist_robust(x, 2)[0] == comp.fit_f_dist(x, 2)[0]


def test_squeeze_keeps_a_zero_variance_raw():
    """The fit floors a zero variance; its posterior is still (d0 s0^2) / (df + d0)."""
    s2 = np.r_[0.0, np.exp(np.linspace(-1, 1, 30))]
    s0, d0, _each, post = comp.squeeze(s2, 3)
    assert post[0] == pytest.approx(d0 * s0 / (3 + d0), rel=1e-12)


def test_unequal_df_prior_stops_short_of_the_upper_bound():
    """Two values give no evidence against an infinite d0: limma's optimiser stops at 8134.84."""
    scale, df2 = eq.fit_f_dist_unequal_df(np.array([2.0, 3.0]), np.array([4.0, 4.0]))
    assert scale == pytest.approx([3.2095143955807939] * 2, rel=1e-10)
    assert df2 == pytest.approx(8134.8447803826621, rel=1e-10)
    assert np.isnan(eq.fit_f_dist_unequal_df(np.array([2.0]), np.array([4.0]))[1])


def test_unequal_df_leaves_out_values_below_the_minimum_df():
    rng = np.random.default_rng(1)
    d = rng.uniform(1, 8, 100)
    x = rng.f(d, 10)
    base = eq.fit_f_dist_unequal_df(x, d)
    for dt, same in ((0.0099, True), (0.01, False)):
        other = eq.fit_f_dist_unequal_df(np.r_[x, 1e-6], np.r_[d, dt])
        assert (other[1] == base[1]) is same


# ---------------------------------------------------------------------------
# Fewer than three variances: no prior at all (limma squeezeVar / eBayes, black-box)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s2", [[2.5], [10.0, 1.0], [10.0, 1.0, np.nan]])
def test_fewer_than_three_variances_are_not_squeezed(s2):
    s2 = np.array(s2)
    s0, common, each, post = comp.squeeze(s2, 3)
    if len(s2) < 3:  # limma: var.prior = var, df.prior = 0, var.post = var
        assert common == 0 and (each == 0).all()
        np.testing.assert_array_equal(post, s2)
        np.testing.assert_array_equal(s0, s2)
    else:  # three values, one missing: the length counts, so the prior is fitted (2.52, 1.94)
        assert common == pytest.approx(1.9430317696319768, rel=1e-10)


def test_three_variances_are_squeezed():
    s0, common, _each, _post = comp.squeeze(np.array([10.0, 1.0, 0.5]), 3)
    assert (s0, common) == pytest.approx((1.4346763019812458, 2.1073383077316294), rel=1e-10)


def test_a_two_group_composition_test_is_an_ordinary_t_test():
    """Two groups: df_prior 0, so each group's p is the ordinary t-test's (limma: p 0.00395 / 0.00576-type
    values, not the 10x smaller ones a fitted prior gives)."""
    Y = np.array([[-1.0, 0.3], [-1.2, 0.5], [-0.9, 0.2], [0.4, -0.6], [0.7, -0.9], [0.5, -0.7]])
    X = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    fit = comp.moderated_test(Y, X, [1])
    assert fit.df_prior == 0
    for g in range(2):
        a, b = Y[3:, g], Y[:3, g]
        assert fit.pval[g] == pytest.approx(stats.ttest_ind(a, b).pvalue, rel=1e-10)
    for robust in (True,):
        assert comp.moderated_test(Y, X, [1], robust=robust).df_prior == 0


def test_ebayes_with_two_genes_is_an_ordinary_t_test():
    from scview.core import voom

    E = np.array([[1.0, 2.0], [1.2, 2.5], [0.9, 1.8], [3.1, 2.2], [3.3, 2.0], [2.9, 2.4]])
    X = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
    eb = voom.ebayes(voom.lm_fit_weighted(E, X), 1)
    assert eb.df_prior == 0
    for g in range(2):
        assert eb.p[g] == pytest.approx(stats.ttest_ind(E[3:, g], E[:3, g]).pvalue, rel=1e-10)


# ---------------------------------------------------------------------------
# An outlier so extreme that its right-tail p underflows (limma works on log p, black-box)
# ---------------------------------------------------------------------------


def test_robust_prior_with_an_underflowing_outlier():
    i = np.arange(1, 41)
    x = stats.f.ppf((i - 0.5) / 40, 4, 8) * (1 + 0.3 * np.sin(i))
    s0, each = comp.fit_f_dist_robust(np.r_[1e200, x], 4)
    assert s0 == pytest.approx(0.96919455013582123, rel=1e-8)
    assert each[1] == pytest.approx(6.6148889288063257, rel=1e-8)
    assert each[0] == pytest.approx(0.002970169846162646, rel=1e-7)


@pytest.mark.parametrize("big, scale1, df2, shrunk1", [  # limma 4.0.1 (e26, e29)
    (1e5, 0.96041692814709956, 8.6010739712814548, 0.099115274954253915),
    (1e75, 0.96041695364138391, 8.6010761709136911, 0.0077907529190675761),
    (1e100, 0.96041695364138391, 8.6010761709136911, 0.0),  # its p underflows: d_out = 0
])
def test_robust_unequal_df_with_an_extreme_outlier(big, scale1, df2, shrunk1):
    j = np.arange(1, 201)
    d = 1 + 7 * ((j * 0.618) % 1)
    y = stats.f.ppf((j - 0.5) / 200, d, 10) * (1 + 0.3 * np.cos(j))
    scale, d2, each = eq.fit_f_dist_robust_unequal_df(np.r_[big, y], np.r_[4.0, d])
    assert scale[0] == pytest.approx(scale1, rel=1e-8)
    assert d2 == pytest.approx(df2, rel=1e-8)
    assert each[0] == pytest.approx(shrunk1, rel=1e-7)


def test_f_log_sf_continues_past_underflow():
    assert comp.f_log_sf(1e20, 4, 6.6) == pytest.approx(stats.f.logsf(1e20, 4, 6.6), rel=1e-12)
    deep = comp.f_log_sf(np.array([1e200, 1e300]), 4, 6.6)
    assert np.isfinite(deep).all() and deep[1] < deep[0] < -1000
    # far tail of F(4, 6.6) falls as x^(-3.3): the step from 1e200 to 1e300 is 3.3 * 100 * ln 10
    assert deep[0] - deep[1] == pytest.approx(3.3 * 100 * np.log(10), rel=1e-9)


@pytest.mark.parametrize("span, df2, scale, shrunk", [  # limma 4.0.1, e31 (3.68 dropped the span here)
    (0.2, 15.79895597720134, [1.3677727806925648, 1.7131613105249379, 2.2317744845715293],
     [15.79895597720134, 0.2458867154044099, 0.24588567078670914, 0.24588567078670914]),
    (0.7, 15.119720230158268, [1.1588595125090349, 1.726251343138832, 2.2023095895836753],
     [15.119720230158268, 0.25265421430103324, 0.2526521867588874, 0.2526523939762419]),
])
def test_robust_unequal_df_keeps_a_custom_span(span, df2, scale, shrunk):
    j = np.arange(1, 301)
    d = 1 + 7 * ((j * 0.618) % 1)
    cv = np.sin(j / 7) * 2
    x = np.exp(0.4 * cv) * stats.f.ppf(((j * 0.377) % 1) * 0.98 + 0.01, d, 12)
    x[[4, 49, 149]] *= [60, 40, 80]
    x[[6, 76]] /= 200
    s, d2, each = eq.fit_f_dist_robust_unequal_df(x, d, cv, span=span)
    assert d2 == pytest.approx(df2, rel=1e-9)
    np.testing.assert_allclose(s[[0, 4, 99]], scale, rtol=1e-9)
    np.testing.assert_allclose(each[[0, 4, 49, 149]], shrunk, rtol=1e-8)
