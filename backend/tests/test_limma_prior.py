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
