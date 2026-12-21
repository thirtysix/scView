"""TMM factors, voom weights and R's lowess (v1.06 clean-room versions) against R run as a black box.

Reference numbers in ``fixtures/tmm_voom_lowess/`` come from ``make.R`` there (edgeR 5.0.0, limma 4.0.1,
R 4.6.1). Each case pins a detail the papers leave open and black-box runs settled: ties at the TMM
trim, the factor of a pair with no difference, all-zero genes out of the voom trend, and lowess's
weight cutoffs, local-mean fallback, early stop and delta skipping.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scview.core import edger_ql as eq
from scview.core import voom

FIX = Path(__file__).parent / "fixtures" / "tmm_voom_lowess"


def test_tmm_with_tied_log_ratios_matches_edger():
    """Low counts tie many log ratios at the 30% trim; edgeR keeps or cuts a tie by the log of the
    ratio of proportions, so the factor depends on computing M that way."""
    C = np.loadtxt(FIX / "tmm_ties.counts.tsv").T
    ref = np.loadtxt(FIX / "tmm_ties.factors.tsv")
    lib = C.sum(axis=1)
    np.testing.assert_allclose(voom.norm_factors(C, "TMM", lib), ref[0], rtol=1e-13)
    # with sample 4 as the reference: each pair factor against it
    pair = np.array([voom._tmm_one(C[k], C[3], lib[k], lib[3]) for k in range(4)])
    np.testing.assert_allclose(pair / pair[3], ref[1] / ref[1][3], rtol=1e-13)
    np.testing.assert_allclose(eq.tmm_factors(C, lib), ref[0], rtol=1e-13)


def test_tmm_reference_when_most_upper_quartiles_are_zero():
    """3 of 5 samples sparse: the median upper quartile is 0, and edgeR then takes the sample with the
    largest sum of sqrt(counts) as the reference, not the one nearest the mean upper quartile."""
    C = np.loadtxt(FIX / "tmm_sparse.counts.tsv").T
    ref = np.loadtxt(FIX / "tmm_sparse.factors.tsv")
    np.testing.assert_allclose(voom.norm_factors(C, "TMM"), ref, rtol=1e-13)
    # positive but under 1e-20 counts as zero too (black-box: 4.97e-21 switches, 4.97e-20 does not)
    lib = C.sum(axis=1)
    assert voom._tmm_reference(C, lib * 1e30) == voom._tmm_reference(C, lib)


def test_tmm_pairs_with_nothing_to_compare_get_one():
    # samples 1 and 2 share no counted gene; edgeR gives the pair 1 (black-box)
    y = np.array([[5.0, 0, 0, 0], [0, 3, 4, 0], [1, 1, 1, 1]])
    np.testing.assert_allclose(voom.norm_factors(y, "TMM"), [1.5874011, 1.5874011, 0.3968503], rtol=1e-7)
    # log ratios all under 1e-6 count as none (edgeR: max |M| 9.99999e-7 -> 1, 1.000001e-6 -> not)
    ref = np.array([100.0, 200, 300])
    for m, one in ((9.9e-7, True), (1.01e-6, False)):
        obs = ref * np.array([2.0**m, 1, 1])
        f = voom._tmm_one(obs, ref, 1e6, 1e6)
        assert (f == 1.0) is one


def test_tmm_refuses_an_empty_sample():
    C = np.random.default_rng(0).poisson(20, (4, 50)).astype(float)
    C[2] = 0
    with pytest.raises(voom.VoomError):
        voom.norm_factors(C, "TMM")


def test_voom_trend_leaves_out_genes_never_counted():
    C = np.loadtxt(FIX / "voom_zero.counts.tsv").T
    ref = np.loadtxt(FIX / "voom_zero.weights.tsv").T
    X = np.column_stack([np.ones(6), np.repeat([0.0, 1.0], 3)])
    _E, w = voom.voom(C, X, lib_size=C.sum(axis=1))
    np.testing.assert_allclose(w, ref, rtol=1e-12)  # R lowess for the trend: exact (statsmodels ~1e-10)


def test_voom_drops_a_repeated_design_column():
    C = np.loadtxt(FIX / "voom_zero.counts.tsv").T
    X = np.column_stack([np.ones(6), np.repeat([0.0, 1.0], 3)])
    f1 = voom.voom_fit(C, X)
    f2 = voom.voom_fit(C, np.column_stack([X, X[:, 1]]))
    np.testing.assert_allclose(f2.weights, f1.weights, rtol=1e-12)


# name: (f, iterations, delta; None = 1% of the range as r_lowess uses)
LOWESS = {"regular": (0.5, 3, None), "line": (0.5, 3, None), "pile": (0.2, 3, None),
          "flat": (0.2, 0, 0.0), "delta": (0.4, 2, 0.3), "band": (0.3, 1, 0.0)}


@pytest.mark.parametrize("name", sorted(LOWESS))
def test_compiled_lowess_matches_r(name):
    """line: R stops iterating when 6 x median |residual| < 1e-7 x mean |residual|; pile: 30 points at
    one x, more than the window; flat: a window too narrow for a line gives a local mean; delta: a
    wide delta skips points; band: a residual at 0.9995 of the bisquare cutoff gets weight 0."""
    k = eq._kernels().get("clowess")
    if k is None:
        pytest.skip("numba unavailable")
    d = np.loadtxt(FIX / f"lowess_{name}.tsv")
    x, y, ref = d[:, 0], d[:, 1], d[:, 2]
    f, it, delta = LOWESS[name]
    if delta is None:
        got = eq.r_lowess(x, y, f, it)
    else:
        got = k(x.copy(), y.copy(), f, it, delta)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())


def test_r_lowess_returns_the_input_order(monkeypatch):
    d = np.loadtxt(FIX / "lowess_regular.tsv")
    perm = np.random.default_rng(4).permutation(len(d))
    x, y, ref = d[perm, 0], d[perm, 1], d[perm, 2]
    np.testing.assert_allclose(eq.r_lowess(x, y, 0.5, 3), ref, rtol=1e-12, atol=1e-12)
    monkeypatch.setattr(eq, "_KERNELS", {})  # no numba: the numpy version of the same rules
    np.testing.assert_allclose(eq.r_lowess(x, y, 0.5, 3), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", sorted(LOWESS))
def test_numpy_lowess_matches_r(name):
    d = np.loadtxt(FIX / f"lowess_{name}.tsv")
    x, y, ref = d[:, 0], d[:, 1], d[:, 2]
    f, it, delta = LOWESS[name]
    delta = 0.01 * np.ptp(x) if delta is None else delta
    np.testing.assert_allclose(eq._clowess_numpy(x, y, f, it, delta), ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
