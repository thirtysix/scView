"""Replicate-aware composition testing: do the groups of a column (cell types,
clusters) make up different shares of the cells in different conditions, with
the samples as the replicates?

A test on pooled cell counts (chi-square, Fisher) treats every cell as an
independent observation. Cells from one sample share that sample's make-up,
and samples differ (donor biology, dissociation, how many of each type a sample
happened to catch), so such a test reads ordinary sample-to-sample variation as
a shift, and the more cells, the smaller its p-values. propeller (Phipson et al.
2022, Bioinformatics 38:4720, PMID 36005887) tests the per-sample proportions
instead, which is what this module does:

1. each sample's share of every group, where a sample is one donor (or sample
   id) in one condition;
2. a logit transform of the shares, with 0.5 added to every count first
   (propeller's default; arcsin-square-root is its alternative, offered here
   too). Rare types sit near 0, where a proportion's variance shrinks with its
   mean; on the log-odds scale a shift is a ratio, so a rare type that doubles
   weighs like an abundant one that doubles, and the pseudocount keeps samples
   with none of a type finite;
3. a linear model per group, with the donor as a blocking factor when every
   donor was sampled in every condition (paired, as on Kang), then a moderated
   t-test for two conditions or an F-test for more. The residual variances are
   shrunk towards their common value by limma's empirical Bayes (``squeezeVar``,
   reimplemented here in numpy/scipy). By default robustly, as propeller calls it
   (``robust=TRUE``, ``fitFDistRobustly``): a group whose variance is an outlier
   gets a smaller prior df, so it is shrunk less and cannot inflate the prior
   for the rest. With fewer than ten groups limma's robust fit is the plain one;
4. Benjamini-Hochberg across the groups.

When the donors pair up across two conditions each group also carries a
``paired_test`` on its raw per-sample shares (Wilcoxon signed-rank and paired
t, core/paired_design.py), for the per-donor slope chart; ``pairing`` says
whether any donor occurs in more than one condition and how many are in all.

With fewer than two samples in a condition there is no replicate variance to
test against, so only the proportions are returned.
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from scview.core import paired_design, results_store
from scview.core import trend as trend_coding
from scview.core.confounding import check, condition_columns, for_comparison, technology_warnings
from scview.core.replicates import few_cell_donors, few_donors, repeated_donors

Transform = Literal["logit", "asin"]

MIN_SAMPLES = 2  # per condition, for a test
MIN_CELLS_PER_SAMPLE = 10  # a smaller sample's shares are mostly noise: left out
MAX_GROUPS = 100
MAX_CONDITIONS = 8
MAX_SAMPLES = 500  # more and the column is per-cell, not per-sample
FDR = 0.05
MAX_COVARIATES = 4
MAX_DROPPED_LISTED = 50
SEP = "\x1f"  # between the condition and the sample value in a sample id


class CompositionError(ValueError):
    """A request the test cannot serve (unknown column, one condition): a 400."""


@dataclass
class GroupResult:
    group: str
    props: dict[str, float | None]  # condition -> mean share over its samples
    n_cells: dict[str, int]  # condition -> cells of this group
    fold_change: float | None = None  # mean share, other condition / reference (2 conditions)
    stat: float | None = None  # moderated t (2 conditions) or F (more)
    pval: float | None = None
    fdr: float | None = None
    df_prior: float | None = None  # this group's prior df (robust: smaller for an outlier)
    # Wilcoxon signed-rank + paired t on the raw shares (%) of the donors in both
    # conditions (two conditions, paired donors only).
    paired_test: dict | None = None
    # A trend over ordered conditions (``trend``): stat / pval / fdr above are the linear
    # term's; the change per level step as an odds ratio (logit: the fitted line through the
    # level means) and in percentage points of the mean shares (descriptive, unadjusted);
    # the quadratic term's moderated t, p and FDR when asked (t signed as a bend: + = a peak,
    # the opposite of R's .Q t; since v1.02, as pseudobulk DE's bend).
    ratio_per_step: float | None = None
    points_per_step: float | None = None
    quad_stat: float | None = None
    quad_pval: float | None = None
    quad_fdr: float | None = None
    # Two conditions, logit: the test's own estimate as an odds ratio (exp of the condition coefficient,
    # adjusted for the pairing and covariates), on the same basis as ``stat``. ``fold_change`` is the ratio
    # of mean shares, where a few samples with large shares weigh more: the two can point in opposite
    # directions (QA round 13: pDC fold 1.53, t -0.21), and ``direction_differs`` says so.
    odds_ratio: float | None = None
    direction_differs: bool = False


@dataclass
class SampleRow:
    sample: str
    condition: str
    n_cells: int
    props: list[float]  # share of each group, in ``groups`` order


@dataclass
class CompositionResult:
    condition_key: str
    sample_key: str | None
    group_key: str
    conditions: list[str]  # reference first
    groups: list[GroupResult]
    samples: list[SampleRow]
    n_samples: dict[str, int]
    n_cells: dict[str, int]
    transform: str
    robust: bool = True
    tested: bool = False
    # "paired" | "unpaired" | "blocked on <person column>" (the person a covariate, the samples
    # nested in it and spanning the conditions: the same model as pairing by that column)
    design: str | None = None
    test: str | None = None  # "moderated t" | "moderated F"
    df_residual: int | None = None
    df_prior: float | None = None  # None with ``tested``: infinite (variances pooled)
    n_outliers: int = 0  # robust: groups given a smaller prior df than the rest
    n_significant: int = 0
    # The same groups tested with a chi-square on the pooled cell counts, for the
    # warning only: how many it would call significant at the same FDR.
    n_significant_cell_level: int | None = None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    dropped_samples: list[str] = field(default_factory=list)
    # {"paired", "n_pairs", "conditions"}: whether the donors recur across conditions; with
    # "blocked_on" the person column blocked on as a covariate.
    pairing: dict = field(default_factory=lambda: {"paired": False, "n_pairs": 0, "conditions": []})
    # Shares within one compartment: {"column", "values", "n_cells"} (None: all cells).
    # Plain defaults: a result stored before these existed still loads.
    within: dict | None = None
    excluded_samples: list | None = None  # sample values left out on request
    # Samples nested in donors with several per donor (core/replicates.py repeated_donors).
    repeated_donors: dict | None = None
    # Per-sample columns in the design before the condition (sex, batch), and notes on
    # those left out; None in results stored before covariates existed.
    covariates: list | None = None
    covariate_notes: list | None = None
    # Ordered conditions: "linear" | "linear+quadratic" (None: compared as unordered), the
    # level scores used, and how many groups the quadratic term finds at the FDR.
    trend: str | None = None
    scores: list | None = None
    n_significant_quadratic: int | None = None

    def comparison(self) -> str:
        """What was compared, for the stored result's label and key."""
        if getattr(self, "trend", None):
            conds = f"{self.trend} trend over {trend_coding.order_text(self.conditions, self.scores)}"
        else:
            conds = (f"{self.conditions[1]} vs {self.conditions[0]}" if len(self.conditions) == 2
                     else ", ".join(self.conditions))
        parts = [f"'{self.group_key}' by '{self.condition_key}' ({conds})"]
        w = getattr(self, "within", None)
        if w:
            parts.append(f"within {w['column']} = {', '.join(w['values'])}")
        ex = getattr(self, "excluded_samples", None)
        if ex:
            parts.append(f"without {', '.join(ex[:4])}{' ...' if len(ex) > 4 else ''}")
        covs = getattr(self, "covariates", None)
        if covs:
            parts.append(f"adjusted for {', '.join(covs)}")
        if (self.pairing or {}).get("n_dropped"):
            parts.append(f"paired on {self.pairing['n_pairs']}")
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return {
            "condition_key": self.condition_key, "sample_key": self.sample_key,
            "group_key": self.group_key, "conditions": self.conditions,
            "reference": self.conditions[0], "transform": self.transform,
            "tested": self.tested, "design": self.design, "test": self.test,
            "robust": self.robust, "n_outliers": self.n_outliers,
            "df_residual": self.df_residual, "df_prior": self.df_prior,
            "n_samples": self.n_samples, "n_cells": self.n_cells,
            "n_significant": self.n_significant, "fdr_threshold": FDR,
            "n_significant_cell_level": self.n_significant_cell_level,
            "groups": [g.__dict__ for g in self.groups],
            "samples": [s.__dict__ for s in self.samples],
            "warnings": self.warnings, "notes": self.notes,
            "dropped_samples": self.dropped_samples, "pairing": self.pairing,
            "within": getattr(self, "within", None),
            "excluded_samples": getattr(self, "excluded_samples", None),
            "repeated_donors": getattr(self, "repeated_donors", None),
            "covariates": getattr(self, "covariates", None) or [],
            "covariate_notes": getattr(self, "covariate_notes", None) or [],
            "trend": getattr(self, "trend", None), "scores": getattr(self, "scores", None),
            "n_significant_quadratic": getattr(self, "n_significant_quadratic", None),
            "comparison": self.comparison(),
        }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


_CLUSTERING_RE = re.compile(r"leiden|louvain|seurat_clusters", re.I)


def is_clustering_column(adata, column: str) -> bool:
    """A clustering (leiden / louvain / seurat_clusters, a sub-clustering ``*_sub``, or the
    clustering a scView run made active) rather than cell-type labels."""
    return bool(_CLUSTERING_RE.search(column) or column.endswith("_sub")
                or adata.uns.get("scview_active_clustering") == column)


def transform_props(counts: np.ndarray, kind: Transform = "logit") -> np.ndarray:
    """Per-sample shares (rows = samples, columns = groups) on the test's scale,
    as propeller's getTransformedProps computes them."""
    counts = np.asarray(counts, dtype=np.float64)
    if kind == "logit":
        p = (counts + 0.5) / (counts + 0.5).sum(axis=1, keepdims=True)
        return np.log(p / (1 - p))
    if kind == "asin":
        return np.arcsin(np.sqrt(counts / counts.sum(axis=1, keepdims=True)))
    raise CompositionError(f"Unknown transform '{kind}' (logit or asin).")


# Empirical Bayes prior for residual variances (Smyth 2004, SAGMB 3:Article3; Phipson et al. 2016,
# Ann Appl Stat 10:946). Written from those papers and limma's help pages; the details the papers
# leave open were settled by running limma 4.0.1 as a black box (research/v106/limma/notes.md).

# Variances below this share of their median (exact zeros included) are raised to it before logs
# are taken; with a median of 0 the floor is this value itself (black-box).
_VAR_FLOOR = 1e-5
# With fewer usable variances than this the robust fit is the plain one (black-box).
_MIN_ROBUST = 10


def _trigamma_inverse(x: float) -> float:
    """y with trigamma(y) = x: Newton's method on 1 / trigamma, which is convex and nearly linear,
    from the start 0.5 + 1/x, so every step goes down and none overshoots (Smyth 2004, appendix).
    Beyond 1e7 and below 1e-6 the asymptotes 1/sqrt(x) and 1/x are exact to double precision."""
    x = float(x)
    if np.isnan(x) or x < 0:
        return float("nan")
    if x == 0:
        return float("inf")
    if x > 1e7:
        return 1.0 / math.sqrt(x)
    if x < 1e-6:
        return 1.0 / x
    y = 0.5 + 1.0 / x
    for _ in range(100):
        tri = float(special.polygamma(1, y))
        step = tri * (1.0 - tri / x) / float(special.polygamma(2, y))
        y += step
        if -step / y < 1e-8:
            break
    return y


def _usable(s2, df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mask, s2, df as arrays): the variances a prior can be fitted to, finite and >= 0 with a
    positive finite df. limma leaves out the rest the same way (black-box)."""
    v = np.atleast_1d(np.asarray(s2, dtype=np.float64))
    d = np.broadcast_to(np.asarray(df, dtype=np.float64), v.shape)
    with np.errstate(invalid="ignore"):
        mask = np.isfinite(v) & (v >= 0) & np.isfinite(d) & (d > 0)
    return mask, v, d


def _raise_small(v: np.ndarray) -> np.ndarray:
    mid = float(np.median(v))
    return np.maximum(v, _VAR_FLOOR * (mid if mid > 0 else 1.0))


def fit_f_dist(s2: np.ndarray, df: float) -> tuple[float, float]:
    """(prior variance s0^2, prior df d0) for residual variances ``s2`` with ``df`` degrees of
    freedom each (a number, or one per value), assuming s2 ~ s0^2 F(df, d0).

    Moment matching on the log scale (Smyth 2004, section 6.2): with
    e = log s2 - digamma(df/2) + log(df/2), the sample variance of e less the mean of
    trigamma(df/2) estimates trigamma(d0/2), and then log s0^2 = mean(e) + digamma(d0/2) - log(d0/2).
    When that excess is not positive the variances vary no more than chi-square sampling allows:
    d0 is inf and s0^2 the mean of the variances (black-box: the mean, not exp(mean(e))).
    One usable value gives (that value, 0)."""
    mask, v, d = _usable(s2, df)
    if not mask.any():
        raise CompositionError("No finite residual variance to fit a prior to.")
    v, d = _raise_small(v[mask]), d[mask]
    if len(v) == 1:
        return float(v[0]), 0.0
    half = d / 2.0
    e = np.log(v) - special.digamma(half) + np.log(half)
    excess = float(e.var(ddof=1) - special.polygamma(1, half).mean())
    if excess <= 0:
        return float(v.mean()), float("inf")
    d0 = 2.0 * _trigamma_inverse(excess)
    return float(np.exp(e.mean() + special.digamma(d0 / 2.0) - np.log(d0 / 2.0))), float(d0)


# 128-point Gauss-Legendre on [0, 1] (statmod's gauss.quad.prob, uniform).
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(128)
_GL_NODES, _GL_WEIGHTS = (_GL_NODES + 1) / 2, _GL_WEIGHTS / 2


def _f_ppf(p: np.ndarray, df1: float, df2: float) -> np.ndarray:
    if np.isinf(df2):
        return stats.chi2.ppf(p, df1) / df1
    return stats.f.ppf(p, df1, df2)


def _f_pdf(x: np.ndarray, df1: float, df2: float) -> np.ndarray:
    if np.isinf(df2):
        return df1 * stats.chi2.pdf(df1 * x, df1)
    return stats.f.pdf(x, df1, df2)


def f_log_sf(x, df1, df2) -> np.ndarray:
    """log of the F(df1, df2) right-tail probability at ``x`` (chi-square/df1 where df2 is inf), finite
    where the probability itself underflows to 0. scipy's logsf is log(sf), so there the tail comes
    from the incomplete beta series: P(F > x) = I_z(df2/2, df1/2) with z = df2 / (df2 + df1 x), and
    I_z(a, b) = z^a (1 - z)^b / (a B(a, b)) 2F1(a + b, 1; a + 1; z) (Abramowitz and Stegun 26.5.23)."""
    x, df1, df2 = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (x, df1, df2)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.where(np.isinf(df2), stats.chi2.logsf(df1 * x, df1), stats.f.logsf(x, df1, df2))
        deep = (out == -np.inf) & np.isfinite(x) & (x > 0) & np.isfinite(df2) & (df2 > 0) & (df1 > 0)
        if deep.any():
            a, b, xd = df2[deep] / 2.0, df1[deep] / 2.0, x[deep]
            log_z = np.log(df2[deep]) - np.log(df1[deep]) - np.log(xd) - np.log1p(df2[deep] / (df1[deep] * xd))
            z = np.exp(log_z)
            out = out.copy()
            out[deep] = (a * log_z + b * np.log1p(-z) - np.log(a) - special.betaln(a, b)
                         + np.log(special.hyp2f1(a + b, 1.0, a + 1.0, z)))
    return out


def _winsorized_moments(df1: float, df2: float, tail: tuple[float, float]) -> tuple[float, float]:
    """Mean and variance of log W, where W is an F(df1, df2) variable pulled in to its ``tail``
    quantiles (lower share, upper share): Phipson et al. 2016, appendix 10.3-10.4. Each tail adds
    its share times log of its quantile; the middle is an integral of log(f) times the F density,
    taken over u = f / (1 + f) between the two quantiles with 128-point Gauss-Legendre."""
    lo_p, hi_p = tail
    q_lo, q_hi = float(_f_ppf(lo_p, df1, df2)), float(_f_ppf(1.0 - hi_p, df1, df2))
    u_lo, u_hi = q_lo / (1.0 + q_lo), q_hi / (1.0 + q_hi)
    width = u_hi - u_lo
    u = u_lo + width * _GL_NODES
    f = u / (1.0 - u)
    dens = _f_pdf(f, df1, df2) / (1.0 - u) ** 2  # the F density carried over to the u scale
    log_f, log_lo, log_hi = np.log(f), math.log(q_lo), math.log(q_hi)
    mean = lo_p * log_lo + width * float(np.sum(_GL_WEIGHTS * log_f * dens)) + hi_p * log_hi
    var = (lo_p * (log_lo - mean) ** 2 + width * float(np.sum(_GL_WEIGHTS * (log_f - mean) ** 2 * dens))
           + hi_p * (log_hi - mean) ** 2)
    return mean, var


def _prior_df_for_spread(df1: float, spread: float, lowest: float, tail: tuple[float, float]) -> float:
    """The prior df d0 >= ``lowest`` whose winsorized log-F variance equals ``spread``. The variance
    falls as d0 grows, so the root is bracketed on log d0 and found by Brent's method; when even
    ``lowest`` gives no more than ``spread``, ``lowest`` itself (black-box: limma never returns a
    robust d0 below the plain one)."""
    def gap(t: float) -> float:
        g = _winsorized_moments(df1, math.exp(t), tail)[1] - spread
        return g if np.isfinite(g) else float("inf")

    lo = math.log(lowest)
    if gap(lo) <= 0:
        return lowest
    while not np.isfinite(_winsorized_moments(df1, math.exp(lo), tail)[1]):  # quantiles overflow
        lo += 0.5
    if gap(lo) <= 0:
        return math.exp(lo)
    hi = max(lo + 1.0, 1.0)
    while gap(hi) > 0:
        if hi > 60:  # past e^60 the prior is chi-square for any practical purpose
            return float("inf")
        lo, hi = hi, hi + 4.0
    return math.exp(optimize.brentq(gap, lo, hi, xtol=1e-12, rtol=1e-14))


def _not_outlier_chance(v: np.ndarray, tail_p: np.ndarray) -> np.ndarray:
    """Per value, the chance that it is not a hypervariable outlier (Phipson et al. 2016, section 4):
    its right-tail p over the share of values at least as large, (n - rank + 0.5) / n, capped at 1."""
    n = len(v)
    above = (n - stats.rankdata(v) + 0.5) / n
    return np.minimum(1.0, tail_p / above)


def fit_f_dist_robust(s2: np.ndarray, df: float, tail: tuple[float, float] = (0.05, 0.1),
                      ) -> tuple[float, np.ndarray]:
    """(prior variance, prior df per value) for residual variances ``s2`` with ``df`` degrees of
    freedom each, robust to outlying variances (Phipson et al. 2016, sections 3-4).

    The log-variances are winsorized at their ``tail`` sample quantiles (lower, upper share) and
    d0 solves: their sample variance = the variance of a log F(df, d0) winsorized at the same
    probabilities; log s0^2 = their mean - the mean of that winsorized log F. Then each value
    gets the chance pi that it is not an outlier (``_not_outlier_chance``), made non-decreasing in
    the tail p (cumulative means, pooled up to their minimum, then a running maximum) and its own
    prior df pi d0 + (1 - pi) d_out, where d_out puts the largest s2 / s0^2 at the median of
    F(df, d_out) (two steps of d <- d log(0.5) / log(p), from d0).

    Details matched to limma by black-box runs: fewer than 10 usable values give the plain fit;
    d0 is never below the plain fit's (a plain d0 of inf returns the plain fit); when the robust d0
    is inf, the values with pi < 1 get pi times the total residual df (n df) and no pooling, only
    the running maximum."""
    mask, v_all, d_all = _usable(s2, df)
    plain_s0, plain_d0 = fit_f_dist(s2, df)
    each = np.full(len(v_all), plain_d0)
    n = int(mask.sum())
    if n < _MIN_ROBUST:
        return plain_s0, each
    v = _raise_small(v_all[mask])
    d = float(d_all[mask][0])
    z = np.log(v)
    z_lo, z_hi = np.quantile(z, [tail[0], 1.0 - tail[1]])
    zw = np.clip(z, z_lo, z_hi)
    spread = float(zw.var(ddof=1))
    if spread <= _winsorized_moments(d, float("inf"), tail)[1]:
        d0 = float("inf")
    elif np.isinf(plain_d0):
        return plain_s0, each
    else:
        d0 = _prior_df_for_spread(d, spread, plain_d0, tail)
    s0 = float(np.exp(zw.mean() - _winsorized_moments(d, d0, tail)[0]))

    ratio = v / s0
    log_tail = f_log_sf(ratio, d, d0)
    chance = _not_outlier_chance(v, np.exp(log_tail))
    order = np.argsort(log_tail, kind="stable")
    ranked = chance[order]
    if np.isfinite(d0):
        running = np.cumsum(ranked) / np.arange(1, n + 1)
        k = int(np.argmin(running))
        ranked[: k + 1] = running[k]
    ranked = np.maximum.accumulate(ranked)
    chance[order] = ranked
    if np.isinf(d0):
        own = np.where(chance < 1.0, chance * d * n, np.inf)
    else:
        top = float(ratio.max())
        d_out = d0
        for _ in range(2):
            # on the log scale, so an outlier whose p underflows still gives a finite d_out (black-box)
            d_out *= math.log(0.5) / float(f_log_sf(top, d, d_out))
        own = chance * d0 + (1.0 - chance) * d_out
    each[:] = d0
    each[mask] = own
    return s0, each


@dataclass
class _Fit:
    stat: np.ndarray
    pval: np.ndarray
    df_residual: int
    df_prior: float  # the common prior df (robust: the non-outliers')
    df_prior_each: np.ndarray  # per group
    coef: np.ndarray | None = None  # the tested coefficient per group (a t-test only)


def squeeze(s2: np.ndarray, df: float, robust: bool = False) -> tuple[float, float, np.ndarray, np.ndarray]:
    """(s0^2, common d0, d0 per value, posterior variances) for residual variances ``s2`` on ``df``
    degrees of freedom: the posterior variance is (df s2 + d0 s0^2) / (df + d0) (Smyth 2004,
    section 4), s0^2 itself where d0 is inf. Fewer than three values (counting missing ones) get no
    prior: d0 = 0, s0^2 and the posterior are the variances themselves (limma squeezeVar, black-box)."""
    s2 = np.asarray(s2, dtype=np.float64)
    if len(s2) < 3:  # limma: no prior from fewer than three values, each keeps its own (black-box)
        return s2.copy(), 0.0, np.zeros(len(s2)), s2.copy()
    if robust:
        s0, each = fit_f_dist_robust(s2, df)
        common = float(np.max(each))  # the values that are not outliers keep the common d0
    else:
        s0, common = fit_f_dist(s2, df)
        each = np.full(len(s2), common)
    with np.errstate(invalid="ignore"):
        post = np.where(np.isinf(each), s0, (df * s2 + each * s0) / (df + each))
    return s0, common, each, post


def moderated_test(Y: np.ndarray, X: np.ndarray, coefs: list[int], robust: bool = False) -> _Fit:
    """Per column of ``Y`` (samples x groups), ordinary least squares on design ``X`` (full column
    rank), each residual variance replaced by its empirical Bayes posterior (``squeeze``), then a
    moderated t-test of the one coefficient in ``coefs`` or a moderated F-test of all of them
    (Smyth 2004, sections 4 and 7: the usual F statistic with the posterior variance). The test's
    t-test's df is the residual df plus the prior df, at most the residual df of all columns
    together (limma eBayes ``df.total``, as its help page states); the F-test's is the same sum
    without that cap, a chi-square when the prior df is inf (black-box). ``robust`` as eBayes'."""
    Y = np.asarray(Y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    df_res = n - p
    if df_res < 1:
        raise CompositionError("No residual degrees of freedom: the design uses every sample.")
    unscaled = np.linalg.inv(X.T @ X)
    beta = unscaled @ X.T @ Y  # coefficients x columns
    resid = Y - X @ beta
    s2 = (resid**2).sum(axis=0) / df_res
    _s0, common, each, post = squeeze(s2, df_res, robust)
    df_total = np.minimum(df_res + each, df_res * Y.shape[1])
    cols = list(coefs)
    if len(cols) == 1:
        j = cols[0]
        b = beta[j]
        with np.errstate(divide="ignore", invalid="ignore"):  # unsqueezed zero variance (< 3 groups)
            t = b / np.sqrt(post * unscaled[j, j])
        pval = 2.0 * stats.t.sf(np.abs(t), df_total)
        return _Fit(stat=t, pval=pval, df_residual=df_res, df_prior=common, df_prior_each=each, coef=b)
    b = beta[cols]  # tested coefficients x columns
    inv_block = np.linalg.inv(unscaled[np.ix_(cols, cols)])
    r = len(cols)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.einsum("ig,ij,jg->g", b, inv_block, b) / (r * post)
    # the F-test's denominator df is NOT capped (black-box): residual + prior df, chi-square at inf
    df_den = df_res + each
    with np.errstate(invalid="ignore"):
        pval = np.where(np.isinf(df_den), stats.chi2.sf(r * F, r), stats.f.sf(F, r, np.where(np.isinf(df_den), 1.0, df_den)))
    return _Fit(stat=F, pval=pval, df_residual=df_res, df_prior=common, df_prior_each=each)


def _bh(p: np.ndarray) -> np.ndarray:
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = stats.false_discovery_control(p[ok], method="bh")
    return out


def cell_level_pvals(cell_counts: np.ndarray) -> np.ndarray:
    """Per group (column of ``cell_counts``, conditions x groups), a chi-square
    test of its cells vs the rest across conditions: the cells-as-replicates test
    the warning is about. Returned for comparison, never as a result."""
    total = cell_counts.sum(axis=1)
    out = np.full(cell_counts.shape[1], np.nan)
    for g in range(cell_counts.shape[1]):
        table = np.vstack([cell_counts[:, g], total - cell_counts[:, g]])
        if (table.sum(axis=1) > 0).all():
            out[g] = stats.chi2_contingency(table)[1]
    return out


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------


def _labels(obs: pd.DataFrame, col: str) -> pd.Series:
    s = obs[col]
    return s.astype(str).where(s.notna())


def _order(values: pd.Series) -> list[str]:
    """Distinct values as text, in the column's category order, else sorted
    (numbers by value: cluster 10 after cluster 9)."""
    present = set(values.dropna().astype(str))
    if isinstance(values.dtype, pd.CategoricalDtype):
        return [str(c) for c in values.cat.categories if str(c) in present]

    def key(v: str):
        try:
            return (0, float(v), v)
        except ValueError:
            return (1, 0.0, v)

    return sorted(present, key=key)


def composition_test(
    obs: pd.DataFrame,
    condition_key: str,
    sample_key: str | None,
    group_key: str,
    *,
    conditions: list[str] | None = None,
    reference: str | None = None,
    transform: Transform = "logit",
    paired: bool | None = None,
    batch_key: str | None = None,
    robust: bool = True,
    group_is_clustering: bool = True,
    exclude_samples: list[str] | None = None,
    within_column: str | None = None,
    within_values: list[str] | None = None,
    donor_key: str | None = None,
    covariates: list[str] | None = None,
    trend: str | None = None,
    scores: list[float] | None = None,
) -> CompositionResult:
    """Test each group of ``group_key`` for a different share of the cells
    between the conditions of ``condition_key``, with the samples of
    ``sample_key`` (one per value per condition) as replicates. ``paired`` None
    pairs by sample when every sample value occurs in every condition.
    ``batch_key`` is the dataset's batch-correction key, if any. ``robust``
    (propeller's default) squeezes the variances robustly.

    ``exclude_samples`` leaves those ``sample_key`` values out; ``within_column`` /
    ``within_values`` test the shares among those cells only (T cells among immune
    cells). ``donor_key`` names the person column the samples nest in, for the
    repeated-donor warning (None: detected).

    ``covariates``: per-sample obs columns (sex, batch, the animal) put in the design
    before the condition, as Milo and pseudobulk DE take them. ``paired`` True pairs on
    the sample values found in every condition and leaves the others out (said in
    ``pairing`` and the notes); None pairs only when every value is in every condition.

    ``trend`` "linear" (or "linear+quadratic"): the conditions are ordered levels, in the
    order of ``conditions`` (else the column's own order), coded as R's ``contr.poly`` of
    their ``scores`` (default 1..k; core/trend.py); each group's linear term is tested
    (moderated t), and the quadratic term too when asked."""
    covariates = list(dict.fromkeys(covariates or []))
    for col in (condition_key, group_key, sample_key, within_column, donor_key, *covariates):
        if col and col not in obs.columns:
            raise CompositionError(f"Column '{col}' not found.")
    if len(covariates) > MAX_COVARIATES:
        raise CompositionError(f"At most {MAX_COVARIATES} covariates.")
    clash = [c for c in covariates if c in (condition_key, group_key, sample_key, within_column)]
    if clash:
        raise CompositionError(
            f"'{clash[0]}' is the condition, group, sample or subset column, so it cannot also be "
            "a covariate.")
    if covariates and not sample_key:
        raise CompositionError("Covariates need a sample column: they are one value per sample.")
    if len({condition_key, group_key, sample_key} - {None}) < (3 if sample_key else 2):
        raise CompositionError("The condition, sample and group columns must be different.")
    if transform not in ("logit", "asin"):
        raise CompositionError(f"Unknown transform '{transform}' (logit or asin).")
    scope = pd.Series(True, index=obs.index)
    if within_column:
        if within_column == group_key:
            raise CompositionError(
                "The subset column must differ from the tested groups' column (shares of a "
                "group among its own cells are all 100%).")
        if not within_values:
            raise CompositionError(f"Name the value(s) of '{within_column}' to test within.")
        wl = _labels(obs, within_column)
        missing = [v for v in within_values if not (wl == v).any()]
        if missing:
            raise CompositionError(f"'{missing[0]}' is not a value of '{within_column}'.")
        scope &= wl.isin(within_values)
    if exclude_samples:
        if not sample_key:
            raise CompositionError("Leaving samples out needs a sample column.")
        sl = _labels(obs, sample_key)
        missing = [v for v in exclude_samples if not (sl == v).any()]
        if missing:
            raise CompositionError(f"'{missing[0]}' is not a value of '{sample_key}'.")
        scope &= ~sl.isin(exclude_samples)

    cond = _labels(obs, condition_key).where(scope)
    available = _order(obs[condition_key].where(cond.notna()))
    chosen = list(dict.fromkeys(conditions)) if conditions else available
    unknown = [c for c in chosen if c not in available]
    if unknown:
        raise CompositionError(f"'{unknown[0]}' is not a value of '{condition_key}'.")
    if len(chosen) < 2:
        raise CompositionError(f"Pick at least two values of '{condition_key}' to compare.")
    if len(chosen) > MAX_CONDITIONS:
        raise CompositionError(
            f"'{condition_key}' has {len(chosen)} values; compare at most {MAX_CONDITIONS}.")
    level_x = None
    if trend is not None:
        if trend not in trend_coding.TRENDS:
            raise CompositionError(f"Unknown trend '{trend}' ({' or '.join(trend_coding.TRENDS)}).")
        if reference is not None and reference != chosen[0]:
            raise CompositionError(
                "A trend keeps the conditions in the order given, the first as the start: leave "
                "the reference out, or put it first in the conditions.")
        reference = None
        try:
            level_x = trend_coding.level_scores(len(chosen), scores)
        except trend_coding.TrendError as exc:
            raise CompositionError(str(exc)) from exc
    elif scores is not None:
        raise CompositionError("Scores are for a trend over ordered conditions: set trend to linear.")
    if reference is not None:
        if reference not in chosen:
            raise CompositionError(f"The reference '{reference}' is not among the compared values.")
        chosen = [reference, *(c for c in chosen if c != reference)]

    group = _labels(obs, group_key)
    keep = cond.isin(chosen) & group.notna()
    sample = _labels(obs, sample_key) if sample_key else None
    if sample is not None:
        keep &= sample.notna()
    if not keep.any():
        raise CompositionError("No cells have all of the chosen columns set.")
    groups = _order(obs[group_key].where(keep))
    if len(groups) < 2:
        raise CompositionError(f"'{group_key}' has fewer than two groups in these cells.")
    if len(groups) > MAX_GROUPS:
        raise CompositionError(
            f"'{group_key}' has {len(groups)} groups; the test takes at most {MAX_GROUPS}.")

    c = cond[keep].to_numpy()
    g_codes = pd.Categorical(group[keep], categories=groups).codes

    # One sample per (sample value, condition).
    if sample is not None:
        s = sample[keep].to_numpy()
        sample_ids = pd.Series(c, dtype=object) + "\x1f" + pd.Series(s, dtype=object)
    else:
        sample_ids = pd.Series(c, dtype=object) + "\x1f"
    s_codes, s_names = pd.factorize(sample_ids, sort=True)
    counts = np.zeros((len(s_names), len(groups)), dtype=np.int64)
    np.add.at(counts, (s_codes, g_codes), 1)
    s_cond = np.array([x.split("\x1f", 1)[0] for x in s_names])
    s_donor = np.array([x.split("\x1f", 1)[1] for x in s_names])
    n_per = counts.sum(axis=1)
    if len(s_names) > MAX_SAMPLES:
        raise CompositionError(
            f"{len(s_names)} samples is too many (at most {MAX_SAMPLES}); '{sample_key}' "
            "looks like a per-cell column rather than a donor or sample.")

    result = CompositionResult(
        condition_key=condition_key, sample_key=sample_key, group_key=group_key,
        conditions=chosen, groups=[], samples=[], n_samples={}, n_cells={},
        transform=transform, robust=robust,
        within=({"column": within_column, "values": [str(v) for v in within_values or []],
                 "n_cells": int(keep.sum())} if within_column else None),
        excluded_samples=[str(v) for v in exclude_samples] if exclude_samples else None,
        trend=trend, scores=[float(v) for v in level_x] if scores is not None else None,
    )
    if trend is not None and not conditions:
        result.notes.append(
            f"Levels in the order of '{condition_key}' itself ({trend_coding.order_text(chosen)}): "
            "name the conditions in order to set another.")
    ok = n_per >= MIN_CELLS_PER_SAMPLE if sample is not None else np.ones(len(n_per), bool)
    result.dropped_samples = [f"{s_donor[i]} ({s_cond[i]}, {n_per[i]} cells)"
                              for i in np.flatnonzero(~ok)]
    cov_values = {name: _sample_values(obs.loc[keep.to_numpy(), name], s_codes, len(s_names), name,
                                       list(s_names))[ok] for name in covariates}
    counts, s_cond, s_donor, n_per = counts[ok], s_cond[ok], s_donor[ok], n_per[ok]
    sides = {k: ((cond == k) & keep).to_numpy() for k in chosen}
    dropped_pairs: list[str] = []
    if paired and sample is not None:
        full = _pairs(obs, s_cond, s_donor, chosen, sample_key, sides, donor_key, condition_key, group_key)
        if len(full) < len(set(s_donor)):
            use = np.isin(s_donor, sorted(full))
            gone = sorted(set(s_donor[~use]))
            shown = ", ".join(gone[:8]) + (f" and {len(gone) - 8} more" if len(gone) > 8 else "")
            result.notes.append(
                f"Paired on the {len(full)} '{sample_key}' values found in every condition; "
                f"{len(gone)} left out because they lack a condition ({shown}).")
            counts, s_cond, s_donor, n_per = counts[use], s_cond[use], s_donor[use], n_per[use]
            cov_values = {k: v[use] for k, v in cov_values.items()}
            dropped_pairs = gone
    props = counts / np.maximum(n_per, 1)[:, None]
    cell_counts = np.vstack([counts[s_cond == k].sum(axis=0) for k in chosen])

    result.n_samples = {k: int((s_cond == k).sum()) for k in chosen}
    result.n_cells = {k: int(cell_counts[i].sum()) for i, k in enumerate(chosen)}
    result.samples = [
        SampleRow(sample=s_donor[i] if sample is not None else s_cond[i], condition=s_cond[i],
                  n_cells=int(n_per[i]), props=[round(float(v), 6) for v in props[i]])
        for i in range(len(n_per))
    ]
    for gi, name in enumerate(groups):
        means = {k: float(props[s_cond == k, gi].mean()) if (s_cond == k).any() else None
                 for k in chosen}
        a, b = means[chosen[0]], means[chosen[-1]]
        fc = b / a if len(chosen) == 2 and a and b is not None else None
        step = None
        if level_x is not None:
            step = trend_coding.line_slope([means[k] for k in chosen], level_x)
        result.groups.append(GroupResult(
            group=name, props=means, fold_change=fc,
            n_cells={k: int(cell_counts[i, gi]) for i, k in enumerate(chosen)},
            points_per_step=None if step is None else step * 100))
    if sample is not None:
        result.pairing = paired_design.detect_design(zip(s_donor, s_cond), chosen)
        if dropped_pairs:
            result.pairing = {**result.pairing, "n_dropped": len(dropped_pairs),
                              "dropped": dropped_pairs[:MAX_DROPPED_LISTED]}
        if result.pairing["paired"] and len(chosen) == 2:
            # On the shares as served (rounded), so the numbers match the plot.
            points = [{"group": g, "condition": row.condition, "sample": row.sample,
                       "value": row.props[gi] * 100}
                      for row in result.samples for gi, g in enumerate(groups)]
            tests = paired_design.group_paired_tests(points, chosen, groups)
            for gr in result.groups:
                gr.paired_test = tests[gr.group]
    warnings, notes = design_warnings(obs, condition_key, group_key, keep.to_numpy(), batch_key)
    result.warnings += warnings
    result.notes += notes
    result.warnings += technology_warnings(
        obs, sides, skip=[c for c in (condition_key, group_key, within_column) if c],
        sample_key=sample_key, what="composition", covariates=covariates)
    only = _one_condition_groups(cell_counts, groups)
    if only:
        shown = ", ".join(only[:5]) + (f" and {len(only) - 5} more" if len(only) > 5 else "")
        lead = (f"{len(only)} of {len(groups)} groups are almost only in one condition (95%+ of "
                f"their cells, adjusted for condition size): {shown}.")
        result.warnings.append(lead + (
            " Clusters built where the conditions separate (a stimulation response, an uncorrected "
            "batch) mark a change of state, not of abundance; compare cell types, or clusters from a "
            "batch-corrected embedding." if group_is_clustering else
            " A real expansion or loss is possible, but so is a label that was called differently in "
            "each condition; check their markers per condition."))

    if sample is not None:
        twice = {d for d in s_donor if (s_donor == d).sum() > 1}
        small = few_cell_donors({f"{d} ({k})" if d in twice else str(d): int(n)
                                 for d, k, n in zip(s_donor, s_cond, n_per)}, "sample")
        if small:
            result.warnings.append(small)
    if sample is None:
        result.warnings.append(
            "No sample or donor column: the cells cannot be grouped into replicates, so "
            "only the proportions are shown. Pick the column that names each donor or sample.")
        return result
    rep = repeated_donors(obs, sample_key, list(sides.values()), donor_key,
                          exclude={condition_key, group_key}, covariates=covariates,
                          unit="level" if trend else "condition" if len(sides) > 2 else "side")
    if rep:
        result.repeated_donors = rep
        if rep["message"]:
            result.warnings.append(rep["message"])
        person = _labels(obs, rep["donor_key"])
        people = {k: int(person[side].nunique()) for k, side in sides.items()}
    else:
        people = dict(result.n_samples)
    few = [k for k in chosen if result.n_samples[k] < MIN_SAMPLES]
    if not few:
        caution = few_donors(people, f"'{rep['donor_key']}' values" if rep else "samples")
        if caution:
            result.warnings.append(caution)
    if few:
        result.warnings.append(
            f"{', '.join(f'{k}: {result.n_samples[k]}' for k in few)} sample(s) of "
            f"'{sample_key}' (with {MIN_CELLS_PER_SAMPLE}+ cells): a test needs at least "
            f"{MIN_SAMPLES} per condition, so only the proportions are shown. One sample per "
            "condition cannot separate a condition effect from that sample's own make-up.")
        return result

    # Pair by donor when every donor was sampled in every condition.
    donors = sorted(set(s_donor))
    complete = all(set(s_cond[s_donor == d]) == set(chosen) for d in donors)
    design = "paired" if (complete if paired is None else paired) else "unpaired"
    if design == "paired" and not complete:
        raise CompositionError(
            f"Pairing needs every '{sample_key}' value in every condition; some are missing.")
    unit = "level" if trend else "condition"
    if paired is None and rep and rep.get("within") and not rep.get("blocked") and all(
            len(set(s_cond[s_donor == d])) == 1 for d in donors):
        who = rep["donor_key"]
        result.notes.append(
            f"Not paired: each '{sample_key}' value is on one {unit}, and the default pairs only "
            f"when every '{sample_key}' value is on every {unit}. The '{sample_key}' values nest in "
            f"'{who}', which spans the {unit}s ({rep.get('n_within', 0)} of {rep['n_donors']} "
            f"'{who}' values have samples on more than one): to block on it, add '{who}' as "
            f"a covariate (covariates: ['{who}']).")
    if paired is None and not complete and any(
            len(set(s_cond[s_donor == d])) > 1 for d in donors):
        n_full = sum(1 for d in donors if set(s_cond[s_donor == d]) == set(chosen))
        result.notes.append(
            f"Some '{sample_key}' values occur in more than one condition but not in all, so "
            "the samples are treated as independent (unpaired)."
            + (f" Paired true pairs the {n_full} in every condition and leaves the rest out."
               if n_full >= paired_design.MIN_PAIRS_TEST else ""))

    if level_x is not None:  # ordered levels: R's contr.poly, the linear column first
        poly = trend_coding.contr_poly(level_x)
        at = {k: i for i, k in enumerate(chosen)}
        cond_cols = poly[[at[c] for c in s_cond]]
    else:
        cond_cols = np.column_stack([(s_cond == k).astype(float) for k in chosen[1:]])
    nuisance = [np.ones(len(s_cond))]
    if design == "paired":
        nuisance += [(s_donor == d).astype(float) for d in donors[1:]]
    nuisance = np.column_stack(nuisance)
    cov_cols, result.covariates, result.covariate_notes = _covariate_columns(
        cov_values, nuisance, cond_cols, s_cond, [f"{d} ({c})" for d, c in zip(s_donor, s_cond)])
    X = np.column_stack([nuisance[:, :1], cond_cols, nuisance[:, 1:], cov_cols])
    Y = transform_props(counts, transform)
    fit = moderated_test(Y, X, [1] if level_x is not None else list(range(1, len(chosen))), robust=robust)

    fdr = _bh(fit.pval)
    for gi, gr in enumerate(result.groups):
        gr.stat = _finite(fit.stat[gi])
        gr.pval = _finite(fit.pval[gi])
        gr.fdr = _finite(fdr[gi])
        gr.df_prior = _finite(fit.df_prior_each[gi])
    if level_x is not None:
        if transform == "logit":
            for gi, gr in enumerate(result.groups):
                gr.ratio_per_step = _finite(np.exp(trend_coding.per_step(fit.coef[gi], level_x)))
        if trend == "linear+quadratic":
            quad = moderated_test(Y, X, [2], robust=robust)
            qfdr = _bh(quad.pval)
            # signed like the bend in pseudobulk DE: + = a peak (R's .Q t is negative for one)
            sign = float(np.sign(trend_coding.bend_unit(level_x)))
            for gi, gr in enumerate(result.groups):
                gr.quad_stat, gr.quad_pval = _finite(sign * quad.stat[gi]), _finite(quad.pval[gi])
                gr.quad_fdr = _finite(qfdr[gi])
            result.n_significant_quadratic = int(np.nansum(qfdr < FDR))
    result.tested = True
    result.design = design
    if (design == "unpaired" and rep and rep.get("blocked") and rep.get("within")
            and rep["donor_key"] in (result.covariates or [])):
        result.design = f"blocked on {rep['donor_key']}"
        result.notes = [n for n in result.notes if "treated as independent (unpaired)" not in n]
        result.pairing = {**result.pairing, "blocked_on": rep["donor_key"]}
    result.test = ("moderated t (linear trend)" if level_x is not None
                   else "moderated t" if len(chosen) == 2 else "moderated F")
    result.df_residual = fit.df_residual
    result.df_prior = fit.df_prior if np.isfinite(fit.df_prior) else None
    result.n_outliers = int((fit.df_prior_each < fit.df_prior).sum()) if robust else 0
    result.n_significant = int(np.nansum(fdr < FDR))
    cell_fdr = _bh(cell_level_pvals(cell_counts))
    result.n_significant_cell_level = int(np.nansum(cell_fdr < FDR))
    if level_x is None and len(chosen) == 2 and fit.coef is not None:
        _directions(result, fit.coef, transform)
    elif level_x is not None:
        _directions(result, None, transform, trend=True)
    return result


def _directions(result: CompositionResult, coef: np.ndarray | None, transform: str, *,
                trend: bool = False) -> None:
    """Two conditions: the odds ratio of the test (logit) and a note naming the groups whose ratio of mean
    shares points the other way from the test's statistic. A trend: the same for the slope of the mean
    shares along the levels (``points_per_step``) against the linear term's t."""
    differ = []
    for gi, gr in enumerate(result.groups):
        if trend:
            change = gr.points_per_step
        else:
            if transform == "logit":
                gr.odds_ratio = _finite(np.exp(coef[gi]))
            fc = gr.fold_change
            change = np.log(fc) if fc is not None and fc > 0 else None
        t = gr.stat
        if change is not None and t is not None and np.sign(change) * np.sign(t) < 0:
            gr.direction_differs = True
            differ.append(gr.group)
    if differ:
        shown = ", ".join(differ[:8]) + (f" and {len(differ) - 8} more" if len(differ) > 8 else "")
        basis = "log-odds" if transform == "logit" else "arcsine square root"
        extra = [w for w, on in (("the pairing", result.design == "paired"),
                                 ("the covariates", bool(result.covariates))) if on]
        what, own = (("points_per_step (the slope of the mean shares along the levels)", "ratio_per_step")
                      if trend else ("fold_change (the ratio of the mean shares)", "odds_ratio"))
        result.notes.append(
            f"For {shown}, {what} and the test's t point in opposite "
            f"directions. The test compares each sample's share on the {basis} scale"
            + (f", adjusted for {' and '.join(extra)}" if extra else "")
            + ", where a few samples with large shares count for less than in the mean; read the direction "
            + (f"from t and {own}." if transform == "logit" else "from t."))


def _sample_values(values: pd.Series, codes: np.ndarray, n: int, name: str,
                   names: list[str]) -> np.ndarray:
    """One value per sample from its cells' values; refuses a column missing for some
    cells or varying within a sample (as pseudobulk DE does)."""
    v = values.to_numpy()
    missing = pd.isna(v)
    if missing.any():
        raise CompositionError(
            f"Covariate '{name}' is missing for {int(missing.sum()):,} of the cells: a covariate "
            "needs a value for every sample.")
    frame = pd.DataFrame({"s": codes, "v": v})
    k = frame.groupby("s")["v"].nunique()
    if (k > 1).any():
        bad = names[int(k.index[np.argmax(k.to_numpy() > 1)])].replace(SEP, " ")
        raise CompositionError(
            f"Covariate '{name}' varies within a sample ({bad} has {int(k.max())} values): a "
            "covariate must be one value per sample (sex, batch, the animal), not per cell.")
    return frame.drop_duplicates("s").set_index("s")["v"].reindex(range(n)).to_numpy()


def _pairs(obs: pd.DataFrame, s_cond: np.ndarray, s_donor: np.ndarray, chosen: list[str],
           sample_key: str, sides: dict, donor_key: str | None, condition_key: str,
           group_key: str) -> set[str]:
    """The sample values present in every condition (the pairs a paired test can use), or
    CompositionError saying why there are too few and what to do instead."""
    full = {d for d in set(s_donor) if set(s_cond[s_donor == d]) == set(chosen)}
    if len(full) >= paired_design.MIN_PAIRS_TEST:
        return full
    if any(len(set(s_cond[s_donor == d])) > 1 for d in set(s_donor)):
        raise CompositionError(
            f"Only {len(full)} '{sample_key}' value{' is' if len(full) == 1 else 's are'} in every "
            f"condition: pairing needs at least {paired_design.MIN_PAIRS_TEST}. Test unpaired "
            "(paired false), or compare two conditions that more of them share.")
    rep = repeated_donors(obs, sample_key, list(sides.values()), donor_key,
                          exclude={condition_key, group_key})
    who = f"'{rep['donor_key']}'" if rep else "the donor or animal column"
    raise CompositionError(
        f"No '{sample_key}' value is in more than one condition: each is one sample of one "
        f"condition, so there is nothing to pair. To pair by {who}, use it as the sample column "
        f"with paired true, or keep '{sample_key}' and add {who} as a covariate (that blocks on it).")


def _covariate_columns(cov: dict[str, np.ndarray], nuisance: np.ndarray, cond_cols: np.ndarray,
                       s_cond: np.ndarray, sample_names: list[str]
                       ) -> tuple[np.ndarray, list[str], list[str]]:
    """(design columns, covariates used, notes) for per-sample ``cov`` values: factors
    as dummies, numbers with more than MAX_NUMERIC_LEVELS values as one scaled slope.
    Refuses a covariate confounded with the condition or partly collinear."""
    from scview.core.confounding import one_level_samples
    from scview.core.pseudobulk import MAX_NUMERIC_LEVELS

    def rank(M: np.ndarray) -> int:
        return int(np.linalg.matrix_rank(M)) if M.size else 0

    base = nuisance
    cols: list[np.ndarray] = []
    used: list[str] = []
    notes: list[str] = []
    for name, raw in cov.items():
        s = pd.Series(raw)
        if s.nunique() < 2:
            notes.append(f"'{name}' has one value in these samples: left out.")
            continue
        numeric = (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                   and s.nunique() > MAX_NUMERIC_LEVELS)
        if numeric:
            x = s.to_numpy(dtype=np.float64)
            block = ((x - x.mean()) / x.std())[:, None]
        else:
            levels = sorted(s.astype(str).unique())
            codes = pd.Categorical(s.astype(str), categories=levels).codes
            block = (codes[:, None] == np.arange(1, len(levels))[None, :]).astype(np.float64)
        gain = rank(np.column_stack([base, block])) - rank(base)
        if gain == 0:
            notes.append(f"'{name}' is constant within each paired sample value, which the paired "
                         "design already holds: left out." if nuisance.shape[1] > 1 else
                         f"'{name}' adds nothing the design does not hold: left out.")
            continue
        if gain < block.shape[1]:
            raise CompositionError(
                f"Covariate '{name}' is partly collinear with the pairs or the other covariates "
                "(some of its values occur with one sample value or one level only): leave it "
                "out or merge its rare values.")
        with_cond = np.column_stack([base, block, cond_cols])
        if rank(with_cond) < rank(np.column_stack([base, block])) + cond_cols.shape[1]:
            raise CompositionError(_confounded_text(name, s, s_cond, numeric))
        base = np.column_stack([base, block])
        cols.append(block)
        used.append(name)
        if not numeric:
            for value, who in one_level_samples(s.astype(str), sample_names):
                notes.append(f"'{name}' value '{value}' is held by one sample ({who}): as a "
                             "covariate it fits that sample exactly, so the condition is "
                             "estimated as if that sample were left out.")
    C = np.column_stack(cols) if cols else np.zeros((len(s_cond), 0))
    return C, used, notes


_ACCEPTED = ("A covariate is a category with fewer values than samples, each value in more than one "
             "condition (sex, batch), or a numeric column (age in years), fitted as one slope.")


def _confounded_text(name: str, s: pd.Series, s_cond: np.ndarray, numeric: bool) -> str:
    """Why ``name`` cannot be in the design. As a category with about one value per sample (an age
    as CELLxGENE's "79-year-old stage" text) every value sits in one condition: that is the reason
    to give, with what is accepted, not "confounded with the condition" and a cut list (QA round 6)."""
    from scview.core.pseudobulk import PseudobulkError, numeric_values

    values = s.astype(str)
    n, k = len(values), values.nunique()
    side = {c: sorted(set(values[s_cond == c])) for c in dict.fromkeys(s_cond)}
    if not numeric and k * 2 > n:  # as many values as samples, nearly
        try:
            reads = numeric_values(s, name).notna().all()
        except PseudobulkError:
            reads = False
        hint = (f" Its values are text with a number in each (such as '{values.iloc[0]}'): as text they are "
                "categories; a column of those numbers would be used as one slope." if reads else "")
        return (f"Covariate '{name}' is read as a category, and its {k} values over {n} samples each "
                f"belong to one condition ({'; '.join(f'{c}: {len(v)} values' for c, v in side.items())}): "
                "as a category it stands in for the samples themselves, so no condition effect is left to "
                f"test. {_ACCEPTED}{hint}")
    shown = "; ".join(f"{c}: {', '.join(v[:8])}" + (f" and {len(v) - 8} more" if len(v) > 8 else "")
                      for c, v in side.items())
    return (f"Covariate '{name}' is confounded with the condition ({shown}): the two cannot be separated, so "
            f"it cannot be in the design. {_ACCEPTED}")


def _finite(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


ONE_CONDITION_SHARE = 0.95
ONE_CONDITION_MIN_CELLS = 20


def _one_condition_groups(cell_counts: np.ndarray, groups: list[str]) -> list[str]:
    """Groups whose cells come almost all from one condition, after scaling each
    condition to the same size (conditions x groups counts)."""
    totals = cell_counts.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        return []
    rate = cell_counts / totals
    share = rate.max(axis=0) / np.maximum(rate.sum(axis=0), 1e-300)
    big = cell_counts.sum(axis=0) >= ONE_CONDITION_MIN_CELLS
    return [g for g, s, b in zip(groups, share, big) if b and s >= ONE_CONDITION_SHARE]


# Clusterings scView (or scanpy, Seurat) makes on an embedding; imported labels
# and per-cell annotations are not built on it.
CLUSTERING_RE = re.compile(r"^scview_|^(leiden|louvain|seurat_clusters)$|_sub$", re.I)


def design_warnings(obs: pd.DataFrame, condition_key: str, group_key: str, mask: np.ndarray,
                    batch_key: str | None) -> tuple[list[str], list[str]]:
    """(warnings, notes) where the design, not the test, limits what a
    composition difference means (core/confounding.py): conditions that are also
    batches, and groups built on an embedding corrected for the condition."""
    warnings: list[str] = []
    notes: list[str] = []
    extra = [batch_key] if batch_key and batch_key != condition_key else []
    hit = for_comparison(obs, condition_key, mask, extra)
    if hit is not None:
        warnings.append(f"{hit.message} A difference in composition is then also a difference "
                        "between batches (capture, dissociation, sequencing run).")
    if batch_key and batch_key in obs.columns:
        same = batch_key == condition_key
        if same or check(obs, batch_key, condition_key, mask) is not None:
            how = "is the condition" if same else "lines up with the condition"
            if CLUSTERING_RE.search(group_key):
                warnings.append(
                    f"The embedding was batch-corrected for '{batch_key}', which {how}. Clusters "
                    "built on it are pulled towards an even mix of the conditions, which can hide "
                    "composition differences.")
            else:
                notes.append(
                    f"The embedding was batch-corrected for '{batch_key}', which {how}: if "
                    f"'{group_key}' was built on that embedding, the correction can hide "
                    "composition differences (labels imported or assigned from expression are "
                    "unaffected).")
    return warnings, notes


# ---------------------------------------------------------------------------
# Co-pilot grounding: the last test run on each loaded dataset
# ---------------------------------------------------------------------------

_last: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_last_id: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # (stored id, when) of _last
_last_lock = threading.Lock()


def remember(adaptor, result: CompositionResult) -> str | None:
    """Keep the last result for the co-pilot (held as long as the loaded dataset is: a
    re-processed, reloaded dataset starts without one) and store it; returns the stored
    result's id. The key and label name the whole comparison (conditions, subset, samples
    left out), so a run of another comparison does not supersede this one."""
    result_id = uuid.uuid4().hex
    try:
        with _last_lock:
            _last[adaptor] = result
            _last_id.pop(adaptor, None)
    except TypeError:  # not weak-referenceable (a test double)
        return None
    what = result.comparison()
    future = results_store.keep(adaptor, "composition", result, result_id=result_id,
                                key=f"{what}|{result.sample_key}", label=f"Composition of {what}")
    if future is None:
        return None
    with _last_lock:
        _last_id[adaptor] = (result_id, time.time())
    return result_id


_CAUTION = (
    "- Cell-type proportions between conditions are tested with the samples (donors) as "
    "replicates (Compare > Composition > Between conditions). Never suggest a chi-square or "
    "Fisher test on cell counts: it treats cells as independent and overstates significance."
)


# How many stored runs the co-pilot looks through for one that still fits.
_MAX_RUNS = 12


def _runs(adaptor):
    """The dataset's composition runs, newest first: the one remembered in memory,
    then the stored ones computed on the data it holds now."""
    try:
        with _last_lock:
            mem = _last.get(adaptor)
            mem_id, _ = _last_id.get(adaptor, (None, None))
    except TypeError:  # not weak-referenceable (a test double)
        return
    if mem is not None and not results_store.was_deleted(mem_id):
        yield mem
    did = results_store.dataset_id_of(adaptor)
    if not did:
        return
    for e in results_store.entries(did, "composition", adaptor=adaptor)[:_MAX_RUNS]:
        if e.get("stale"):
            continue
        got = results_store.load(did, e["id"])
        if got is not None and isinstance(got[1], CompositionResult):
            yield got[1]


def _fits(r: CompositionResult, obs: pd.DataFrame) -> bool:
    """Whether a run's columns and groups are still the dataset's."""
    if any(k and k not in obs.columns for k in (r.condition_key, r.sample_key, r.group_key)):
        return False
    groups = obs[r.group_key]
    w = getattr(r, "within", None)
    if w:  # a subset run: the groups among its cells
        if w["column"] not in obs.columns:
            return False
        groups = groups.where(_labels(obs, w["column"]).isin(w["values"]))
    return set(_order(groups)) == {g.group for g in r.groups}  # not renamed / re-clustered


def _pick(adaptor, obs: pd.DataFrame, group_key: str | None = None
          ) -> tuple[CompositionResult | None, CompositionResult | None]:
    """The newest run that still fits and was tested (else the newest that fits),
    and the newest run when it is not that one (its columns changed, or it was not
    tested). ``group_key``: only runs on that column."""
    newest = untested = None
    for r in _runs(adaptor):
        if group_key is not None and r.group_key != group_key:
            continue
        newest = newest or r
        if not _fits(r, obs):
            continue
        if r.tested:
            return r, (newest if newest is not r else None)
        untested = untested or r
    return untested, (newest if newest is not untested else None)


def _last_result(adaptor, obs: pd.DataFrame, group_key: str | None = None) -> CompositionResult | None:
    return _pick(adaptor, obs, group_key)[0]


def _run_name(r: CompositionResult) -> str:
    return f"'{r.group_key}' by '{r.condition_key}'"


def scope_text(r: CompositionResult) -> str:
    """What a run's shares are shares OF and how its samples were paired or blocked,
    from the result's own fields: the co-pilot once read shares within CD14 monocytes
    as shares of all cells, and a run blocked on donor_id as unpaired (QA round 14)."""
    w = getattr(r, "within", None)
    if w:
        n = w.get("n_cells")
        size = f", {n:,} cells" if isinstance(n, int) else ""
        parts = [f"shares of the cells within {w['column']} = {', '.join(map(str, w['values']))}"
                 f"{size} (not of all cells)"]
    else:
        parts = ["shares of all cells"]
    covs = list(getattr(r, "covariates", None) or [])
    pairing = r.pairing or {}
    if r.design == "paired":
        n = pairing.get("n_pairs")
        parts.append(f"paired: each '{r.sample_key}' value is in every condition and is a term in the model"
                     + (f" ({n} of them)" if n else ""))
    if covs:
        parts.append(f"blocked on / adjusted for {', '.join(covs)} (a term in the model)")
    if r.design != "paired" and not covs and r.tested:
        parts.append("samples treated as independent (no donor term in the model)")
    ex = getattr(r, "excluded_samples", None)
    if ex:
        parts.append(f"samples left out on request: {', '.join(map(str, ex[:6]))}"
                     + (f" and {len(ex) - 6} more" if len(ex) > 6 else ""))
    if r.dropped_samples:
        parts.append(f"{len(r.dropped_samples)} samples dropped for too few cells")
    return "; ".join(parts)


def _fact(r: CompositionResult) -> tuple[str, list[str]]:
    """One run's head line (the ChatSource detail) and its per-group lines."""
    trend = getattr(r, "trend", None)
    if trend:
        vs = f"{trend} trend over {trend_coding.order_text(r.conditions, getattr(r, 'scores', None))}"
    else:
        vs = " vs ".join(reversed(r.conditions)) if len(r.conditions) == 2 else ", ".join(r.conditions)
    head = f"{vs} by '{r.group_key}'"
    run = f" (run: {_run_name(r)})"
    scope = scope_text(r)
    if not r.tested:
        detail = f"{head}: proportions only, not tested{run}; {scope}. " + " ".join(r.warnings)
        return detail.strip(), []
    reps = ", ".join(f"{k} {n}" for k, n in r.n_samples.items())
    detail = (f"{head}, samples from '{r.sample_key}' ({reps}); {scope}; {r.test}: "
              f"{r.n_significant} of {len(r.groups)} groups at FDR < {FDR}{run}")
    w = getattr(r, "within", None)
    of = f" of {', '.join(map(str, w['values']))} cells" if w else ""
    lines = []
    for g in sorted(r.groups, key=lambda g: (g.fdr is None, g.fdr or 1.0))[:5]:
        shares = " -> ".join("n/a" if g.props[k] is None else f"{g.props[k] * 100:.1f}%"
                             for k in r.conditions)
        fdr = "n/a" if g.fdr is None else f"{g.fdr:.2g}"
        step = ""
        if trend:
            parts = []
            if getattr(g, "ratio_per_step", None) is not None:
                parts.append(f"odds x{g.ratio_per_step:.2f} per step")
            if getattr(g, "points_per_step", None) is not None:
                parts.append(f"{g.points_per_step:+.2f} points per step")
            if getattr(g, "quad_fdr", None) is not None:
                parts.append(f"quadratic FDR {g.quad_fdr:.2g}")
            step = f"; {', '.join(parts)}" if parts else ""
        lines.append(f"- {g.group}: {shares}{of} ({' -> '.join(r.conditions)}), "
                     f"{'linear trend ' if trend else ''}FDR {fdr}{step}")
    return detail, lines


def _terms(r: CompositionResult) -> tuple[str, ...]:
    w = getattr(r, "within", None) or {}
    return tuple(str(x) for x in (
        *r.conditions, r.condition_key, r.group_key, w.get("column"), *(w.get("values") or []),
        *(getattr(r, "covariates", None) or []), getattr(r, "trend", None) and "trend",
        getattr(r, "trend", None) == "linear+quadratic" and "bend") if x)


def copilot_facts(adaptor, obs: pd.DataFrame) -> list:
    """Every stored run, newest first, as co-pilot facts (core/result_facts.py); those
    computed before the data changed, or whose columns or groups are gone, last and
    without their numbers. An older run of the same comparison is left out unless it was
    tested and the newer was not; the newest tested run is the preferred one (given in full
    first), as ``_pick`` chooses."""
    from scview.core.result_facts import Fact, read_entries, stale_fact, tag

    facts: list[Fact] = []
    old: list[Fact] = []
    seen: set[str] = set()
    tested_seen = False
    compared: dict[str, bool] = {}  # comparison key -> a kept run of it was tested

    def add(r: CompositionResult, rid: str | None, when: float | None) -> None:
        nonlocal tested_seen
        key = f"{r.comparison()}|{r.sample_key}"  # remember()'s store key
        if compared.get(key) or (key in compared and not r.tested):
            return  # an older run of the same comparison (kept: a tested one behind an untested)
        compared[key] = compared.get(key, False) or r.tested
        ref = tag("result:composition", rid)
        detail, lines = _fact(r)
        facts.append(Fact(ref=ref, title=f"composition of {r.comparison()}", detail=detail,
                          lines=lines, terms=_terms(r), when=when, result_id=rid,
                          preferred=r.tested and not tested_seen))
        tested_seen = tested_seen or r.tested

    try:
        with _last_lock:
            mem = _last.get(adaptor)
            mem_id, mem_when = _last_id.get(adaptor, (None, None))
    except TypeError:  # not weak-referenceable (a test double)
        return []
    did = results_store.dataset_id_of(adaptor)
    entries, offer = read_entries(adaptor, "composition", mem_id)
    if not offer:
        mem = None  # its result was deleted
    stale = {e["id"] for e in entries if e.get("stale")}
    if mem is not None and mem_id not in stale and _fits(mem, obs):
        add(mem, mem_id, mem_when)
        if mem_id:
            seen.add(mem_id)
    n_read = 0
    for e in entries:
        if e["id"] in seen:
            continue
        reason = None
        if e["id"] not in stale:
            if n_read >= _MAX_RUNS * 2:
                continue
            got = results_store.load(did, e["id"])
            n_read += 1
            if got is None or not isinstance(got[1], CompositionResult):
                continue
            if _fits(got[1], obs):
                add(got[1], e["id"], e.get("created_at"))
                continue
            reason = "its columns or groups changed after this result"
        if e.get("status") != "superseded" and not e["rerun"]:
            old.append(stale_fact("result:composition", e, reason))
    return facts + old


def grounding_lines(adaptor, obs: pd.DataFrame, query: str = "", view_context: dict | None = None,
                    ) -> tuple[list[str], list[tuple[str, str, str, bool]]]:
    """For the co-pilot: every stored test (core/result_facts.py: an index line each, the
    numbers of the newest tested one and those the question names, stale ones listed only),
    as context lines and a ``(ref, detail, evidence, stale)`` per test, plus the caution on
    cell-level tests wherever conditions exist."""
    from scview.core.result_facts import block

    facts = copilot_facts(adaptor, obs)
    lines, cites = block("Composition tests (samples as replicates, propeller-style)", facts,
                         query, view_context, [_CAUTION])
    if all(f.stale for f in facts) and condition_columns(obs):  # no block with the caution
        lines += [f"\n## Composition between conditions\n{_CAUTION}"]
    return lines, cites
