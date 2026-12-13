"""Ordered conditions: the polynomial coding a trend test fits (healthy < mild < moderate
< severe), shared by the composition test (core/composition.py) and pseudobulk DE
(core/pseudobulk.py ``pseudobulk_trend``).

The levels enter the design as R's ``contr.poly`` codes them for an ordered factor: k - 1
orthonormal polynomial columns of the level scores (rank 1..k by default, or the numbers
given per level), so the model holds every level's own mean, as a factor would, and the
linear column's coefficient is the linear contrast of the level means. Testing it asks
"does the value rise (or fall) along the order", the paper-standard ordinal trend
(Stephenson 2021 tested composition over six severity levels so). A level that departs from
the line (a rise, then a fall at the end) does not inflate the residual: that is the
quadratic column, tested on request.

Effects are given per level step: the slope of the least-squares line through the level
means on the test's scale, ``coefficient / ||scores - mean||`` (the linear column is
``(scores - mean) / ||scores - mean||``). With scores given, per unit of score. A bend
(the quadratic column) is given as the height of the middle of the range over the straight
line joining the end levels (``bend_unit``): positive for a peak, negative for a dip (a rise or
fall that levels off bends too: the middle then sits off the end line as well).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MIN_LEVELS = 3
TRENDS = ("linear", "linear+quadratic")


class TrendError(ValueError):
    """A trend request the test cannot serve (too few levels, bad scores): a 400."""


def level_scores(n_levels: int, scores: Sequence[float] | None = None) -> np.ndarray:
    """The scores of the levels in order: 1..k, or ``scores`` (numbers, increasing)."""
    if n_levels < MIN_LEVELS:
        raise TrendError(
            f"A trend needs at least {MIN_LEVELS} ordered levels (got {n_levels}); for two, compare "
            "them directly.")
    if scores is None:
        return np.arange(1, n_levels + 1, dtype=np.float64)
    x = np.asarray(list(scores), dtype=np.float64)
    if len(x) != n_levels:
        raise TrendError(f"Give one score per level: {n_levels} levels, {len(x)} scores.")
    if not np.isfinite(x).all():
        raise TrendError("Every score must be a number.")
    if (np.diff(x) <= 0).any():
        raise TrendError("Scores must increase along the order of the levels (one per level, no ties).")
    return x


def contr_poly(scores: np.ndarray) -> np.ndarray:
    """R's ``contr.poly(k, scores)``: levels x (k - 1) orthonormal polynomial columns
    (linear first, then quadratic, cubic, ...), each orthogonal to the constant. The sign
    convention is R's (the linear column rises with the score)."""
    x = np.asarray(scores, dtype=np.float64)
    k = len(x)
    V = np.vander(x - x.mean(), k, increasing=True)
    Q, R = np.linalg.qr(V)
    Z = Q * np.sign(np.diag(R))[None, :]
    return Z[:, 1:]


def per_step(coef: np.ndarray | float, scores: np.ndarray) -> np.ndarray | float:
    """The linear column's coefficient as a slope per level step (per unit of score)."""
    x = np.asarray(scores, dtype=np.float64)
    return np.asarray(coef) / float(np.sqrt(((x - x.mean()) ** 2).sum()))


def bend_unit(scores: np.ndarray) -> float:
    """The factor taking the quadratic column's coefficient to the bend's size: how far the
    quadratic part of the fit puts the middle of the score range above the straight line
    joining the first and last levels (negative: below). The quadratic column is
    ``c2 x^2 + c1 x + c0`` of the scores; its height at the mid-range over that line is
    ``-c2 (x_last - x_first)^2 / 4`` (the linear terms cancel), so a peak (a rise, then a
    fall) is positive. On the test's scale: log2 for pseudobulk DE."""
    x = np.asarray(scores, dtype=np.float64)
    q = contr_poly(x)[:, 1]
    c2 = float(np.polyfit(x - x.mean(), q, 2)[0])
    return -c2 * float(x[-1] - x[0]) ** 2 / 4.0


def line_slope(level_means: Sequence[float | None], scores: np.ndarray) -> float | None:
    """The least-squares slope of the level means against the scores (levels without a
    mean left out): a descriptive change per step on the means' own scale."""
    m = np.array([np.nan if v is None else v for v in level_means], dtype=np.float64)
    x = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(m)
    if ok.sum() < 2:
        return None
    xc = x[ok] - x[ok].mean()
    return float((xc * m[ok]).sum() / (xc**2).sum())


def order_text(levels: Sequence[str], scores: Sequence[float] | None = None) -> str:
    """"Healthy < Mild < Severe", with the scores when given: "Healthy (0) < Mild (1)"."""
    if scores is None:
        return " < ".join(map(str, levels))
    return " < ".join(f"{lv} ({s:g})" for lv, s in zip(levels, scores))
