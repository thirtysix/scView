"""edgeR v4's quasi-likelihood pipeline (glmQLFit with legacy=FALSE, then glmQLFTest) on
per-sample counts, vectorised over genes. Pseudobulk DE runs it as ``method="edger_ql"`` (core/pseudobulk.py).

    res = glm_ql(counts, design, coef=-1)          # counts: samples x genes
    res.logFC, res.F, res.pvalue, res.padj          # + dispersion, df_prior, s2_prior, s2_post, ...

The steps, in edgeR v4's order:

1. TMM factors (Robinson & Oshlack 2010) and AveLogCPM (log2 of an intercept-only NB mean with a
   library-scaled prior count of 2, dispersion 0.05).
2. One NB dispersion psi for every gene: the Cox-Reid common dispersion (McCarthy et al 2012) of
   the ``top_proportion`` most abundant genes, top_proportion = chooseLowessSpan(G sqrt(n - p),
   small.n 20, min.span 0.02) (the documented default), maximised over psi^(1/4) by Brent's method.
3. The QL-NB variance sigma^2 mu + psi mu^2 (Chen et al 2025): an average quasi-dispersion
   ``avg`` (two passes of the 90% quantile of a robust lowess trend of s2^(1/4) on AveLogCPM),
   then the GLM refitted at phi = psi / avg.
4. Adjusted deviances: each unit deviance is a scaled chi-square on fractional df matching its
   first two moments; df = (1 - h) k(mu/avg, psi), deviance = d_phi(y, mu) / s(mu/avg, psi), the
   exact NB moments read from a table (``UnitMoments``).
5. Empirical Bayes with unequal df (limma's fitFDistUnequalDF1): s2 ~ s0^2 F(d, d0) with
   log-scale moments for the scale (weights 1/trigamma(d/2), a weighted lowess trend on
   AveLogCPM) and profile likelihood for d0 (Smyth 2004, Phipson et al 2016). With
   ``robust=True`` (as miloR calls glmQLFit) genes whose s2 is an outlier on either side are
   down-weighted in that fit, and right-tail outliers get a smaller d0 of their own.
6. Quasi F-test: LR (null model refitted at phi) / (df_test s2_post) on F(df_test, d0 + df),
   the denominator df capped at the pooled residual df G (n - p).

Provenance: written from the papers (Chen, Chen, Lun, Baldoni & Smyth, NAR 2025 gkaf018; Lund
et al 2012; Chen, Lun & Smyth 2016; Robinson & Oshlack 2010; McCarthy et al 2012; Smyth 2004;
Phipson et al 2016; Cleveland 1979/1981 for lowess), the Bioconductor help pages (argument
documentation) and black-box comparison with R edgeR 4.6.3 / limma 3.64.3, since v1.06 edgeR 5.0.0 /
limma 4.0.1 (its robust prior takes each outlier chance from the robust fit): their outputs, and
the arguments and results of their internal calls, observed by instrumenting the call site.
A licence audit in December 2026 found that earlier versions of the unequal-df prior
(``fit_f_dist_unequal_df``, ``fit_f_dist_robust_unequal_df``), ``tmm_factors`` and the lowess
kernel followed limma/edgeR/R source; those were written again in v1.06 by LLM agents barred from
that source and from the earlier versions, from the papers, the help pages and black-box runs
only. Each rule found by black-box runs is marked "black-box" below. Agreement with R and the parts that differ: see
``tests/test_edger_ql.py`` and the module's report (median |d log10 p| ~2e-5 on Kang pseudobulk).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import special, stats

# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------

_GOLD = 0.5 * (3.0 - math.sqrt(5.0))
_EPS = math.sqrt(np.finfo(float).eps)


def brent_min(f, a: float, b: float, tol: float) -> float:
    """Brent's (1973) golden-section / parabolic minimiser on [a, b] with absolute tolerance
    ``tol`` (the published algorithm, as used by R's ``optimize``)."""
    v = w = x = a + _GOLD * (b - a)
    fv = fw = fx = f(x)
    d = e = 0.0
    tol3 = tol / 3.0
    while True:
        xm = 0.5 * (a + b)
        tol1 = _EPS * abs(x) + tol3
        t2 = 2.0 * tol1
        if abs(x - xm) <= t2 - 0.5 * (b - a):
            return x
        p = q = r = 0.0
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(0.5 * q * r) or p <= q * (a - x) or p >= q * (b - x):
            e = (b - x) if x < xm else (a - x)
            d = _GOLD * e
        else:
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:
                d = tol1 if x < xm else -tol1
        u = x + d if abs(d) >= tol1 else (x + tol1 if d > 0.0 else x - tol1)
        fu = f(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu


def choose_lowess_span(n: int, small_n: float = 50, min_span: float = 0.3, power: float = 1 / 3) -> float:
    """limma's chooseLowessSpan (documented formula)."""
    if n <= small_n:
        return 1.0
    return float(min(min_span + (1 - min_span) * (small_n / n) ** power, 1.0))


# ---------------------------------------------------------------------------
# Negative binomial pieces
# ---------------------------------------------------------------------------


def unit_deviance(y: np.ndarray, mu: np.ndarray, phi) -> np.ndarray:
    """NB unit deviance 2[y log(y/mu) - (y + 1/phi) log((1 + phi y)/(1 + phi mu))]; 0 where mu = 0."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    pos = mu > 0
    m = np.where(pos, mu, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / m), 0.0)
        t2 = (y + 1.0 / phi) * np.log1p(phi * (y - m) / (1.0 + phi * m))
        # y = 0: (2/phi) log(1 + phi mu) in plain floating point, which is exactly 0 once phi mu is
        # below machine precision (as edgeR's: matters only for fits with a diverging coefficient)
        d0 = (2.0 / phi) * np.log(1.0 + phi * m)
    return np.where(pos, np.where(y > 0, np.maximum(2.0 * (t1 - t2), 0.0), d0), 0.0)


def nb_loglik(y: np.ndarray, mu: np.ndarray, phi: float) -> np.ndarray:
    r = 1.0 / phi
    pos = mu > 0
    m = np.where(pos, mu, 1.0)
    ll = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1.0)
          - r * np.log1p(phi * m) + np.where(y > 0, y * np.log(phi * m / (1.0 + phi * m)), 0.0))
    return np.where(pos, ll, np.where(y > 0, -np.inf, 0.0))


# ---------------------------------------------------------------------------
# Moments of the NB unit deviance
# ---------------------------------------------------------------------------

_SUM_SD = 15.0  # window: mean +- 15 SD, and at least 40 decay lengths of the right tail
_N_INT = 400  # counts summed one by one; beyond them the sum is an integral (Simpson in log y)


def deviance_moments(m: np.ndarray, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of the unit deviance d(y, m, phi) for y ~ NB(mean m, dispersion phi).

    The pmf (gamma-function form) times d and d^2 is summed count by count over the first
    ``_N_INT`` counts of the window; the rest of a wider window is the integral from half a count
    before its start (midpoint rule, error ~ f''/24, negligible where f varies on a scale of tens
    of counts), by Simpson's rule on a log-spaced grid. Relative error < 1e-5 against brute-force
    sums for phi 0.005..3 and m 1e-6..2e4 (tests)."""
    m = np.atleast_1d(np.asarray(m, dtype=np.float64))
    r = 1.0 / phi
    sd = np.sqrt(m * (1.0 + phi * m))
    lo = np.maximum(0.0, np.floor(m - _SUM_SD * sd))
    hi = np.ceil(m + np.maximum(_SUM_SD * sd, 40.0 * (1.0 + phi * m)) + 15.0)
    k = np.arange(_N_INT, dtype=np.float64)
    ya = lo[:, None] + k[None, :]
    wa = (ya <= hi[:, None]).astype(np.float64)
    a = lo + _N_INT - 0.5  # integral part over [a, hi + 0.5] where needed
    need = hi > lo + _N_INT - 1
    b = np.where(need, hi + 0.5, a + 1.0)
    nb = _N_INT  # even number of Simpson intervals
    u = np.linspace(0.0, 1.0, nb + 1)
    la, lb = np.log(a), np.log(b)
    yb = np.exp(la[:, None] + (lb - la)[:, None] * u[None, :])
    simpson = np.ones(nb + 1)
    simpson[1:-1:2] = 4.0
    simpson[2:-1:2] = 2.0
    wb = np.where(need[:, None], yb * ((lb - la) / (3.0 * nb))[:, None] * simpson[None, :], 0.0)
    y = np.concatenate([ya, yb], axis=1)
    wt = np.concatenate([wa, wb], axis=1)
    mm = m[:, None]
    lp = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1.0)
          + r * np.log(r / (r + mm)) + y * np.log(mm / (r + mm)))
    p = wt * np.exp(lp)
    d = unit_deviance(y, mm, phi)
    tot = p.sum(axis=1)
    E = (p * d).sum(axis=1) / tot
    V = (p * (d - E[:, None]) ** 2).sum(axis=1) / tot
    return E, V


# ---------------------------------------------------------------------------
# Smoothers
# ---------------------------------------------------------------------------


def _anchor_index(xs: np.ndarray, delta: float) -> np.ndarray:
    """lowess anchors on sorted x: the first point, then each point more than ``delta`` beyond the
    previous anchor, and the last point."""
    n = len(xs)
    if delta <= 0:
        idx = np.flatnonzero(np.r_[True, np.diff(xs) > 0])
    else:
        idx = [0]
        last = xs[0]
        nxt = np.searchsorted(xs, last + delta, side="right")
        while nxt < n - 1:
            idx.append(nxt)
            last = xs[nxt]
            nxt = np.searchsorted(xs, last + delta, side="right")
        idx = np.asarray(idx)
    if idx[-1] != n - 1:
        idx = np.r_[idx, n - 1]
    return idx


def weighted_lowess(x: np.ndarray, y: np.ndarray, w: np.ndarray, span: float, delta: float) -> np.ndarray:
    """Local linear regression with prior weights (limma's weightedLowess, one iteration, as its
    help page describes it): each anchor's window is the smallest set of nearest neighbours whose
    prior weights reach ``span`` of the total; tricube distance weights times prior weights;
    anchors as in lowess (points more than ``delta`` beyond the last anchor); linear interpolation
    between anchors. Vectorised over anchors (black-box identical to limma to ~1e-14)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = len(x)
    o = np.argsort(x, kind="stable")
    xs, ys, ws = x[o], y[o], w[o]
    if n == 1:
        return y.copy()
    # Span 1: every point, also those of no weight beyond the last weighted one (black-box: limma's
    # trend to 5e-7). Asked for as the whole weight, rounding of the running sum decided whether the
    # window went on to them, so the trend moved by 1.5% between CPU types.
    target = span * ws.sum() if span < 1.0 else np.inf
    a = _anchor_index(xs, delta)
    x0 = xs[a]
    k = _kernels().get("wlowess")
    if k is not None:
        out = np.empty(n)
        out[o] = np.interp(xs, x0, k(xs, ys, ws, float(target), a.astype(np.int64)))
        return out
    cw = np.r_[0.0, np.cumsum(ws)]
    # window radius: the smallest r with weight(|x - x0| <= r) >= target, by bisection
    lo_r = np.zeros(len(a))
    hi_r = np.full(len(a), xs[-1] - xs[0] + 1.0)
    for _ in range(200):
        mid = 0.5 * (lo_r + hi_r)
        wt = cw[np.searchsorted(xs, x0 + mid, side="right")] - cw[np.searchsorted(xs, x0 - mid, side="left")]
        ok = wt >= target * (1 - 1e-15)
        hi_r = np.where(ok, mid, hi_r)
        lo_r = np.where(ok, lo_r, mid)
        if np.all(hi_r - lo_r <= 1e-15 * np.maximum(1.0, np.abs(x0))):
            break
    li = np.searchsorted(xs, x0 - hi_r, side="left")
    ri = np.searchsorted(xs, x0 + hi_r, side="right") - 1
    h = np.maximum(x0 - xs[li], xs[ri] - x0)
    D = np.abs(xs[None, :] - x0[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(h[:, None] > 0, D / h[:, None], np.where(D == 0, 0.0, 2.0))
    tw = np.clip(1.0 - u**3, 0.0, None) ** 3
    ww = tw * ws[None, :]
    sw = ww.sum(axis=1)
    # No weight left once tricube is applied (a zero-weight anchor whose weighted neighbours all
    # sit at the window's edge: Milo rows with no df): the window's prior-weighted mean
    cwy = np.r_[0.0, np.cumsum(ws * ys)]
    wsum = cw[ri + 1] - cw[li]
    flat = np.where(wsum > 0, (cwy[ri + 1] - cwy[li]) / np.where(wsum > 0, wsum, 1.0), ys[a])
    empty = sw <= 0
    sw = np.where(empty, 1.0, sw)
    mx = (ww @ xs) / sw
    my = (ww @ ys) / sw
    dx = xs[None, :] - mx[:, None]
    vx = (ww * dx * dx).sum(axis=1)
    cxy = (ww * dx) @ ys
    lin = vx > 1e-12 * np.maximum(1.0, mx * mx) * sw
    fit = np.where(lin, my + np.where(lin, cxy / np.where(lin, vx, 1.0), 0.0) * (x0 - mx), my)
    fit = np.where(empty, flat, fit)
    out = np.empty(n)
    out[o] = np.interp(xs, x0, fit)
    return out


def lowess_delta(x: np.ndarray, npts: int = 200) -> float:
    """weightedLowess's anchor spacing for ``npts`` anchors: the d with
    ``npts * d = sum(min(gap, d))`` over the gaps between sorted distinct x (0 when there are no
    more than ``npts`` distinct values). Matches limma's delta (black-box, 8 cases)."""
    g = np.sort(np.diff(np.unique(np.asarray(x, dtype=np.float64))))[::-1]  # largest first
    m = len(g)
    if m + 1 <= npts:
        return 0.0
    tail = np.concatenate([np.cumsum(g[::-1])[::-1], [0.0]])  # tail[k] = sum(g[k:])
    for k in range(min(m, npts)):  # exactly the k largest gaps exceed d
        d = tail[k] / (npts - k)
        if (k == 0 or g[k - 1] > d) and d >= g[k]:
            return float(d)
    return float(tail[0] / npts)


def _clowess_numpy(x: np.ndarray, y: np.ndarray, f: float, nsteps: int, delta: float) -> np.ndarray:
    """``_clowess_loop`` without numba (same rules, same numbers): numpy over all points at each
    fitting point, h as the q-th smallest distance."""
    n = len(x)
    fit = np.empty(n)
    if n == 0:
        return fit
    q = min(max(int(math.floor(f * n)), 2), n)
    tiny_sd = 0.001 * (x[-1] - x[0])
    rw = np.ones(n)
    for step in range(nsteps + 1):
        last = -1
        i = 0
        while i < n:
            x0 = x[i]
            d = np.abs(x - x0)
            h = np.partition(d, q - 1)[q - 1]
            if h > 0.0:
                t = d / h
                w = np.where(t <= 0.001, 1.0, np.where(t > 0.999, 0.0, (1.0 - np.minimum(t, 1.0) ** 3) ** 3))
            else:
                w = (d <= 0.0).astype(np.float64)
            w *= rw
            sw = w.sum()
            if sw > 0.0:
                mx = (w * x).sum() / sw
                my = (w * y).sum() / sw
                sxx = (w * (x - mx) ** 2).sum()
                if math.sqrt(sxx / sw) > tiny_sd:
                    fit[i] = my + (w * (x - mx) * (y - my)).sum() / sxx * (x0 - mx)
                else:
                    fit[i] = my
            else:
                fit[i] = y[i]
            j = int(np.searchsorted(x, x0, side="right"))  # past the points tied with x0
            fit[i + 1:j] = fit[i]
            if last >= 0 and i - last > 1:
                fit[last + 1:i] = fit[last] + (fit[i] - fit[last]) * (x[last + 1:i] - x[last]) / (x0 - x[last])
            last = j - 1
            if last >= n - 1:
                break
            i = max(last + 1, int(np.searchsorted(x, x[last] + delta, side="right")) - 1)
        if step == nsteps:
            break
        res = np.abs(y - fit)
        c = 6.0 * np.median(res)
        if c <= 0.0 or c < 1e-7 * res.mean():
            break
        u = res / c
        rw = np.where(u <= 0.001, 1.0, np.where(u > 0.999, 0.0, (1.0 - np.minimum(u, 1.0) ** 2) ** 2))
    return fit


def r_lowess(x: np.ndarray, y: np.ndarray, f: float, iterations: int = 3) -> np.ndarray:
    """R's lowess(x, y, f, iter) fitted values in the input order, delta = 1% of the range of x (R's
    default): Cleveland's (1979) robust locally weighted regression, with the details R's lowess
    settles matched by black-box runs (see ``_clowess_loop``; numpy ``_clowess_numpy`` without numba).
    Agrees with R 4.6.1 to ~1e-14; statsmodels' lowess, a different reading of the same paper,
    differs from R by up to ~1e-5 with delta > 0 and more on tied x."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    xs, ys = np.ascontiguousarray(x[order]), np.ascontiguousarray(y[order])
    delta = 0.01 * float(xs[-1] - xs[0]) if len(xs) else 0.0
    k = _kernels().get("clowess")
    fit = np.empty(len(x))
    fit[order] = (k if k is not None else _clowess_numpy)(xs, ys, float(f), int(iterations), delta)
    return fit


# ---------------------------------------------------------------------------
# NB GLM fitting (log link, offsets, a dispersion per gene or constant)
# ---------------------------------------------------------------------------


def design_groups(X: np.ndarray) -> np.ndarray | None:
    """Group label per sample when the design is a one-way layout (as many distinct rows as
    columns, full rank), else None."""
    _, inv = np.unique(np.round(X, 12), axis=0, return_inverse=True)
    inv = np.ravel(inv)
    if inv.max() + 1 == X.shape[1]:
        return inv
    return None


def _fit_one_group(y: np.ndarray, off: np.ndarray, phi, tol: float = 1e-11, maxit: int = 60) -> np.ndarray:
    """Intercept-only NB MLE per gene (columns of y: samples x genes). Returns beta (-inf if all 0)."""
    tot = y.sum(axis=0)
    eo = np.exp(off)
    b = np.log(np.maximum(tot, 1e-300) / eo.sum(axis=0))
    pos = tot > 0
    k = _kernels().get("one_group")
    if k is not None:
        ph = np.broadcast_to(np.asarray(phi, dtype=np.float64), b.shape).copy()
        return k(np.ascontiguousarray(y, dtype=np.float64), np.ascontiguousarray(off, dtype=np.float64), ph, b, tol, maxit)
    for _ in range(maxit):
        mu = np.exp(b + off)
        den = 1.0 + phi * mu
        score = ((y - mu) / den).sum(axis=0)
        info = (mu / den).sum(axis=0)
        step = np.where(pos, score / np.where(info > 0, info, 1.0), 0.0)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    return np.where(pos, b, -np.inf)


def glm_fit(counts: np.ndarray, X: np.ndarray, offset: np.ndarray, phi, groups: np.ndarray | None = None,
            maxit: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """NB GLM fits for every gene (columns of ``counts``, samples x genes): (coefficients p x genes,
    fitted means samples x genes). ``offset`` is samples or samples x genes; ``phi`` scalar or per gene."""
    y = np.asarray(counts, dtype=np.float64)
    n, G = y.shape
    off = np.broadcast_to(np.asarray(offset, dtype=np.float64).reshape(n, -1), (n, G))
    phi = np.broadcast_to(np.asarray(phi, dtype=np.float64), (G,))
    if groups is None:
        groups = design_groups(X)
    if groups is not None:
        k = int(groups.max()) + 1
        gb = np.empty((k, G))
        mu = np.zeros((n, G))
        for j in range(k):
            idx = groups == j
            gb[j] = _fit_one_group(y[idx], off[idx], phi)
            mu[idx] = np.where(np.isfinite(gb[j]), np.exp(gb[j] + off[idx]), 0.0)
        # design coefficients from the group means: X_unique @ beta = group beta
        first = np.array([np.flatnonzero(groups == j)[0] for j in range(k)])
        Xu = X[first]
        with np.errstate(invalid="ignore"):
            coef = np.linalg.solve(Xu, np.where(np.isfinite(gb), gb, -1e8))
        return coef, mu
    return _glm_irls(y, X, off, phi, maxit)


_LM_START = 1e-6  # first damping, as a share of the largest diagonal of X'WX (edgeR's mglmLevenberg, black-box)
# Retries allowed in one iteration before a gene keeps its last fit: our own guard, so that the loop ends (at the
# optimum, rounding can make the recomputed deviance read higher however small the step). 52 doublings lift the
# damping from its floor (machine epsilon x the largest diagonal) to that diagonal, where the step is about
# score / diagonal; 53 more take such a step below the rounding of a coefficient; 23 are spare, for a score up to
# ~1e7 times the diagonal. After that a retry can change nothing.
_LM_RETRIES = 128


def _glm_irls(y, X, off, phi, maxit, tol: float = 1e-6):
    """Levenberg-Marquardt damped Fisher scoring vectorised over genes (general designs; McCarthy et al 2012),
    along the path edgeR 5.0.0's mglmLevenberg takes. The path matters: where a coefficient diverges (a
    condition or donor with all-zero counts) the fitted means left there, ~1e-7, depend only on where the
    iterations stop, and the Cox-Reid term of the common dispersion takes their log. Black-box rules:

    * start: an intercept alone, the mean of y / N with weights N / (1 + phi N), N = exp(off);
    * step: (X'WX + lambda I)^-1 score, lambda = 1e-6 max diag(X'WX) of the first iteration;
    * a step that raises the deviance is retried with lambda doubled; a step taken at the first try divides
      lambda by 10 for the next iteration, one that needed retries leaves lambda as it is;
    * stop after the step whose score . step is below ``tol``."""
    n, G = y.shape
    p = X.shape[1]
    beta = np.zeros((p, G))
    tot = y.sum(axis=0)
    w0 = 1.0 / (1.0 + phi[None, :] * np.exp(off))
    beta[0] = np.log(np.maximum((w0 * y).sum(axis=0), 1e-300) / (w0 * np.exp(off)).sum(axis=0))
    if not np.allclose(X[:, 0], 1.0):  # no intercept column: least squares on the null fit
        beta = np.linalg.lstsq(X, np.broadcast_to(beta[0], (n, G)), rcond=None)[0]
    mu = np.exp(X @ beta + off)
    dev = unit_deviance(y, mu, phi[None, :]).sum(axis=0)
    active = tot > 0
    mu[:, ~active] = 0.0
    idx = np.arange(p)
    lam = np.zeros(G)
    for it in range(maxit):
        if not active.any():
            break
        a = np.flatnonzero(active)
        ma, ya, oa, pa = mu[:, a], y[:, a], off[:, a], phi[a]
        den = 1.0 + pa[None, :] * ma
        score = X.T @ ((ya - ma) / den)
        XtWX = np.einsum("ni,ng,nj->gij", X, ma / den, X)
        top = XtWX[:, idx, idx].max(axis=1)
        if it == 0:
            lam[a] = _LM_START * top
        # below rounding error the damping changes nothing but keeps the matrix invertible
        la = np.maximum(lam[a], np.finfo(float).eps * top)
        b_old, d_old = beta[:, a], dev[a]
        cand, mu_c, d_c, step = b_old.copy(), ma.copy(), d_old.copy(), np.zeros_like(b_old)
        retried = np.zeros(len(a), dtype=bool)
        todo = np.arange(len(a))
        for _ in range(1 + _LM_RETRIES):
            if not todo.size:
                break
            A = XtWX[todo]
            A[:, idx, idx] += la[todo][:, None]
            st = np.linalg.solve(A, score[:, todo].T[..., None])[..., 0].T
            bt = b_old[:, todo] + st
            mt = np.exp(np.clip(X @ bt + oa[:, todo], -700.0, 700.0))
            dt = unit_deviance(ya[:, todo], mt, pa[None, todo]).sum(axis=0)
            ok = dt <= d_old[todo]
            good = todo[ok]
            cand[:, good], mu_c[:, good], d_c[good], step[:, good] = bt[:, ok], mt[:, ok], dt[ok], st[:, ok]
            todo = todo[~ok]
            la[todo] *= 2.0
            retried[todo] = True
        # a gene still in todo has step 0, which ends it below
        beta[:, a], mu[:, a], dev[a] = cand, mu_c, d_c
        lam[a] = np.where(retried, la, la / 10.0)
        active[a[(score * step).sum(axis=0) < tol]] = False
    return beta, mu


def leverage(mu: np.ndarray, X: np.ndarray, phi, groups: np.ndarray | None = None) -> np.ndarray:
    """Hat values of the working weighted least squares, W = mu / (1 + phi mu)."""
    phi = np.asarray(phi, dtype=np.float64)
    W = mu / (1.0 + phi * mu)
    if groups is not None:
        h = np.zeros_like(W)
        for j in range(int(groups.max()) + 1):
            idx = groups == j
            s = W[idx].sum(axis=0)
            h[idx] = np.where(s > 0, W[idx] / np.where(s > 0, s, 1.0), 0.0)
        return h
    A = np.einsum("ni,ng,nj->gij", X, W, X)
    Ai = np.linalg.pinv(A)
    return np.clip(W * np.einsum("ni,gij,nj->ng", X, Ai, X), 0.0, 1.0)


def tmm_factors(counts: np.ndarray, lib: np.ndarray) -> np.ndarray:
    """TMM normalisation factors (Robinson & Oshlack 2010; edgeR calcNormFactors defaults: 30% of
    log ratios and 5% of abundances trimmed each side, precision weights, reference = the sample
    whose upper-quartile count fraction is nearest the mean). One implementation serves both
    pipelines: this is ``voom.norm_factors(counts, "TMM", lib)``."""
    from scview.core.voom import norm_factors

    return norm_factors(np.asarray(counts, dtype=np.float64), "TMM", np.asarray(lib, dtype=np.float64))


def nb_deviance(y: np.ndarray, mu: np.ndarray, phi) -> np.ndarray:
    return unit_deviance(y, mu, np.asarray(phi, dtype=np.float64)).sum(axis=0)


def add_prior_count(y: np.ndarray, lib: np.ndarray, prior_count: float) -> tuple[np.ndarray, np.ndarray]:
    """edgeR's addPriorCount (as documented): prior scaled by library size, library sizes
    increased by twice the scaled prior. Returns (y + prior, log offsets)."""
    pc = prior_count * lib / lib.mean()
    return y + pc[:, None], np.log(lib + 2.0 * pc)


def ave_log_cpm(counts: np.ndarray, lib: np.ndarray, prior_count: float = 2.0, dispersion: float = 0.05) -> np.ndarray:
    """edgeR's aveLogCPM: log2 of the NB intercept-only mean per million after adding a prior count."""
    y, off = add_prior_count(np.asarray(counts, dtype=np.float64), lib, prior_count)
    b = _fit_one_group(y, np.broadcast_to(off[:, None], y.shape), dispersion, tol=1e-13)
    return (b + math.log(1e6)) / math.log(2.0)


def _cox_reid_apl(y, X, off, phi, groups):
    _, mu = glm_fit(y, X, off, phi, groups)
    ll = nb_loglik(y, mu, phi).sum(axis=0)
    W = mu / (1.0 + phi * mu)
    A = np.einsum("ni,ng,nj->gij", X, W, X)
    return float(np.sum(ll - 0.5 * _chol_logdet(A)))


_PIVOT_FLOOR = 1e-20  # Cholesky pivots below this are set to it (edgeR's APL, black-box)
_PIVOT_REL = 1e-12  # ... and pivots below this share of their diagonal (rounding noise)


def _chol_logdet(A: np.ndarray) -> np.ndarray:
    """log det of each p x p matrix in A (G x p x p) by Cholesky, flooring pivots at 1e-20, so a
    level with no expression (zero weights) adds a constant instead of -inf."""
    G, p, _ = A.shape
    L = np.zeros_like(A)
    out = np.zeros(G)
    for j in range(p):
        d = A[:, j, j] - np.sum(L[:, j, :j] ** 2, axis=1)
        # a pivot that is rounding noise (a level with no weight) is set to the floor too
        d = np.where(d < np.maximum(_PIVOT_FLOOR, _PIVOT_REL * A[:, j, j]), _PIVOT_FLOOR, d)
        out += np.log(d)
        L[:, j, j] = np.sqrt(d)
        for i in range(j + 1, p):
            L[:, i, j] = (A[:, i, j] - np.sum(L[:, i, :j] * L[:, j, :j], axis=1)) / L[:, j, j]
    return out


def common_dispersion(counts: np.ndarray, X: np.ndarray, offset: np.ndarray, groups=None,
                      interval: tuple[float, float] = (0.0, 4.0), tol: float = 1e-5, min_row_sum: float = 5) -> float:
    """Cox-Reid common dispersion (McCarthy et al 2012): maximise the summed adjusted profile
    likelihood over phi^(1/4) in interval^(1/4) with Brent's method (as edgeR's dispCoxReid)."""
    y = np.asarray(counts, dtype=np.float64)
    y = y[:, y.sum(axis=0) >= min_row_sum]
    off = np.broadcast_to(np.asarray(offset, dtype=np.float64)[:, None], y.shape)
    lo, hi = interval[0] ** 0.25, interval[1] ** 0.25
    kern = _kernels().get("apl_oneway")
    if kern is not None and groups is not None:
        yc, oc = np.ascontiguousarray(y), np.ascontiguousarray(off)
        gr = np.asarray(groups, dtype=np.int64)
        k = int(gr.max()) + 1
        gb = np.full((k, y.shape[1]), np.nan)
        Xc = np.ascontiguousarray(X, dtype=np.float64)

        def f(p):
            return -kern(yc, oc, gr, k, Xc, max(p, 1e-300) ** 4, gb, 1e-11, 60, _PIVOT_FLOOR)
    else:
        def f(p):
            return -_cox_reid_apl(y, X, off, max(p, 1e-300) ** 4, groups)
    par = brent_min(f, lo, hi, tol)
    return float(par**4)


def top_proportion(n_genes: int, df_residual: int) -> float:
    return choose_lowess_span(n_genes * math.sqrt(df_residual), small_n=20, min_span=0.02)


# ---------------------------------------------------------------------------
# Adjusted deviances and residual df (edgeR v4)
# ---------------------------------------------------------------------------

_MIN_DF = 1e-8
_TINY_MU = 1e-6
_GRID_STEP = 0.25  # spacing of the moment table in log(mean)
_M_FLOOR = 1e-10


class UnitMoments:
    """Scaled chi-square approximation of the NB unit deviance at dispersion ``psi``: for mean m,
    df k(m) = 2E^2/V and scale s(m) = V/(2E) from the exact moments (``deviance_moments``) on a
    log-spaced table, read by a cubic spline in log m on log E and log V. The table grows to cover
    the means asked for; below ``_M_FLOOR`` k is taken proportional to m (its limit) and s fixed.

    edgeR's own k and s are not exact moments everywhere: within ~1e-4 of them for means up to ~50,
    then up to 0.1% (psi 0.1) to 0.3% (psi 3) apart, constant above means ~1e4 at large psi
    (black-box). That approximation is not reproduced; it is most of the remaining difference
    in s2.prior (~1e-3) and p-values (median |d log10 p| ~2e-5)."""

    def __init__(self, psi: float, step: float = _GRID_STEP):
        self.psi = float(psi)
        self.step = step
        self.t = None

    def _build(self, lo: float, hi: float) -> None:
        from scipy.interpolate import CubicSpline

        k = max(int(math.ceil((hi - lo) / self.step)), 3)
        self.t = np.linspace(lo, hi, k + 1)
        self.dt = self.t[1] - self.t[0]
        E, V = deviance_moments(np.exp(self.t), self.psi)
        self._cE = CubicSpline(self.t, np.log(E)).c
        self._cV = CubicSpline(self.t, np.log(V)).c

    def _eval(self, c: np.ndarray, lt: np.ndarray, idx: np.ndarray, dx: np.ndarray) -> np.ndarray:
        return ((c[0, idx] * dx + c[1, idx]) * dx + c[2, idx]) * dx + c[3, idx]

    def ensure(self, lo: float, hi: float) -> None:
        """Make the table cover log means lo..hi."""
        if self.t is None or lo < self.t[0] or hi > self.t[-1]:
            a = lo - self.step if self.t is None else min(lo - self.step, self.t[0])
            b = hi + self.step if self.t is None else max(hi + self.step, self.t[-1])
            self._build(a, b)

    def __call__(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray(m, dtype=np.float64)
        lt = np.log(np.maximum(m, _M_FLOOR))
        self.ensure(float(lt.min()), float(lt.max()))
        idx = np.clip(((lt - self.t[0]) / self.dt).astype(np.int64), 0, len(self.t) - 2)
        dx = lt - self.t[idx]
        E = np.exp(self._eval(self._cE, lt, idx, dx))
        V = np.exp(self._eval(self._cV, lt, idx, dx))
        k = 2.0 * E * E / V
        k = np.where(m < _M_FLOOR, k * m / _M_FLOOR, k)
        return k, V / (2.0 * E)


def adjusted_deviance(y: np.ndarray, mu: np.ndarray, X: np.ndarray, psi: float, avg: float,
                      groups: np.ndarray | None = None, um: UnitMoments | None = None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """edgeR v4 adjusted unit deviances and df (black-box verified against glmQLFit keep.unit.mat):
    the GLM is at phi = psi/avg; m = mu/avg; unit df = (1 - h) k(m, psi), unit deviance
    d_phi(y, mu) / s(m, psi). Returns (deviance.adj, df.residual.adj, unit dev adj, unit df adj)."""
    phi = psi / avg
    pos = mu > 0
    um = UnitMoments(psi) if um is None else um
    h = leverage(mu, X, phi, groups)
    kern = _kernels().get("adjust")
    if kern is not None and pos.any():
        mp = mu[pos]
        um.ensure(math.log(max(float(mp.min()) / avg, _M_FLOOR)), math.log(max(float(mp.max()) / avg, _M_FLOOR)))
        uda, udf = kern(np.ascontiguousarray(y, dtype=np.float64), np.ascontiguousarray(mu), np.ascontiguousarray(h),
                        float(phi), float(avg), float(um.t[0]), float(um.dt), um._cE, um._cV, _M_FLOOR)
        return uda.sum(axis=0), udf.sum(axis=0), uda, udf
    m = np.where(pos, mu / avg, 1.0)
    k, s = um(m)
    udf = np.where(pos, (1.0 - h) * k, 0.0)
    uda = np.where(pos, unit_deviance(y, mu, phi) / s, 0.0)
    return uda.sum(axis=0), udf.sum(axis=0), uda, udf


def average_ql_dispersion(y, mu, X, psi, ave_log_cpm_, groups=None, iterations: int = 2,
                          um: UnitMoments | None = None) -> float:
    """edgeR v4's average quasi-dispersion (black-box rule, matches .cxx_compute_ave_qd exactly when
    fed R's adjusted deviances): start at 1; each iteration takes the 90% quantile of a robust lowess
    trend (span 0.5, 3 robustness iterations) of the adjusted s2^(1/4) against AveLogCPM, to the 4th."""
    a = 1.0
    um = UnitMoments(psi) if um is None else um
    tiny = mu < _TINY_MU
    for _ in range(iterations):
        _D, F, uda, _f = adjusted_deviance(y, mu, X, psi, a, groups, um)
        # units fitted at (almost) zero by a diverging coefficient add df but no deviance here, so a
        # gene made only of perfect fits and such units has s2 = 0 (as edgeR's, black-box; such
        # genes arise only in designs that are not one-way)
        D = np.where(tiny, 0.0, uda).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s2 = D / F
        ok = F > _MIN_DF  # genes with (almost) no residual df are left out of the trend
        tr = r_lowess(ave_log_cpm_[ok], s2[ok] ** 0.25, 0.5, 3)
        a = max(float(np.quantile(tr, 0.9)) ** 4, 1.0)
    return a


# ---------------------------------------------------------------------------
# Empirical Bayes with unequal df (limma's fitFDistUnequalDF1, written from its help page, Smyth 2004,
# Phipson et al 2016 and Chen et al 2025; every detail the help page leaves open was settled by running
# limma 4.0.1 as a black box, with 3.68.5 alongside where they differ, research/v106/limma/notes.md)
# ---------------------------------------------------------------------------

# d0 is searched as u = d0 / (d0 + 2) on this interval (d0 from 2 to 9998) by Brent's method with this
# absolute tolerance; limma's df2 agrees to ~1e-11 with exactly these three numbers (black-box)
_U_RANGE = (0.5, 0.9998)
_U_TOL = 2.0**-13
# values whose df1 is below this are left out of the plain fit (black-box: 0.01 itself is kept)
_EB_MIN_DF = 0.01
# x below this share of the median positive x is raised to it before logs are taken (black-box)
_X_FLOOR = 1e-12
# the default lowess span: chooseLowessSpan(n, small.n = 500), n counting every value (help page; black-box)
_SPAN_SMALL_N = 500


# Bounds of the trend's weights, as multiples of their 75% quantile over all values, those left out (weight 0)
# included. Black-box: limma 4.0.1's fitFDistUnequalDF1 perturbed one value at a time gives its smoother's
# weights; 59 inputs. With over 75% of the values left out the quantile is 0 and the kept ones weigh the same.
_WEIGHT_Q, _WEIGHT_LO, _WEIGHT_HI = 0.75, 1e-8, 100.0


def _log_scale_base(x: np.ndarray, df1: np.ndarray, keep: np.ndarray, weights: np.ndarray,
                    covariate: np.ndarray | None, span: float | None) -> np.ndarray:
    """Per value, the weighted mean (or, with a covariate, the weighted lowess trend) of
    e = log x - digamma(df1/2) + log(df1/2), whose expectation is log s0^2 - digamma(d0/2) + log(d0/2)
    (Smyth 2004, section 6.2). The weights are 1/trigamma(df1/2), the inverse of e's chi-square
    variance, times the prior weights; values not kept weigh 0. For the trend they are bounded
    (``_WEIGHT_Q``), for the mean they are not."""
    half = np.where(keep, df1, 1.0) / 2.0
    e = np.where(keep, np.log(x) - special.digamma(half) + np.log(half), 0.0)
    w = np.where(keep, weights / special.polygamma(1, half), 0.0)
    if covariate is None:
        return np.full(len(x), float(np.sum(w * e) / np.sum(w)))
    typical = float(np.quantile(w, _WEIGHT_Q))
    w = np.where(w > 0, np.clip(w, _WEIGHT_LO * typical, _WEIGHT_HI * typical) if typical > 0 else 1.0, 0.0)
    cov = np.asarray(covariate, dtype=np.float64)
    if span is None:
        span = choose_lowess_span(len(x), small_n=_SPAN_SMALL_N)
    return weighted_lowess(cov, e, w, span, lowess_delta(cov))


def _unequal_fit(x: np.ndarray, df1: np.ndarray, keep: np.ndarray, weights: np.ndarray,
                 covariate: np.ndarray | None, span: float | None) -> tuple[np.ndarray, float]:
    """(scale per value, df2) of x ~ scale F(df1, df2) over the kept values: the log scale is the
    weighted moment baseline plus digamma(d0/2) - log(d0/2), and d0 maximises the prior-weighted
    log-likelihood of the kept values given that scale (a profile likelihood)."""
    if keep.sum() < 2:
        return np.full(len(x), np.nan), float("nan")
    pos = x[keep & (x > 0)]
    xr = np.maximum(x, _X_FLOOR * (float(np.median(pos)) if len(pos) else 1.0))
    base = _log_scale_base(xr, df1, keep, weights, covariate, span)
    xk, dk, wk, bk = xr[keep], df1[keep], weights[keep], base[keep]

    def log_scale(d0: float, b: np.ndarray) -> np.ndarray:
        return b + special.digamma(d0 / 2.0) - math.log(d0 / 2.0)

    def minus_loglik(u: float) -> float:
        d0 = 2.0 * u / (1.0 - u)
        ls = log_scale(d0, bk)
        return -float(np.sum(wk * (_f_logpdf(xk / np.exp(ls), dk, d0) - ls)))

    u = brent_min(minus_loglik, _U_RANGE[0], _U_RANGE[1], _U_TOL)
    d0 = 2.0 * u / (1.0 - u)
    return np.exp(log_scale(d0, base)), d0


def fit_f_dist_unequal_df(x: np.ndarray, df1: np.ndarray, covariate: np.ndarray | None = None,
                          span: float | None = None, prior_weights: np.ndarray | None = None,
                          ) -> tuple[np.ndarray, float]:
    """(scale per value, df2) of x_g ~ scale_g F(df1_g, df2) when each value has its own df1, as
    limma's fitFDistUnequalDF1 (robust=FALSE) does it per its help page: weighted moments on the log
    scale for the scale, values with fewer df counting less (weights 1/trigamma(df1/2)), a weighted
    lowess trend when there is a covariate, and profile maximum likelihood for df2. ``prior_weights``
    multiply both the moment weights and each value's log-likelihood term. Values with df1 below
    ``_EB_MIN_DF`` are left out of the fit but still get a scale. Fewer than two values: NaN."""
    x = np.asarray(x, dtype=np.float64)
    d = np.broadcast_to(np.asarray(df1, dtype=np.float64), x.shape)
    w = np.ones(len(x)) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(x) & (x >= 0) & np.isfinite(d) & (d >= _EB_MIN_DF)
    return _unequal_fit(x, d, keep, w, covariate, span)


_ROBUST_Q = 0.3  # values whose two-sided outlier FDR is below this are down-weighted (black-box)


def _non_outlier_chance(ratio: np.ndarray, right_p: np.ndarray, log_right: np.ndarray) -> np.ndarray:
    """Phipson et al 2016, section 4: the chance a value is not a hypervariable outlier, its right-tail
    p over (n - rank + 0.5) / n (rank of ``ratio``, ascending), at most 1; then, in order of increasing
    p, the leading run is pooled at the minimum of the running means and a running maximum makes it
    non-decreasing in p."""
    n = len(ratio)
    chance = np.minimum(1.0, right_p * n / (n - stats.rankdata(ratio) + 0.5))
    order = np.argsort(log_right, kind="stable")  # p values that underflow to 0 still sort apart
    run = chance[order]
    means = np.cumsum(run) / np.arange(1, n + 1)
    k = int(np.argmin(means))
    run[: k + 1] = means[k]
    chance[order] = np.maximum.accumulate(run)
    return chance


def fit_f_dist_robust_unequal_df(x: np.ndarray, df1: np.ndarray, covariate: np.ndarray | None = None,
                                 span: float | None = None,
                                 ) -> tuple[np.ndarray, float, np.ndarray]:
    """(scale per value, df2, df2 per value) as ``fit_f_dist_unequal_df`` but robust to outlying values
    (limma's fitFDistUnequalDF1 robust=TRUE: its help page says outliers are down-weighted through
    the prior weights; Phipson et al 2016 for the outlier df). Steps, each matched to limma 4.0.1 by
    black-box runs:

    1. the plain fit; under it each value's two-sided tail p, Benjamini-Hochberg across all values;
       nothing below ``_ROBUST_Q`` returns the plain fit with one df2 for all;
    2. the fit again with prior weight q for each value with q < ``_ROBUST_Q`` and 1 for the rest;
    3. per value, the chance of not being an outlier (``_non_outlier_chance``) from its right-tail p
       under the robust fit of step 2, and its own df2: chance df2 + (1 - chance) d_out, where d_out
       starts at df2 log(0.5) / log(p) for the value with the smallest p and is refined once at that
       d_out. limma 3.68 took these p values from the plain fit of step 1; limma 4.0.1 (its changelog)
       and scView take them from the robust fit, which lowers the outliers' df2.

    In all three steps a value with df1 below ``_EB_MIN_DF`` counts as df1 = 1 and takes part
    (black-box), unlike the plain fit, which leaves it out."""
    x = np.asarray(x, dtype=np.float64)
    d = np.broadcast_to(np.asarray(df1, dtype=np.float64), x.shape)
    scale0, d0 = fit_f_dist_unequal_df(x, d, covariate, span)
    every = np.full(len(x), d0)
    if not np.isfinite(d0):
        return scale0, d0, every
    dd = np.where(d < _EB_MIN_DF, 1.0, d)
    ratio = x / scale0
    from scview.core.composition import f_log_sf

    log_right = f_log_sf(ratio, dd, d0)  # log scale: an extreme outlier's p may underflow (black-box)
    right = np.exp(log_right)
    two_sided = np.minimum(1.0, 2.0 * np.minimum(right, stats.f.cdf(ratio, dd, d0)))
    q = _bh(two_sided)
    flagged = q < _ROBUST_Q
    if not flagged.any():
        return scale0, d0, every
    weights = np.where(flagged, q, 1.0)
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(x) & (x >= 0) & np.isfinite(dd)
    scale, df2 = _unequal_fit(x, dd, usable, weights, covariate, span)
    # limma 4.0.1: the outlier chance and d_out come from the robust fit, not the plain one (changelog)
    ratio = x / scale
    log_right = f_log_sf(ratio, dd, df2)
    right = np.exp(log_right)
    chance = _non_outlier_chance(ratio, right, log_right)
    top = int(np.argmin(log_right))
    if right[top] == 0.0:  # limma 4.0.1: a p that underflows gives d_out = 0 (black-box, e29)
        return scale, df2, chance * df2
    d_out = df2 * math.log(0.5) / float(log_right[top])
    d_out *= math.log(0.5) / float(f_log_sf(ratio[top], dd[top], d_out))
    return scale, df2, chance * df2 + (1.0 - chance) * d_out


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values (NaN stays NaN, the rest are adjusted among themselves)."""
    from scipy import stats

    out = np.full(len(p), np.nan)
    fin = np.isfinite(p)
    if fin.any():
        out[fin] = stats.false_discovery_control(np.clip(p[fin], 0.0, 1.0), method="bh")
    return out


def _f_logpdf(q, d1, d2):
    return (0.5 * d1 * np.log(d1 / d2) + (0.5 * d1 - 1) * np.log(q) - 0.5 * (d1 + d2) * np.log1p(d1 * q / d2)
            - special.betaln(0.5 * d1, 0.5 * d2))


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


@dataclass
class QLTest:
    """``glmQLFTest(fit, coef)`` of one more coefficient of the same fit, per gene."""

    logFC: np.ndarray
    F: np.ndarray
    pvalue: np.ndarray
    padj: np.ndarray


@dataclass
class QLResult:
    """Per gene (arrays of length G) unless noted."""

    logFC: np.ndarray  # log2 fold change from the fit with prior count 0.125 (as topTags)
    F: np.ndarray  # quasi-likelihood F statistic
    pvalue: np.ndarray
    padj: np.ndarray  # Benjamini-Hochberg
    AveLogCPM: np.ndarray
    dispersion: float  # the NB dispersion psi (fit$dispersion)
    average_ql_dispersion: float
    df_prior: float | np.ndarray  # a vector when robust
    s2_prior: np.ndarray
    s2_post: np.ndarray
    df_resid: np.ndarray  # adjusted residual df (fit$df.residual.adj)
    deviance_adj: np.ndarray
    norm_factors: np.ndarray  # per sample
    fitted: np.ndarray  # samples x genes, at phi = psi / avg
    coefficients: np.ndarray  # p x genes, natural log scale, unshrunk
    # ``also``: each further coefficient's own test from the same fit (X's column index)
    also: dict[int, QLTest] = field(default_factory=dict)


def glm_ql(counts: np.ndarray, X: np.ndarray, coef: int = -1, *, robust: bool = False,
           lib_size: np.ndarray | None = None, norm_factors: np.ndarray | None = None,
           also: tuple[int, ...] = ()) -> QLResult:
    """edgeR v4 quasi-likelihood test of one coefficient: ``glmQLFit(y, X)`` (legacy=FALSE, NB
    dispersion from the most abundant genes, abundance trend) then ``glmQLFTest(fit, coef)``.
    ``robust`` as glmQLFit's: the prior is fitted robustly and outlier genes get a smaller prior
    df of their own (``fit_f_dist_robust_unequal_df``; ``df_prior`` is then per gene).

    ``counts`` is samples x genes (raw counts), ``X`` samples x coefficients of full column rank
    with at least two columns; ``coef`` indexes X's columns (Python order, -1 = last).
    ``lib_size`` defaults to the column sums and ``norm_factors`` to TMM, as
    ``calcNormFactors(DGEList(t(counts)))``. ``also``: further coefficients tested on the same
    fit (one reduced fit each), in ``QLResult.also``; ``coef``'s own results do not change."""
    from scipy import stats

    C = np.asarray(counts, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if C.ndim != 2 or X.ndim != 2 or C.shape[0] != X.shape[0]:
        raise ValueError("counts (samples x genes) and X (samples x coefficients) need one row per sample.")
    n, G = C.shape
    p = X.shape[1]
    if p < 2 or np.linalg.matrix_rank(X) < p or n <= p:
        raise ValueError("The design needs >= 2 columns, full column rank and more samples than columns.")
    coef = coef % p
    lib0 = C.sum(axis=1) if lib_size is None else np.asarray(lib_size, dtype=np.float64)
    nf = tmm_factors(C, lib0) if norm_factors is None else np.asarray(norm_factors, dtype=np.float64)
    lib = lib0 * nf
    off = np.log(lib)
    alc = ave_log_cpm(C, lib)
    groups = design_groups(X)
    ntop = int(math.ceil(top_proportion(G, n - p) * G))
    top = np.argsort(-alc, kind="stable")[:ntop]
    psi = common_dispersion(C[:, top], X, off, groups)
    _b1, mu1 = glm_fit(C, X, off, psi, groups)
    um = UnitMoments(psi)
    avg = average_ql_dispersion(C, mu1, X, psi, alc, groups, um=um)
    phi = psi / avg
    beta, mu = glm_fit(C, X, off, phi, groups)
    D, F, _uda, _udf = adjusted_deviance(C, mu, X, psi, avg, groups, um)
    with np.errstate(divide="ignore", invalid="ignore"):
        # genes with round-off residual df (perfect fits) go in as s2 = 0 (black-box: R's are all
        # < 3e-7, the smallest kept 0.89); the plain fit leaves them out either way, the robust one
        # counts them as left-tail outliers
        s2 = np.where(F < _EB_MIN_DF, 0.0, D / F)
    if robust:
        s2_prior, _d0, d0 = fit_f_dist_robust_unequal_df(s2, F, alc)
    else:
        s2_prior, d0 = fit_f_dist_unequal_df(s2, F, alc)
    s2_post = np.where(F > 0, (F * np.nan_to_num(s2) + d0 * s2_prior) / (F + d0), s2_prior)
    # capped at the pooled residual df of all genes (black-box: glmQLFTest's df.total)
    df_total = np.minimum(d0 + F, float(G * (n - p)))
    dev_full = nb_deviance(C, mu, phi)

    def f_test(j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keep = [i for i in range(p) if i != j]
        X0 = X[:, keep]
        _b0, mu0 = glm_fit(C, X0, off, phi, design_groups(X0))
        Fstat = np.maximum(nb_deviance(C, mu0, phi) - dev_full, 0.0) / s2_post
        pval = stats.f.sf(Fstat, 1, df_total)
        padj = np.full(G, np.nan)
        fin = np.isfinite(pval)
        padj[fin] = stats.false_discovery_control(pval[fin], method="bh")
        return Fstat, pval, padj

    Fstat, pval, padj = f_test(coef)
    yp, offp = add_prior_count(C, lib, 0.125)
    bs, _ = glm_fit(yp, X, offp, phi, groups)
    more = {}
    for j in dict.fromkeys(int(a) % p for a in also):
        if j != coef:
            Fj, pj, qj = f_test(j)
            more[j] = QLTest(logFC=bs[j] / math.log(2.0), F=Fj, pvalue=pj, padj=qj)
    return QLResult(logFC=bs[coef] / math.log(2.0), F=Fstat, pvalue=pval, padj=padj, AveLogCPM=alc,
                    dispersion=psi, average_ql_dispersion=avg, df_prior=d0, s2_prior=s2_prior, s2_post=s2_post,
                    df_resid=F, deviance_adj=D, norm_factors=nf, fitted=mu, coefficients=beta, also=more)


# ---------------------------------------------------------------------------
# Compiled kernels (numba, which comes with scanpy); the numpy paths remain when it is missing
# ---------------------------------------------------------------------------

_KERNELS: dict | None = None


def _wlowess_loop(xs, ys, ws, target, anchors):
    """weightedLowess fitted values at the anchors (inputs sorted by x)."""
    n = xs.shape[0]
    out = np.empty(anchors.shape[0])
    for k in range(anchors.shape[0]):
        i = anchors[k]
        x0 = xs[i]
        lo = i
        hi = i
        tot = ws[i]
        # grow the window from the anchor, nearer side first, until it holds the target weight
        while tot < target and (lo > 0 or hi < n - 1):
            dl = x0 - xs[lo - 1] if lo > 0 else np.inf
            dr = xs[hi + 1] - x0 if hi < n - 1 else np.inf
            if dl <= dr:
                lo -= 1
                tot += ws[lo]
            else:
                hi += 1
                tot += ws[hi]
        h = max(x0 - xs[lo], xs[hi] - x0)
        sw = 0.0
        sx = 0.0
        sxx = 0.0
        sy = 0.0
        sxy = 0.0
        for j in range(lo, hi + 1):
            tw = 1.0
            if h > 0:
                u = abs(xs[j] - x0) / h
                t = 1.0 - u * u * u
                tw = t * t * t if t > 0 else 0.0
            wj = tw * ws[j]
            xj = xs[j]
            sw += wj
            sx += wj * xj
            sxx += wj * xj * xj
            sy += wj * ys[j]
            sxy += wj * xj * ys[j]
        if sw <= 0.0:  # no weight left after tricube: the window's prior-weighted mean (ties at its edge in)
            sw = 0.0
            sy = 0.0
            for j in range(n):
                if abs(xs[j] - x0) <= h:
                    sw += ws[j]
                    sy += ws[j] * ys[j]
            out[k] = sy / sw if sw > 0 else ys[i]
            continue
        mx = sx / sw
        my = sy / sw
        vx = sxx - sw * mx * mx
        if vx > 1e-12 * max(1.0, mx * mx) * sw:
            out[k] = my + (sxy - sw * mx * my) / vx * (x0 - mx)
        else:
            out[k] = my
    return out


def _one_group_loop(y, off, phi, b, tol, maxit):
    """Intercept-only NB MLE per gene (columns of y): Newton's method on the score, which is
    decreasing in b, kept inside a bracket of the root (bisection when a step leaves it);
    -inf where all counts are zero."""
    n, G = y.shape
    for g in range(G):
        tot = 0.0
        for i in range(n):
            tot += y[i, g]
        if tot <= 0:
            b[g] = -np.inf
            continue
        bg = b[g]
        lo = -np.inf
        hi = np.inf
        for _ in range(maxit):
            sc = 0.0
            dsc = 0.0
            for i in range(n):
                mu = math.exp(bg + off[i, g])
                den = 1.0 + phi[g] * mu
                sc += (y[i, g] - mu) / den
                dsc += mu * (1.0 + phi[g] * y[i, g]) / (den * den)
            if sc > 0:
                lo = bg
            else:
                hi = bg
            step = sc / dsc
            if abs(step) < tol:
                bg += step
                break
            new = bg + step
            if not (lo < new < hi):
                if np.isfinite(lo) and np.isfinite(hi):
                    new = 0.5 * (lo + hi)
                else:
                    new = bg + (1.0 if sc > 0 else -1.0)
            if abs(new - bg) < tol:
                bg = new
                break
            bg = new
        b[g] = bg
    return b


def _clowess_loop(x, y, f, nsteps, delta):
    """Cleveland's (1979, 1981) LOWESS on sorted x: local linear fits with tricube weights over the
    f*n nearest points, ``nsteps`` robustness iterations with bisquare weights (6 x median absolute
    residual), fits only at points more than ``delta`` apart, linear interpolation between.

    Written from Cleveland (1979) section 2 and R's ?lowess: at a fitting point x0, h is the
    distance to its q-th nearest point (q = floor(f n), x0 itself counted), found from a window of
    q consecutive sorted points slid right while that brings it nearer; every point within h gets
    tricube weight (1 - (d/h)^3)^3 times its robustness weight, and the fit is the weighted
    least-squares line at x0. Robustness weights are the bisquare (1 - u^2)^2 of u = residual /
    (6 x median absolute residual). Points tied in x share a fit. Matched to R 4.6.1's lowess by
    black-box runs: tricube weight 1 within 0.001 h and 0 beyond 0.999 h, bisquare weight 1 for
    u <= 0.001 and 0 for u > 0.999; when h is 0 every point
    at x0 counts fully; a local mean instead of a line when the weighted SD of x in the window is
    at most 0.001 x the range of x; iteration stops when 6 x the median absolute residual falls
    below 1e-7 x their mean; the next fitting point is the last one within ``delta`` of the
    previous (at least one point on)."""
    n = x.shape[0]
    fit = np.empty(n)
    if n == 0:
        return fit
    q = int(math.floor(f * n))
    q = min(max(q, 2), n)
    tiny_sd = 0.001 * (x[n - 1] - x[0])
    rw = np.ones(n)
    res = np.empty(n)
    wt = np.empty(n)
    for step in range(nsteps + 1):
        lo = 0
        last = -1
        i = 0
        while i < n:
            x0 = x[i]
            while lo + q < n and x[lo + q] - x0 < x0 - x[lo]:
                lo += 1
            h = max(x0 - x[lo], x[lo + q - 1] - x0)
            a = lo
            while a > 0 and x0 - x[a - 1] <= h:
                a -= 1
            b = lo + q - 1
            while b < n - 1 and x[b + 1] - x0 <= h:
                b += 1
            sw = 0.0
            sx = 0.0
            sy = 0.0
            for j in range(a, b + 1):
                d = abs(x[j] - x0)
                if h <= 0.0:
                    w = 1.0 if d <= 0.0 else 0.0
                else:
                    t = d / h
                    if t <= 0.001:
                        w = 1.0
                    elif t > 0.999:
                        w = 0.0
                    else:
                        t = 1.0 - t * t * t
                        w = t * t * t
                w *= rw[j]
                wt[j] = w
                sw += w
                sx += w * x[j]
                sy += w * y[j]
            if sw > 0.0:
                mx = sx / sw
                my = sy / sw
                sxx = 0.0
                sxy = 0.0
                for j in range(a, b + 1):
                    w = wt[j]
                    sxx += w * (x[j] - mx) * (x[j] - mx)
                    sxy += w * (x[j] - mx) * (y[j] - my)
                if math.sqrt(sxx / sw) > tiny_sd:
                    fit[i] = my + sxy / sxx * (x0 - mx)
                else:
                    fit[i] = my
            else:
                fit[i] = y[i]
            j = i + 1
            while j < n and x[j] == x0:  # points tied with x0 share its fit
                fit[j] = fit[i]
                j += 1
            if last >= 0 and i - last > 1:  # straight line from the previous fitting point
                gap = x0 - x[last]
                for k in range(last + 1, i):
                    fit[k] = fit[last] + (fit[i] - fit[last]) * (x[k] - x[last]) / gap
            last = j - 1
            if last >= n - 1:
                break
            nxt = last + 1
            while nxt + 1 < n and x[nxt + 1] <= x[last] + delta:
                nxt += 1
            i = nxt
        if step == nsteps:
            break
        total = 0.0
        for k in range(n):
            res[k] = abs(y[k] - fit[k])
            total += res[k]
        c = 6.0 * np.median(res)
        if c <= 0.0 or c < 1e-7 * total / n:
            break
        for k in range(n):
            u = res[k] / c
            if u <= 0.001:
                rw[k] = 1.0
            elif u <= 0.999:
                u = 1.0 - u * u
                rw[k] = u * u
            else:
                rw[k] = 0.0
    return fit


def _adjust_loop(y, mu, h, phi, avg, t0, dt, cE, cV, mfloor):
    """Per unit: df (1 - h) k(m) and deviance d_phi(y, mu) / s(m), m = mu / avg, k and s from the
    moment table's cubic pieces (log E, log V on an even grid in log m)."""
    n, G = y.shape
    uda = np.zeros((n, G))
    udf = np.zeros((n, G))
    last = cE.shape[1] - 1
    for i in range(n):
        for g in range(G):
            m_ = mu[i, g]
            if m_ <= 0.0:
                continue
            mm = m_ / avg
            lt = math.log(max(mm, mfloor))
            j = int((lt - t0) / dt)
            if j < 0:
                j = 0
            elif j > last:
                j = last
            dx = lt - (t0 + j * dt)
            lE = ((cE[0, j] * dx + cE[1, j]) * dx + cE[2, j]) * dx + cE[3, j]
            lV = ((cV[0, j] * dx + cV[1, j]) * dx + cV[2, j]) * dx + cV[3, j]
            E = math.exp(lE)
            V = math.exp(lV)
            k = 2.0 * E * E / V
            if mm < mfloor:
                k *= mm / mfloor
            sc = V / (2.0 * E)
            yy = y[i, g]
            if yy > 0:
                t1 = yy * math.log(yy / m_)
                t2 = (yy + 1.0 / phi) * math.log1p(phi * (yy - m_) / (1.0 + phi * m_))
                d = 2.0 * (t1 - t2)
                if d < 0.0:
                    d = 0.0
            else:
                d = (2.0 / phi) * math.log(1.0 + phi * m_)
            uda[i, g] = d / sc
            udf[i, g] = (1.0 - h[i, g]) * k
    return uda, udf


def _apl_oneway_loop(y, off, grp, ngrp, X, phi, gb, tol, maxit, floor):
    """Summed Cox-Reid adjusted profile log-likelihood at dispersion phi for a one-way design:
    each group's mean by Newton (from gb, updated in place), NB log-likelihood, and
    -0.5 log det(X'WX) by Cholesky with pivots floored at ``floor``."""
    n, G = y.shape
    p = X.shape[1]
    r = 1.0 / phi
    lgr = math.lgamma(r)
    total = 0.0
    mu = np.empty(n)
    A = np.empty((p, p))
    L = np.empty((p, p))
    for g in range(G):
        for j in range(ngrp):
            tot = 0.0
            for i in range(n):
                if grp[i] == j:
                    tot += y[i, g]
            if tot <= 0:
                gb[j, g] = -np.inf
                continue
            b = gb[j, g]
            if not np.isfinite(b):
                s0 = 0.0
                for i in range(n):
                    if grp[i] == j:
                        s0 += math.exp(off[i, g])
                b = math.log(tot / s0)
            for _ in range(maxit):
                sc = 0.0
                dsc = 0.0
                for i in range(n):
                    if grp[i] == j:
                        m_ = math.exp(b + off[i, g])
                        den = 1.0 + phi * m_
                        sc += (y[i, g] - m_) / den
                        dsc += m_ * (1.0 + phi * y[i, g]) / (den * den)
                step = sc / dsc
                if step > 5.0:
                    step = 5.0
                elif step < -5.0:
                    step = -5.0
                b += step
                if abs(step) < tol:
                    break
            gb[j, g] = b
        ll = 0.0
        for i in range(n):
            bj = gb[grp[i], g]
            yy = y[i, g]
            if np.isfinite(bj):
                m_ = math.exp(bj + off[i, g])
                ll += (math.lgamma(yy + r) - lgr - math.lgamma(yy + 1.0) - r * math.log1p(phi * m_))
                if yy > 0:
                    ll += yy * math.log(phi * m_ / (1.0 + phi * m_))
                mu[i] = m_
            else:
                mu[i] = 0.0
        for a in range(p):
            for c in range(p):
                A[a, c] = 0.0
        for i in range(n):
            w = mu[i] / (1.0 + phi * mu[i])
            for a in range(p):
                for c in range(p):
                    A[a, c] += w * X[i, a] * X[i, c]
        logdet = 0.0
        for c in range(p):
            d = A[c, c]
            for q in range(c):
                d -= L[c, q] * L[c, q]
            if d < floor or d < 1e-12 * A[c, c]:
                d = floor
            logdet += math.log(d)
            L[c, c] = math.sqrt(d)
            for a in range(c + 1, p):
                v = A[a, c]
                for q in range(c):
                    v -= L[a, q] * L[c, q]
                L[a, c] = v / L[c, c]
        total += ll - 0.5 * logdet
    return total


def _compile(cache: bool) -> dict:
    """The kernels, compiled now on tiny inputs (so a failing compile or cache shows here)."""
    import numba

    jit = numba.njit(nogil=True, cache=cache)
    k = {"wlowess": jit(_wlowess_loop), "one_group": jit(_one_group_loop), "clowess": jit(_clowess_loop),
         "adjust": jit(_adjust_loop), "apl_oneway": jit(_apl_oneway_loop)}
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([[1.0, 2.0], [0.0, 3.0], [2.0, 1.0], [4.0, 0.0]])
    off = np.zeros((4, 2))
    X = np.column_stack([np.ones(4), [0.0, 0.0, 1.0, 1.0]])
    c = np.zeros((4, 3))
    k["wlowess"](x, x, np.ones(4), 2.0, np.array([0, 3], dtype=np.int64))
    k["one_group"](y, off, np.full(2, 0.1), np.zeros(2), 1e-11, 60)
    k["clowess"](x, x, 0.5, 3, 0.0)
    k["adjust"](y, y + 0.5, np.full((4, 2), 0.5), 0.1, 1.0, 0.0, 1.0, c, c, 1e-10)
    k["apl_oneway"](y, off, np.array([0, 0, 1, 1], dtype=np.int64), 2, X, 0.1, np.full((2, 2), np.nan), 1e-11, 60,
                    1e-20)
    return k


def _kernels() -> dict:
    """numba kernels, compiled once per process (cached on disk where it can be); {} when numba is
    missing or cannot compile, and the numpy paths run instead."""
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = {}
        for cache in (True, False):
            try:
                _KERNELS = _compile(cache)
                break
            except Exception:  # noqa: BLE001 - no writable cache, no numba: try without, then numpy
                continue
    return _KERNELS
