"""Cell hashing: each cell's sample from its hashtag counts (C118).

Hashtag oligos (HTOs: TotalSeq-A/B/C hashtag antibodies, or 10x CellPlex
multiplexing oligos, CMOs) label each sample's cells before they are pooled
into one lane. A cell's tags say which sample it came from, and a droplet with
two samples' tags is a doublet. The counts live in ``obsm["hto_counts"]``
(cells x tags, a DataFrame):

- CellPlex "Multiplexing Capture" features go there at load
  (``core/protein.split_features``);
- hashtags read as "Antibody Capture" features stay in the protein modality
  until the user confirms them (``suggest_tags`` proposes names that look like
  hashtags: Hashtag, HTO, TotalSeq hashtag IDs A0251-C0265, CMO3xx): a panel's
  names alone cannot say which antibodies were the hashtags. The confirmed ones
  are moved into ``hto_counts`` when the call is saved, and the protein CLR is
  made again without them.

Two calls, the user's choice (both deterministic, so the replay is exact):

``htodemux`` (default): Seurat's HTODemux (Stoeckius et al. 2018, Genome Biol
19:224, PMID 30567574; ported from Seurat 5.1.0's ``HTODemux`` source). Each tag's counts are
CLR-normalised across cells, as ``NormalizeData(method = "CLR", margin = 1)``:
``log1p(x / exp(sum(log1p(x)) / n))`` per tag. The cells are clustered on those
values into (tags + 1) groups by CLARA k-medoids (Kaufman & Rousseeuw 1990), run as
Seurat runs ``cluster::clara`` (100 samples, clara's built-in sampling generator, which
``set.seed`` does not touch). scView's ``clara`` was written from the book and clara's help
page, with the sampling and tie rules matched to R by black-box runs, so the groups are
R's on the data checked. For each tag the group with the
lowest mean ``expm1(CLR)`` is its background; a negative binomial is fitted to
that group's counts by maximum likelihood and a cell is positive for the tag
when its count is above the fit's 0.99 quantile. One positive tag: singlet,
called to the tag with the highest CLR (as Seurat does); two or more: doublet;
none: negative. Seurat's fit uses ``fitdistrplus`` (Nelder-Mead); the exact
maximum is used here, which moves the fitted mean by ~0.01% and leaves the
integer cutoffs unchanged on the data checked.

``hashedDrops``: DropletUtils' ``hashedDrops`` (A. Lun; DropletUtils, Lun et al.
2019, Genome Biol 20:63, PMID 30902100; the cell hashing chapter of OSCA,
Amezquita et al. 2020, Nat Methods 17:137, PMID 31792435), written from its help pages
(``?hashedDrops``, ``?ambientProfileBimodal``) with the details they leave open matched
to DropletUtils by black-box runs, on log-fold changes of the top two tags. The ambient
profile is each tag's mean count over its lower mode (a two-centre k-means on ``log1p``
counts started from the 5% and 95% quantiles, with Hartigan-Wong's single-value
transfers after Lloyd's iterations). Per
cell, the ambient is scaled to the cell (median count/ambient ratio over tags;
the 3rd largest with 3-4 tags) and subtracted; ``LogFC`` = log2 of the top tag
over the second, ``LogFC2`` = log2 of the second over the ambient level. A
doublet has ``LogFC2`` more than 3 MADs above the median (and above 2); a
confident singlet, among the rest, ``LogFC`` not more than 3 MADs below the
median (and above 2). hashedDrops calls no negatives: a cell that is neither
is stored as "Negative" here (not assigned).

Checked against R on GSE108313 (8-HTO PBMC, 20,238 cells; 12-HTO cell lines,
8,410 cells): the same class and tag for every cell as Seurat 5.1.0 and
DropletUtils 1.24 (tests/fixtures/hashing has a 1,000-cell reference).

Checks before saving (``check_call``): a tag at 0 in more than a quarter of the cells
(those cells were counted against another tag panel: Papalexi 2021's lanes 1-4 and 5-8),
a tag hashedDrops leaves out for an ambient level of 0 (DropletUtils does too, with a
warning: no cell can be called to it), and a tag under 1 count per cell block the save
(409, naming a channel column that explains the zeros, ``suggest_split``) unless the
caller allows it; then the warnings are kept with the call. ``split_by`` calls the
cells within each channel on that channel's own tags (``split_call``): on Papalexi,
HTODemux per lane called 5,970 of 6,001 rep3 and 5,222 of 5,300 rep2 cells where a call
over all cells refused or called no rep1 cell at all.

Outputs (obs): ``hash_call`` (tag / "Doublet" / "Negative"), ``hash_class``
(Singlet / Doublet / Negative), ``hash_max`` and ``hash_second`` (top and
second tag), ``hash_margin`` (the top tag's lead: CLR difference, or LogFC for
hashedDrops). ``sample_column`` writes a sample column from a tag -> sample
mapping: singlets get their sample's name, doublets and negatives are left
empty. ``hash_class`` is the doublet views' primary call once it exists, with
Scrublet as the second opinion (``core/doublet_source.py``).
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

HTO_KEY = "hto_counts"
UNS_KEY = "scview_hashing"  # JSON string: sources, moved features, the saved call, the mapping
CMO_TYPE = "Multiplexing Capture"
ANTIBODY_SOURCE = "Antibody Capture"
# obsm keys other tools leave hashtag counts under (DataFrames with tag names).
FOREIGN_KEYS = ("HTO", "hto", "hashtags", "hashtag_counts", "cmo_counts", "CMO")

CALL, CLASS, MAX, SECOND, MARGIN = "hash_call", "hash_class", "hash_max", "hash_second", "hash_margin"
OBS_COLUMNS = (CALL, CLASS, MAX, SECOND, MARGIN)
SINGLET, DOUBLET, NEGATIVE = "Singlet", "Doublet", "Negative"
CLASSES = (SINGLET, DOUBLET, NEGATIVE)
DEFAULT_SAMPLE_COLUMN = "hash_sample"

HTODEMUX, HASHEDDROPS = "htodemux", "hashedDrops"
METHODS = (HTODEMUX, HASHEDDROPS)
METHOD_LABELS = {HTODEMUX: "HTODemux (Seurat)", HASHEDDROPS: "hashedDrops (DropletUtils)"}
POSITIVE_QUANTILE = 0.99
CLARA_SAMPLES = 100
# hashedDrops defaults (DropletUtils 1.24).
MIN_PROP = 0.05
PSEUDO_COUNT = 5
DOUBLET_NMADS, DOUBLET_MIN = 3.0, 2.0
CONFIDENT_NMADS, CONFIDENT_MIN = 3.0, 2.0

MIN_TAGS = 2
MAX_TAGS = 50  # more is not a hashing panel
MIN_CELLS = 50
HIST_BINS = 40
TAG = "result:hashing"
# Checks before a call is saved (QA 2026-11-14, Papalexi 2021: lanes 1-4 and 5-8 were counted
# against different tag panels, so each tag was 0 in about half the cells; hashedDrops then
# found no ambient level for rep1-tx and called none of its 9,428 cells). Ambient tag counts
# put a few reads on every tag in nearly every droplet: in Stoeckius 2018's 8-HTO PBMC no tag
# is 0 in more than 7% of cells.
ZERO_SHARE_FLAG = 0.25  # a tag at 0 in more cells than this: counted against another tag panel
SPLIT_ABSENT_SHARE = 0.95  # within one channel, a tag at 0 in this share of its cells was not in its panel
SPLIT_MIN_CELLS = MIN_CELLS
MAX_SPLIT_GROUPS = 64
# A tag under 1 count per cell on average was not used (Papalexi's ctrl and PDL1 tags: 0.05-0.65;
# its four used tags 4.3-59; the 8-HTO PBMC's tags 13-53 at the median).
MIN_TAG_MEAN = 1.0

# TotalSeq-A/B/C hashtag antibodies are A0251-A0265, B0251-..., C0251-...;
# CellPlex CMOs are CMO301-CMO312; MULTI-seq and custom panels say HTO / Hashtag.
_TAG_NAME = re.compile(
    r"hashtag|(^|[^a-z])hto([^a-z]|$)|(^|[^a-z0-9])[abc]0?2(5[1-9]|6[0-5])([^0-9a-z]|$)|(^|[^a-z])cmo\d{3}",
    re.I,
)


class HashingError(ValueError):
    """A request this cannot serve; nothing was changed. ``status`` is the HTTP code."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# Which features are tags
# ---------------------------------------------------------------------------


def looks_like_tag(name: str) -> bool:
    return bool(_TAG_NAME.search(str(name)))


def suggest_tags(names) -> list[str]:
    """The names that look like hashtags (to be confirmed by the user)."""
    return [str(n) for n in names if looks_like_tag(n)]


def _uniq(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        k = seen.get(n, 0)
        out.append(n if k == 0 else f"{n}-{k}")
        seen[n] = k + 1
    return out


def read_state(adata) -> dict:
    """The stored hashing record (``uns[UNS_KEY]``), or an empty one."""
    raw = adata.uns.get(UNS_KEY) if hasattr(adata, "uns") else None
    try:
        state = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        logger.warning("Ignoring an unreadable %s", UNS_KEY)
        state = {}
    return state if isinstance(state, dict) else {}


def _write_state(adata, state: dict) -> None:
    # A new string each time: write_derived saves replaced uns entries.
    adata.uns[UNS_KEY] = json.dumps(state, default=str)


def attach_counts(adata, counts, features: list[str], source: str) -> list[str]:
    """Add tag counts (cells x ``features``) to ``obsm[HTO_KEY]``, beside any
    already there, and note where they came from. Returns the column names."""
    from scview.core.protein import display_name

    dense = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    old = adata.obsm.get(HTO_KEY)
    taken = [str(c) for c in old.columns] if isinstance(old, pd.DataFrame) else []
    names = _uniq(taken + [display_name(str(f)) for f in features])[len(taken):]
    frame = pd.DataFrame(np.asarray(dense, dtype=np.float32), index=adata.obs_names, columns=names)
    adata.obsm[HTO_KEY] = pd.concat([old, frame], axis=1) if taken else frame
    state = read_state(adata)
    state.setdefault("sources", {}).update({n: source for n in names})
    state.setdefault("original", {}).update({n: str(f) for n, f in zip(names, features) if n != str(f)})
    _write_state(adata, state)
    return names


def _tag_key(adata) -> str | None:
    """The obsm key holding tag counts: scView's, else a hashtag table another
    tool left under a known name (a DataFrame of counts)."""
    if not hasattr(adata, "obsm"):
        return None
    m = adata.obsm.get(HTO_KEY)
    if isinstance(m, pd.DataFrame) and m.shape[1] > 0:
        return HTO_KEY
    for key in FOREIGN_KEYS:
        m = adata.obsm.get(key)
        if isinstance(m, pd.DataFrame) and 0 < m.shape[1] <= MAX_TAGS:
            v = m.to_numpy(dtype=np.float64)
            if np.isfinite(v).all() and v.min() >= 0 and np.allclose(v, np.round(v)):
                return key
    return None


def tag_counts_frame(adata) -> pd.DataFrame | None:
    """The tag counts (cells x tags), wherever ``_tag_key`` finds them."""
    key = _tag_key(adata)
    return None if key is None else adata.obsm[key]


def candidates(adata) -> dict[str, Any]:
    """What could be demultiplexed: tag counts already kept, protein features
    that look like hashtags, and every protein feature (one can be marked)."""
    from scview.core import protein

    key = _tag_key(adata)
    frame = None if key is None else adata.obsm[key]
    state = read_state(adata)
    tags = [str(c) for c in frame.columns] if frame is not None else []
    proteins = protein.protein_names(adata)
    sources = state.get("sources", {})
    return {
        "tags": tags,
        "tag_sources": {t: (f"obsm {key}" if key != HTO_KEY else sources.get(t, "obsm")) for t in tags},
        "proteins": proteins,
        "suggested": suggest_tags(proteins),
        "moved_from_protein": [t for t in state.get("moved_from_protein", []) if t in tags],
    }


# ---------------------------------------------------------------------------
# HTODemux (Seurat 5.1.0), with CLARA run as cluster::clara runs it
# ---------------------------------------------------------------------------


def clr_denominators(counts) -> np.ndarray:
    """Each tag's CLR divisor ``exp(sum(log1p(x[x > 0])) / n)`` (0 for a tag
    with no counts). The sum is accumulated in long double, in order, and log1p
    / exp are the C library's, as R's ``sum`` and maths functions are."""
    x = np.asarray(counts, dtype=np.float64)
    n = x.shape[0]
    log1p = np.frompyfunc(math.log1p, 1, 1)
    out = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        pos = x[x[:, j] > 0, j]
        if pos.size:
            out[j] = math.exp(float(np.cumsum(log1p(pos).astype(np.longdouble))[-1]) / n)
    return out


def clr_tags(counts) -> np.ndarray:
    """Seurat's CLR across cells, one tag (column) at a time (margin = 1):
    ``log1p(x / exp(sum(log1p(x[x > 0])) / n))``."""
    x = np.asarray(counts, dtype=np.float64)
    out = np.zeros_like(x)
    log1p = np.frompyfunc(math.log1p, 1, 1)
    for j, denom in enumerate(clr_denominators(x)):
        if denom > 0:
            out[:, j] = log1p(x[:, j] / denom).astype(np.float64)
    return out


def _randm(nrun: int) -> tuple[int, float]:
    """The next state of the sampling generator R's clara uses when ``rngR = FALSE``,
    and its value in [0, 1). Its help page says the generator is built in, has period
    2^16 and ignores ``set.seed``; the recurrence ``state = (5761 state + 999) mod
    65536`` from a state of 0 was read off clara's own trace output (``trace = 4``
    prints every state; a search over all multipliers and increments mod 2^16 left
    this one), not from its code."""
    nrun = (5761 * nrun + 999) % 65536
    return nrun, nrun / 65536.0


def _sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, rows of ``a`` x rows of ``b``. Each pair's sum
    runs over the features one at a time, first to last, so the rounding is that of a
    plain loop (numpy's pairwise summation can differ in the last bit, which can
    change a tie)."""
    out = np.zeros((a.shape[0], b.shape[0]))
    for f in range(a.shape[1]):
        step = a[:, f, None] - b[None, :, f]
        out += step * step
    return out


def _seqsum(v: np.ndarray, axis: int = -1) -> np.ndarray:
    """Sums along ``axis`` added up first to last (a running total), for the same
    reason as ``_sq_dist``."""
    return np.take(np.cumsum(v, axis=axis), -1, axis=axis)


def _pam_sample(k: int, d: np.ndarray) -> np.ndarray:
    """k medoids of one sample from its distance matrix ``d``: PAM's BUILD then SWAP
    (Kaufman & Rousseeuw 1990, Finding Groups in Data, ch. 2.4). Returns the medoid
    flags over the sample.

    BUILD takes first the object with the smallest total distance to all others, then
    one at a time the object that lowers the total distance to the nearest medoid the
    most; a tie goes to the later object (measured on R: with the earlier object, 161
    of 439 small test sets got other medoids). SWAP then takes, while it is negative,
    the most negative change in that total over every (medoid i, non-medoid h)
    exchange, looking at h in order and, for each, i in order (the first pair wins a
    tie).

    The change for one exchange is a sum of one term per object j, with D_j its distance
    to its nearest medoid. If i is not among j's nearest medoids the term is the book's,
    min(d_jh - D_j, 0): j moves to h only if h is closer. Where clara with ``pamLike =
    FALSE`` departs from the book (its help page says the swap phase keeps a one-letter
    difference from PAM) the terms below were measured on R, not taken from the book:
    on 711 swap steps traced in R (``trace = 4`` prints each swap and its change) every
    change and every chosen pair is reproduced when, for i the only nearest medoid of
    j, the term is d_jh - D_j (j is taken to move to h even when its second medoid is
    closer; the book has min(d_jh, E_j) - D_j), and for i one of two or more equally
    near medoids the term is 0."""
    n = d.shape[0]
    med = np.zeros(n, dtype=bool)
    # Before the first pick every object is "far": 1.1 x the largest distance + 1. The
    # first gain is then n x far - (total distance), added up in order; its rounding
    # settles near-ties the way R's does (black-box: the only start of those tried that
    # gave R's first pick on tied 1-D samples).
    near = np.full(n, 1.1 * float(d.max()) + 1.0)
    for _ in range(k):
        gain = _seqsum(np.maximum(near[:, None] - d, 0.0), axis=0)
        gain[med] = -np.inf
        pick = n - 1 - int(np.argmax(gain[::-1]))  # the last of equal gains
        med[pick] = True
        near = np.minimum(near, d[:, pick])
    while True:
        idx = np.flatnonzero(med)
        to_med = d[:, idx]
        nearest = to_med.min(axis=1)
        at_nearest = to_med == nearest[:, None]  # objects x medoids
        alone = at_nearest & (at_nearest.sum(axis=1) == 1)[:, None]
        best, pair = 0.0, None
        for h in np.flatnonzero(~med):
            move = d[:, h] - nearest
            terms = np.where(alone, move[:, None], np.where(at_nearest, 0.0, np.minimum(move, 0.0)[:, None]))
            change = _seqsum(terms, axis=0)
            j = int(np.argmin(change))  # the first medoid on a tie
            if change[j] < best:
                best, pair = float(change[j]), (h, idx[j])
        if pair is None:
            return med
        med[pair[1]], med[pair[0]] = False, True


def _clara_sample(n: int, size: int, keep: np.ndarray | None, nrun: int) -> tuple[np.ndarray, int]:
    """One clara sample of ``size`` rows (sorted) and the generator's new state.

    Behaviour read from R's trace output (black box): row ``floor(n u)`` (0-based) is
    drawn for each generator value u, and a row already taken is drawn again. When the
    sample is more than half the data, the draws pick the ``n - size`` rows left OUT
    instead, and then a draw may not hit one of ``keep`` (the best medoids so far, which
    every sample after the first must hold). Otherwise the sample starts from ``keep``
    and draws the rest."""
    taken = np.zeros(n, dtype=bool)
    left_out = size > n / 2
    if left_out:
        need, blocked = n - size, np.zeros(n, dtype=bool)
        if keep is not None:
            blocked[keep] = True
    else:
        need, blocked = size, taken
        if keep is not None:
            taken[keep] = True
    got = int(taken.sum())
    while got < need:
        nrun, u = _randm(nrun)
        row = int(n * u)
        if taken[row] or blocked[row]:
            continue
        taken[row] = True
        got += 1
    return np.flatnonzero(~taken if left_out else taken), nrun


def clara(x: np.ndarray, k: int, samples: int = CLARA_SAMPLES, sampsize: int | None = None) -> np.ndarray:
    """CLARA k-medoids (Kaufman & Rousseeuw 1990, ch. 3) with Euclidean distances,
    as R's ``cluster::clara(x, k, samples)`` runs it with its defaults ``rngR = FALSE``
    and ``pamLike = FALSE`` (Seurat's HTODemux call). Cluster numbers 1..k per row.
    ``x`` has no NaN.

    Each of ``samples`` samples of ``sampsize`` rows (default ``min(n, 40 + 2k)``, as
    ?clara gives it; all rows when that is n, and then one sample) is split into k
    groups by ``_pam_sample``; every row of ``x`` goes to its nearest medoid, and the
    sample with the smallest mean distance is kept (a later sample must be strictly
    better). From the second sample on, a sample holds the best medoids so far
    (?clara, Details). The rows drawn, the order of the draws, the PAM tie rules and
    the cluster numbers were matched to R (cluster 2.1.8) by black-box runs: the same
    clusters as R on 439 single-sample sets, 300 small integer sets full of equal
    distances, 30 larger sets (120-3,000 rows, 5-100 samples, incl. CLR hashtag data),
    the test fixtures and the 1,000-cell PBMC reference."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    size = min(n, 40 + 2 * k) if sampsize is None else int(sampsize)
    full = size >= n
    best_cost, best_med, nrun = math.inf, None, 0
    for _ in range(1 if full else samples):
        if full:
            rows = np.arange(n)
        else:
            rows, nrun = _clara_sample(n, size, best_med, nrun)
        sub = x[rows]
        med = rows[_pam_sample(k, np.sqrt(_sq_dist(sub, sub)))]
        cost = float(_seqsum(np.sqrt(_sq_dist(x, x[med])).min(axis=1))) / n
        if cost < best_cost:
            best_cost, best_med = cost, med
    # Cluster numbers, as measured on R (300 small integer sets with many equal
    # distances): a medoid is in its own cluster; the clusters are numbered in the order
    # they first come up down the rows when each other row goes to the first of its
    # nearest medoids in row order; then a row with several nearest medoids joins the
    # one with the lowest number.
    meds = np.sort(best_med)
    to_med = np.sqrt(_sq_dist(x, x[meds]))
    tied = to_med == to_med.min(axis=1)[:, None]
    tied[meds] = np.eye(len(meds), dtype=bool)
    first = np.argmax(tied, axis=1)
    _, seen = np.unique(first, return_index=True)
    number = np.empty(len(meds), dtype=np.int64)
    number[first[np.sort(seen)]] = np.arange(1, len(meds) + 1)
    return np.where(tied, number[None, :], len(meds) + 1).min(axis=1)


def nb_fit(values: np.ndarray) -> tuple[float, float]:
    """Negative binomial ``(size, mu)`` by maximum likelihood. ``mu`` is the
    mean; ``size`` solves the profile score equation
    ``sum_i [digamma(x_i + r) - digamma(r)] = n log(1 + mu / r)``, with the
    digamma difference written as ``sum_{k < x_i} 1 / (r + k)`` (integer counts:
    exact, and no cancellation at large r). ``inf`` when the counts are not
    over-dispersed (the Poisson limit)."""
    from scipy.optimize import brentq

    v = np.rint(np.asarray(values, dtype=np.float64)).astype(np.int64)
    m = float(v.mean()) if v.size else 0.0
    if v.size == 0 or m == 0.0 or float(v.var()) <= m:
        return math.inf, m
    n = v.size
    # above[k] = how many counts exceed k, for k = 0 .. max - 1
    above = n - np.cumsum(np.bincount(v, minlength=int(v.max()) + 1))[:-1]
    ks = np.arange(above.size, dtype=np.float64)

    def score(log_r: float) -> float:
        r = math.exp(log_r)
        return float((above / (r + ks)).sum() - n * math.log1p(m / r))

    lo, hi = -30.0, 30.0
    if score(hi) > 0:  # still rising at size = e^30: Poisson for all purposes
        return math.inf, m
    while score(lo) < 0 and lo > -200:
        lo -= 30
    return math.exp(brentq(score, lo, hi, xtol=1e-14, rtol=1e-14)), m


def nb_quantile(size: float, mu: float, q: float = POSITIVE_QUANTILE) -> int:
    """R's ``qnbinom(q, size, mu = mu)``: the smallest count whose CDF reaches
    ``q``; Poisson when ``size`` is infinite. A CDF within 8 eps (relative) below ``q``
    counts as reaching it: on R 4.6.1, qnbinom/qpois still give count k for p about 8-9
    eps above k's CDF and k + 1 from 16 eps (black-box runs; a 64-eps allowance
    agreed with R on 293 of 468 such cases, 8 eps on 460, none at all on 389; scipy's
    CDF itself is up to ~12 eps off R's, which accounts for the rest)."""
    from scipy import stats

    if mu <= 0:
        return 0
    target = q * (1 - 8 * np.finfo(float).eps)
    dist = stats.poisson(mu) if math.isinf(size) else stats.nbinom(size, size / (size + mu))
    hi = max(16, int(dist.ppf(q)) + 2)
    while dist.cdf(hi) < target:
        hi *= 2
    ks = np.arange(hi + 1)
    return int(ks[np.argmax(dist.cdf(ks) >= target)])


@dataclass
class Call:
    """One demultiplexing of a cells x tags count matrix."""

    method: str
    tags: list[str]
    best: np.ndarray  # tag index per cell (hash_max)
    second: np.ndarray  # tag index (hash_second)
    margin: np.ndarray  # float
    cls: np.ndarray  # "Singlet" / "Doublet" / "Negative"
    per_tag: list[dict] = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    @property
    def call(self) -> np.ndarray:
        names = np.asarray(self.tags, dtype=object)
        out = np.where(self.cls == SINGLET, names[self.best], self.cls)
        return out.astype(object)


def htodemux(counts: np.ndarray, tags: list[str], quantile: float = POSITIVE_QUANTILE,
             samples: int = CLARA_SAMPLES) -> Call:
    """Seurat's HTODemux on ``counts`` (cells x tags)."""
    counts = np.asarray(counts, dtype=np.float64)
    n, t = counts.shape
    data = clr_tags(counts)
    groups = clara(data, t + 1, samples=samples)
    levels = np.unique(groups)
    sizes = np.array([(groups == g).sum() for g in levels], dtype=np.float64)
    discrete = np.zeros((n, t), dtype=bool)
    per_tag = []
    for j, name in enumerate(tags):
        e = np.expm1(data[:, j])
        avg = np.array([e[groups == g].sum() for g in levels]) / sizes
        if (avg == 0).any():
            empty = int(levels[np.flatnonzero(avg == 0)[0]])
            raise HashingError(
                f"A group of {int(sizes[levels == empty][0]):,} cells has no {name} counts at all, so "
                "HTODemux cannot fit its background (Seurat stops here too: 'Cells with zero counts "
                "exist as a cluster'). Leave out tags that were not used, or try hashedDrops.")
        bg = int(levels[int(np.argmin(avg))])
        vals = counts[groups == bg, j]
        size, mu = nb_fit(vals)
        cutoff = nb_quantile(size, mu, quantile)
        discrete[:, j] = counts[:, j] > cutoff
        per_tag.append({"tag": name, "cutoff": cutoff, "background_group": bg,
                        "background_cells": int(vals.size), "background_mean": round(float(mu), 4),
                        "nb_size": None if math.isinf(size) else round(float(size), 6),
                        "n_positive": int(discrete[:, j].sum())})
    npos = discrete.sum(axis=1)
    cls = np.where(npos == 0, NEGATIVE, np.where(npos == 1, SINGLET, DOUBLET)).astype(object)
    hmax = data.max(axis=1)
    best = np.argmax(data == hmax[:, None], axis=1)  # the first tag at the maximum
    # Seurat's MaxN(N = 2): the second-largest value, ties with the maximum included;
    # its tag is the first one holding that value.
    second_val = np.sort(data, axis=1)[:, -2] if t > 1 else hmax
    second = np.argmax(data == second_val[:, None], axis=1)
    return Call(HTODEMUX, list(tags), best, second, hmax - second_val, cls, per_tag,
                {"positive_quantile": quantile},
                {"positive_quantile": quantile, "clara_samples": samples, "k": t + 1,
                 "clustering": "cluster::clara, built-in generator (no seed)"})


# ---------------------------------------------------------------------------
# hashedDrops (DropletUtils 1.24 behaviour)
# ---------------------------------------------------------------------------


def _lower_mode(x: np.ndarray, p: float) -> np.ndarray:
    """Which values of ``x`` (one tag's log1p counts) are in its lower mode: the lower
    of two k-means groups whose centres start at the ``p`` and ``1 - p`` quantiles, as
    ?ambientProfileBimodal describes. Lloyd's iterations first (each value to its
    nearer centre, a tie to the lower one; centres = group means), then single values
    are moved between the groups while a move lowers the within-group sum of squares,
    the transfer rule of Hartigan & Wong (1979, Appl Stat 28:100, AS 136), which is
    what R's ``kmeans`` does by default; with Lloyd's iterations alone 13 of 42 test
    matrices gave a different ambient level from R. When the two quantiles are equal
    the lower mode is every value at or below them (matched to R by black-box runs)."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.quantile(x, [p, 1 - p])
    if not lo < hi:
        return x <= lo
    low = np.abs(x - lo) <= np.abs(x - hi)
    while True:  # Lloyd
        a, b = x[low].mean(), x[~low].mean()
        new = np.abs(x - a) <= np.abs(x - b)
        if (new == low).all() or new.all() or not new.any():
            break
        low = new
    n_low, size = int(low.sum()), x.size
    s_low, s_high = float(x[low].sum()), float(x[~low].sum())
    tol = 1e-12 * (1.0 + float((x * x).sum()))
    while True:  # Hartigan: one value at a time, the move that lowers the sum of squares most first
        n_high = size - n_low
        m_low, m_high = s_low / n_low, s_high / n_high
        # change in the within-group sum of squares if the value changed group
        out_low = n_low / (n_low - 1) if n_low > 1 else math.inf
        out_high = n_high / (n_high - 1) if n_high > 1 else math.inf
        with np.errstate(invalid="ignore"):
            cost = np.where(low,
                            n_high / (n_high + 1) * (x - m_high) ** 2 - out_low * (x - m_low) ** 2,
                            n_low / (n_low + 1) * (x - m_low) ** 2 - out_high * (x - m_high) ** 2)
        if n_low == 1:  # never empty a group
            cost[low] = np.inf
        if n_high == 1:
            cost[~low] = np.inf
        i = int(np.argmin(cost))
        if not cost[i] < -tol:
            break
        step = -1 if low[i] else 1
        low[i] = not low[i]
        n_low += step
        s_low += step * x[i]
        s_high -= step * x[i]
    return low


def ambient_profile(counts: np.ndarray, min_prop: float = MIN_PROP) -> np.ndarray:
    """Each tag's ambient level when no empty droplets are at hand: the mean count of
    the cells in the lower mode of its log1p counts (``_lower_mode``), on the idea of
    DropletUtils' ``ambientProfileBimodal`` (Lun et al. 2019; its help page): a tag
    labels a minority of the cells, and the rest carry only ambient tag counts."""
    counts = np.asarray(counts, dtype=np.float64)
    return np.array([float(counts[_lower_mode(np.log1p(col), min_prop), j].mean()) if col.size else 0.0
                     for j, col in enumerate(counts.T)])


def _mad(v: np.ndarray, center: float) -> float:
    """The median absolute deviation from ``center``, times 1.4826 (R's ``mad``
    default: consistent with the SD for normal data)."""
    return 1.4826 * float(np.median(np.abs(np.asarray(v, dtype=np.float64) - center)))


def hashed_drops_stats(counts: np.ndarray, ambient: np.ndarray | None = None) -> dict[str, Any]:
    """Per-cell statistics of DropletUtils' hashedDrops, from its help page (Lun et al.
    2019, Genome Biol 20:63; Stoeckius et al. 2018). Per cell:

    - the ambient profile (``ambient_profile`` unless given) is scaled to the cell by the
      median of its count / ambient ratios over the tags (5 tags or more), the 3rd
      largest ratio (3-4 tags) or the 2nd largest (2 tags), and subtracted (floored at 0);
    - pc = the mean of the scaled profile, at least ``PSEUDO_COUNT``;
    - ``lfc`` = log2((top + pc) / (second + pc)) and ``lfc2`` = log2((second + pc) / pc)
      on the ambient-free amounts (NaN with 2 tags or fewer).

    A tag with an ambient level of 0 is left out of everything (DropletUtils drops it
    too, with a warning). Among equal amounts the later tag ranks higher (matched to R
    by black-box runs). Returns ``best``, ``second`` (tag indices into ``counts``; with
    one usable tag both are it), ``lfc``, ``lfc2``, ``ambient`` and ``used`` (tags kept)."""
    counts = np.asarray(counts, dtype=np.float64)
    n, t = counts.shape
    amb = ambient_profile(counts) if ambient is None else np.asarray(ambient, dtype=np.float64)
    used = np.flatnonzero(amb > 0)
    best, second = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    lfc, lfc2 = np.full(n, np.nan), np.full(n, np.nan)
    out = {"best": best, "second": second, "lfc": lfc, "lfc2": lfc2, "ambient": amb, "used": used}
    if used.size == 0 or n == 0:
        return out
    x, a = counts[:, used], amb[used]
    m = used.size
    if m == 1:
        best[:], second[:] = used[0], used[0]
        return out
    ratios = np.sort(x / a, axis=1)
    scale = np.median(ratios, axis=1) if m >= 5 else ratios[:, -3] if m >= 3 else ratios[:, -2]
    level = scale[:, None] * a[None, :]
    clean = np.maximum(x - level, 0.0)
    pc = np.maximum(level.mean(axis=1), PSEUDO_COUNT)
    rank = np.argsort(clean, axis=1, kind="stable")  # ascending; equal amounts keep tag order
    top, nxt = rank[:, -1], rank[:, -2]
    rows = np.arange(n)
    best[:], second[:] = used[top], used[nxt]
    lfc[:] = np.log2((clean[rows, top] + pc) / (clean[rows, nxt] + pc))
    if m > 2:
        lfc2[:] = np.log2((clean[rows, nxt] + pc) / pc)
    return out


def hashed_drops(counts: np.ndarray, tags: list[str], ambient: np.ndarray | None = None) -> Call:
    """DropletUtils' hashedDrops on ``counts`` (cells x tags) with its default
    settings, from its help page: a doublet has ``lfc2`` above both its median +
    ``DOUBLET_NMADS`` MADs (over all cells) and ``DOUBLET_MIN``; a confident singlet is
    a cell that is not a doublet with ``lfc`` above both the median - ``CONFIDENT_NMADS``
    MADs (over the non-doublets) and ``CONFIDENT_MIN``. Both comparisons are strict
    (a value on the threshold is not called; checked on R). With 2 usable tags there
    are no doublet calls. hashedDrops calls no negatives: the cells that are neither
    are "Negative" here (not assigned). ``hash_margin`` is ``lfc``. Fewer than 2 tags
    with an ambient level above 0 is a HashingError (scView's choice: every cell would
    otherwise come out "Negative" without a word)."""
    counts = np.asarray(counts, dtype=np.float64)
    st = hashed_drops_stats(counts, ambient)
    if st["used"].size < 2:
        empty = [tags[j] for j in range(len(tags)) if j not in set(st["used"].tolist())]
        raise HashingError(
            f"hashedDrops needs at least 2 tags with background counts, and {', '.join(empty)} "
            f"{'has' if len(empty) == 1 else 'have'} none (0 in most cells), so it cannot call "
            "any cell. Pick tags that were used in this experiment, or try HTODemux.")
    lfc, lfc2 = st["lfc"], st["lfc2"]
    n = counts.shape[0]
    doublet = np.zeros(n, dtype=bool)
    d_thr = c_thr = None
    if st["used"].size > 2 and n:
        mid = float(np.median(lfc2))
        d_thr = max(mid + DOUBLET_NMADS * _mad(lfc2, mid), DOUBLET_MIN)
        doublet = lfc2 > d_thr
    rest = lfc[~doublet]
    confident = np.zeros(n, dtype=bool)
    if st["used"].size > 1 and rest.size:
        mid = float(np.median(rest))
        c_thr = max(mid - CONFIDENT_NMADS * _mad(rest, mid), CONFIDENT_MIN)
        confident = ~doublet & (lfc > c_thr)
    cls = np.where(doublet, DOUBLET, np.where(confident, SINGLET, NEGATIVE)).astype(object)
    best, amb = st["best"], st["ambient"]
    per_tag = [{"tag": name, "ambient": round(float(amb[j]), 6),
                "n_singlets": int(((cls == SINGLET) & (best == j)).sum())} for j, name in enumerate(tags)]
    thresholds = {"doublet_lfc2": None if d_thr is None else round(d_thr, 4),
                  "confident_lfc": None if c_thr is None else round(c_thr, 4)}
    params = {"ambient": "given" if ambient is not None else "lower mode of each tag (ambientProfileBimodal)",
              "min_prop": MIN_PROP, "pseudo_count": PSEUDO_COUNT, "doublet_nmads": DOUBLET_NMADS,
              "doublet_min": DOUBLET_MIN, "confident_nmads": CONFIDENT_NMADS, "confident_min": CONFIDENT_MIN}
    margin = np.where(np.isfinite(lfc), lfc, 0.0)
    return Call(HASHEDDROPS, list(tags), best, st["second"], margin, cls, per_tag, thresholds, params)


def call_columns(call: Call) -> dict[str, Any]:
    """The obs columns of a call: ``hash_call``, ``hash_class``, ``hash_max``,
    ``hash_second`` (categoricals, tags in the call's order) and ``hash_margin``."""
    names = np.asarray(call.tags, dtype=object)
    tags = list(dict.fromkeys(call.tags))
    called = np.array([c is not None for c in call.cls], dtype=bool)  # a split call leaves some uncalled
    return {
        CALL: pd.Categorical(call.call, categories=list(dict.fromkeys(tags + [DOUBLET, NEGATIVE]))),
        CLASS: pd.Categorical(call.cls, categories=list(CLASSES)),
        MAX: pd.Categorical(np.where(called, names[call.best], None), categories=tags),
        SECOND: pd.Categorical(np.where(called, names[call.second], None), categories=tags),
        MARGIN: np.asarray(call.margin, dtype=np.float32),
    }


def split_call(counts: np.ndarray, tags: list[str], groups: np.ndarray, method: str = HTODEMUX,
               quantile: float = POSITIVE_QUANTILE) -> tuple[Call, list[dict]]:
    """The call within each value of ``groups`` (a channel: a 10x lane, a capture), on
    the tags present there (0 in under ``SPLIT_ABSENT_SHARE`` of its cells): channels
    counted against different tag panels are each called on their own panel. A channel
    with fewer than ``SPLIT_MIN_CELLS`` cells or two tags, or one the method refuses, is
    left uncalled (class None) with its reason. Returns the joined call and, per channel,
    ``{"group", "n_cells", "tags", "absent", "counts", "per_tag", "thresholds", "error"}``."""
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.shape[0]
    groups = np.asarray(groups, dtype=object)
    best, second = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    margin = np.full(n, np.nan)
    cls = np.full(n, None, dtype=object)
    per_tag, info, thresholds, params = [], [], {}, {}
    for g in pd.unique(groups):
        rows = np.flatnonzero(groups == g)
        zero = (counts[rows] == 0).mean(axis=0) if rows.size else np.ones(len(tags))
        present = [j for j in range(len(tags)) if zero[j] < SPLIT_ABSENT_SHARE]
        entry = {"group": str(g), "n_cells": int(rows.size), "tags": [tags[j] for j in present],
                 "absent": [tags[j] for j in range(len(tags)) if j not in present], "counts": None,
                 "per_tag": [], "thresholds": {}, "error": None}
        info.append(entry)
        if rows.size < SPLIT_MIN_CELLS or len(present) < 2:
            entry["error"] = (f"{rows.size:,} cells, too few to call" if rows.size < SPLIT_MIN_CELLS else
                              "no tag has counts there" if not present else
                              f"only {tags[present[0]]} has counts there: no second tag to tell it from")
            continue
        sub = counts[np.ix_(rows, present)]
        names = [tags[j] for j in present]
        try:
            c = htodemux(sub, names, quantile) if method == HTODEMUX else hashed_drops(sub, names)
        except HashingError as e:
            entry["error"] = str(e)
            continue
        idx = np.asarray(present)
        best[rows], second[rows], margin[rows], cls[rows] = idx[c.best], idx[c.second], c.margin, c.cls
        entry["counts"] = {k: int((c.cls == k).sum()) for k in CLASSES}
        entry["per_tag"], entry["thresholds"] = c.per_tag, c.thresholds
        per_tag += [{**p, "group": str(g)} for p in c.per_tag]
        thresholds[str(g)] = c.thresholds
        params = c.params
    return Call(method, list(tags), best, second, margin, cls, per_tag, thresholds, params), info


def run(counts: np.ndarray, tags: list[str], method: str = HTODEMUX, quantile: float = POSITIVE_QUANTILE) -> Call:
    """The chosen call on ``counts`` (cells x tags), validated first."""
    if method not in METHODS:
        raise HashingError(f"Unknown method '{method}' (htodemux or hashedDrops).")
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[1] != len(tags):
        raise HashingError("The counts do not match the tags.")
    if not MIN_TAGS <= len(tags) <= MAX_TAGS:
        raise HashingError(f"Pick {MIN_TAGS} to {MAX_TAGS} tags (got {len(tags)}).")
    if counts.shape[0] < MIN_CELLS:
        raise HashingError(f"At least {MIN_CELLS} cells are needed (got {counts.shape[0]}).")
    if not np.isfinite(counts).all() or counts.min() < 0:
        raise HashingError("Tag counts must be finite and not negative.")
    if not 0.5 < quantile < 1:
        raise HashingError("The positive quantile must be between 0.5 and 1.")
    if method == HTODEMUX:
        return htodemux(counts, tags, quantile)
    return hashed_drops(counts, tags)


# ---------------------------------------------------------------------------
# The dataset: gathering the counts, saving a call, the sample column
# ---------------------------------------------------------------------------


def _protein_counts(adata) -> pd.DataFrame | None:
    from scview.core import protein

    m = adata.obsm.get(protein.COUNTS_KEY) if hasattr(adata, "obsm") else None
    return m if isinstance(m, pd.DataFrame) and m.shape[1] > 0 else None


def gather(adata, tags: list[str]) -> tuple[np.ndarray, list[str]]:
    """The counts (cells x ``tags``) and, per tag, where they are: "tags" (the
    tag counts) or "protein" (an antibody feature still in the protein
    modality). Raises HashingError naming any tag found nowhere."""
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise HashingError("Tags must be a list of feature names.")
    if len(set(tags)) != len(tags):
        raise HashingError("A tag is listed twice.")
    frame, prot = tag_counts_frame(adata), _protein_counts(adata)
    cols, where, missing = [], [], []
    for t in tags:
        if frame is not None and t in frame.columns:
            cols.append(frame[t].to_numpy(dtype=np.float64))
            where.append("tags")
        elif prot is not None and t in prot.columns:
            cols.append(prot[t].to_numpy(dtype=np.float64))
            where.append("protein")
        else:
            missing.append(t)
    if missing:
        raise HashingError(f"Not a tag or antibody feature of this dataset: {', '.join(missing[:5])}.")
    counts = np.column_stack(cols) if cols else np.zeros((adata.n_obs, 0))
    return counts, where


def _move_to_tags(adata, names: list[str]) -> None:
    """Antibody features out of the protein modality into the tag counts; the
    protein CLR is made again without them (it is per cell across proteins)."""
    prot = _protein_counts(adata)
    if not names or prot is None:
        return
    from scview.core import protein

    taken = adata.obsm.get(HTO_KEY)
    add = prot[names].astype(np.float32)
    adata.obsm[HTO_KEY] = pd.concat([taken, add], axis=1) if isinstance(taken, pd.DataFrame) else add
    info = adata.uns.get(protein.UNS_KEY)
    renamed = (info.get("original") or {}) if isinstance(info, dict) else {}
    rest = prot.drop(columns=names)
    _set_protein(adata, rest)
    state = read_state(adata)
    state.setdefault("sources", {}).update({n: ANTIBODY_SOURCE for n in names})
    state.setdefault("original", {}).update({n: str(renamed[n]) for n in names if n in renamed})
    moved = [m for m in state.get("moved_from_protein", []) if m not in names] + list(names)
    state["moved_from_protein"] = moved
    _write_state(adata, state)


def _set_protein(adata, frame: pd.DataFrame) -> None:
    from scview.core import protein

    info = adata.uns.get(protein.UNS_KEY)
    if frame.shape[1]:
        adata.obsm[protein.COUNTS_KEY] = frame
        protein.renormalise(adata)
    else:  # every antibody was a hashtag: no protein modality left
        adata.obsm.pop(protein.COUNTS_KEY, None)
        adata.obsm.pop(protein.CLR_KEY, None)
        adata.obsm.pop(protein.DSB_KEY, None)
    if isinstance(info, dict):
        new = dict(info)
        new["names"] = [str(c) for c in frame.columns]
        new["n_proteins"] = int(frame.shape[1])
        new["controls"] = [c for c in info.get("controls", []) if c in frame.columns]
        adata.uns[protein.UNS_KEY] = new


def _move_back(adata, names: list[str]) -> None:
    """Features moved here from the protein modality earlier, back to it."""
    frame = adata.obsm.get(HTO_KEY)
    if not names or not isinstance(frame, pd.DataFrame):
        return
    prot = _protein_counts(adata)
    back = frame[names].astype(np.float32)
    _set_protein(adata, pd.concat([prot, back], axis=1) if prot is not None else back)
    rest = frame.drop(columns=names)
    if rest.shape[1]:
        adata.obsm[HTO_KEY] = rest
    else:
        adata.obsm.pop(HTO_KEY, None)
    state = read_state(adata)
    state["moved_from_protein"] = [m for m in state.get("moved_from_protein", []) if m not in names]
    for n in names:
        state.get("sources", {}).pop(n, None)
    _write_state(adata, state)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _split_columns(obs: pd.DataFrame) -> list[str]:
    """obs columns that could name each cell's channel: text or categorical, 2 to
    ``MAX_SPLIT_GROUPS`` values, none of the hashing call's own."""
    out = []
    for c in obs.columns:
        s = obs[c]
        if str(c) in OBS_COLUMNS or not (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object):
            continue
        try:
            n = s.nunique(dropna=True)
        except TypeError:
            continue
        if 2 <= n <= MAX_SPLIT_GROUPS:
            out.append(str(c))
    return out


def _group_values(obs: pd.DataFrame, column: str) -> np.ndarray:
    return obs[column].astype(object).where(obs[column].notna(), "").astype(str).to_numpy(dtype=object)


def suggest_split(obs: pd.DataFrame, counts: np.ndarray, tags: list[str]) -> dict | None:
    """When some tag is 0 in more than ``ZERO_SHARE_FLAG`` of the cells: the obs column
    whose values explain it (in each of its groups of at least ``SPLIT_MIN_CELLS`` cells,
    every tag is either present or absent: 0 in under ``ZERO_SHARE_FLAG`` or in at least
    ``SPLIT_ABSENT_SHARE`` of the group), the one with the most groups (a 10x lane is the
    channel hashing is made in). Tags under ``MIN_TAG_MEAN`` counts per cell are left out
    of it (not used). ``{"column", "n_groups"}`` or None."""
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size:
        counts = counts[:, counts.mean(axis=0) >= MIN_TAG_MEAN]
    zero = counts == 0
    if zero.size == 0 or (zero.mean(axis=0) <= ZERO_SHARE_FLAG).all():
        return None
    best = None
    for c in _split_columns(obs):
        codes, uniques = pd.factorize(_group_values(obs, c))
        sizes = np.bincount(codes, minlength=len(uniques))
        if sizes.min() < SPLIT_MIN_CELLS:
            continue
        ok = True
        for k in range(len(uniques)):
            z = zero[codes == k].mean(axis=0)
            if ((z > ZERO_SHARE_FLAG) & (z < SPLIT_ABSENT_SHARE)).any():
                ok = False
                break
        if ok and (best is None or len(uniques) > best["n_groups"]):
            best = {"column": c, "n_groups": int(len(uniques))}
    return best


def check_call(call: Call, counts: np.ndarray, tags: list[str], groups: list[dict] | None = None) -> list[dict]:
    """What makes a call unsafe to save as the doublet source (``blocking``) or worth a
    word: tags at 0 in more than ``ZERO_SHARE_FLAG`` of the cells (within each channel
    of a split call, its own tags), a tag hashedDrops left out for an ambient level of 0
    (no cell can be called to it; DropletUtils drops such a tag too, with a warning),
    and tags no cell is a singlet of. ``[{"kind", "tag", "blocking", "text"}]``."""
    out: list[dict] = []
    counts = np.asarray(counts, dtype=np.float64)
    mean = counts.mean(axis=0) if counts.size else np.zeros(len(tags))
    empty = [(t, m) for t, m in zip(tags, mean) if m < MIN_TAG_MEAN]
    if empty:
        out.append({"kind": "empty", "tag": [t for t, _ in empty], "blocking": True,
                    "text": _names([t for t, _ in empty]) + f" {'has' if len(empty) == 1 else 'have'} almost no "
                            f"counts (under {MIN_TAG_MEAN:g} per cell on average): tags that were not used"})
    used = {t for t, m in zip(tags, mean) if m >= MIN_TAG_MEAN}
    if groups is None:
        zeros = [(t, z) for t, z in zip(tags, (counts == 0).mean(axis=0)) if z > ZERO_SHARE_FLAG and t in used]
        if zeros:
            shares = [z for _, z in zeros]
            span = f"{min(shares):.0%}" if max(shares) - min(shares) < 0.01 else f"{min(shares):.0%} to {max(shares):.0%}"
            out.append({"kind": "zeros", "tag": [t for t, _ in zeros], "blocking": True,
                        "text": f"{_names([t for t, _ in zeros])} {'has' if len(zeros) == 1 else 'have'} no counts "
                                f"at all in {span} of the cells: those cells were probably counted against another "
                                "tag panel (another lane or channel)"})
    else:
        for g in groups:
            zeros = [p["tag"] for p in g["per_tag"]
                     if (p.get("zero_share") or 0) > ZERO_SHARE_FLAG and p["tag"] in used]
            if zeros:
                out.append({"kind": "zeros", "tag": zeros, "blocking": True,
                            "text": f"{_names(zeros)} {'has' if len(zeros) == 1 else 'have'} no counts in more than "
                                    f"{ZERO_SHARE_FLAG:.0%} of the cells of {g['group']}"})
    if call.method == HASHEDDROPS:  # one sentence for every used tag left out for an ambient of 0
        zero_amb = [p["tag"] + (f" in {p['group']}" if "group" in p else "") for p in call.per_tag
                    if p.get("ambient") == 0 and p["tag"] in used]
        if zero_amb:
            one = len(zero_amb) == 1
            out.append({"kind": "ambient", "tag": [p["tag"] for p in call.per_tag
                                                   if p.get("ambient") == 0 and p["tag"] in used],
                        "blocking": True,
                        "text": f"{_names(zero_amb)} {'has' if one else 'have'} an ambient level of 0 (the lower "
                                "mode is all zeros), so hashedDrops leaves "
                                f"{'it' if one else 'them'} out and no cell can be called to "
                                f"{'it' if one else 'them'}"})
    called = pd.Series(call.call).value_counts()
    named = {x for d in out for x in (d["tag"] if isinstance(d["tag"], list) else [d["tag"]])}
    for t in tags:
        if int(called.get(t, 0)) == 0 and t not in named:
            out.append({"kind": "unused", "tag": t, "blocking": False,
                        "text": f"no cell is a singlet of {t}: if it was not used, leave it out (an unused tag "
                                "changes the other tags' calls)"})
    if groups is not None:
        for g in groups:
            if g["error"]:
                out.append({"kind": "uncalled", "tag": None, "blocking": False,
                            "text": f"{g['group']} ({g['n_cells']:,} cells) left uncalled: {g['error']}"})
    return out


def _names(tags: list[str]) -> str:
    return tags[0] if len(tags) == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]


def _refusal(problems: list[dict], suggestion: dict | None, split_by: str | None) -> str:
    parts = "; ".join(p["text"] for p in problems if p["blocking"])
    if suggestion and not split_by:
        hint = (f" Demultiplex within each channel: split by '{suggestion['column']}' (its "
                f"{suggestion['n_groups']} groups each hold one tag panel), or leave out tags that were not used.")
    else:
        hint = " Leave out tags that were not used, or split by the column that names each cell's lane or channel."
    return (f"Not saved: {parts}.{hint} To save it as it is (it would become the doublet source), "
            "demultiplex again with 'Save anyway'.")


def call_cells(adata, counts: np.ndarray, tags: list[str], method: str, quantile: float,
               split_by: str | None) -> tuple[Call, list[dict] | None, list[dict]]:
    """The call (validated as ``run`` does), its channels when split, and ``check_call``."""
    if split_by is None:
        call = run(counts, tags, method, quantile)
        return call, None, check_call(call, counts, tags)
    if split_by not in adata.obs.columns:
        raise HashingError(f"Column '{split_by}' not found.")
    if method not in METHODS:
        raise HashingError(f"Unknown method '{method}' (htodemux or hashedDrops).")
    if not MIN_TAGS <= len(tags) <= MAX_TAGS:
        raise HashingError(f"Pick {MIN_TAGS} to {MAX_TAGS} tags (got {len(tags)}).")
    if not np.isfinite(counts).all() or counts.min() < 0:
        raise HashingError("Tag counts must be finite and not negative.")
    if not 0.5 < quantile < 1:
        raise HashingError("The positive quantile must be between 0.5 and 1.")
    values = _group_values(adata.obs, split_by)
    if pd.unique(values).size > MAX_SPLIT_GROUPS:
        raise HashingError(f"'{split_by}' has more than {MAX_SPLIT_GROUPS} values: not a channel column.")
    call, groups = split_call(counts, tags, values, method, quantile)
    if all(g["error"] for g in groups):
        raise HashingError("No channel could be called: " + "; ".join(f"{g['group']}: {g['error']}"
                                                                     for g in groups[:5]))
    for g in groups:  # each present tag's zeros within its channel, for check_call
        rows = values == g["group"]
        zero = (counts[rows] == 0).mean(axis=0)
        for p in g["per_tag"]:
            p["zero_share"] = round(float(zero[tags.index(p["tag"])]), 4)
    return call, groups, check_call(call, counts, tags, groups)


def demux(adata, tags: list[str], method: str = HTODEMUX, quantile: float = POSITIVE_QUANTILE,
          split_by: str | None = None, allow_warnings: bool = False) -> dict:
    """Call every cell's tag and save it: the ``hash_*`` obs columns, the record
    in ``uns`` and provenance. Antibody features among ``tags`` are moved into
    the tag counts; features moved earlier but no longer listed go back to the
    protein modality. ``split_by``: called within each value (``split_call``).
    Everything is checked (and the call computed) before the dataset changes, so a
    HashingError leaves it as it was; a call ``check_call`` finds unsafe is refused
    (409) unless ``allow_warnings``, and then saved with its warnings. Returns ``summary``."""
    from scview.core import provenance
    from scview.core.obs_writes import forget_column_results

    counts, where = gather(adata, tags)
    call, groups, problems = call_cells(adata, counts, tags, method, quantile, split_by or None)
    if any(p["blocking"] for p in problems) and not allow_warnings:  # raises before any change
        raise HashingError(_refusal(problems, suggest_split(adata.obs, counts, tags), split_by), status=409)

    key = _tag_key(adata)
    if key not in (None, HTO_KEY):  # another tool's table: copied under scView's key
        frame = adata.obsm[key]
        adata.obsm[HTO_KEY] = frame.astype(np.float32)
        state = read_state(adata)
        state.setdefault("sources", {}).update({str(c): f"obsm {key}" for c in frame.columns})
        _write_state(adata, state)
    back = [m for m in read_state(adata).get("moved_from_protein", []) if m not in tags]
    _move_back(adata, back)
    moved = [t for t, w in zip(tags, where) if w == "protein"]
    _move_to_tags(adata, moved)

    obs = adata.obs
    for col, values in call_columns(call).items():
        obs[col] = values
    n_cls = {c: int((call.cls == c).sum()) for c in CLASSES}
    state = read_state(adata)
    sources = state.get("sources", {})
    features = {t: str(state.get("original", {}).get(t, t)) for t in tags}
    record = {
        "method": call.method, "label": METHOD_LABELS[call.method], "tags": list(tags),
        "params": call.params, "thresholds": call.thresholds, "per_tag": call.per_tag,
        "n_cells": int(adata.n_obs), "counts": n_cls, "when": _now(),
        "split_by": split_by or None, "warnings": [p["text"] for p in problems],
        "saved_with_problems": any(p["blocking"] for p in problems),
        "groups": None if groups is None else [{k: g[k] for k in ("group", "n_cells", "tags", "absent", "counts",
                                                                   "error")} for g in groups],
    }
    state["call"] = record
    _write_state(adata, state)
    for col in OBS_COLUMNS:
        forget_column_results(adata, col)
    samples = state.get("samples")
    redone = None
    if isinstance(samples, dict) and samples.get("column") in obs.columns:
        # The sample column follows the new call (same mapping; new tags keep their names).
        mapping = {t: (samples.get("mapping") or {}).get(t, t) for t in tags}
        _write_samples(adata, mapping, samples["column"], record_step=False)
        redone = {"column": samples["column"], "mapping": mapping}
    try:
        provenance.record_step(adata, step="hashing_demux", tool=f"scview hashing ({METHOD_LABELS[call.method]})",
                               params={
                                   "method": call.method, "tags": list(tags),
                                   "features": features,
                                   "sources": {t: sources.get(t, "") for t in tags},
                                   "moved_from_protein": moved, "moved_back_to_protein": back,
                                   **call.params,
                                   "cutoffs": {(f"{p['tag']} ({p['group']})" if "group" in p else p["tag"]): p["cutoff"]
                                               for p in call.per_tag if "cutoff" in p},
                                   "thresholds": call.thresholds, "counts": n_cls,
                                   "sample_column": redone, "split_by": split_by or None,
                                   "warnings": [p["text"] for p in problems],
                               })
    except Exception as e:  # provenance must never block the result
        logger.warning("Could not record the hashing call in provenance: %s", e)
    return summary(adata)


def _clean_mapping(mapping: dict, tags: list[str]) -> dict[str, str]:
    from scview.core.user_labels import LabelError, clean_label

    if not isinstance(mapping, dict):
        raise HashingError("The mapping must be an object: tag -> sample name.")
    unknown = [k for k in mapping if k not in tags]
    if unknown:
        raise HashingError(f"Not a tag of the saved call: {', '.join(map(str, unknown[:5]))}.")
    out = {}
    for t in tags:
        v = mapping.get(t)
        if v is None or (isinstance(v, str) and not v.strip()):
            out[t] = t
            continue
        try:
            out[t] = clean_label(v)
        except LabelError as e:
            raise HashingError(f"{t}: {e}") from None
    return out


def _write_samples(adata, mapping: dict[str, str], column: str, record_step: bool = True) -> dict:
    from scview.core import provenance
    from scview.core.obs_writes import forget_column_results

    calls = adata.obs[CALL].astype(object).to_numpy()
    values = np.array([mapping.get(c) if c in mapping else None for c in calls], dtype=object)
    order = list(dict.fromkeys(mapping[t] for t in mapping))
    adata.obs[column] = pd.Categorical(values, categories=order)
    state = read_state(adata)
    state["samples"] = {"column": column, "mapping": mapping}
    _write_state(adata, state)
    forget_column_results(adata, column)
    counts = adata.obs[column].value_counts(dropna=False)
    n_missing = int(adata.obs[column].isna().sum())
    if record_step:
        try:
            provenance.record_step(adata, step="hashing_samples", tool="scview hashing (tag -> sample)",
                                   params={"column": column, "mapping": mapping, "source": CALL,
                                           "n_unassigned": n_missing})
        except Exception as e:
            logger.warning("Could not record the sample column in provenance: %s", e)
    return {"column": column, "mapping": mapping,
            "counts": {str(k): int(v) for k, v in counts.items() if not pd.isna(k)},
            "n_unassigned": n_missing}


def sample_column(adata, mapping: dict, column: str = DEFAULT_SAMPLE_COLUMN) -> dict:
    """Write ``column``: each singlet's sample name from ``mapping`` (tag ->
    name; a tag left out keeps its own name), doublets and negatives empty. A
    column this module wrote before is replaced; any other existing column is
    not (409)."""
    from scview.core.user_labels import LabelError, clean_column_name

    state = read_state(adata)
    call = state.get("call")
    if not isinstance(call, dict) or CALL not in adata.obs.columns:
        raise HashingError("Demultiplex first: there is no hashing call to name samples from.", status=409)
    tags = [str(t) for t in call.get("tags", [])]
    clean = _clean_mapping(mapping, tags)
    ours = (state.get("samples") or {}).get("column")
    name = column.strip() if isinstance(column, str) else ""
    if name != ours:
        try:
            name = clean_column_name(name, adata.obs.columns)
        except LabelError as e:
            raise HashingError(str(e), status=e.status) from None
    if name in OBS_COLUMNS:
        raise HashingError(f"'{name}' is one of the hashing call's own columns.", status=409)
    if ours and ours != name and ours in adata.obs.columns:
        del adata.obs[ours]  # renamed: the old copy goes
    return _write_samples(adata, clean, name)


# ---------------------------------------------------------------------------
# What the card shows
# ---------------------------------------------------------------------------


def _doublet_source(obs: pd.DataFrame) -> str | None:
    """The obs column the doublet views read (``doublet_source.resolve``, auto):
    ``hash_class`` once demultiplexed, else Scrublet's, else a text column."""
    from scview.core import doublet_source

    used = doublet_source.resolve(obs)
    return None if used is None else used.columns[0]


def _suggestion(adata) -> dict | None:
    """``suggest_split`` on all the tag counts (the card's default channel column)."""
    try:
        frame = tag_counts_frame(adata)
        if frame is None:
            return None
        return suggest_split(adata.obs, frame.to_numpy(dtype=np.float64), [str(c) for c in frame.columns])
    except Exception as e:  # never break the card
        logger.debug("hashing split suggestion failed: %s", e)
        return None


def available(adata) -> dict | None:
    """For the dataset info: hashtag counts kept (obsm hto_counts) or a saved call, else None."""
    try:
        m = adata.obsm[HTO_KEY] if HTO_KEY in adata.obsm else None
        n = int(m.shape[1]) if m is not None else 0
        called = CALL in adata.obs.columns
        return {"n_tags": n, "called": called} if n or called else None
    except Exception as e:  # never break the dataset info
        logger.debug("hashing.available failed: %s", e)
        return None


def summary(adata) -> dict:
    """Everything the hashing card shows: candidate tags, the saved call (counts
    from the current cells), the sample column and how hashing doublets compare
    with Scrublet's calls."""
    cand = candidates(adata)
    state = read_state(adata)
    obs = adata.obs
    out: dict[str, Any] = {
        "n_cells": int(adata.n_obs),
        "available": bool(cand["tags"] or cand["proteins"]),
        **cand,
        "methods": [{"id": m, "label": METHOD_LABELS[m]} for m in METHODS],
        "defaults": {"method": HTODEMUX, "quantile": POSITIVE_QUANTILE},
        "limits": {"min_tags": MIN_TAGS, "max_tags": MAX_TAGS, "min_cells": MIN_CELLS},
        "default_sample_column": DEFAULT_SAMPLE_COLUMN,
        "call": None,
        "samples": None,
        "scrublet": None,
        "doublet_source": _doublet_source(obs),
        "split_suggestion": _suggestion(adata),
        "split_columns": _split_columns(obs),
    }
    call = state.get("call")
    if isinstance(call, dict) and CALL in obs.columns and CLASS in obs.columns:
        cls = obs[CLASS].astype(object)
        per_call = obs[CALL].astype(object).value_counts()
        out["call"] = {
            **{k: call.get(k) for k in ("method", "label", "tags", "params", "thresholds", "per_tag", "when")},
            **{k: call.get(k) for k in ("split_by", "groups")}, "warnings": call.get("warnings") or [],
            "saved_with_problems": bool(call.get("saved_with_problems")),
            "n_cells_at_call": call.get("n_cells"),
            "counts": {c: int((cls == c).sum()) for c in CLASSES},
            "per_call": {str(k): int(v) for k, v in per_call.items()},
            "n_uncalled": int(cls.isna().sum()),
        }
        if "predicted_doublet" in obs.columns:
            from scview.core import doublet_source

            scr = doublet_source.scrublet_calls(obs)
            if scr is not None:
                out["scrublet"] = {c: {"scrublet_doublet": int(((cls == c).to_numpy() & scr).sum()),
                                       "scrublet_singlet": int(((cls == c).to_numpy() & ~scr).sum())}
                                   for c in CLASSES}
    samples = state.get("samples")
    if isinstance(samples, dict) and samples.get("column") in obs.columns:
        col = obs[samples["column"]]
        out["samples"] = {"column": samples["column"], "mapping": samples.get("mapping") or {},
                          "counts": {str(k): int(v) for k, v in col.value_counts().items()},
                          "n_unassigned": int(col.isna().sum())}
    return out


def _hist(values: np.ndarray, edges: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, list[int]]:
    return {g: np.histogram(values[m], bins=edges)[0].tolist() for g, m in groups.items()}


def plot_data(adata) -> dict:
    """Per tag: a CLR histogram split by the call (this tag's singlets, all
    doublets, the rest) with the cutoff drawn in CLR units; the tag x call
    heatmap (mean CLR of each tag in each call group); for hashedDrops the
    LogFC / LogFC2 histograms with their thresholds."""
    state = read_state(adata)
    call = state.get("call") if isinstance(state.get("call"), dict) else None
    frame = tag_counts_frame(adata)
    if call and CALL in adata.obs.columns:
        tags = [t for t in call.get("tags", []) if frame is not None and t in frame.columns]
    else:
        call = None
        tags = [str(c) for c in frame.columns] if frame is not None else []
    if not tags:
        return {"available": False, "tags": [], "n_cells": int(adata.n_obs)}
    counts = frame[tags].to_numpy(dtype=np.float64)
    denom = clr_denominators(counts)
    data = clr_tags(counts)
    called = adata.obs[CALL].astype(object).to_numpy() if call else np.full(adata.n_obs, None, dtype=object)
    doublet = called == DOUBLET
    # A split call has a cutoff per channel: none is drawn on the pooled histograms.
    cutoffs = {} if (call or {}).get("split_by") else {p["tag"]: p.get("cutoff") for p in (call or {}).get("per_tag", [])}
    per_tag = []
    for j, t in enumerate(tags):
        top = float(data[:, j].max()) if data.shape[0] else 1.0
        edges = np.linspace(0.0, max(top, 1e-6), HIST_BINS + 1)
        this = called == t
        groups = {"tag": this, "doublet": doublet, "other": ~this & ~doublet} if call else {
            "all": np.ones(len(called), dtype=bool)}
        c = cutoffs.get(t)
        thr = (math.log1p((c + 0.5) / denom[j]) if c is not None and denom[j] > 0 else None)
        per_tag.append({
            "tag": t, "bin_edges": np.round(edges, 4).tolist(), "counts": _hist(data[:, j], edges, groups),
            "cutoff": c, "cutoff_clr": None if thr is None else round(thr, 4),
            "n_above": None if c is None else int((counts[:, j] > c).sum()),
            "median_count": float(np.median(counts[:, j])),
        })
    out: dict[str, Any] = {"available": True, "tags": tags, "n_cells": int(adata.n_obs), "per_tag": per_tag,
                           "method": call.get("method") if call else None, "heatmap": None, "lfc": None}
    if call:
        cols = [c for c in list(tags) + [DOUBLET, NEGATIVE] if (called == c).any()]
        out["heatmap"] = {
            "tags": tags, "calls": cols,
            "n": [int((called == c).sum()) for c in cols],
            "mean_clr": [[round(float(data[called == c, j].mean()), 4) for c in cols] for j in range(len(tags))],
        }
        if call.get("method") == HASHEDDROPS and not call.get("split_by"):  # one set of thresholds
            out["lfc"] = _lfc_hists(counts, call.get("thresholds") or {})
    return out


def _lfc_hists(counts: np.ndarray, thresholds: dict) -> dict:
    """LogFC (top over second tag) and LogFC2 (second over ambient) per cell,
    on the current cells, binned, with the saved call's thresholds."""
    stats = hashed_drops_stats(counts)
    out = {}
    for key, values, thr in (("lfc", stats["lfc"], thresholds.get("confident_lfc")),
                             ("lfc2", stats["lfc2"], thresholds.get("doublet_lfc2"))):
        v = values[np.isfinite(values)]
        if not v.size:
            out[key] = None
            continue
        edges = np.linspace(float(min(v.min(), 0.0)), float(max(v.max(), 1e-6)), HIST_BINS + 1)
        out[key] = {"bin_edges": np.round(edges, 4).tolist(), "counts": np.histogram(v, bins=edges)[0].tolist(),
                    "threshold": thr}
    return out


# What the replay script copies from this module (core/replay_script.py): the
# calls themselves, so the script computes exactly what scView did.
REPLAY_CONSTANTS = ("CALL", "CLASS", "MAX", "SECOND", "MARGIN", "SINGLET", "DOUBLET", "NEGATIVE", "CLASSES",
                    "HTODEMUX", "HASHEDDROPS", "POSITIVE_QUANTILE", "CLARA_SAMPLES", "MIN_PROP",
                    "PSEUDO_COUNT", "DOUBLET_NMADS", "DOUBLET_MIN", "CONFIDENT_NMADS", "CONFIDENT_MIN",
                    "SPLIT_ABSENT_SHARE", "SPLIT_MIN_CELLS")
REPLAY_CODE = (HashingError, clr_denominators, clr_tags, _randm, _sq_dist, _seqsum, _pam_sample, _clara_sample,
               clara, nb_fit, nb_quantile, Call, htodemux, _lower_mode, ambient_profile, _mad, hashed_drops_stats,
               hashed_drops, call_columns, split_call)


def grounding_lines(adata) -> tuple[list[str], str]:
    """The co-pilot's fact: the saved hashing call on the current cells (method,
    tags, singlets / doublets / negatives, singlets per sample, the cutoffs), or
    the tags found when nothing is called yet. ``(lines, detail)``."""
    s = summary(adata)
    call = s["call"]
    if not call:
        found = s["tags"] or s["suggested"]
        if not found:
            return [], ""
        where = "tag counts" if s["tags"] else "antibody features that look like hashtags"
        line = (f"- Cell hashing: {len(found)} {where} ({', '.join(found[:12])}), not demultiplexed yet "
                f"(Data Assessment > Cell hashing) [{TAG}]")
        return [line], f"{len(found)} tags, no call"
    c = call["counts"]
    n = sum(c.values())
    pct = (lambda k: f"{c[k] / n:.1%}") if n else (lambda k: "0%")
    tags = call.get("tags") or []
    samples = s.get("samples")
    if samples:
        per = ", ".join(f"{k} {v:,}" for k, v in samples["counts"].items())
        per_text = f"cells per sample ('{samples['column']}'): {per}"
    else:
        per = ", ".join(f"{t} {call['per_call'].get(t, 0):,}" for t in tags)
        per_text = f"singlets per tag: {per}"
    if call.get("method") == HTODEMUX:
        cuts = ", ".join(f"{p['tag']}{' in ' + p['group'] if 'group' in p else ''} {p['cutoff']}"
                         for p in call.get("per_tag") or [] if "cutoff" in p)
        rule = f"positive above the background fit's {call['params'].get('positive_quantile', 0.99)} quantile; " \
               f"count cutoffs: {cuts}"
    else:
        th = call.get("thresholds") or {}
        rule = (f"doublet when LogFC2 > {th.get('doublet_lfc2')}, confident singlet when LogFC > "
                f"{th.get('confident_lfc')}; 'Negative' = not confidently assigned")
    used = s.get("doublet_source")
    views = ("the doublet views use these hashing calls (so does the filtering step's 'drop doublets', "
             "source auto)" if used == CLASS else f"the doublet views use '{used}'" if used else "")
    scr = s.get("scrublet")
    if used == CLASS and scr:
        views += (f"; Scrublet, the second opinion, also calls {scr[DOUBLET]['scrublet_doublet']:,} of the "
                  f"hashing doublets and {scr[SINGLET]['scrublet_doublet']:,} hashing singlets "
                  "(same-sample doublets hashing cannot see, or false calls)")
    if call.get("split_by"):
        rule += f"; called within each value of '{call['split_by']}' (one tag panel per channel)"
    if call.get("warnings"):
        rule += ("; saved despite failed checks: " if call.get("saved_with_problems") else "; notes: ") + \
            "; ".join(call["warnings"][:4])
    line = (f"- Cell hashing ({call.get('label')}, {len(tags)} tags): of {n:,} cells, {c[SINGLET]:,} singlets "
            f"({pct(SINGLET)}), {c[DOUBLET]:,} doublets ({pct(DOUBLET)}), {c[NEGATIVE]:,} negatives "
            f"({pct(NEGATIVE)}); {per_text}; {rule}" + (f"; {views}" if views else "") + f" [{TAG}]")
    return [line], f"{call.get('label')}: {c[SINGLET]:,} singlets, {c[DOUBLET]:,} doublets, {c[NEGATIVE]:,} negatives"
