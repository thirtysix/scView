"""Pseudobulk differential expression across donors (limma-voom / voomByGroup via
core/voom.py, edgeR v4 quasi-likelihood via core/edger_ql.py, or DESeq2 via
core/deseq2_vec.py), optionally with RUV factors.

A cell-level test treats every cell as an independent replicate, so when two
conditions also differ by donor its p-values are far too small. Here each
donor's raw counts are summed per condition into one pseudobulk sample, and those
samples are compared (limma-voom's moderated t by default): the replicate is the
donor, not the cell.

When every donor contributes a sample to both conditions (the usual
stimulated-vs-control layout), the design is paired, ``~donor + condition``, so
donor-to-donor baseline differences are absorbed; otherwise it is ``~condition``.

``method``: ``voom`` (default: TMM, one mean-variance trend, moderated t),
``voombygroup`` (a trend per condition, for when one condition's donors vary more)
``edger_ql`` (edgeR v4's quasi-likelihood F-test, glmQLFit legacy=FALSE: matched
R edgeR 4.6 to 3 decimals in p) or ``deseq2`` (negative-binomial Wald test,
vectorised over genes: within 0.01 of R DESeq2's p, and its dispersion trend is
fitted as R fits it, where pydeseq2's departs). voom is the default because it held
its false discovery rate on real donor splits where DESeq2 did not: true FDP at a
nominal 5% was 13% / 7% / 6% at 2 / 3 / 4 donors per side for voom and 34% / 20% /
15% for DESeq2 (R and pydeseq2 alike), over 18 datasets; edgeR QL held it as voom did
(docs/validation/pseudobulk-de.md). Whatever the method, each condition's own trend and residual variance are
compared (``heteroscedasticity``). ``ruv_k`` > 0 adds that many RUVg factors from
empirical control genes (core/ruv.py) to the design.

``covariates`` adds per-sample obs columns (sex, batch, age, chemistry) to the
design, ``~sex + batch + condition`` (as Milo takes them): a column must hold one
value per pseudobulk sample, and one that cannot be separated from the condition
(every level on one side) is refused. Text, boolean and categorical columns, and
numbers with at most ``MAX_NUMERIC_LEVELS`` distinct values, are factors; other
numbers enter as one centred and scaled slope, as does a column named in
``numeric_covariates`` (``read_numbers`` reads text such as "54-year-old stage" as 54, and refuses
text whose values carry more than one time unit; the result's ``numeric_readings`` lists the
number each text value was read as). A covariate the paired design already holds (constant
within each donor, as sex is) is left out with a note.
"""

from __future__ import annotations

import logging
import re
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from scview.core.confounding import one_level_samples

logger = logging.getLogger(__name__)

# A donor x condition sample needs this many cells to be a usable sum.
MIN_CELLS_PER_SAMPLE = 10
# Pseudobulk samples (donors) required in each condition.
MIN_REPLICATES = 2
# A gene is tested when it has at least this many counts in enough samples: as many as
# the smaller condition has, and above FILTER_LARGE_N of them only that many plus
# FILTER_MIN_PROP of the rest (``samples_needed``). The sample-count rule is edgeR
# filterByExpr's (large.n = 10, min.prop = 0.7); a sample passes on its counts (10+), where
# edgeR takes the CPM of 10 counts in a library of median size.
MIN_GENE_COUNT = 10
FILTER_LARGE_N = 10
FILTER_MIN_PROP = 0.7
# A gene the filter leaves out is named (``gene_filter["notable"]``) when its detection
# differs this much between the sides (share of samples with MIN_GENE_COUNT+ counts) and the
# higher side has at least NOTABLE_MIN_SAMPLES such samples: an on/off gene, not a quiet one.
NOTABLE_GAP = 0.5
NOTABLE_MIN_SAMPLES = 3
MAX_NOTABLE = 15
# Compute bounds: the count models fit every gene, so cost is samples x genes.
MAX_SAMPLES = 300
MAX_GENES = 20_000
METHODS = ("deseq2", "voom", "voombygroup", "edger_ql")
METHOD_NAMES = {"deseq2": "DESeq2", "voom": "limma-voom", "voombygroup": "voomByGroup",
                "edger_ql": "edgeR QL"}
MAX_RUV_K = 3
# DESeq2 called more false genes than its FDR on real donor splits below this many
# donors on the smaller side (true FDP at a nominal 5%: 34% at 2, 20% at 3, 15% at
# 4, 11% at 6; voom 13%, 7%, 6%, 6%): a chosen DESeq2 run warns under it.
DESEQ2_FDR_DONORS = 6
# One condition's median residual variance this many times the other's flags
# heteroscedastic groups (voomByGroup then fits each its own trend).
HETERO_RATIO = 2.0
# Points per group trend sent for the plot.
TREND_POINTS = 60
# A RUV factor correlated with the condition at least this much may take signal.
RUV_CONDITION_R = 0.5
TAG = "result:pseudobulk"  # the co-pilot's tag for the last run
MAX_COVARIATES = 4
# A numeric covariate with at most this many distinct sample values is a factor
# (batch 1/2/3 is not a slope); more, and it is one slope (age).
MAX_NUMERIC_LEVELS = 5
# Text values of a numeric covariate listed with the number each was read as (all of
# CELLxGENE's human development stages fit).
READING_ROWS = 60

# The time unit of a numeric covariate's text (CELLxGENE development_stage: HsapDv, MmusDv).
# Before birth and after it are separate scales: "15th week post-fertilization stage" and
# "15-year-old stage" both hold 15. The first pattern that matches names a value's unit.
_UNITS: tuple[tuple[str, re.Pattern], ...] = (
    ("week post-fertilization", re.compile(
        r"weeks?.{0,5}(post[- ]?(fertili[sz]ation|conception)|gestation)|gestational week|lmp week"
        r"|\b(gw|pcw|wpc)\s?\d|\d\s?(gw|pcw|wpc)\b", re.I)),
    ("day post-fertilization", re.compile(
        r"embryonic day|days?.{0,5}post[- ]?(fertili[sz]ation|conception|coitum)|\b(dpf|dpc)\b"
        r"|(?-i:\bE\d+(\.\d+)?\b)", re.I)),
    ("hour post-fertilization", re.compile(r"hours?.{0,5}post[- ]?fertili[sz]ation|\bhpf\b", re.I)),
    ("Carnegie stage", re.compile(r"carnegie", re.I)),
    ("Theiler stage", re.compile(r"theiler", re.I)),
    ("year", re.compile(r"year|\byrs?\b", re.I)),
    ("month", re.compile(r"month|\bmo\b", re.I)),
    ("week", re.compile(r"week|\bwks?\b", re.I)),
    ("day", re.compile(r"\bdays?\b|(?-i:\bP\d+\b)", re.I)),
    ("hour", re.compile(r"\bhours?\b|\bhrs?\b", re.I)),
)
NO_UNIT = "no unit"


class PseudobulkError(ValueError):
    """A request pseudobulk DE cannot serve (no counts, too few donors): a 400."""


@dataclass
class PseudobulkResult:
    genes: list[tuple[str, float, float, float]]  # (gene, log2FC, p, adjusted p)
    n_samples_a: int
    n_samples_b: int
    n_cells_a: int
    n_cells_b: int
    n_genes_tested: int
    design: str
    paired: bool
    counts_source: str
    dropped_samples: list[str] = field(default_factory=list)
    # gene -> Wald statistic (DESeq2), moderated t (voom) or signed sqrt(F) (edgeR QL)
    stats: dict[str, float] = field(default_factory=dict)
    method: str = "voom"
    ruv_k: int = 0
    heteroscedasticity: dict | None = None
    ruv: dict | None = None
    covariates: list[str] = field(default_factory=list)  # in the design, as asked
    covariate_notes: list[str] = field(default_factory=list)  # left out, and why
    # A numeric covariate read from text: its unit and each text value's number (numeric_reading).
    numeric_readings: dict[str, dict] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)  # design cautions (repeated donors)
    # Genes left out and by which filter (``gene_filter``), and each asked gene's fate.
    gene_filter: dict | None = None
    asked_genes: list[dict] = field(default_factory=list)


def _sample_values(values: pd.Series, codes: np.ndarray, n: int, name: str,
                   names: list[str]) -> np.ndarray:
    """One value per pseudobulk sample from the cells' values; refuses a column that is
    missing for some cells or varies within a sample."""
    v = values.to_numpy()
    missing = pd.isna(v)
    if missing.any():
        raise PseudobulkError(
            f"Covariate '{name}' is missing for {int(missing.sum()):,} of the compared cells: "
            "a covariate needs a value for every sample.")
    frame = pd.DataFrame({"s": codes, "v": v})
    k = frame.groupby("s")["v"].nunique()
    if (k > 1).any():
        bad = names[int(k.index[np.argmax(k.to_numpy() > 1)])]
        raise PseudobulkError(
            f"Covariate '{name}' varies within a sample ({bad} has {int(k.max())} values): a "
            "covariate must be one value per pseudobulk sample (sex, batch, age), not per cell.")
    first = frame.drop_duplicates("s").set_index("s")["v"]
    return first.reindex(range(n)).to_numpy()


def _rank(M: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(M)) if M.size else 0


def value_unit(text: str) -> str:
    """The time unit of a covariate's text value ("54-year-old stage" -> year), or NO_UNIT."""
    return next((unit for unit, pattern in _UNITS if pattern.search(text)), NO_UNIT)


def read_numbers(values: pd.Series, name: str) -> tuple[pd.Series, str | None]:
    """(a covariate column as numbers, the unit of its text): numbers as they are (unit None),
    text by its first number ("54-year-old stage" -> 54, CELLxGENE's development_stage).
    Refuses a value with no number, and text whose values carry more than one unit: its
    numbers are then not on one scale (weeks after fertilization next to years of age)."""
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return values.astype(np.float64), None
    text = values.astype(str).where(values.notna())
    got = text.str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    bad = text.notna() & got.isna()
    if bad.any():
        raise PseudobulkError(
            f"Covariate '{name}' value '{text[bad].iloc[0]}' holds no number: a numeric covariate "
            "needs one in every value.")
    units: dict[str, list[str]] = {}
    for value in text.dropna().value_counts().index:  # most cells first: common examples
        units.setdefault(value_unit(str(value)), []).append(str(value))
    if len(units) > 1:
        raise PseudobulkError(mixed_units_text(name, units))
    return got.astype(np.float64), next(iter(units), NO_UNIT)


def mixed_units_text(name: str, units: dict[str, list[str]]) -> str:
    """Why a numeric covariate whose values carry several units is refused, and what to do."""
    def first_number(v: str) -> str:
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        return m.group(0) if m else "?"

    order = sorted(units, key=lambda u: -len(units[u]))
    found = "; ".join(f"{u} ({len(units[u])} value{'s' if len(units[u]) != 1 else ''}, such as "
                      f"'{units[u][0]}')" for u in order)
    # Two values of different units read as one number, when there are (QA round 12: "15th week
    # post-fertilization" and "15-year-old" both 15); else the first value of the two commonest units.
    same = next(((a, b) for i, u in enumerate(order) for w in order[i + 1:] for a in units[u] for b in units[w]
                 if first_number(a) == first_number(b)), None)
    if same:
        read = f"Read as numbers, '{same[0]}' and '{same[1]}' are both {first_number(same[0])}. "
    else:
        a, b = units[order[0]][0], units[order[1]][0]
        read = f"Read as numbers, '{a}' is {first_number(a)} and '{b}' is {first_number(b)}. "
    return (f"Covariate '{name}' mixes units, so its numbers are not on one scale: {found}. " + read +
            "Use a column in one unit, or group the values into bins in a new column (set_labels or "
            "combine_columns) and pass that column in covariates, as a category.")


def numeric_values(values: pd.Series, name: str) -> pd.Series:
    """A covariate column as numbers (``read_numbers`` without the unit)."""
    return read_numbers(values, name)[0]


def numeric_reading(texts: np.ndarray, numbers: np.ndarray, unit: str | None) -> dict:
    """How a text covariate was read: each text value the samples hold, the number used and
    how many samples hold it, by number (the first ``READING_ROWS``), and the unit."""
    frame = pd.DataFrame({"value": pd.Series(texts).astype(str), "number": numbers})
    rows = (frame.groupby("value", sort=False)
            .agg(number=("number", "first"), n_samples=("number", "size"))
            .reset_index().sort_values(["number", "value"], kind="stable"))
    return {
        "unit": None if unit in (None, NO_UNIT) else unit,
        "n_values": len(rows),
        "rows": [{"value": str(v), "number": float(x), "n_samples": int(k)}
                 for v, x, k in rows.head(READING_ROWS).itertuples(index=False)],
    }


def _covariate_design(cov: dict[str, np.ndarray], nuisance: np.ndarray, is_a: np.ndarray,
                      sample_cond: np.ndarray, names: dict[str, str],
                      sample_names: list[str] | None = None, numeric_names: frozenset = frozenset(),
                      ) -> tuple[np.ndarray, dict[str, pd.Series], list[str], list[str]]:
    """(the covariates' design columns, each used covariate's per-sample values for
    DESeq2's formula, the covariates used, notes on those left out). Refuses one that
    is confounded with the condition or only partly separable from the rest."""
    cols: list[np.ndarray] = []
    meta: dict[str, pd.Series] = {}
    used: list[str] = []
    notes: list[str] = []
    base = nuisance
    for j, (name, raw) in enumerate(cov.items()):
        s = pd.Series(raw)
        numeric = (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                   and (s.nunique() > MAX_NUMERIC_LEVELS or name in numeric_names))
        if s.nunique() < 2:
            notes.append(f"'{name}' has one value in these samples: left out.")
            continue
        if numeric:
            x = s.to_numpy(dtype=np.float64)
            z = (x - x.mean()) / x.std()
            block = z[:, None]
            meta[f"c{j}"] = pd.Series(z)
        else:
            levels = sorted(s.astype(str).unique())
            codes = pd.Categorical(s.astype(str), categories=levels).codes
            block = (codes[:, None] == np.arange(1, len(levels))[None, :]).astype(np.float64)
            meta[f"c{j}"] = pd.Series([f"v{c}" for c in codes])
        hint = (f" '{name}' enters as {s.nunique()} levels: if it is a number (an age), pass it in "
                "numeric_covariates to fit one slope." if not numeric and s.nunique() > MAX_NUMERIC_LEVELS
                else "")
        r0 = _rank(base)
        gain = _rank(np.column_stack([base, block])) - r0
        if gain == 0:
            notes.append(f"'{name}' is constant within each donor, which the paired design already "
                         "holds: left out." if nuisance.shape[1] > 1 else
                         f"'{name}' adds nothing the design does not hold: left out.")
            meta.pop(f"c{j}")
            continue
        if gain < block.shape[1]:
            raise PseudobulkError(
                f"Covariate '{name}' is partly collinear with the donors or the other covariates "
                "(some of its values occur with one donor or one level only): leave it out or "
                "merge its rare values." + hint)
        cond = is_a.reshape(len(is_a), -1)  # one column (A vs B), or a trend's level columns
        with_cond = np.column_stack([base, block, cond])
        if _rank(with_cond) < _rank(np.column_stack([base, block])) + cond.shape[1]:
            side = {names[k]: sorted(set(s.astype(str)[sample_cond == k]))[:4] for k in names}
            shown = "; ".join(f"{k}: {', '.join(v)}" for k, v in side.items())
            raise PseudobulkError(
                f"Covariate '{name}' is confounded with the condition ({shown}): the two cannot "
                "be separated, so it cannot be in the design." + hint)
        base = np.column_stack([base, block])
        cols.append(block)
        used.append(name)
        if not numeric and sample_names is not None:
            for value, who in one_level_samples(s.astype(str), sample_names):
                notes.append(
                    f"'{name}' value '{value}' is held by one sample ({who}): as a covariate it fits "
                    "that sample exactly, so the condition is estimated as if that sample were "
                    "left out.")
    C = np.column_stack(cols) if cols else np.zeros((len(is_a), 0))
    return C, meta, used, notes


def _covariate_values(covariates: pd.DataFrame | None, rows: np.ndarray, codes: np.ndarray, n: int,
                      sample_names: list[str], numeric_covariates: list[str] | None
                      ) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, str | None]]]:
    """Each covariate's one value per pseudobulk sample (``_sample_values``), those in
    ``numeric_covariates`` read as numbers (``read_numbers``); and for those read from text,
    each sample's text and the unit (for ``numeric_reading``)."""
    cov_values: dict[str, np.ndarray] = {}
    cov_texts: dict[str, tuple[np.ndarray, str | None]] = {}
    for name in (covariates.columns if covariates is not None else []):
        col = covariates[name].iloc[rows].reset_index(drop=True)
        text, unit = None, None
        if numeric_covariates and name in numeric_covariates:
            text = col
            col, unit = read_numbers(text, str(name))
        cov_values[str(name)] = _sample_values(col, codes, n, str(name), sample_names)
        if text is not None and unit is not None:
            first = pd.DataFrame({"s": codes, "v": text.astype(str).to_numpy()}).drop_duplicates("s")
            cov_texts[str(name)] = (first.set_index("s")["v"].reindex(range(n)).to_numpy(), unit)
    return cov_values, cov_texts


def raw_counts(adata):
    """(matrix, gene names, where it came from) for the dataset's raw counts:
    ``layers['counts']``, else ``.raw``, else ``X``, whichever first holds counts."""
    from scview.core.large_mode import counts_of
    from scview.core.pipeline import looks_like_counts  # lazy: pipeline is heavy

    large = counts_of(adata)  # a large dataset's counts sidecar (row reads only)
    if large is not None:
        return large, adata.var_names, "the counts file"
    candidates = []
    if "counts" in adata.layers:
        candidates.append((adata.layers["counts"], adata.var_names, "layers['counts']"))
    if adata.raw is not None:
        candidates.append((adata.raw.X, adata.raw.var_names, ".raw"))
    candidates.append((adata.X, adata.var_names, "X"))
    for M, names, source in candidates:
        if looks_like_counts(M):
            return M, names, source
    raise PseudobulkError(
        "Pseudobulk DE sums raw counts, and this dataset has none (not in "
        "layers['counts'], .raw or X; X holds normalised values). Use the cell-level "
        "test, or re-load the dataset from a file that keeps its counts."
    )


def _sum_by_sample(M, codes: np.ndarray, n_samples: int) -> sp.csr_matrix:
    """Sum the rows of ``M`` (cells x genes) into ``n_samples`` rows by ``codes`` (float64;
    a float32 or integer M is never cast whole: ``sparse_sums.left_product``)."""
    from scview.core.sparse_sums import left_product

    S = sp.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(n_samples, len(codes))
    )
    return sp.csr_matrix(left_product(S, M if sp.issparse(M) else np.asarray(M)))


# Cells per read of a counts matrix on disk (a large dataset's counts file: at most
# large_mode.MAX_READ_BYTES per read; 5,000 cells of 4,500 genes each are 180 MB).
SUM_ROW_BLOCK = 5_000


def _in_memory(M) -> bool:
    return sp.issparse(M) or isinstance(M, np.ndarray)


def sum_rows(M, rows: np.ndarray, codes: np.ndarray, n_samples: int) -> sp.csr_matrix:
    """``_sum_by_sample(M[rows], codes, n_samples)``. On disk (a large dataset's counts
    file, a backed matrix) the cells are read in spans of ``SUM_ROW_BLOCK`` rows, as they
    are stored, so only one span and the sums are ever held; the sums are the same
    (float64, added span by span in row order). ``rows`` ascending."""
    rows = np.asarray(rows, dtype=np.int64)
    if _in_memory(M):
        return _sum_by_sample(M if rows.size == M.shape[0] else M[rows], codes, n_samples)
    from scview.core.large_mode import LargeDatasetError

    total = sp.csr_matrix((n_samples, M.shape[1]), dtype=np.float64)
    step = SUM_ROW_BLOCK
    i = 0
    while i < rows.size:
        lo = int(rows[i])
        hi = min(lo + step, M.shape[0])
        j = int(np.searchsorted(rows, hi))
        try:
            block = M[lo:hi]
        except LargeDatasetError:
            if step == 1:
                raise
            step = max(1, step // 2)  # very deep cells: smaller spans
            continue
        block = sp.csr_matrix(block) if sp.issparse(block) else np.asarray(block)
        part = block[rows[i:j] - lo]
        total = total + _sum_by_sample(part, codes[i:j], n_samples)
        i = j
    return sp.csr_matrix(total)


def min_sample_size(n_smaller: int) -> float:
    """edgeR filterByExpr's MinSampleSize for two groups: the smaller side's samples
    (``n_smaller``), and above ``FILTER_LARGE_N`` of them ``FILTER_LARGE_N`` plus
    ``FILTER_MIN_PROP`` of the rest: 22 samples -> 10 + 0.7 x 12 = 18.4. Without it a gene
    off in one side of a large cohort (IFI27, absent from 17 of 23 healthy donors in QA
    round 13) had to pass in nearly every sample of the other side."""
    n = float(n_smaller)
    return n if n <= FILTER_LARGE_N else FILTER_LARGE_N + (n - FILTER_LARGE_N) * FILTER_MIN_PROP


def samples_needed(n_smaller: int) -> int:
    """The samples with ``MIN_GENE_COUNT``+ counts a gene needs: the whole number edgeR's
    ``rowSums(...) >= MinSampleSize - tol`` asks for (18.4 -> 19; tol as edgeR's, 1e-14)."""
    return int(np.ceil(min_sample_size(n_smaller) - 1e-14))


def _filter_genes(P: sp.csr_matrix, n_smaller: int) -> np.ndarray:
    """Column indices of the genes worth testing (``samples_needed`` of the smaller side's
    ``n_smaller`` samples), capped at ``MAX_GENES`` by total count."""
    expressed = _samples_with_counts(P) >= samples_needed(n_smaller)
    idx = np.flatnonzero(expressed)
    if len(idx) > MAX_GENES:
        totals = np.asarray(P[:, idx].sum(axis=0)).ravel()
        idx = np.sort(idx[np.argsort(-totals, kind="stable")[:MAX_GENES]])
    return idx


def _samples_with_counts(P: sp.csr_matrix) -> np.ndarray:
    """Per gene, the pseudobulk samples with at least ``MIN_GENE_COUNT`` counts."""
    return np.asarray((P >= MIN_GENE_COUNT).sum(axis=0)).ravel()


MAX_ASKED_GENES = 50


def filter_rule(n_smaller: int, n_samples: int, n_sides: int = 2) -> str:
    """The gene filter in words, for ``gene_filter["rule"]``. With more than two sides (a
    trend's levels) the smallest level's samples count, as filterByExpr's group rule."""
    need = samples_needed(n_smaller)
    side = "the smaller side" if n_sides == 2 else "the smallest level"
    if n_smaller <= FILTER_LARGE_N:
        why = f"{side}'s number"
    else:
        why = (f"{side} has {n_smaller}; above {FILTER_LARGE_N} the rule is {FILTER_LARGE_N} + "
               f"{FILTER_MIN_PROP:g} x the rest = {min_sample_size(n_smaller):g}, as edgeR's filterByExpr")
    return (f"tested when it has at least {MIN_GENE_COUNT} counts in at least {need} of the "
            f"{n_samples} donor samples ({why})")


def _low_counts_reason(n_with: int, per_side: dict[str, tuple[int, int]], need: int) -> str:
    per = ", ".join(f"{name} {k} of {n}" for name, (k, n) in per_side.items())
    return (f"{MIN_GENE_COUNT}+ counts in {n_with} donor sample{'' if n_with == 1 else 's'} ({per}); the "
            f"filter needs {need}: too few counts to test at donor level")


def _notable_dropped(P: sp.csr_matrix, names_arr: np.ndarray, expressed: np.ndarray, side: dict[str, np.ndarray],
                     names: dict[str, str], need: int) -> tuple[list[dict], int]:
    """The genes the count filter left out although their detection differs between the
    sides by ``NOTABLE_GAP`` or more (10+ counts in 15 of 22 samples of one side and 0 of
    23 of the other): each with its reason, the largest difference first, at most
    ``MAX_NOTABLE``; and how many there are in all."""
    keys = list(side)
    n_side = {k: int(side[k].sum()) for k in keys}
    if min(n_side.values()) == 0:
        return [], 0
    with_counts = {k: _samples_with_counts(P[np.flatnonzero(side[k])]) for k in keys}
    share = {k: with_counts[k] / n_side[k] for k in keys}
    shares = np.vstack([share[k] for k in keys])
    gap = shares.max(axis=0) - shares.min(axis=0)
    top = np.vstack([with_counts[k] for k in keys]).max(axis=0)
    idx = np.flatnonzero(~expressed & (gap >= NOTABLE_GAP - 1e-12) & (top >= NOTABLE_MIN_SAMPLES))
    if idx.size == 0:
        return [], 0
    totals = np.asarray(P[:, idx].sum(axis=0)).ravel()
    order = np.lexsort((idx, -totals, -np.round(gap[idx], 6)))
    out = []
    for i in idx[order][:MAX_NOTABLE]:
        per_side = {names[k]: (int(with_counts[k][i]), n_side[k]) for k in keys}
        higher = keys[int(np.argmax(shares[:, i]))]
        out.append({"gene": str(names_arr[i]), "higher_in": names[higher],
                    "samples_with_counts": {n: list(v) for n, v in per_side.items()},
                    "reason": _low_counts_reason(int(sum(with_counts[k][i] for k in keys)), per_side, need)})
    return out, int(idx.size)


def gene_fates(P: sp.csr_matrix, gene_names, genes_idx: np.ndarray, fitted: dict[str, tuple], n_smaller: int,
               sample_cond: np.ndarray, sample_donor: np.ndarray, names: dict[str, str], asked: list[str] | None
               ) -> tuple[dict, list[dict]]:
    """How many genes each filter left out (``gene_filter``), and for each asked gene
    whether it was tested and, if not, why: NRG1 untestable IDA vs M2 in QA round 7
    (its M2 donor sums near 0) was only visible as a missing row. ``n_smaller``: the
    smaller side's samples (``samples_needed`` of them are needed). ``gene_filter["notable"]``
    names the left-out genes that are on in one side and off in the other
    (``_notable_dropped``), asked about or not."""
    names_arr = np.asarray(gene_names).astype(str)
    need = samples_needed(n_smaller)
    n_with = _samples_with_counts(P)
    expressed = n_with >= need
    n_expr = int(expressed.sum())
    n_fit = len(fitted)
    side = {k: sample_cond == k for k in names}
    notable, n_notable = _notable_dropped(P, names_arr, expressed, side, names, need)
    summary = {"n_genes": int(P.shape[1]), "n_tested": n_fit,
               "rule": filter_rule(n_smaller, int(P.shape[0]), len(names)),
               "dropped": {"low_counts": int(P.shape[1] - n_expr), "gene_cap": int(n_expr - len(genes_idx)),
                           "not_fit": int(len(genes_idx) - n_fit)},
               "n_notable": n_notable, "notable": notable}
    if n_notable:
        summary["notable_note"] = (
            f"{n_notable} gene{'s' if n_notable != 1 else ''} left out for too few counts "
            f"{'are' if n_notable != 1 else 'is'} detected in one side far more than the other (a difference "
            f"of {NOTABLE_GAP:.0%} of the samples or more): not tested is not the same as unchanged"
            + (f"; the {MAX_NOTABLE} with the largest difference are listed" if n_notable > MAX_NOTABLE else "")
            + ".")
    out: list[dict] = []
    if not asked:
        return summary, out
    where = {g: i for i, g in enumerate(names_arr)}
    lower: dict[str, int] = {}
    for i, g in enumerate(names_arr):
        lower.setdefault(g.lower(), i)
    in_idx = set(int(i) for i in genes_idx)
    seen: set[str] = set()
    for gene in list(dict.fromkeys(str(g).strip() for g in asked if str(g).strip()))[:MAX_ASKED_GENES]:
        i = where.get(gene, lower.get(gene.lower()))
        if i is None:
            out.append({"gene": gene, "status": "not_found", "reason": "not a gene of this dataset"})
            continue
        name = str(names_arr[i])
        if name in seen:  # "Isg15" after "ISG15"
            continue
        seen.add(name)
        col = np.asarray(P[:, i].toarray()).ravel()
        rec: dict[str, Any] = {"gene": name, "n_samples_with_counts": int(n_with[i]), "needs": need,
                               "counts": {names[k]: {str(d): int(round(v)) for d, v in zip(sample_donor[side[k]],
                                                                                            col[side[k]])}
                                          for k in names}}
        if name in fitted:
            lfc, p, padj = fitted[name][:3]
            rec.update(status="tested", log2fc=lfc, pval=p, pval_adj=padj)
        elif not expressed[i]:
            per_side = {names[k]: (int((col[side[k]] >= MIN_GENE_COUNT).sum()), int(side[k].sum()))
                        for k in names}
            rec.update(status="low_counts", reason=_low_counts_reason(int(n_with[i]), per_side, need))
        elif i not in in_idx:
            rec.update(status="gene_cap", reason=(
                f"expressed, but outside the {MAX_GENES:,} genes with the most counts that are tested"))
        else:
            rec.update(status="not_fit", reason="the model gave no estimate (an outlier sample or no variance)")
        out.append(rec)
    return summary, out


def pseudobulk_de(
    adata,
    in_a: np.ndarray,
    donors: pd.Series,
    *,
    label_a: str = "A",
    label_b: str = "B",
    donor_key: str = "donor",
    method: str = "voom",
    ruv_k: int = 0,
    covariates: pd.DataFrame | None = None,
    numeric_covariates: list[str] | None = None,
    genes: list[str] | None = None,
) -> PseudobulkResult:
    """Condition A vs B on per-donor pseudobulk sums: limma-voom / voomByGroup's
    moderated t, edgeR QL's F-test, or DESeq2's Wald test (``method``), with ``ruv_k`` RUVg
    factors in the design.

    ``adata`` holds only the compared cells; ``in_a`` marks the A cells (the
    rest are B) and ``donors`` gives each cell's donor (missing = left out: a large
    dataset is passed whole, its other cells without a donor, and its counts file is
    read in blocks of cells).
    ``covariates``: per-sample obs columns of those cells (one column each) to
    put in the design before the condition; those in ``numeric_covariates`` are read as
    numbers (``numeric_values``) and enter as one slope.
    ``genes``: genes the caller asked about; ``asked_genes`` says of each whether it was
    tested and, if not, which filter left it out.
    """
    if method not in METHODS:
        raise PseudobulkError(f"Unknown pseudobulk method '{method}' ({', '.join(METHODS)}).")
    if not 0 <= ruv_k <= MAX_RUV_K:
        raise PseudobulkError(f"RUV k must be 0 to {MAX_RUV_K}.")
    if covariates is not None and covariates.shape[1] > MAX_COVARIATES:
        raise PseudobulkError(f"At most {MAX_COVARIATES} covariates.")
    M, gene_names, source = raw_counts(adata)
    donor = donors.astype(str).where(donors.notna()).to_numpy()
    has_donor = pd.notna(donor)
    cond = np.where(in_a, "a", "b")

    # One sample per (donor, condition) present in the data.
    key = pd.Series(cond[has_donor]) + "\x1f" + pd.Series(donor[has_donor].astype(str))
    codes, samples = pd.factorize(key, sort=True)
    n_cells = np.bincount(codes, minlength=len(samples))
    sample_cond = np.array([s.split("\x1f", 1)[0] for s in samples])
    sample_donor = np.array([s.split("\x1f", 1)[1] for s in samples])

    rows = np.flatnonzero(has_donor)
    P = sum_rows(M, rows, codes, len(samples))

    ok = n_cells >= MIN_CELLS_PER_SAMPLE
    names = {"a": label_a, "b": label_b}
    sample_names = [f"{sample_donor[i]} ({names[sample_cond[i]]})" for i in range(len(samples))]
    cov_values, cov_texts = _covariate_values(covariates, rows, codes, len(samples), sample_names,
                                              numeric_covariates)
    dropped = [f"{sample_donor[i]} ({names[sample_cond[i]]}, {n_cells[i]} cells)"
               for i in np.flatnonzero(~ok)]
    n_a = int((ok & (sample_cond == "a")).sum())
    n_b = int((ok & (sample_cond == "b")).sum())
    if min(n_a, n_b) < MIN_REPLICATES:
        raise PseudobulkError(
            f"Pseudobulk DE needs at least {MIN_REPLICATES} donors in each group, each with "
            f"at least {MIN_CELLS_PER_SAMPLE} cells, in '{donor_key}' ({label_a}: {n_a}, "
            f"{label_b}: {n_b}). Pick another donor column, widen the cell scope, or use "
            "the cell-level test."
        )
    if n_a + n_b > MAX_SAMPLES:
        raise PseudobulkError(
            f"Too many pseudobulk samples ({n_a + n_b}; the limit is {MAX_SAMPLES}). "
            f"'{donor_key}' may be a per-cell column rather than a donor or sample."
        )

    P, sample_cond, sample_donor = P[ok], sample_cond[ok], sample_donor[ok]
    n_cells_kept = n_cells[ok]
    cov_values = {k: v[ok] for k, v in cov_values.items()}
    cov_texts = {k: (t[ok], u) for k, (t, u) in cov_texts.items()}
    genes_idx = _filter_genes(P, min(n_a, n_b))
    if len(genes_idx) == 0:
        raise PseudobulkError(
            f"No gene has at least {MIN_GENE_COUNT} counts in {samples_needed(min(n_a, n_b))} or more "
            "pseudobulk samples; there is too little signal to test."
        )

    # Neutral labels: the model never sees the user's group or donor names.
    donor_codes = pd.factorize(sample_donor, sort=True)[0]
    index = [f"s{i}" for i in range(len(sample_cond))]
    counts_df = pd.DataFrame(
        P[:, genes_idx].toarray().round().astype(np.int64),
        index=index,
        columns=[str(g) for g in np.asarray(gene_names)[genes_idx]],
    )
    meta = pd.DataFrame(
        {"condition": sample_cond, "donor": [f"d{c}" for c in donor_codes]}, index=index
    )
    by_donor = meta.groupby("donor")["condition"].nunique()
    paired = bool((by_donor == 2).all())

    from scview.core import voom as vm

    # The design as a matrix (for voom and RUV): intercept, donors when paired,
    # RUV factors, then A (=1) vs B, whose coefficient is the log2 fold change.
    C = counts_df.to_numpy(dtype=np.float64)
    is_a = (sample_cond == "a").astype(np.float64)
    nuisance = np.ones((len(C), 1))
    if paired:
        dummies = donor_codes[:, None] == np.arange(1, donor_codes.max() + 1)[None, :]
        nuisance = np.column_stack([nuisance, dummies.astype(np.float64)])
    cov_cols, cov_meta, cov_used, cov_notes = _covariate_design(
        cov_values, nuisance, is_a, sample_cond, names,
        [f"{d} ({names[c]})" for d, c in zip(sample_donor, sample_cond)],
        frozenset(map(str, numeric_covariates or ())))
    nuisance = np.column_stack([nuisance, cov_cols])
    lib = C.sum(axis=1)
    try:
        eff_lib = lib * vm.norm_factors(C, "TMM", lib)
    except vm.VoomError as exc:
        if method != "deseq2" or ruv_k:
            raise PseudobulkError(str(exc)) from exc
        eff_lib = lib
    try:  # a side check: never the reason a DESeq2 run fails
        hetero = _heteroscedasticity(C, np.column_stack([nuisance, is_a]), sample_cond, eff_lib,
                                     names, method)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("pseudobulk: variance check failed: %s", exc)
        hetero = None

    W = np.zeros((len(C), 0))
    ruv = None
    if ruv_k:
        W, ruv = _ruv(C, nuisance, is_a, eff_lib, sample_cond, sample_donor, n_cells_kept,
                      ruv_k, method, names, paired)
    X = np.column_stack([nuisance, W, is_a])
    if len(vm.full_rank_columns(X)) < X.shape[1] or X.shape[0] - X.shape[1] < 1:
        n_w = W.shape[1]
        many = [n for n, v in cov_values.items() if n in cov_used and n not in (numeric_covariates or ())
                and pd.Series(v).nunique() > MAX_NUMERIC_LEVELS]
        hint = (f" '{many[0]}' enters as {pd.Series(cov_values[many[0]]).nunique()} levels: if it is a "
                "number (an age), pass it in numeric_covariates to fit one slope." if many else "")
        raise PseudobulkError(
            f"{len(C)} pseudobulk samples leave no residual degrees of freedom for this design"
            + (f" with {n_w} RUV factor{'s' if n_w != 1 else ''}; use a smaller k." if n_w else ".")
            + hint
        )
    w_names = [f"W{j + 1}" for j in range(W.shape[1])]
    # Neutral names in the formula (c0, c1 ...); the reported design uses the columns'.
    terms = w_names + (["donor"] if paired else []) + list(cov_meta) + ["condition"]
    shown = dict(zip(cov_meta, cov_used))

    asked = genes
    if method == "deseq2":
        genes, stat = _run_deseq2(C, X, list(counts_df.columns))
    elif method == "edger_ql":
        genes, stat = _run_edger_ql(C, X, list(counts_df.columns))
    else:
        genes, stat = _run_voom(C, X, sample_cond if method == "voombygroup" else None,
                                eff_lib, list(counts_df.columns))
    gene_filter, asked_genes = gene_fates(P, gene_names, genes_idx, {g[0]: g[1:] for g in genes}, min(n_a, n_b),
                                          sample_cond, sample_donor, names, asked)
    return PseudobulkResult(
        genes=genes,
        gene_filter=gene_filter,
        asked_genes=asked_genes,
        n_samples_a=n_a,
        n_samples_b=n_b,
        n_cells_a=int(n_cells_kept[sample_cond == "a"].sum()),
        n_cells_b=int(n_cells_kept[sample_cond == "b"].sum()),
        n_genes_tested=len(genes_idx),
        design="~" + " + ".join(donor_key if t == "donor" else shown.get(t, t) for t in terms),
        paired=paired,
        counts_source=source,
        dropped_samples=dropped,
        stats=stat,
        method=method,
        ruv_k=int(W.shape[1]),
        heteroscedasticity=hetero,
        ruv=ruv,
        covariates=cov_used,
        covariate_notes=cov_notes,
        numeric_readings={n: numeric_reading(t, cov_values[n], u)
                          for n, (t, u) in cov_texts.items() if n in cov_used},
    )


TREND_METHODS = ("voom", "edger_ql")


@dataclass
class TrendDEResult:
    """A pseudobulk trend over ordered levels (``pseudobulk_trend``). ``genes`` rows are
    (gene, log2 change per level step, p, adjusted p) of the linear term. ``bend`` (when the
    quadratic term was tested) maps a gene to (bend in log2, statistic, p, adjusted p): the
    bend is how far the quadratic part puts the middle of the range above the line joining
    the end levels (``trend.bend_unit``; positive = a peak or a rise that levels off, negative =
    a dip), the statistic
    has its sign (R's .Q t, or signed sqrt F, times -1) and the FDR is over the bend tests
    alone."""

    genes: list[tuple[str, float, float, float]]
    levels: list[str]
    scores: list[float] | None  # as given (None: 1..k, equal steps)
    n_samples: dict[str, int]  # per level, in order
    n_cells: dict[str, int]
    n_genes_tested: int
    design: str
    paired: bool
    counts_source: str
    method: str
    dropped_samples: list[str] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)  # moderated t (voom) / signed sqrt(F) (edgeR QL)
    covariates: list[str] = field(default_factory=list)
    covariate_notes: list[str] = field(default_factory=list)
    numeric_readings: dict[str, dict] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    gene_filter: dict | None = None
    asked_genes: list[dict] = field(default_factory=list)
    bend: dict[str, tuple[float, float, float, float]] | None = None


def check_trend_method(method: str) -> None:
    """PseudobulkError for a model the trend does not take (before any read)."""
    if method not in TREND_METHODS:
        named = METHOD_NAMES.get(method, method)
        raise PseudobulkError(
            f"A trend is tested with limma-voom or edgeR QL; {named} does not take it in this version "
            "(pick voom or edger_ql).")


def pseudobulk_trend(
    adata,
    level_of_cell: np.ndarray,
    levels: list[str],
    donors: pd.Series,
    *,
    scores: list[float] | None = None,
    donor_key: str = "donor",
    method: str = "voom",
    covariates: pd.DataFrame | None = None,
    numeric_covariates: list[str] | None = None,
    genes: list[str] | None = None,
    bend: bool = False,
) -> TrendDEResult:
    """A linear trend over ordered ``levels`` on per-donor pseudobulk sums: one sample per
    (donor, level), the levels coded as R's ``contr.poly`` of their ``scores`` (core/trend.py:
    every level keeps its mean, the linear column is tested), covariates before them as
    pseudobulk_de takes them. ``method`` voom (moderated t of the linear term) or edger_ql
    (QL F-test of it). ``level_of_cell``: each cell's level index (-1: not compared);
    ``donors`` each cell's donor (missing = left out). The log2 change is per level step
    (per unit of score). The gene filter takes the smallest level's samples, as edgeR's
    filterByExpr does with a group. ``bend``: test the quadratic term too, on the same fit
    (the linear results do not change)."""
    from scview.core import trend as tr
    from scview.core import voom as vm

    check_trend_method(method)
    if covariates is not None and covariates.shape[1] > MAX_COVARIATES:
        raise PseudobulkError(f"At most {MAX_COVARIATES} covariates.")
    try:
        x = tr.level_scores(len(levels), scores)
    except tr.TrendError as exc:
        raise PseudobulkError(str(exc)) from exc
    k = len(levels)
    M, gene_names, source = raw_counts(adata)
    lvl = np.asarray(level_of_cell, dtype=np.int64)
    donor = donors.astype(str).where(donors.notna()).to_numpy()
    has = pd.notna(donor) & (lvl >= 0)
    key = pd.Series(lvl[has].astype(str)) + "\x1f" + pd.Series(donor[has].astype(str))
    codes, samples = pd.factorize(key, sort=True)
    n_cells = np.bincount(codes, minlength=len(samples))
    sample_lvl = np.array([int(s.split("\x1f", 1)[0]) for s in samples], dtype=np.int64)
    sample_donor = np.array([s.split("\x1f", 1)[1] for s in samples])
    rows = np.flatnonzero(has)
    P = sum_rows(M, rows, codes, len(samples))

    ok = n_cells >= MIN_CELLS_PER_SAMPLE
    sample_names = [f"{sample_donor[i]} ({levels[sample_lvl[i]]})" for i in range(len(samples))]
    cov_values, cov_texts = _covariate_values(covariates, rows, codes, len(samples), sample_names,
                                              numeric_covariates)
    dropped = [f"{sample_names[i][:-1]}, {n_cells[i]} cells)" for i in np.flatnonzero(~ok)]
    per_level = {lv: int((ok & (sample_lvl == i)).sum()) for i, lv in enumerate(levels)}
    if min(per_level.values()) < MIN_REPLICATES:
        shown = ", ".join(f"{lv}: {n}" for lv, n in per_level.items())
        raise PseudobulkError(
            f"A trend needs at least {MIN_REPLICATES} donors on every level, each with at least "
            f"{MIN_CELLS_PER_SAMPLE} cells, in '{donor_key}' ({shown}). Leave the short level out of the "
            "order, widen the cell scope, or pick another donor column.")
    if int(ok.sum()) > MAX_SAMPLES:
        raise PseudobulkError(
            f"Too many pseudobulk samples ({int(ok.sum())}; the limit is {MAX_SAMPLES}). "
            f"'{donor_key}' may be a per-cell column rather than a donor or sample.")
    P, sample_lvl, sample_donor = P[ok], sample_lvl[ok], sample_donor[ok]
    n_kept = n_cells[ok]
    cov_values = {c: v[ok] for c, v in cov_values.items()}
    cov_texts = {c: (t[ok], u) for c, (t, u) in cov_texts.items()}
    n_smallest = min(per_level.values())
    genes_idx = _filter_genes(P, n_smallest)
    if len(genes_idx) == 0:
        raise PseudobulkError(
            f"No gene has at least {MIN_GENE_COUNT} counts in {samples_needed(n_smallest)} or more "
            "pseudobulk samples; there is too little signal to test.")

    C = P[:, genes_idx].toarray().round()
    gene_list = [str(g) for g in np.asarray(gene_names)[genes_idx]]
    donor_codes = pd.factorize(sample_donor, sort=True)[0]
    paired = all(len(set(sample_lvl[donor_codes == d])) == k for d in range(donor_codes.max() + 1))
    nuisance = np.ones((len(C), 1))
    if paired:
        dummies = donor_codes[:, None] == np.arange(1, donor_codes.max() + 1)[None, :]
        nuisance = np.column_stack([nuisance, dummies.astype(np.float64)])
    poly = tr.contr_poly(x)[sample_lvl]  # linear column first
    keys = [str(i) for i in range(k)]
    names = dict(zip(keys, levels))
    s_key = sample_lvl.astype(str)
    cov_cols, _meta, cov_used, cov_notes = _covariate_design(
        cov_values, nuisance, poly, s_key, names,
        [f"{d} ({levels[v]})" for d, v in zip(sample_donor, sample_lvl)],
        frozenset(map(str, numeric_covariates or ())))
    # The linear column last: every engine tests the design's last column.
    X = np.column_stack([nuisance, cov_cols, poly[:, 1:], poly[:, :1]])
    if len(vm.full_rank_columns(X)) < X.shape[1] or X.shape[0] - X.shape[1] < 1:
        raise PseudobulkError(
            f"{len(C)} pseudobulk samples leave no residual degrees of freedom for {k} levels"
            + (" and these covariates." if cov_used else "."))
    lib = C.sum(axis=1)
    # the quadratic column: first of poly[:, 1:], just before the linear one
    quad = X.shape[1] - (k - 1) if bend else None
    if method == "edger_ql":
        rows_out, stat, quad_rows = _edger_ql_tests(C, X, gene_list, quad)
    else:
        try:
            eff_lib = lib * vm.norm_factors(C, "TMM", lib)
        except vm.VoomError as exc:
            raise PseudobulkError(str(exc)) from exc
        rows_out, stat, quad_rows = _voom_rows(C, X, None, eff_lib, gene_list, quad)
    rows_out = _ranked(rows_out, stat)
    unit = float(tr.per_step(1.0, x))  # the linear column's coefficient -> change per step
    rows_out = [(g, lfc * unit, p, q) for g, lfc, p, q in rows_out]
    gene_filter, asked_genes = gene_fates(P, gene_names, genes_idx, {g[0]: g[1:] for g in rows_out}, n_smallest,
                                          s_key, sample_donor, names, genes)
    bends = None
    if quad_rows is not None:
        b_unit = tr.bend_unit(x)
        # sign: + = a peak, for the bend and its statistic alike (R's .Q coefficient is
        # negative for a peak, as b_unit is)
        b_sign = float(np.sign(b_unit))
        q_rows, q_stat = quad_rows
        bends = {g: (c * b_unit, b_sign * q_stat[g] if g in q_stat else float("nan"), p, q)
                 for g, c, p, q in q_rows}
        for rec in asked_genes:
            if rec.get("status") == "tested" and rec["gene"] in bends:
                eff, _st, bp, bq = bends[rec["gene"]]
                rec.update(bend=eff, bend_pval=bp, bend_pval_adj=bq)
    terms = (["donor"] if paired else []) + cov_used + [f"{tr.order_text(levels)} (ordered)"]
    return TrendDEResult(
        genes=rows_out, levels=list(levels), scores=[float(v) for v in x] if scores is not None else None,
        n_samples=per_level,
        n_cells={lv: int(n_kept[sample_lvl == i].sum()) for i, lv in enumerate(levels)},
        n_genes_tested=len(genes_idx),
        design="~" + " + ".join(donor_key if t == "donor" else t for t in terms),
        paired=paired, counts_source=source, method=method, dropped_samples=dropped, stats=stat,
        covariates=cov_used, covariate_notes=cov_notes,
        numeric_readings={n: numeric_reading(t, cov_values[n], u) for n, (t, u) in cov_texts.items()
                          if n in cov_used},
        gene_filter=gene_filter, asked_genes=asked_genes, bend=bends,
    )


def _ranked(rows: list[tuple[str, float, float, float]], stat: dict
            ) -> list[tuple[str, float, float, float]]:
    """Rank like the Wilcoxon results (scanpy's score order): strongest up first,
    strongest down last, by the statistic, else by signed -log10 p. Callers take
    "the top genes" from the front of each side."""
    def _rank(row: tuple[str, float, float, float]) -> float:
        s = stat.get(row[0])
        if s is not None and np.isfinite(s):
            return float(s)
        return float(np.sign(row[1]) * -np.log10(max(row[2], 1e-300)))

    return sorted(rows, key=_rank, reverse=True)


def _run_deseq2(C: np.ndarray, X: np.ndarray, gene_names: list[str]
                ) -> tuple[list[tuple[str, float, float, float]], dict[str, float]]:
    """(gene, log2FC, p, adjusted p) per tested gene, strongest up first, and each
    gene's Wald statistic: DESeq2's Wald test of the design's last column
    (core/deseq2_vec.py, pydeseq2's steps vectorised over genes)."""
    from scview.core import deseq2_vec

    try:
        res = deseq2_vec.deseq2_wald(np.rint(C).astype(np.int64), X, coef=-1)
    except ValueError as exc:
        raise PseudobulkError(str(exc)) from exc
    out: list[tuple[str, float, float, float]] = []
    wald: dict[str, float] = {}
    for i, gene in enumerate(gene_names):
        lfc, p, padj, st = res.log2fc[i], res.pvalue[i], res.padj[i], res.stat[i]
        # NaN LFC/p: an all-zero or Cook's-outlier gene, not tested. NaN padj
        # alone: DESeq2's independent filtering left a low-mean gene out of the
        # FDR correction, which reads as "not significant".
        if not (np.isfinite(lfc) and np.isfinite(p)):
            continue
        out.append((gene, float(lfc), float(p), float(padj) if np.isfinite(padj) else 1.0))
        if np.isfinite(st):
            wald[gene] = float(st)
    return _ranked(out, wald), wald


def _run_edger_ql(C: np.ndarray, X: np.ndarray, gene_names: list[str]
                  ) -> tuple[list[tuple[str, float, float, float]], dict[str, float]]:
    """(gene, log2FC, p, adjusted p) per gene, strongest up first, and each gene's
    statistic as sign(log2FC) * sqrt(F) (F has one numerator df, so this is the
    t-like signed form the tables and GSEA rank by): edgeR v4's QL F-test of the
    design's last column (core/edger_ql.py)."""
    rows, stat, _bend = _edger_ql_tests(C, X, gene_names, None)
    return _ranked(rows, stat), stat


Rows = list[tuple[str, float, float, float]]


def _edger_ql_tests(C: np.ndarray, X: np.ndarray, gene_names: list[str], bend: int | None
                    ) -> tuple[Rows, dict[str, float], tuple[Rows, dict[str, float]] | None]:
    """The QL F-test of the design's last column (rows, signed sqrt F), and with ``bend``
    (a column index) the same fit's test of that column too."""
    from scview.core import edger_ql

    try:
        res = edger_ql.glm_ql(C, X, coef=-1, also=() if bend is None else (bend,))
    except ValueError as exc:
        raise PseudobulkError(str(exc)) from exc
    rows, stat = _ql_rows(res.logFC, res.F, res.pvalue, res.padj, gene_names)
    if bend is None:
        return rows, stat, None
    q = res.also[bend % X.shape[1]]
    return rows, stat, _ql_rows(q.logFC, q.F, q.pvalue, q.padj, gene_names)


def _ql_rows(lfc: np.ndarray, F: np.ndarray, p: np.ndarray, padj: np.ndarray, gene_names: list[str]
             ) -> tuple[Rows, dict[str, float]]:
    ok = np.isfinite(lfc) & np.isfinite(p)
    padj = np.where(np.isfinite(padj), padj, 1.0)
    rows = [(gene_names[i], float(lfc[i]), float(p[i]), float(padj[i])) for i in np.flatnonzero(ok)]
    signed = np.sign(lfc) * np.sqrt(np.maximum(F, 0.0))
    stat = {gene_names[i]: float(signed[i]) for i in np.flatnonzero(ok & np.isfinite(signed))}
    return rows, stat


def _voom_test(C: np.ndarray, X: np.ndarray, group: np.ndarray | None, lib: np.ndarray):
    """The moderated t-test of the design's last column under voom (``group``
    None) or voomByGroup (a trend per value of ``group``)."""
    return _voom_tests(C, X, group, lib, None)[0]


def _voom_tests(C: np.ndarray, X: np.ndarray, group: np.ndarray | None, lib: np.ndarray,
                bend: int | None):
    """(the moderated t-test of the design's last column, the same fit's test of column
    ``bend`` or None): one voom and one weighted fit; eBayes's prior is the fit's, so it
    is the same for both."""
    from scview.core import voom as vm

    E, w = vm.voom(C, X, group=group, lib_size=lib)
    fit = vm.lm_fit_weighted(E, X, w)
    return vm.ebayes(fit, X.shape[1] - 1), None if bend is None else vm.ebayes(fit, bend % X.shape[1])


def _run_voom(C: np.ndarray, X: np.ndarray, group: np.ndarray | None, lib: np.ndarray,
              gene_names: list[str]) -> tuple[Rows, dict[str, float]]:
    """(gene, log2FC, p, adjusted p) per gene, strongest up first, and each gene's
    moderated t."""
    rows, stat, _bend = _voom_rows(C, X, group, lib, gene_names, None)
    return _ranked(rows, stat), stat


def _voom_rows(C: np.ndarray, X: np.ndarray, group: np.ndarray | None, lib: np.ndarray,
               gene_names: list[str], bend: int | None
               ) -> tuple[Rows, dict[str, float], tuple[Rows, dict[str, float]] | None]:
    """``_run_voom``'s rows and moderated t (unranked), and with ``bend`` (a column index)
    those of that column's test on the same fit."""
    from scview.core.voom import VoomError

    try:
        eb, eb_bend = _voom_tests(C, X, group, lib, bend)
    except VoomError as exc:
        raise PseudobulkError(str(exc)) from exc
    rows, stat = _t_rows(eb, gene_names)
    return rows, stat, None if eb_bend is None else _t_rows(eb_bend, gene_names)


def _t_rows(eb, gene_names: list[str]) -> tuple[Rows, dict[str, float]]:
    from scipy import stats

    ok = np.isfinite(eb.logfc) & np.isfinite(eb.p)
    padj = np.ones(len(eb.p))
    if ok.any():
        padj[ok] = stats.false_discovery_control(eb.p[ok], method="bh")
    rows = [(gene_names[i], float(eb.logfc[i]), float(eb.p[i]), float(padj[i]))
            for i in np.flatnonzero(ok)]
    stat = {gene_names[i]: float(eb.t[i]) for i in np.flatnonzero(ok & np.isfinite(eb.t))}
    return rows, stat


def _heteroscedasticity(C: np.ndarray, X: np.ndarray, cond: np.ndarray, lib: np.ndarray,
                        names: dict[str, str], method: str) -> dict | None:
    """Each condition's voom trend (sqrt SD against mean log2 count, fitted on its
    own samples as voomByGroup does) and median residual variance of log2 CPM over
    the better-expressed half of the genes, where donor variation rather than
    counting noise sets it; flagged when one is HETERO_RATIO-fold the other."""
    from scview.core import voom as vm

    try:
        fit = vm.voom_fit(C, X, group=cond, lib_size=lib)
    except vm.VoomError:
        return None
    mean_e = fit.E.mean(axis=0)
    upper = mean_e >= np.median(mean_e)
    groups = []
    for key in ("a", "b"):
        trend, s2 = fit.trends.get(key), fit.s2.get(key)
        if trend is None or s2 is None:
            return None
        groups.append({"group": names[key], "n_samples": int((cond == key).sum()),
                       "median_variance": float(np.nanmedian(s2[upper])),
                       "trend": trend.points(TREND_POINTS)})
    hi, lo = sorted(groups, key=lambda g: -g["median_variance"])
    ratio = hi["median_variance"] / lo["median_variance"] if lo["median_variance"] > 0 else None
    flag = ratio is not None and ratio >= HETERO_RATIO
    if flag:
        tail = ("voomByGroup (in use) fits each group its own trend." if method == "voombygroup"
                else "Try voomByGroup: it fits each group its own trend, so "
                f"{lo['group']} does not take on {hi['group']}'s variance.")
        message = (f"{hi['group']} samples vary {ratio:.1f}x as much as {lo['group']} samples "
                   f"(median residual variance of log-CPM). {tail}")
    else:
        shown = f"{ratio:.1f}x" if ratio is not None else "no estimate"
        message = f"The two groups vary about as much ({shown}); one trend (voom) fits both."
    return {"groups": groups, "ratio": ratio, "higher": hi["group"], "flag": flag,
            "threshold": HETERO_RATIO, "message": message}


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _ruv(C, nuisance, is_a, lib, cond, donor, n_cells, k, method, names, paired):
    """RUVg factors (samples x k) from the genes a first pass found least
    associated with the condition (voomByGroup's for that method, else voom's:
    DESeq2 takes voom's too, which is far quicker), and how the factors line up
    with the samples' condition, depth, cell count and donor."""
    from scview.core import ruv as ruvm
    from scview.core.voom import VoomError

    first = np.column_stack([nuisance, is_a])
    try:
        eb = _voom_test(C, first, cond if method == "voombygroup" else None, lib)
    except VoomError as exc:
        raise PseudobulkError(str(exc)) from exc
    controls = ruvm.empirical_controls(eb.p)
    if len(controls) < 2:
        raise PseudobulkError("Too few tested genes to pick RUV control genes from.")
    W = ruvm.ruvg_factors(ruvm.log_normalised(C, lib), controls, k,
                          nuisance=nuisance if paired else None)
    log_depth = np.log10(np.maximum(C.sum(axis=1), 1))
    factors = []
    for j in range(W.shape[1]):
        w = W[:, j]
        r2 = None
        if paired:  # the share of the factor's variance between donors
            means = pd.Series(w).groupby(np.asarray(donor)).transform("mean").to_numpy()
            tot = float(((w - w.mean()) ** 2).sum())
            r2 = float(((means - w.mean()) ** 2).sum() / tot) if tot > 0 else None
        factors.append({"name": f"W{j + 1}", "r_condition": _corr(w, is_a),
                        "r_log_depth": _corr(w, log_depth),
                        "r_n_cells": _corr(w, n_cells.astype(np.float64)), "r2_donor": r2})
    follows = [f for f in factors
               if f["r_condition"] is not None and abs(f["r_condition"]) >= RUV_CONDITION_R]
    warning = None
    if follows:
        f = follows[0]
        warning = (f"{f['name']} follows the condition (r = {f['r_condition']:.2f}): RUV may "
                   "remove real signal along with the unwanted variation.")
    samples = [{"donor": str(donor[i]), "group": names[cond[i]], "n_cells": int(n_cells[i]),
                "log10_depth": float(log_depth[i]), "W": [float(v) for v in W[i]]}
               for i in range(len(C))]
    summary = {"k": int(W.shape[1]), "n_controls": int(len(controls)),
               "control_source": (f"the {len(controls):,} genes least associated with the "
                                  "condition in a first limma-voom pass"),
               "factors": factors, "samples": samples, "warning": warning}
    return W, summary


# --- The co-pilot's fact: the last pseudobulk run on a dataset ---

_last: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_last_lock = threading.Lock()


def method_caution(method: str, n_a: int, n_b: int) -> str | None:
    """The DESeq2 FDR caution for a run with fewer than DESEQ2_FDR_DONORS donors on
    its smaller side (None for voom, or for enough donors)."""
    n = min(n_a, n_b)
    if method != "deseq2" or n >= DESEQ2_FDR_DONORS:
        return None
    return (f"DESeq2 with {n} donors on the smaller side: on real donor splits it called "
            "more false genes than its FDR says (about 1 in 3 at 2 donors per side, 1 in 6 at 4, "
            "for a nominal 1 in 20). limma-voom held its FDR much better; prefer it here, or "
            "read DESeq2's padj as optimistic.")


SIG_PADJ = 0.05


def significance(rows: list[tuple[str, float, float, float]]) -> dict:
    """How far a run got (``rows``: gene, log2FC, p, adjusted p): genes at adjusted p
    < 0.05, the smallest adjusted p and its gene, and genes at nominal p < 0.05 against
    the number chance alone gives. ``note`` (0 significant only) makes "0 genes" readable:
    nothing came close, or many nominal hits that do not survive the correction."""
    p = np.array([r[2] for r in rows], dtype=np.float64)
    q = np.array([r[3] for r in rows], dtype=np.float64)
    ok = np.isfinite(q)
    n = int(len(rows))
    out: dict = {"n_tested": n, "n_significant": int(np.sum(q[ok] < SIG_PADJ)),
                 "min_padj": None, "min_padj_gene": None,
                 "n_nominal": int(np.sum(p[np.isfinite(p)] < SIG_PADJ)),
                 "n_nominal_expected": round(SIG_PADJ * n, 1), "note": None}
    if ok.any():
        i = int(np.flatnonzero(ok)[np.argmin(q[ok])])
        out["min_padj"] = float(q[i])
        out["min_padj_gene"] = str(rows[i][0])
    if out["n_significant"] == 0 and n:
        nom, exp = out["n_nominal"], SIG_PADJ * n
        smallest = (f"the smallest adjusted p is {out['min_padj']:.2g} ({out['min_padj_gene']})"
                    if out["min_padj"] is not None else "no gene has an adjusted p")
        chance = ("about what chance alone gives" if nom <= 1.5 * exp else
                  f"more than the {exp:,.0f} chance alone gives, so there is signal the "
                  "correction over every gene does not let through at this number of samples")
        out["note"] = (f"No gene reaches adjusted p < {SIG_PADJ:g}: {smallest}. {nom:,} of "
                       f"{n:,} genes have p < {SIG_PADJ:g} before adjustment, {chance}.")
    return out


def summary_params(res: PseudobulkResult, label: str) -> dict:
    """What a run's DE store entry keeps beside its comparison (its params), and
    what the co-pilot's line reads."""
    h = res.heteroscedasticity or {}
    return {
        "pb_method": res.method, "ruv_k": res.ruv_k, "pb_label": label,
        "n_sig": int(sum(1 for g in res.genes if g[3] < 0.05)), "n_tested": res.n_genes_tested,
        "n_samples_a": res.n_samples_a, "n_samples_b": res.n_samples_b,
        "hetero_ratio": h.get("ratio"), "hetero_higher": h.get("higher"),
        "hetero_flag": bool(h.get("flag")),
        "ruv_warning": (res.ruv or {}).get("warning"),
        "covariates": list(getattr(res, "covariates", None) or []),
    }


def remember(adaptor, params: dict) -> None:
    try:
        with _last_lock:
            _last[adaptor] = params
    except TypeError:  # not weak-referenceable (a test double)
        pass


def _scope(p: dict) -> str:
    """Which cells a run used and its model, from its own fields (QA round 14: a
    fact without them let the model read a subset run as one on all cells)."""
    within = p.get("within_value")
    if isinstance(within, list):
        within = ", ".join(map(str, within))
    cells = (f"cells within {p['within_column']} = {within}" if p.get("within_column") and within is not None
             else "all cells")
    parts = [cells]
    if p.get("replicate_key"):
        parts.append(f"one sample per '{p['replicate_key']}' value")
    if p.get("design"):
        parts.append(f"model {p['design']}")
    return "; ".join(parts)


def _fact(p: dict) -> tuple[str, list[str]]:
    """One run's head line (the ChatSource detail) and its further lines."""
    name = METHOD_NAMES.get(p.get("pb_method") or "deseq2", "DESeq2")
    if p.get("mode") == "trend":  # api/v1/de.py /de/trend
        per = ", ".join(f"{k} {v}" for k, v in (p.get("n_samples") or {}).items())
        covs = "".join(f" + {c}" for c in p.get("covariates") or [])
        detail = (f"{p['pb_label']} ({name}{covs}; donor samples per level: {per}; {_scope(p)}): "
                  f"{p.get('n_sig')} of {p.get('n_tested')} genes with a linear trend at adj. p < 0.05 "
                  "(log2FC = change per level step)")
        if p.get("n_bend_peak") is not None:
            detail += (f"; bend tested: {p['n_bend_peak']} genes peak and {p.get('n_bend_dip')} dip along the "
                       "levels at bend FDR < 0.05")
        return detail, []
    ruv = f" + RUV k={p['ruv_k']}" if p.get("ruv_k") else ""
    ruv += "".join(f" + {c}" for c in p.get("covariates") or [])
    detail = (f"{p['pb_label']} ({name}{ruv}; {p.get('n_samples_a')} vs {p.get('n_samples_b')} "
              f"donor samples; {_scope(p)}): {p.get('n_sig')} of {p.get('n_tested')} genes at adj. p < 0.05")
    lines = []
    ratio = p.get("hetero_ratio")
    if ratio is not None:
        if p.get("hetero_flag"):
            used = "used" if p.get("pb_method") == "voombygroup" else "suggested"
            lines.append(f"- {p.get('hetero_higher')} samples vary {ratio:.1f}x as much as the other "
                         f"group (median residual variance); voomByGroup {used}.")
        else:
            lines.append(f"- The two groups vary about as much ({ratio:.1f}x); one voom trend fits.")
    if p.get("ruv_warning"):
        lines.append(f"- RUV caution: {p['ruv_warning']}")
    return detail, lines


def _terms(p: dict) -> tuple[str, ...]:
    within = p.get("within_value")
    within = within if isinstance(within, list) else [within]
    trend = p.get("mode") == "trend"
    return tuple(str(x) for x in (
        *(p.get("levels") or []), p.get("group_a"), p.get("group_b"), p.get("column"),
        p.get("within_column"), *within, *(p.get("covariates") or []),
        METHOD_NAMES.get(p.get("pb_method") or "deseq2"), trend and "trend",
        p.get("trend") == "linear+quadratic" and "bend") if x)


def copilot_facts(adaptor) -> list:
    """Every pseudobulk DE run on the dataset, newest first, as co-pilot facts
    (core/result_facts.py), each by its result id: the last run (in memory, its id kept
    with it by api/v1/de.py) first, then the stored ones; the stale ones last, without
    their numbers."""
    from scview.core.result_facts import Fact, read_entries, stale_fact, tag

    try:
        with _last_lock:
            mem = _last.get(adaptor)
    except TypeError:
        return []
    runs: list[tuple[dict, str | None, float | None]] = []
    old = []
    entries, offer = read_entries(adaptor, "de", (mem or {}).get("result_id"))
    if not offer:
        mem = None  # its result was deleted
    for e in entries:
        p = e.get("params") or {}
        if e.get("stale") and mem is not None and e["id"] == mem.get("result_id"):
            mem = None  # still in memory, but the data changed since
        if p.get("method") != "pseudobulk" or not p.get("pb_label") or e.get("status") == "superseded":
            continue
        if not e.get("stale"):
            runs.append((p, e["id"], e.get("created_at")))
        elif not e["rerun"]:
            old.append(stale_fact(TAG, {**e, "label": p["pb_label"]}))
    if mem is not None and mem.get("pb_label"):  # the last run, stored or still being written
        rid = mem.get("result_id")
        runs = [(mem, rid, next((w for _, i, w in runs if i == rid), None) if rid else None),
                *(r for r in runs if not rid or r[1] != rid)]
    out = []
    for p, rid, when in runs:
        ref = tag(TAG, rid)
        detail, lines = _fact(p)
        out.append(Fact(ref=ref, title=p["pb_label"], detail=detail, lines=lines, terms=_terms(p),
                        when=when, result_id=rid))
    return out + old


def grounding_lines(adaptor, query: str = "", view_context: dict | None = None,
                    ) -> tuple[list[str], list[tuple[str, str, str, bool]]]:
    """For the co-pilot: every pseudobulk DE run (core/result_facts.py: an index line
    each, the numbers of the newest and those the question names, stale ones listed
    only), with each run's cells, model, hits and the per-group variance check."""
    from scview.core.result_facts import block

    return block("Pseudobulk DE (donors as replicates)", copilot_facts(adaptor), query, view_context)
