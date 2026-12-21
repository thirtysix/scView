"""Batch x condition confounding: when a technical grouping and a biological one
coincide, their effects can't be told apart.

Two shapes matter (Hicks et al. 2018; Luecken & Theis 2019):

- **confounded**: each batch holds one condition and each condition one batch
  (1:1). A difference between the conditions is equally a difference between
  the batches, so DE between them measures both, and batch correction on that
  column removes the condition effect along with the batch effect.
- **nested**: each batch holds one condition, but a condition spans several
  batches. Batches can then serve as replicates (pseudobulk), but correcting
  for the batch still removes the condition difference from the embedding.

Used by DE between groups (api/v1/de.py), the joint-embedding plan
(core/integration.py) and the QC report's study design (core/qc_report.py).

A third shape is checked for cell-level DE and the composition test
(``one_sided_levels``): a technology or batch value present on one side only, holding
a fair share of that side's cells (Wilson 2022: the one 3' library is 37% of the
control nuclei, every DKD library 5'; half the cell-level DKD genes are also 5'-vs-3'
genes). Such a column is crossed with the condition, so ``check`` lets it pass.
A technology or protocol column whose values never meet across the sides (``aliased_columns``,
QA round 11's PSC liver: 5' v1 normal, 5' v2 PSC) cannot be separated by any design: one
warning, no covariate advice. ``technology_warnings`` is the one call for DE (cell-level and
pseudobulk), composition, Milo and per-donor values. It also checks region / tissue columns
(``region_warnings``, QA round 12: all ganglionic-eminence donors male, so female vs male
called the GE genes male genes) with the same aliased and one-sided rules.
Donor columns are not batches here: donors nested in conditions are the normal
design, handled by the replicate guard and pseudobulk.

``single_sample_clusters``: a cluster whose cells come almost all from one sample, in a
dataset of several samples (QA on the gastrulation erythroid atlas: a default run gave a
Leiden cluster that was one sample, with no word of it). Often a batch effect, sometimes
a population only that sample has: a note, never a flag that changes anything. It is in the
MCP run reply after a clustering, the cluster QC report (``single_sample_for``: a
dataset-level note, never a cluster flag, as flags feed ``pipeline.decide_clusters``) and so
the co-pilot's cluster QC facts.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scview.core.replicates import MAX_SAMPLE_VALUES
from scview.core.replicates import _words as name_words

logger = logging.getLogger(__name__)

CONDITION_RE = re.compile(
    r"condition|stim|treat|disease|status|genotype|timepoint|time_point|infect|perturb|group",
    re.I,
)
BATCH_RE = re.compile(r"batch|library|lane|plate|chip|^dataset$|^run$|seq_?run", re.I)
# Technology columns (CELLxGENE ``assay``, a chemistry or kit): few values, and a value
# on one side only makes a cell-level comparison partly a technology comparison.
TECH_RE = re.compile(r"assay|chemistry|technolog|platform|protocol|^kit|_kit|suspension_type|"
                     r"seq_?tech|library_prep", re.I)

# A batch counts as holding a condition only with this many of its cells (and
# this share of them): a few stray or mislabelled cells must not hide a design
# that is confounded for every practical purpose.
MIN_CELLS = 10
MIN_SHARE = 0.02


@dataclass
class Confounding:
    batch: str
    condition: str
    kind: str  # "confounded" | "nested"
    n_batches: int
    n_conditions: int
    role: str = "comparison"  # "comparison" (DE between groups) | "correction" (a batch key)

    @property
    def message(self) -> str:
        if self.batch == self.condition and self.role == "correction":
            return (f"Batch correction used '{self.batch}', which looks like a condition: it "
                    f"removes the '{self.batch}' difference from the embedding and clusters "
                    "(expression values and DE are unaffected).")
        if self.batch == self.condition:
            return (f"The two sides are different '{self.batch}' groups, i.e. different batches, "
                    "so their differences mix technical and biological effects.")
        if self.kind == "confounded":
            return (f"Each '{self.batch}' group holds one '{self.condition}' group and vice versa, "
                    f"so '{self.condition}' differences can't be told apart from '{self.batch}' "
                    "(technical) differences.")
        return (f"Every '{self.batch}' group holds a single '{self.condition}' group, so "
                f"correcting for '{self.batch}' can also remove the '{self.condition}' difference.")

    def to_dict(self) -> dict:
        return {"batch": self.batch, "condition": self.condition, "kind": self.kind,
                "n_batches": self.n_batches, "n_conditions": self.n_conditions,
                "role": self.role, "message": self.message}


def check(obs: pd.DataFrame, batch: str, condition: str,
          mask: np.ndarray | None = None) -> Confounding | None:
    """How ``batch`` and ``condition`` relate over the cells in ``mask``:
    confounded, nested, or None (crossed, so the two can be separated)."""
    if batch not in obs.columns or condition not in obs.columns:
        return None
    sub = obs if mask is None else obs.loc[np.asarray(mask, dtype=bool)]
    b = sub[batch].astype(str).where(sub[batch].notna())
    c = sub[condition].astype(str).where(sub[condition].notna())
    keep = b.notna() & c.notna()
    if keep.sum() == 0:
        return None
    table = pd.crosstab(b[keep], c[keep])
    if table.shape[1] < 2:
        return None  # one condition: nothing to confound
    sizes = table.sum(axis=1)
    present = (table >= MIN_CELLS) & (table.div(sizes, axis=0) >= MIN_SHARE)
    present = present[present.any(axis=1)]  # batches too small to hold anything are ignored
    per_batch = present.sum(axis=1)
    if present.shape[0] < 1 or (per_batch != 1).any():
        return None  # some batch holds several conditions: crossed
    per_condition = present.sum(axis=0)
    per_condition = per_condition[per_condition > 0]
    kind = "confounded" if (per_condition == 1).all() else "nested"
    return Confounding(batch=batch, condition=condition, kind=kind,
                       n_batches=int(present.shape[0]), n_conditions=int(per_condition.size))


def batch_columns(obs: pd.DataFrame, extra: Sequence[str] = ()) -> list[str]:
    """Batch-like obs columns (by name) plus ``extra`` (e.g. the pipeline's batch
    key), each with 2-50 values."""
    out: list[str] = []
    for col in [*extra, *(str(c) for c in obs.columns if BATCH_RE.search(str(c)))]:
        if col in obs.columns and col not in out and 2 <= obs[col].nunique(dropna=True) <= 50:
            out.append(col)
    return out


def condition_columns(obs: pd.DataFrame) -> list[str]:
    """Condition-like obs columns (by name) with 2-8 values."""
    return [str(c) for c in obs.columns
            if CONDITION_RE.search(str(c)) and 2 <= obs[c].nunique(dropna=True) <= 8]


def recorded_batch_key(adata) -> str | None:
    """The batch key of the dataset's latest batch-correction run, if any."""
    from scview.core import provenance

    for entry in reversed(provenance.read_provenance(adata).get("history", [])):
        if entry.get("step") == "batch_correction":
            key = (entry.get("params") or {}).get("batch_key")
            return str(key) if key else None
    return None


def for_comparison(obs: pd.DataFrame, split_by: str, mask: np.ndarray,
                   batch_extra: Sequence[str] = ()) -> Confounding | None:
    """For DE between two groups of ``split_by`` (cells in ``mask``): a batch
    whose groups line up with the two sides, so the comparison is also between
    batches. ``split_by`` itself counts when it is batch-like."""
    for batch in batch_columns(obs, batch_extra):
        found = check(obs, batch, split_by, mask)
        if found is not None and found.kind == "confounded":
            return found
    return None


def in_design(adata) -> list[Confounding]:
    """Every batch/condition pair of the dataset that is confounded or nested,
    the batch-correction key first."""
    obs = adata.obs
    key = recorded_batch_key(adata)
    found: list[Confounding] = []
    for batch in batch_columns(obs, [key] if key else []):
        for condition in condition_columns(obs):
            if condition == batch and batch != key:
                continue  # a condition column that merely looks batch-like by name
            hit = check(obs, batch, condition)
            if hit is not None:
                hit.role = "correction" if batch == key else "comparison"
                found.append(hit)
    return found


# A value on one side only is worth a warning when it holds at least this share of that
# side's cells; a column with more values than this is per sample, not a technology.
ONE_SIDED_SHARE = 0.10
ONE_SIDED_MAX_LEVELS = 8
MAX_SAMPLES_NAMED = 5


def one_sided_levels(obs: pd.DataFrame, sides: dict[str, np.ndarray], *, skip: Sequence[str] = (),
                     sample_key: str | None = None, extra: Sequence[str] = (),
                     what: str = "de") -> list[dict]:
    """Technology or batch values found on one side only (``sides``: label -> cell mask),
    each holding at least ONE_SIDED_SHARE of that side's cells: ``{"column", "value",
    "side", "share", "n_cells", "samples", "n_samples", "message"}``, largest share first.
    ``samples`` names the ``sample_key`` values behind it (one sample: the effect rests on
    one library). ``what`` ("de", "pseudobulk", "per_donor" or "composition") words the consequence."""
    labels = list(sides)
    if len(labels) < 2:
        return []
    side_of = np.full(len(obs), None, dtype=object)
    for k in labels:
        m = np.asarray(sides[k], bool) & pd.isna(side_of)
        side_of[m] = k
    keep = pd.notna(side_of)
    if not keep.any():
        return []
    sub = obs.loc[keep]
    side = pd.Series(side_of[keep], index=sub.index)
    skipped = set(skip) | ({sample_key} if sample_key else set())
    named = [str(c) for c in obs.columns if TECH_RE.search(str(c)) or BATCH_RE.search(str(c))]
    out: list[dict] = []
    for col in dict.fromkeys([*extra, *named]):
        if col not in obs.columns or col in skipped:
            continue
        v = sub[col].astype(str).where(sub[col].notna())
        ok = v.notna()
        if not 2 <= v[ok].nunique() <= ONE_SIDED_MAX_LEVELS:
            continue
        counts = pd.crosstab(v[ok], side[ok]).reindex(columns=labels, fill_value=0)
        sizes = counts.sum(axis=1)
        present = (counts >= MIN_CELLS) & (counts.div(sizes, axis=0) >= MIN_SHARE)
        if (present.sum(axis=0) == 0).any():
            continue  # a side with no value present: too few cells to say anything
        n_sides = present.sum(axis=1)
        if (n_sides[n_sides > 0] == 1).all():
            # Every value on one side: samples nested in the sides (the usual design), or,
            # for a technology, the sides cannot be told apart from it (``aliased_columns``).
            continue
        side_sizes = counts.sum(axis=0)
        for level in counts.index[n_sides == 1]:
            k = present.columns[present.loc[level].to_numpy()][0]
            share = float(counts.loc[level, k]) / max(float(side_sizes[k]), 1.0)
            if share < ONE_SIDED_SHARE:
                continue
            if any(h["side"] == str(k) and h["n_cells"] == int(counts.loc[level, k]) for h in out):
                continue  # the same cells under another column (CELLxGENE's assay_ontology_term_id)
            samples: list[str] = []
            if sample_key and sample_key in obs.columns:
                cells = ((v == level) & (side == k)).to_numpy()
                samples = sorted(set(sub.loc[cells, sample_key].dropna().astype(str)))
            out.append({"column": col, "value": str(level), "side": str(k), "share": round(share, 4),
                        "n_cells": int(counts.loc[level, k]), "samples": samples[:MAX_SAMPLES_NAMED],
                        "n_samples": len(samples),
                        "message": _one_sided_message(col, str(level), str(k), share, samples,
                                                      sample_key, what)})
    out.sort(key=lambda d: -d["share"])
    return out


def _one_sided_message(col: str, level: str, side: str, share: float, samples: list[str],
                       sample_key: str | None, what: str) -> str:
    if len(samples) == 1:
        src, drop = f", all from one '{sample_key}' value: {samples[0]}", f"leave {samples[0]} out"
    elif samples:
        src, drop = f", from {len(samples)} '{sample_key}' values", "leave those samples out"
    else:
        src, drop = "", "leave those cells out"
    head = f"'{col}' value '{level}' is only in {side} ({share:.0%} of its cells{src})"
    if what == "composition":
        return (f"{head}: technologies and batches recover cell types differently, so a difference "
                f"in composition is partly a '{col}' difference. Add '{col}' as a covariate, or {drop}.")
    if what == "pseudobulk":
        return (f"{head}: a test between the sides' donors is partly a '{level}' vs other '{col}' "
                f"test. Add '{col}' as a covariate, or {drop}.")
    if what == "per_donor":
        return (f"{head}: the per-donor values compare partly '{level}' vs other '{col}'. To check, "
                f"{drop}.")
    return (f"{head}: a cell-level test between the sides is partly a '{level}' vs other '{col}' "
            f"test. Compare donors (pseudobulk) with '{col}' as a covariate, or {drop}.")


# How the cells were made beyond the technology: the dissociation, how the tissue was taken
# and kept (CELLxGENE's suspension_derivation_process, sample_derivation_process, the donor
# type donor_living_at_sample_collection). Checked for aliasing only, never per value.
PROTOCOL_RE = re.compile(r"dissociation|derivation_process|preservation|living_at_sample", re.I)
# Values that say nothing about the cells' technology ('unknown' platform on one side).
_NO_VALUE = frozenset(("", "nan", "none", "unknown", "na", "n/a", "not reported", "unspecified"))
MAX_VALUES_SHOWN = 3


def aliased_columns(obs: pd.DataFrame, sides: dict[str, np.ndarray], *,
                    skip: Sequence[str] = (), extra: Sequence[str] = (),
                    named: Sequence[str] | None = None,
                    max_levels: int = ONE_SIDED_MAX_LEVELS) -> list[dict]:
    """Technology and protocol columns whose values line up with the sides exactly: every
    known value on one side only, every side with its own (QA round 11: on the PSC liver
    all normal donors are 10x 5' v1 with enzymatic dissociation, all PSC donors 5' v2 with
    added mechanical dissociation). No design can separate such a column from the sides:
    as a covariate it is refused (collinear), and leaving its samples out leaves one side.
    ``{"column", "values": {side: [values]}}``, a CELLxGENE ``*_ontology_term_id`` twin of
    a listed column left out. ``named``: the columns to look at instead of the technology and
    protocol ones (``region_warnings``), with up to ``max_levels`` values."""
    labels = list(sides)
    if len(labels) < 2:
        return []
    side_of = np.full(len(obs), None, dtype=object)
    for k in labels:
        m = np.asarray(sides[k], bool) & pd.isna(side_of)
        side_of[m] = k
    keep = pd.notna(side_of)
    if not keep.any():
        return []
    sub = obs.loc[keep]
    side = pd.Series(side_of[keep], index=sub.index)
    if named is None:
        named = [str(c) for c in obs.columns if TECH_RE.search(str(c)) or PROTOCOL_RE.search(str(c))]
    # The technology leads the warning, then the protocol; a readable name before its term id.
    named = sorted(named, key=lambda c: (c.endswith("_ontology_term_id"), not TECH_RE.search(c)))
    out: list[dict] = []
    for col in dict.fromkeys([*extra, *named]):
        if col not in obs.columns or col in skip:
            continue
        v = sub[col].astype(str).where(sub[col].notna())
        v = v.where(~v.str.strip().str.lower().isin(_NO_VALUE))
        ok = v.notna()
        if not 2 <= v[ok].nunique() <= max_levels:
            continue
        counts = pd.crosstab(v[ok], side[ok]).reindex(columns=labels, fill_value=0)
        sizes = counts.sum(axis=1)
        present = (counts >= MIN_CELLS) & (counts.div(sizes, axis=0) >= MIN_SHARE)
        present = present[present.any(axis=1)]
        if present.empty or (present.sum(axis=0) == 0).any() or (present.sum(axis=1) != 1).any():
            continue  # a side without a known value, or a value on several sides: separable
        if col.removesuffix("_ontology_term_id") in {h["column"] for h in out}:
            continue  # CELLxGENE's term-id twin of a listed column
        out.append({"column": col, "values": {k: [str(lv) for lv in present.index[present[k].to_numpy()]]
                                              for k in labels}})
    return out


def aliased_message(hits: list[dict], what: str = "de") -> str | None:
    """One warning for every aliased column (``aliased_columns``): the comparison cannot
    separate them from the sides, with no covariate or subset advice (both would fail)."""
    if not hits:
        return None
    first = hits[0]

    def shown(vals: list[str]) -> str:
        more = f" and {len(vals) - MAX_VALUES_SHOWN} more" if len(vals) > MAX_VALUES_SHOWN else ""
        return ", ".join(f"'{x}'" for x in vals[:MAX_VALUES_SHOWN]) + more

    split = "; ".join(f"{shown(vals)} only in {k}" for k, vals in first["values"].items())
    others = [f"'{h['column']}'" for h in hits[1:]]
    also = ""
    if others:
        also = f", and so {'do' if len(others) > 1 else 'does'} " + (
            ", ".join(others[:-1]) + " and " + others[-1] if len(others) > 1 else others[0])
    what_differs = {"composition": "a difference in composition",
                    "per_donor": "a difference between the donors' values"}.get(what, "a gene's difference")
    return (f"'{first['column']}' lines up with the compared groups ({split}){also}. This comparison "
            f"cannot separate them from the groups: {what_differs} is equally a difference in "
            f"'{first['column']}'. A covariate for it cannot be fitted (it is the comparison itself) and "
            "leaving its samples out leaves one side, so neither helps here; only data with both "
            "on each side can separate them.")


# Where the cells were taken (QA round 12, a fetal brain atlas: every donor with ganglionic
# eminence samples was male, so female vs male put the GE genes DLX2/DLX5/ASCL1 as "male").
# Words of the name: CELLxGENE's tissue / tissue_type / tissue_general, a brain region or area,
# a dissection, an anatomical or body site, an organ. Not Visium's in_tissue flag, not a column
# named for the person (donor_region: where the donor lives, an attribute of the person, as
# core/replicates.py is_attribute_column reads donor_* names).
REGION_WORDS = frozenset(("tissue", "tissues", "region", "regions", "anatomical", "anatomic", "anatomy",
                          "organ", "organs", "site", "dissection", "area", "subregion", "lobe"))
_NOT_REGION_WORDS = frozenset(("in", "donor", "patient", "individual", "subject", "participant"))
# A region column is chosen by name, so it may hold as many values as a batch (batch_columns):
# a brain atlas' dissections are more than a technology's 8.
REGION_MAX_LEVELS = 50


# A "site" may be a part of the body (BiopsySite, anatomical_site) or the place the samples came from
# (QA round 13: the 'Site' of a COVID-19 cohort holds three hospitals and a lab, and a warning called it
# "a region or tissue difference"). Only a name with a body word is said as a region or tissue.
_BODY_WORDS = (REGION_WORDS - {"site"}) | frozenset(("biopsy", "body", "brain"))
_CENTRE_WORDS = frozenset(("centre", "center", "centres", "centers", "hospital", "hospitals", "clinic",
                           "clinics", "institution", "institute", "collection", "cohort", "lab", "laboratory"))


def place_difference(name: str) -> str:
    """What a difference along a region-like column is, in words: "a region or tissue difference" for a
    part of the body, "a difference between centres" for a hospital or centre, else the column's name."""
    words = set(name_words(str(name).removesuffix("_ontology_term_id")))
    if words & _BODY_WORDS:
        return "a region or tissue difference"
    if words & _CENTRE_WORDS:
        return "a difference between centres"
    return f"a '{name}' difference"


def is_region_column(name: str) -> bool:
    """An obs column named for where the cells were taken (REGION_WORDS), not a technology,
    batch or protocol column (those have their own checks)."""
    words = set(name_words(str(name)))
    if not words & REGION_WORDS or words & _NOT_REGION_WORDS:
        return False
    return not (TECH_RE.search(str(name)) or BATCH_RE.search(str(name)) or PROTOCOL_RE.search(str(name)))


def _side_of(obs: pd.DataFrame, sides: dict[str, np.ndarray]) -> np.ndarray:
    side_of = np.full(len(obs), None, dtype=object)
    for k in sides:
        m = np.asarray(sides[k], bool) & pd.isna(side_of)
        side_of[m] = k
    return side_of


def _is_compared(col: pd.Series, side_of: np.ndarray) -> bool:
    """The column's values on the sides never meet (it is the compared column, or a copy)."""
    keep = pd.notna(side_of) & col.notna().to_numpy()
    if not keep.any():
        return False
    counts = pd.crosstab(col.astype(str).to_numpy()[keep], side_of[keep])
    present = counts >= MIN_CELLS
    return counts.shape[1] >= 2 and bool((present.sum(axis=1) <= 1).all())


def _shown(vals: Sequence[str]) -> str:
    vals = list(vals)
    if len(vals) == 1:
        return f"'{vals[0]}'"
    head = vals[:MAX_VALUES_SHOWN] if len(vals) > MAX_VALUES_SHOWN else vals[:-1]
    tail = f" and {len(vals) - MAX_VALUES_SHOWN} more" if len(vals) > MAX_VALUES_SHOWN else f" and '{vals[-1]}'"
    return ", ".join(f"'{x}'" for x in head) + tail


_REGION_DIFFERENCE = {"composition": "a difference in composition",
                      "per_donor": "a difference between the donors' values",
                      "trend": "a gene's trend"}


def region_warnings(obs: pd.DataFrame, sides: dict[str, np.ndarray], *, skip: Sequence[str] = (),
                    sample_key: str | None = None, what: str = "de") -> list[str]:
    """Region / tissue columns (``is_region_column``) that line up with the sides
    (``aliased_columns``), or whose values on one side only hold at least ONE_SIDED_SHARE of
    that side's cells (the levels of a column summed: an atlas may split one region three
    ways). Only cells of a ``sample_key`` x region group on one side count there: a region
    shared by both sides' cells within a sample (hepatocytes vs T cells of the same liver) is
    biology, not a confound. No ``sample_key``: no check (the two cannot be told apart). Not
    run when the compared column is itself a region (comparing regions)."""
    labels = list(sides)
    if len(labels) < 2 or not sample_key or sample_key not in obs.columns:
        return []
    side_of = _side_of(obs, sides)
    if not pd.notna(side_of).any():
        return []
    if any(c in obs.columns and is_region_column(c) and _is_compared(obs[c], side_of) for c in skip):
        return []
    named = [str(c) for c in obs.columns if str(c) not in skip and str(c) != sample_key
             and is_region_column(str(c))]
    if not named:
        return []
    hits = aliased_columns(obs, sides, skip=[*skip, sample_key], named=named, max_levels=REGION_MAX_LEVELS)
    differs = _REGION_DIFFERENCE.get(what, "a gene's difference")
    versus = (f"a {labels[0]} vs {labels[1]} one" if len(labels) == 2
              else "one along the levels" if what == "trend" else "one between the sides")
    out: list[str] = []
    if hits:
        first = hits[0]
        split = "; ".join(f"{_shown(vals)} only in {k}" for k, vals in first["values"].items())
        others = [h["column"] for h in hits[1:]]
        also = f", and so {'do' if len(others) > 1 else 'does'} {_shown(others)}" if others else ""
        out.append(f"'{first['column']}' lines up with the compared groups ({split}){also}: "
                   f"{differs} here may be {place_difference(first['column'])}, and this comparison "
                   f"cannot separate the two; only data with each '{first['column']}' value on "
                   "both sides can.")
    keep = pd.notna(side_of)
    sub = obs.loc[keep]
    side = pd.Series(side_of[keep], index=sub.index)
    sample = sub[sample_key].astype(str).where(sub[sample_key].notna())
    side_sizes = side.value_counts().reindex(labels, fill_value=0)
    done = {h["column"] for h in hits}
    for col in sorted(named, key=lambda c: c.endswith("_ontology_term_id")):
        if col in done or col.removesuffix("_ontology_term_id") in done:
            continue
        v = sub[col].astype(str).where(sub[col].notna())
        v = v.where(~v.str.strip().str.lower().isin(_NO_VALUE))
        ok = v.notna()
        if not 2 <= v[ok].nunique() <= REGION_MAX_LEVELS:
            continue
        counts = pd.crosstab(v[ok], side[ok]).reindex(columns=labels, fill_value=0)
        present = (counts >= MIN_CELLS) & (counts.div(counts.sum(axis=1), axis=0) >= MIN_SHARE)
        if (present.sum(axis=0) == 0).any():
            continue
        n_sides = present.sum(axis=1)
        if (n_sides[n_sides > 0] == 1).all():
            continue  # aliased: said above, or not supported by a sample on one side
        # A sample x region group counts on its side only when no other side holds MIN_CELLS of it.
        ok_s = ok & sample.notna()
        group = pd.crosstab([sample[ok_s], v[ok_s]], side[ok_s]).reindex(columns=labels, fill_value=0)
        for k in labels:
            levels = [str(lv) for lv in counts.index[(n_sides == 1).to_numpy() & present[k].to_numpy()]]
            if not levels:
                continue
            own = group[(group.index.get_level_values(1).isin(levels))
                        & ((group.drop(columns=k) < MIN_CELLS).all(axis=1))]
            share = float(own[k].sum()) / max(float(side_sizes[k]), 1.0)
            if share < ONE_SIDED_SHARE:
                continue
            levels = [lv for lv in levels if lv in set(own.index.get_level_values(1)[own[k] > 0])]
            n_with = own.index.get_level_values(0)[own[k] > 0].nunique()
            n_side = sample[(side == k) & sample.notna()].nunique()
            word = "value" if len(levels) == 1 else "values"
            out.append(
                f"'{col}' {word} {_shown(levels)} {'is' if len(levels) == 1 else 'are'} only in {k} "
                f"({share:.0%} of its cells, from {n_with} of its {n_side} '{sample_key}' values): "
                f"{differs} between the sides may be {place_difference(col)} "
                f"({_shown(levels)} vs other '{col}'), not {versus}. To check, compare within one "
                f"'{col}' value, or leave those cells out.")
            done.add(col)
    return out


# More than two sides (ordered levels, a trend; QA round 13: six severity levels, no site
# warning although 8 of 9 asymptomatic donors came from one centre and another centre had no
# healthy donor). A level is held by one value when this share of its samples has it, and
# that value's share of all the samples is at least LEVEL_SHARE_GAP lower; a value is missing
# from a level of LEVEL_MIN_SAMPLES+ samples when none of its samples is there.
LEVEL_DOMINANT_SHARE = 0.8
LEVEL_SHARE_GAP = 0.3
LEVEL_MIN_SAMPLES = 3
# QA round 14 (a vaccine time course: one vaccine's donors sampled at V1-V3, the others' at
# V1, V2, V4-V6): the gaps were said for 'library', 29 values one by one, while the column that
# explains them, 'Vaccine', has no batch-like name. Any per-sample column with up to this many
# values is looked at too; such a column (not named as a technology, batch or region) counts
# only for its gaps, and a gap only when chance would leave it in under LEVEL_CHANCE_P of
# draws (the samples of the values that miss a level, drawn at random over the samples).
LEVEL_OTHER_MAX_VALUES = 8
LEVEL_CHANCE_P = 0.05
MAX_GAPS_SHOWN = 3


def _listed(vals: Sequence[str]) -> str:
    vals = [str(x) for x in vals]
    return vals[0] if len(vals) == 1 else ", ".join(vals[:-1]) + " or " + vals[-1]


def _and_listed(vals: Sequence[str]) -> str:
    vals = [str(x) for x in vals]
    return vals[0] if len(vals) == 1 else ", ".join(vals[:-1]) + " and " + vals[-1]


_LEVEL_DIFFERENCE = {"composition": "a difference in composition along the levels",
                     "per_donor": "a difference between the donors' values along the levels",
                     "trend": "a gene's trend along the levels"}


def _codes_at(col: pd.Series, pos: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """The value code of the cells at ``pos`` (-1: missing, or a value that says nothing:
    'unknown') and the values' names: a categorical's own codes, else a factorize of those
    cells only, never a string per cell of the whole column."""
    if isinstance(col.dtype, pd.CategoricalDtype):
        codes = np.asarray(col.cat.codes.to_numpy()[pos], np.int64)
        names = [str(c) for c in col.cat.categories]
    else:
        vals = col.to_numpy()[pos]
        try:
            codes, uniques = pd.factorize(vals, sort=True)
        except TypeError:  # values that do not sort together
            codes, uniques = pd.factorize(vals)
        codes = np.asarray(codes, np.int64)
        names = [str(u) for u in uniques]
    bad = np.array([n.strip().lower() in _NO_VALUE for n in names], dtype=bool)
    if bad.any():
        new = np.cumsum(~bad) - 1
        safe = np.maximum(codes, 0)
        codes = np.where((codes >= 0) & ~bad[safe], new[safe], -1)
        names = [n for n, b in zip(names, bad) if not b]
    return codes, names


def _measured_values(col: pd.Series, rows: np.ndarray) -> bool:
    """A float column whose values at ``rows`` are not whole numbers (a BMI): a measurement."""
    if not pd.api.types.is_float_dtype(col.dtype):
        return False
    v = np.asarray(col.to_numpy()[rows], dtype=float)
    v = v[np.isfinite(v)]
    return bool(v.size) and not np.all(v == np.round(v))


def _person_of(obs: pd.DataFrame, pos: np.ndarray, s_codes: np.ndarray, rep: np.ndarray,
               sample_key: str, skip: set[str]) -> tuple[str | None, np.ndarray | None]:
    """(column, the person of each (level, sample) pair, read at its cell ``rep``): the sample
    column itself when it names the person, else the first person-named column the samples
    nest in (each sample one person); (None, None) without one."""
    from scview.core.replicates import donor_candidates, names_person

    if names_person(sample_key):
        return sample_key, obs[sample_key].astype(object).to_numpy()[rep]
    n_s = int(s_codes.max()) + 1 if s_codes.size else 0
    for cand in donor_candidates(obs, skip):
        if not names_person(cand):
            continue
        p_codes, p_names = _codes_at(obs[cand], pos)
        ok = p_codes >= 0
        if not ok.any():
            continue
        pairs = np.unique(s_codes[ok] * (len(p_names) + 1) + p_codes[ok])
        if np.bincount(pairs // (len(p_names) + 1), minlength=n_s).max() > 1:
            continue  # a sample with several people's cells: not nested
        p_rep, _ = _codes_at(obs[cand], rep)
        named = np.asarray(p_names + [None], dtype=object)
        return cand, named[np.where(p_rep >= 0, p_rep, len(p_names))]
    return None, None


def _other_columns(obs: pd.DataFrame, named: Sequence[str], skipped: set[str]) -> list[str]:
    """Columns beyond the technology / batch / region ones that may hold a per-sample grouping
    (vaccine, cohort, arm), by name only: not the sample, replicate or person itself. Their values
    are counted on the compared cells (``level_coincidence``)."""
    from scview.core.replicates import DONOR_PATTERNS, is_attribute_column

    out = []
    for c in obs.columns:
        name = str(c)
        if name in skipped or name in named:
            continue
        if any(p.search(name) for p in DONOR_PATTERNS) and not is_attribute_column(name):
            continue  # which person or sample, not a grouping of them
        out.append(name)
    return out


def _chance_of_gap(n_all: int, n_levels: int, n_value: int) -> float:
    """P(none of ``n_value`` samples among the ``n_levels`` samples of the missed levels), the
    samples drawn at random from ``n_all``."""
    if n_value <= 0 or n_levels <= 0:
        return 1.0
    if n_all - n_levels < n_value:
        return 0.0
    return float(np.exp(sum(np.log(n_all - n_levels - i) - np.log(n_all - i) for i in range(n_value))))


def _gap_groups(missing: dict[str, list[str]]) -> list[tuple[list[str], list[str]]]:
    """(values, levels): the values that miss the same levels together, most values first."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for value, ks in missing.items():
        groups.setdefault(tuple(ks), []).append(value)
    return sorted(((vals, list(ks)) for ks, vals in groups.items()), key=lambda g: -len(g[0]))


def _gap_text(col: str, vals: list[str], ks: list[str]) -> str:
    if len(vals) <= MAX_VALUES_SHOWN:
        quoted = [f"'{v}'" for v in vals]
        return f"no {_listed(quoted)} samples in {_listed(ks)}"
    head = ", ".join(f"'{v}'" for v in vals[:MAX_VALUES_SHOWN])
    return (f"no samples of {len(vals)} '{col}' values in {_listed(ks)} ({head} and "
            f"{len(vals) - MAX_VALUES_SHOWN} more)")


def _explains(lead: dict, other: dict) -> bool:
    """Every gap of ``other`` follows from ``lead``: each sample of a value missing on a level
    has only ``lead`` values missing on that level too (samples without a ``lead`` value, all
    'unknown', say nothing either way; at least one gap must be explained); and each level
    ``other`` dominates is a level some ``lead`` value misses."""
    lead_on, lead_present = lead["sample_values"], lead["present"]
    explained = False
    for value, ks in other["missing"].items():
        col = other["sample_values"][value]
        samples = col.index[col.to_numpy()]
        rows = lead_on.reindex(samples).fillna(False).to_numpy(bool)
        rows = rows[rows.any(axis=1)]
        if not len(rows):
            continue
        for k in ks:
            if (rows & lead_present.loc[k].to_numpy(bool)[None, :]).any():
                return False
        explained = True
    gapped = {k for ks in lead["missing"].values() for k in ks}
    return (explained or not other["missing"]) and all(k in gapped for k in other["dominated"])


def level_coincidence(obs: pd.DataFrame, sides: dict[str, np.ndarray], *, skip: Sequence[str] = (),
                      sample_key: str | None = None, extra: Sequence[str] = (),
                      what: str = "de", adjusted: Sequence[str] = ()) -> list[dict]:
    """With three or more sides (levels): columns whose values coincide with some levels without
    lining up with all of them, counted in ``sample_key`` values (a sample is on a level with
    MIN_CELLS+ of its cells there): levels whose samples come (nearly) all from one value
    (``dominated``: level -> (value, k, n, share of that value over all samples)) and values found
    on several levels but on none of the others (``missing``: value -> levels).

    Technology, batch and region / site columns count for both; any other per-sample column with
    up to LEVEL_OTHER_MAX_VALUES values (a vaccine, cohort or arm, constant within each person
    when the samples nest in one) for its gaps only, and only gaps unlikely by chance
    (LEVEL_CHANCE_P). Columns are ranked by how many columns' gaps they explain (``_explains``),
    fewer values first on a tie: the first is named, the columns it explains are folded into its
    warning (``explains``), and the rest keep the gaps it does not explain. ``adjusted`` columns
    (covariates in the design) rank too but are not warned about, nor what they explain.
    ``{"column",
    "dominated", "missing", "explains", "shared_levels", "message"}`` per warning. No
    ``sample_key``: no check."""
    labels = list(sides)
    if len(labels) < 3 or not sample_key or sample_key not in obs.columns:
        return []
    # Positions of the compared cells and their level; every column is then read at these
    # positions only (codes, not a string per cell), and judged first on one cell per
    # (level, sample) pair, so a column of a value per cell costs a few hundred reads.
    level_of = np.full(len(obs), -1, np.int64)
    for i, k in enumerate(labels):
        level_of[np.asarray(sides[k], bool) & (level_of < 0)] = i
    pos = np.flatnonzero(level_of >= 0)
    s_codes, s_names = _codes_at(obs[sample_key], pos)
    pos, lv_codes, s_codes = pos[s_codes >= 0], level_of[pos[s_codes >= 0]], s_codes[s_codes >= 0]
    if not pos.size:
        return []
    quiet = {str(c) for c in adjusted if c in obs.columns}
    skipped = (set(skip) - quiet) | {sample_key}
    named = [str(c) for c in obs.columns if TECH_RE.search(str(c)) or BATCH_RE.search(str(c))
             or is_region_column(str(c))]
    named = list(dict.fromkeys([*extra, *named, *(c for c in adjusted if c in quiet)]))
    others = _other_columns(obs, named, skipped)
    # (level, sample) pairs once; each column is then a bincount over them.
    n_s = max(len(s_names), 1)
    key_codes, key_pairs = pd.factorize(lv_codes * n_s + s_codes, sort=True)
    key_level, key_sample = np.divmod(np.asarray(key_pairs), n_s)
    key_index = pd.MultiIndex.from_arrays([np.asarray(labels, dtype=object)[key_level],
                                           np.asarray(s_names, dtype=object)[key_sample]])
    first = np.zeros(len(key_pairs), np.int64)
    first[key_codes] = np.arange(len(key_codes))  # a cell of each (level, sample) pair
    rep = pos[first]
    person_key, key_person = _person_of(obs, pos, s_codes, rep, sample_key, skipped)
    if key_person is not None:
        key_person = pd.Series(key_person, index=key_index)
    # Longitudinal: some person has samples on several levels, so the design can block on them.
    longitudinal = key_person is not None and bool(
        (pd.Series(key_level).groupby(key_person.to_numpy()).nunique() > 1).any())
    differs = _LEVEL_DIFFERENCE.get(what, "a difference along the levels")
    cands: list[dict] = []
    for col in [*named, *others]:
        if col not in obs.columns or col in skipped or col.removesuffix("_ontology_term_id") in {
                h["column"] for h in cands}:
            continue
        is_named = col in named
        cap = REGION_MAX_LEVELS if is_named else LEVEL_OTHER_MAX_VALUES
        if not is_named:
            r_codes, r_names = _codes_at(obs[col], rep)  # one cell per pair: a lower bound
            if np.unique(r_codes[r_codes >= 0]).size > cap or _measured_values(obs[col], rep):
                continue
        v_codes, values = _codes_at(obs[col], pos)
        ok = v_codes >= 0
        n_values = int(np.count_nonzero(np.bincount(v_codes[ok], minlength=len(values))))
        if not 2 <= n_values <= cap:
            continue
        counts = np.bincount(key_codes[ok] * len(values) + v_codes[ok],
                             minlength=len(key_pairs) * len(values)).reshape(len(key_pairs), len(values))
        on = pd.DataFrame(counts >= MIN_CELLS, index=key_index, columns=values)
        on = on.loc[:, on.any(axis=0)]
        on = on[on.any(axis=1)]  # (level, sample) x value: the sample's value(s) on that level
        if on.empty:
            continue
        per = on.groupby(level=0).sum().reindex(labels, fill_value=0)  # level x value: samples
        per_sample = not (on.sum(axis=1) > 1).any()
        per_person = False
        if key_person is not None and per_sample:
            who = key_person.reindex(on.index).to_numpy()
            per_person = not (on.idxmax(axis=1).groupby(who).nunique() > 1).any()
        # Each level holds one value: the column is the levels, coarser (a dose of the visits,
        # a clinical grade of the severity). As a covariate it is refused (it is a sum of the
        # level columns), and no two values share a level to compare within.
        of_levels = bool(((per > 0).sum(axis=1) <= 1).all())
        if not is_named:
            if not per_sample or of_levels:
                continue  # varies within a sample, or a copy of the levels
            if key_person is not None and not per_person:
                continue  # varies within a person, as the levels do (a dose, a visit)
        n_level = on.any(axis=1).groupby(level=0).sum().reindex(labels, fill_value=0)
        total = per.sum(axis=0)
        overall = total / max(int(total.sum()), 1)
        dominated: dict[str, tuple] = {}
        for k in labels if is_named else ():
            n = int(n_level[k])
            if n < LEVEL_MIN_SAMPLES:
                continue
            top = per.loc[k].idxmax()
            share = float(per.loc[k, top]) / n
            if share >= LEVEL_DOMINANT_SHARE and float(overall[top]) <= share - LEVEL_SHARE_GAP:
                dominated[k] = (str(top), int(per.loc[k, top]), n, float(overall[top]))
        missing: dict[str, list[str]] = {}
        for value in per.columns:
            present = per[value] > 0
            if int(total[value]) < LEVEL_MIN_SAMPLES or int(present.sum()) < 2:
                continue  # rare, or on one level only (one_sided_levels / region_warnings)
            gone = [k for k in labels if not present[k] and int(n_level[k]) >= LEVEL_MIN_SAMPLES]
            if gone:
                missing[str(value)] = gone
        if not is_named and missing:
            n_all = int(n_level.sum())
            likely = set()
            for vals, ks in _gap_groups(missing):
                if _chance_of_gap(n_all, int(n_level[ks].sum()), int(total[vals].sum())) < LEVEL_CHANCE_P:
                    likely.update(vals)
            missing = {val: ks for val, ks in missing.items() if val in likely}
        if not dominated and not missing:
            continue
        cands.append({"column": col, "named": is_named, "n_values": n_values, "per": per,
                      "dominated": dominated, "missing": missing, "present": per > 0,
                      "sample_values": on.groupby(level=1).any(), "per_sample": per_sample,
                      "absorbed_by": person_key if longitudinal and per_person else None,
                      "of_levels": of_levels,
                      "single": [str(val) for val in per.columns if int((per[val] > 0).sum()) == 1]})
    for i, c in enumerate(cands):
        c["order"] = i
    out: list[dict] = []
    while cands:
        folds = {c["order"]: [o for o in cands if o is not c and _explains(c, o)] for c in cands}
        lead = min(cands, key=lambda c: (-len(folds[c["order"]]), c["n_values"], c["order"]))
        folded = folds[lead["order"]]
        if lead["column"] not in quiet:
            out.append(_level_warning(lead, folded, labels, sample_key, differs))
        gone = {lead["order"], *(f["order"] for f in folded)}
        cands = [c for c in cands if c["order"] not in gone]
        for c in cands:  # what the lead explains is said once, under it
            for value in list(c["missing"]):
                part = {**c, "missing": {value: c["missing"][value]}, "dominated": {}}
                if _explains(lead, part):
                    del c["missing"][value]
        cands = [c for c in cands if c["missing"] or c["dominated"]]
    return out


def _level_warning(c: dict, folded: list[dict], labels: list[str], sample_key: str, differs: str) -> dict:
    """The warning for one column (``level_coincidence``): what coincides, the columns it explains,
    and advice that can be followed. With gaps, a covariate is offered first only when it can
    work: one value per sample, and not one value per person of a design that blocks on the
    person (the block already holds it)."""
    col, per = c["column"], c["per"]
    parts = [f"{k}: {n_of} of {n} '{sample_key}' values are '{val}' ({o:.0%} of all samples)"
             for k, (val, n_of, n, o) in c["dominated"].items()]
    groups = _gap_groups(c["missing"])
    parts += [_gap_text(col, vals, ks) for vals, ks in groups[:MAX_GAPS_SHOWN]]
    if len(groups) > MAX_GAPS_SHOWN:
        parts.append(f"and {len(groups) - MAX_GAPS_SHOWN} more gaps")
    counted = [str(val) for val in per.columns if int(per[val].sum()) >= LEVEL_MIN_SAMPLES]
    shared = [k for k in labels if bool(c["present"].loc[k, counted].all())] if counted else []
    single = c["single"]
    if c["of_levels"]:  # the levels, coarser: as a covariate it is a sum of the level columns
        advice = (f"Each level holds one '{col}' value, so '{col}' cannot be a covariate here (it "
                  f"would stand for the levels): compare within one '{col}' value.")
    elif single:  # a level's own value: as a covariate it stands for that level
        advice = (f"{_shown(single)} {'is' if len(single) == 1 else 'are'} on one level only, so "
                  f"'{col}' cannot be a covariate here (it would stand for that level): compare "
                  f"within one '{col}' value, or leave those samples out.")
    elif c["missing"]:
        within = (f"test within the '{col}' values that share their levels (leave the other "
                  "values' samples out)"
                  + (f", or test only the levels every '{col}' value has ({_and_listed(shared)})"
                     if len(shared) >= 2 else ""))
        person = c["absorbed_by"]
        if c["per_sample"] and not person:
            advice = (f"Add '{col}' as a covariate (it can be fitted, and assumes the '{col}' "
                      f"difference is the same on every level), or {within}.")
        else:
            advice = f"To compare like with like, {within}."
            if person:
                advice += (f" A '{col}' covariate adds nothing once the design blocks on "
                           f"'{person}' (each '{person}' value has one '{col}' value).")
    elif c["per_sample"]:
        advice = (f"Add '{col}' as a covariate (each value spans several levels, so it can be "
                  f"fitted), or compare within one '{col}' value.")
    else:
        advice = (f"Compare within one '{col}' value ('{col}' varies within a sample, so it cannot "
                  "be a covariate).")
    also = ""
    if folded:
        names = [f"'{f['column']}'" for f in folded]
        shown = _and_listed(names[:MAX_VALUES_SHOWN]) if len(names) <= MAX_VALUES_SHOWN else (
            ", ".join(names[:MAX_VALUES_SHOWN]) + f" and {len(names) - MAX_VALUES_SHOWN} more")
        also = (f" {shown} {'has' if len(names) == 1 else 'have'} gaps at the same levels, which "
                f"follow from '{col}'.")
    return {"column": col, "dominated": {k: list(t) for k, t in c["dominated"].items()},
            "missing": c["missing"], "explains": [f["column"] for f in folded],
            "shared_levels": shared,
            "message": (f"'{col}' and the levels coincide in part ({'; '.join(parts)}): "
                        f"{differs} is then partly a '{col}' difference at those levels.{also} {advice}")}


def technology_warnings(obs: pd.DataFrame, sides: dict[str, np.ndarray], *, skip: Sequence[str] = (),
                        sample_key: str | None = None, extra: Sequence[str] = (),
                        what: str = "de", covariates: Sequence[str] = ()) -> list[str]:
    """The ONE technology check of a comparison (cell-level and pseudobulk DE, composition,
    per-donor values, Milo, trends): the aliased columns first (``aliased_message``), then
    values on one side only (``one_sided_levels``) of the other columns, then region / tissue
    columns (``region_warnings``), then, with three or more sides, columns that coincide
    with some of the levels (``level_coincidence``). ``covariates`` already in the design are
    not warned about (they are adjusted for)."""
    skipped = [*skip, *covariates]
    hits = aliased_columns(obs, sides, skip=skipped, extra=extra)
    out = [m] if (m := aliased_message(hits, what)) else []
    done = {h["column"] for h in hits}
    one = [h for h in one_sided_levels(obs, sides, skip=skipped, sample_key=sample_key,
                                       extra=extra, what=what) if h["column"] not in done]
    out += [h["message"] for h in one]
    out += region_warnings(obs, sides, skip=skipped, sample_key=sample_key, what=what)
    # An aliased column is said once; a value on one level only is said above and again here
    # with the rest of what the column does across the levels.
    out += [h["message"] for h in level_coincidence(obs, sides, skip=[*skipped, *done],
                                                    sample_key=sample_key, extra=extra, what=what,
                                                    adjusted=covariates)]
    return out


def one_level_samples(values: Sequence, sample_names: Sequence[str]) -> list[tuple[str, str]]:
    """(value, sample) for each value of a per-sample covariate held by one sample only:
    as a covariate it fits that sample exactly, so the condition is estimated without it."""
    s = pd.Series([str(v) for v in values])
    counts = s.value_counts()
    return [(str(v), str(sample_names[int(np.flatnonzero(s.to_numpy() == v)[0])]))
            for v in counts.index[counts == 1]]


SINGLE_SAMPLE_SHARE = 0.9  # a cluster this much from one sample
SINGLE_SAMPLE_MIN_SAMPLES = 3  # with fewer samples, one-sample clusters are expected
SINGLE_SAMPLE_MAX_SAMPLE_SHARE = 0.5  # a sample holding this much of the data fills clusters by itself
SINGLE_SAMPLE_LISTED = 5


def single_sample_clusters(obs: pd.DataFrame, cluster_col: str, sample_col: str,
                           share_min: float = SINGLE_SAMPLE_SHARE) -> list[dict]:
    """Clusters of at least MIN_CELLS cells with ``share_min`` (SINGLE_SAMPLE_SHARE) or more of
    them from one sample, when ``sample_col`` has SINGLE_SAMPLE_MIN_SAMPLES or more samples and
    that sample holds under SINGLE_SAMPLE_MAX_SAMPLE_SHARE of the cells. Largest share first."""
    if cluster_col not in obs.columns or sample_col not in obs.columns:
        return []
    clusters = obs[cluster_col].astype(str).where(obs[cluster_col].notna())
    samples = obs[sample_col].astype(str).where(obs[sample_col].notna())
    both = clusters.notna() & samples.notna()
    if samples[both].nunique() < SINGLE_SAMPLE_MIN_SAMPLES:
        return []
    overall = samples[both].value_counts(normalize=True)
    counts = pd.crosstab(clusters[both], samples[both])
    out = []
    for cluster, row in counts.iterrows():
        n = int(row.sum())
        top = row.idxmax()
        share = float(row[top]) / n if n else 0.0
        if n >= MIN_CELLS and share >= share_min and overall[top] < SINGLE_SAMPLE_MAX_SAMPLE_SHARE:
            out.append({"cluster": str(cluster), "n_cells": n, "sample": str(top), "share": round(share, 3),
                        "sample_share_of_data": round(float(overall[top]), 3)})
    out.sort(key=lambda r: (-r["share"], -r["n_cells"]))
    return out


def single_sample_note(found: list[dict], cluster_col: str, sample_col: str, n_samples: int,
                       corrected: bool = False, cnv_high: set[str] | None = None) -> str | None:
    """One sentence naming the clusters ``single_sample_clusters`` found, or None.
    ``corrected``: the dataset's batch correction already used ``sample_col``, so the
    advice is not to correct for it (a run that had just done so was told to).
    ``cnv_high``: clusters mostly CNV-high in the copy-number result (v0.92): tumour cells are
    private to each patient, so they are named apart and get no batch-correction advice (QA round
    10: Harmony by tumour was advised for 10 cancer clusters)."""
    if not found:
        return None
    tumour = [r for r in found if r["cluster"] in (cnv_high or set())]
    if tumour:
        names = ", ".join(r["cluster"] for r in tumour[:SINGLE_SAMPLE_LISTED])
        more = f" and {len(tumour) - SINGLE_SAMPLE_LISTED} more" if len(tumour) > SINGLE_SAMPLE_LISTED else ""
        part = (f"{len(tumour)} {cluster_col} cluster{'s' if len(tumour) > 1 else ''} almost all one {sample_col} "
                f"({names}{more}) {'are' if len(tumour) > 1 else 'is'} CNV-high in the copy-number result: likely "
                "tumour cells, which are private to each patient, so one sample is expected there, not a batch "
                "effect.")
        rest = [r for r in found if r["cluster"] not in (cnv_high or set())]
        return f"{single_sample_note(rest, cluster_col, sample_col, n_samples, corrected)} {part}" if rest else part
    named = "; ".join(f"{r['cluster']} ({r['n_cells']:,} cells, {r['share']:.0%} from {r['sample']}, which is "
                      f"{r['sample_share_of_data']:.0%} of the data)" for r in found[:SINGLE_SAMPLE_LISTED])
    more = f" and {len(found) - SINGLE_SAMPLE_LISTED} more" if len(found) > SINGLE_SAMPLE_LISTED else ""
    head = (f"{len(found)} {cluster_col} cluster{'s are' if len(found) > 1 else ' is'} almost all one {sample_col} "
            f"(of {n_samples} in all): {named}{more}. A cluster made of one sample is often a batch effect, not a "
            f"cell type: check with crosstab({cluster_col} x {sample_col})")
    if corrected:
        return (f"{head}. The dataset is already corrected for {sample_col} (Harmony), and the correction did not "
                "merge it: it may be cells only that sample has, or cells of low quality.")
    return f"{head}, or correct for {sample_col} (Harmony) before clustering."


def single_sample_for(adata, cluster_col: str) -> dict | None:
    """``single_sample_clusters`` of ``cluster_col`` against the dataset's sample column
    (``qc_groups.sample_grouping``): {sample_column, n_samples, clusters, text}. None when
    there is no sample column, the grouping is that column, or no cluster is one sample."""
    from scview.core import qc_groups  # qc_groups imports cluster_qc

    # A table of counts, nothing drawn side by side: not the 50 of the violins.
    sample_col, _why = qc_groups.sample_grouping(adata, max_groups=MAX_SAMPLE_VALUES)
    if not cluster_col or not sample_col or sample_col == cluster_col:
        return None
    found = single_sample_clusters(adata.obs, cluster_col, sample_col)
    if not found:
        return None
    n_samples = int(adata.obs[sample_col].nunique())
    cnv_high = _cnv_high_clusters(adata, cluster_col)
    for r in found:
        if r["cluster"] in cnv_high:
            r["cnv_high"] = True
    return {"sample_column": sample_col, "n_samples": n_samples, "clusters": found,
            "text": single_sample_note(found, cluster_col, sample_col, n_samples,
                                       corrected=recorded_batch_key(adata) == sample_col, cnv_high=cnv_high)}


def _cnv_high_clusters(adata, cluster_col: str) -> set[str]:
    """Clusters of ``cluster_col`` mostly CNV-high in the copy-number result (core/cnv.py); empty
    without one. Best effort."""
    from scview.core import cnv

    try:
        return set(cnv.high_groups(adata, cluster_col) or {})
    except Exception:  # noqa: BLE001 - a note only
        logger.debug("one-sample note: CNV call not read", exc_info=True)
        return set()
