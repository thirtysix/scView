"""Finding a dataset's donor / sample column: the ONE rule.

``donor_candidates`` ranks the obs columns that can name the donors or samples and
``pick_donor`` takes the first with replicates in every compared group. Every guess goes
through them: DE and pseudobulk (api/v1/de.py), composition, Milo, the study planner,
per-donor plots, the QC report (core/qc_report.py) and, through
``qc_groups.sample_grouping``, cluster QC's one-donor flag, QC per sample, the sex
check, the library check, the sample PCA and the doublet channels; selection facts and
learned gates take the first candidate too. The frontend's lib/de.ts mirrors the ranking
(``suggestReplicateColumn``), held to it by tests/fixtures/replicate_column_names.json.

The ranking, in order:
1. by name, most specific first (``DONOR_PATTERNS``: a donor column before a sample one),
   and within a pattern the names that only say who (donor_id before donor_split);
2. never an attribute of the person or sample (``is_attribute_column``: donor_age,
   sample_preservation_method, and a re-sample flag such as Resample);
3. never a column with about a value per cell (``PER_CELL_SHARE``: a barcode named
   sample_barcode), whatever limit the reader has or has not;
4. a column named for the person (``PERSON_PATTERNS``: donor, patient, individual,
   subject, participant) keeps its place whatever its number of values: two donors are
   the unit, and nothing sample-named goes before them (a paired comparison is keyed by
   the donor, not by its donor x condition samples);
5. among the columns named only for a sample, a replicate or orig.ident, those with
   fewer than ``MIN_REPLICATE_VALUES`` values go last: there two values are a flag or a
   condition far more often than two samples (sample = tumour / normal beside 12
   orig.idents).
A caller that can show or fit only so many groups passes its limit to
``qc_groups.sample_grouping``; the limit never promotes a lesser column over the pick
(QA round 13: a 50-group limit dropped donor_id (120) and sample_id (143), and the
2-value Resample was taken as the donors). Under a limit a person-named column may
stand in with two values; a sample-named one needs ``MIN_REPLICATE_VALUES``.

Which column names the PEOPLE behind the samples (the repeated-donor check, the samples per
person) is stricter: ``person_columns``. No word list holds every attribute (subject.cmv,
DonorPool), so beside a column that says who by an identifier (donor_id), a person-named one
without one never counts.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

# Most specific first, as in the frontend's lib/de.ts: a donor column beats a
# per-sample one, which often just encodes the condition (Kang's orig_ident is
# CTRL/STIM while Donor holds the 8 people).
DONOR_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"donor", r"patient", r"individual", r"^ind$", r"subject",
        r"participant", r"replicate", r"sample", r"orig[._]ident",
    )
]
# Columns that name a person (not a sample, replicate or library): the level samples nest in.
PERSON_PATTERNS = DONOR_PATTERNS[:6]


def names_person(name: str) -> bool:
    """The column is named for the person (donor, patient, individual, subject, participant)."""
    return any(p.search(str(name)) for p in PERSON_PATTERNS)


# A donor-named column that says something ABOUT the person or sample, not which one it is:
# CELLxGENE's schema adds donor_age, donor_cause_of_death, donor_living_at_sample_collection,
# sample_preservation_method and sample_derivation_process to every Discover dataset, others
# donor_sex, donor_BMI, patient_group. Taken as the person, age bins pooled unrelated people
# (QA round 11, PSC liver). Words of the name (camelCase split), any of these: an attribute.
ATTRIBUTE_WORDS = frozenset((
    "age", "ages", "sex", "gender", "bmi", "cause", "death", "living", "alive", "ethnicity", "ethnic",
    "race", "ancestry", "weight", "height", "smoker", "smoking", "alcohol", "status", "disease",
    "diagnosis", "condition", "type", "group", "cohort", "tissue", "organ", "site", "region",
    "location", "time", "day", "days", "year", "years", "date", "stage", "grade", "treatment",
    "therapy", "history", "collection", "method", "process", "derivation", "preservation", "source",
    "origin", "development", "genotype", "phenotype", "outcome", "survival", "response", "protocol",
    "assay", "chemistry", "interval", "handling", "batch",
    # A re-sample flag (Stephenson 2021's Resample: Initial / Resample) says whether the
    # sample is a second draw, not which sample it is (QA round 13).
    "resample", "resampled", "resampling",
    # Pilot round 5 (592 CELLxGENE datasets): donor_category, sample_retrieval, sample_Classification,
    # sampletype, donor_diseases_term_name, subject.cmv, donor_times_pregnant,
    # donor_reported_favored_breast, sample_provided_in, scvi_leiden_donorassay_full.
    "category", "categories", "class", "classification", "sampletype", "diseases", "cmv", "serostatus",
    "times", "pregnant", "reported", "provided", "retrieval", "leiden", "louvain", "cluster", "clusters",
))
# Words that name WHICH person or sample (donor_id, sample_uuid, PatientNumber, orig.ident).
_WHO_WORDS = frozenset((
    "donor", "donors", "patient", "patients", "individual", "ind", "subject", "participant",
    "replicate", "rep", "sample", "samples", "orig", "ident",
    "id", "ids", "name", "label", "code", "key", "nr", "nb", "no", "num", "number", "uuid", "guid", "barcode",
    "tag", "hash", "accession", "short", "index", "idx", "alias",
))
_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


def _words(name: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(str(name))]


def _resampled(words: list[str]) -> bool:
    """"re" then "sample" as two words (re_sample, ReSample, re-sampled); as one word
    (Resample) it is in ``ATTRIBUTE_WORDS``."""
    return any(a == "re" and b.startswith("sampl") for a, b in zip(words, words[1:]))


def is_attribute_column(name: str) -> bool:
    """A donor- or sample-named column that holds an attribute of the person or sample
    (donor_age, donor_cause_of_death, sample_preservation_method, Resample), never the
    person: the ONE rule for every donor/sample detector (here, selection facts, learned
    gates, the CELLxGENE check, V(D)J sample choices; the frontend's lib/de.ts mirrors it).
    A name that ends in an identifier word (donor_id, patient_group_id) is the person, unless
    the identifier is an ontology term's (donor_diseases_term_name, donor_disease_term_id)."""
    words = _words(name)
    if "term" in words[:-1] and any(w in ATTRIBUTE_WORDS for w in words):
        return True
    if not words or words[-1] in _WHO_WORDS - {"donor", "patient", "sample", "subject"}:
        return False
    return any(w in ATTRIBUTE_WORDS for w in words) or _resampled(words)


def _names_who(name: str) -> bool:
    """Every word of the name says who (donor_id, Donor, sample_uuid): ranked before the
    other matches of its pattern (donor_split), so donor_id wins when present."""
    return all(w in _WHO_WORDS or w.isdigit() for w in _words(name))


# The words of ``_WHO_WORDS`` that only an identifier has: "donor" alone may start any name.
_ID_WORDS = _WHO_WORDS - {
    "donor", "donors", "patient", "patients", "individual", "ind", "subject", "participant",
    "replicate", "rep", "sample", "samples", "orig", "ident"}


def _identifies(name: str) -> bool:
    """The name says who outright: only who-words (Donor, patient_sample) or an identifier word
    among others (donorID_unified, HTAN_Participant_ID). Not subject.cmv, DonorPool."""
    return _names_who(name) or any(w in _ID_WORDS for w in _words(name))


def _measured(s) -> bool:
    """A float column with non-whole values (a BMI, an age in years): a measurement."""
    if not pd.api.types.is_float_dtype(s):
        return False
    v = np.asarray(s, dtype=float)
    v = v[np.isfinite(v)]
    return bool(v.size) and not np.all(v == np.round(v))


# Fewer values than this and a column named for a sample, a replicate or orig.ident is more
# often a flag or a condition (orig_ident = CTRL / STIM, sample = tumour / normal) than the
# samples: it ranks after the other sample-named columns. Never applied to a column named
# for the person: two donors are two donors (review of v0.99: demoted, a 2-donor dataset
# lost its donor column to 60 libraries, to a per-cell barcode, and to its own donor x
# condition samples).
MIN_REPLICATE_VALUES = 3
# More distinct values than this share of the cells that have one (under 2 cells a value on
# average) and the column is per cell: a barcode or an index, whatever its name.
PER_CELL_SHARE = 0.5
# The limit of the checks that draw nothing side by side (the one-donor flag, the one-sample
# note): more groups than this are not samples to them (as the sex check, the QC report and
# label import take it).
MAX_SAMPLE_VALUES = 1000


def per_cell(n_values: int, n_cells: int) -> bool:
    """About a value per cell: more values than ``PER_CELL_SHARE`` of the cells that have one."""
    return n_values > PER_CELL_SHARE * n_cells


def donor_candidates(obs, exclude: Iterable[str] = ()) -> list[str]:
    """Donor-like obs columns with more than one value, best first (the module's rule): by
    name, per pattern the names that only say who (donor_id) before the rest; a column named
    for the person keeps that place whatever its number of values, and the sample-named
    ones with under ``MIN_REPLICATE_VALUES`` values go last. Attributes of the person or
    sample (``is_attribute_column``), measured values and per-cell columns (``per_cell``)
    never count."""
    skip = set(exclude)
    out: list[str] = []
    few: list[str] = []
    for pattern in DONOR_PATTERNS:
        person = pattern in PERSON_PATTERNS
        hits = [str(c) for c in obs.columns if pattern.search(str(c))]
        for name in sorted(hits, key=lambda n: not _names_who(n)):
            if name in skip or name in out or name in few or is_attribute_column(name):
                continue
            col = obs[name]
            n = col.nunique(dropna=True)
            if n > 1 and not _measured(col) and not per_cell(n, int(col.notna().sum())):
                (out if person or n >= MIN_REPLICATE_VALUES else few).append(name)
    return out + few


def person_columns(obs, exclude: Iterable[str] = (), sample_key: str | None = None) -> list[str]:
    """The columns that can name the people the samples (``sample_key``) came from, best first:
    the person-named ``donor_candidates``. When one of them, or ``sample_key`` itself, says who
    by an identifier (donor_id), those without one are left out: with donor_id there, subject.cmv
    (Positive / Negative) is what the donors are, and taken for the people it made 232 donors
    "2 people with many samples each" (pilot round 5)."""
    names = [c for c in donor_candidates(obs, exclude) if names_person(c) and c != sample_key]
    keyed = sample_key is not None and names_person(sample_key) and _identifies(sample_key)
    if keyed or any(_identifies(c) for c in names):
        names = [c for c in names if _identifies(c)]
    return names


FEW_DONORS = 3  # fewer on a side: the between-donor variance rests on one or two people
MAX_NAMED = 8  # donors named in a warning


def _differs_within(obs, frame: pd.DataFrame, cand: str, skip: set[str]) -> str | None:
    """A column (2-8 values) that is one value per sample but differs between one
    person's samples: what the person's samples are (a depot, a time point)."""
    rows = frame.index
    many = frame.drop_duplicates("s").groupby("d", observed=True)["s"].transform("size") > 1
    if not many.any():
        return None
    for col in obs.columns:
        name = str(col)
        if name in skip or name == cand:
            continue
        v = obs.loc[rows, col]
        if not 2 <= v.nunique(dropna=True) <= 8 or v.isna().any():
            continue
        f = pd.DataFrame({"s": frame["s"].to_numpy(), "d": frame["d"].to_numpy(),
                          "v": v.astype(str).to_numpy()})
        if (f.groupby("s", observed=True)["v"].nunique() > 1).any():
            continue  # varies within a sample: a per-cell column
        if (f.drop_duplicates("s").groupby("d", observed=True)["v"].nunique() > 1).any():
            return name
    return None


def repeated_donors(obs, sample_key: str, sides: Sequence, donor_key: str | None = None,
                    exclude: Iterable[str] = (), covariates: Iterable[str] = (),
                    unit: str = "side") -> dict | None:
    """When the replicates (``sample_key``, one per value per side) nest in a person
    column with more than one replicate for some person among the cells of ``sides``
    (boolean masks, one per side): ``{"donor_key", "n_samples", "n_donors", "donors":
    {donor: n replicates}, "within", "blocked", "message"}``. ``donor_key`` None tries
    ``person_columns``; None when there is none, or every person gives one replicate.

    The advice fits the design: ``within`` is set when some person has samples on both
    sides (the compared factor varies inside a person, as a depot does inside a mouse), so
    the person is blocked on, not pooled; ``blocked`` (``message`` None) when the person
    column is already in ``covariates``, which is that blocking. ``unit`` names what the
    sides are in the advice: "level" for a trend over ordered levels, "condition" for three or
    more conditions; "side" (two sides) keeps the two-group wording."""
    covs = set(covariates)
    if donor_key is not None:
        candidates = [donor_key] if donor_key != sample_key and donor_key in obs.columns else []
    else:
        candidates = person_columns(obs, set(exclude) | {sample_key}, sample_key)
        candidates.sort(key=lambda c: c not in covs)  # a blocked person column first
    if not candidates:
        return None
    in_any = np.zeros(len(obs), bool)
    side_of = np.full(len(obs), -1)
    for i, mask in enumerate(sides):
        m = np.asarray(mask, bool)
        side_of[m & ~in_any] = i
        in_any |= m
    sample = obs[sample_key].astype(str).where(obs[sample_key].notna())
    for cand in candidates:
        person = obs[cand].astype(str).where(obs[cand].notna())
        frame = pd.DataFrame({"s": sample.to_numpy(), "d": person.to_numpy(), "side": side_of},
                             index=obs.index)
        frame = frame[in_any].dropna()
        if frame.empty or (frame.groupby("s", observed=True)["d"].nunique() > 1).any():
            continue  # not nested: a sample with cells of several people (pooled) or no person
        # Distinct sample values per person: a donor used as its own replicate column on
        # both sides (paired) is one value, and pseudobulk already blocks on it.
        reps = frame.drop_duplicates("s")
        per = reps.groupby("d", observed=True).size()
        many = per[per > 1].sort_values(ascending=False)
        if many.empty:
            continue  # one sample per person here (a copy of the sample column, or truly one each)
        donors = {str(k): int(v) for k, v in many.items()}
        shown = ", ".join(f"{k}: {v}" for k, v in list(donors.items())[:MAX_NAMED])
        more = f" and {len(donors) - MAX_NAMED} more" if len(donors) > MAX_NAMED else ""
        both = reps.drop_duplicates(["d", "side"]).groupby("d", observed=True).size()
        n_within = int((both > 1).sum())
        out = {"donor_key": cand, "n_samples": int(len(reps)), "n_donors": int(per.size),
               "donors": donors, "within": n_within > 0, "n_within": n_within, "blocked": cand in covs}
        if cand in covs:
            out["message"] = None
            return out
        head = (f"Samples are not independent: {len(donors)} of {per.size} '{cand}' values give "
                f"more than one '{sample_key}' value here ({shown}{more}). Each sample is counted "
                "as an independent replicate, so p values are optimistic")
        if n_within:
            factor, where, summed = (
                ("The compared factor varies", "on both sides", "are summed per side and paired")
                if unit == "side" else
                (f"The {unit}s vary", f"on more than one {unit}", f"are then summed per {unit}"))
            out["message"] = (
                f"{head}. {factor} within '{cand}' ({n_within} of them have "
                f"samples {where}), so block on it: add '{cand}' as a covariate (each "
                f"one's samples are then compared within it), or use '{cand}' as the replicate "
                f"column (its cells {summed}).")
            return out
        other = _differs_within(obs, frame, cand, set(exclude) | {sample_key} | covs)
        if other:
            out["differs_by"] = other
            out["message"] = (
                f"{head}. A '{cand}' value's samples differ in '{other}': use '{cand}' as the "
                f"replicate column to count each one once (that pools its '{other}' levels), "
                f"or test within one '{other}' value.")
        else:
            out["message"] = (f"{head}; use '{cand}' as the replicate column to count each "
                              f"'{cand}' value once.")
        return out
    return None


def on_both_sides(obs, key: str, mask_a, mask_b, min_cells: int) -> list[str]:
    """The ``key`` values with at least ``min_cells`` cells on each side."""
    col = obs[key].astype(str).where(obs[key].notna())
    a = col[np.asarray(mask_a, bool)].value_counts()
    b = col[np.asarray(mask_b, bool)].value_counts()
    return sorted(set(a[a >= min_cells].index) & set(b[b >= min_cells].index))


def paired_subset(obs, key: str, shared: Sequence[str], mask, skip: set[str] | frozenset = frozenset(),
                  max_values: int = 20) -> tuple[str, str, int] | None:
    """A column with one value per donor (among the cells compared, ``mask``) whose value holds
    only donors on both sides, two or more: ``(column, value, donors)``, the value with most,
    or None. Restricting to it (within_column / within_value) makes the comparison paired:
    Reck 2025's kidney, disease = obstructive nephropathy (the 5 UUO donors)."""
    m = np.asarray(mask, bool)
    donors = obs[key][m].astype(str)
    both = set(map(str, shared))
    best = None
    for col in obs.columns:
        if col == key or col in skip:
            continue
        vals = obs[col][m]
        if vals.nunique(dropna=True) > max_values or pd.api.types.is_float_dtype(vals):
            continue
        frame = pd.DataFrame({"d": donors.to_numpy(), "v": vals.astype(str).where(vals.notna()).to_numpy()}).dropna()
        per = frame.groupby("d")["v"].nunique()
        if frame.empty or (per > 1).any():
            continue
        for value, ds in frame.drop_duplicates().groupby("v")["d"]:
            ds = set(ds)
            if len(ds) >= 2 and ds <= both and (best is None or len(ds) > best[2]):
                best = (str(col), str(value), len(ds))
    return best


def partly_paired(shared: Sequence[str], key: str, design: str,
                  subset: tuple[str, str, int] | None = None) -> str:
    """The warning for donors on both sides of an unpaired design (not every donor is), with
    how to compare only those donors (``subset``: ``paired_subset``'s column and value)."""
    shown = ", ".join(list(shared)[:MAX_NAMED]) + (" ..." if len(shared) > MAX_NAMED else "")
    listed = ", ".join(f"'{d}'" for d in shared)
    how = (f" Paired: restrict to them with within_column '{key}' and within_value [{listed}] "
           f"(replicate_key '{key}')")
    if subset:
        col, value, n = subset
        how += f", or with within_column '{col}' = '{value}' (its {n} donors are all on both sides)"
    return (f"{len(shared)} '{key}' value{'s are' if len(shared) != 1 else ' is'} on both sides "
            f"({shown}) but not every one, so the design cannot block on them ({design}): each "
            "one's two samples count as independent and p values are optimistic. Compare only the "
            f"donors on both sides, or keep one sample per donor.{how}: the design then blocks on "
            f"'{key}'.")


def few_donors(counts: dict[str, int], unit: str) -> str | None:
    """A warning when a side has fewer than FEW_DONORS (``counts``: side -> people)."""
    few = {k: n for k, n in counts.items() if n < FEW_DONORS}
    if not few:
        return None
    where = ", ".join(f"{k}: {n}" for k, n in few.items())
    return (f"Fewer than {FEW_DONORS} {unit} on a side ({where}): the variance between them rests "
            "on one or two people, so one unusual person can make or hide a difference.")


# A donor (or sample) with fewer cells than this share of the median one's: its shares and its
# pseudobulk rest on few cells, so they carry over sqrt(3) = 1.7 times a typical donor's sampling
# error, yet the test weighs it as one replicate like the rest. A third catches the Wilson 2022
# kidney's diabetic_5 (884 nuclei, 0.30 of the median donor's 2,996: 150 PT nuclei); the QC per
# sample table's few-cells flag (a tenth, ``qc_groups.FEW_CELLS_SHARE``) is about thresholds, not tests.
FEW_CELLS_SHARE = 1 / 3
MIN_DONORS_FOR_SIZE = 3  # a median of two says nothing about which is small


def few_cell_donors(sizes: dict[str, int], unit: str = "donor") -> str | None:
    """A caution naming the donors (``sizes``: donor -> cells in the comparison) with fewer
    than ``FEW_CELLS_SHARE`` of the median donor's cells, or None."""
    if len(sizes) < MIN_DONORS_FOR_SIZE:
        return None
    med = float(np.median(list(sizes.values())))
    few = sorted(((k, n) for k, n in sizes.items() if n < FEW_CELLS_SHARE * med), key=lambda kv: kv[1])
    if not few:
        return None
    shown = ", ".join(f"{k} ({n:,} cells)" for k, n in few[:MAX_NAMED]) + (" ..." if len(few) > MAX_NAMED else "")
    many = len(few) > 1
    return (f"{'These' if many else 'This'} {unit}{'s have' if many else ' has'} under a third of the median "
            f"{unit}'s {med:,.0f} cells: {shown}. {'Their' if many else 'Its'} numbers rest on few cells and "
            f"are noisier, yet {'each counts' if many else 'it counts'} as a full replicate; check that one "
            f"small {unit} does not drive a difference (leave it out and compare).")


def pick_donor(obs, candidates: Sequence[str], groups: Sequence) -> str | None:
    """The first candidate with at least 2 donors in every group (boolean masks
    over the cells), else the best-named one. A sample column that only repeats
    the condition has one value per group, so it loses to a real donor column."""
    for name in candidates:
        if all(obs[name][mask].nunique() >= 2 for mask in groups):
            return name
    return candidates[0] if candidates else None
