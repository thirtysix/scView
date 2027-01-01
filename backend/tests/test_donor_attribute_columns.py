"""Donor attribute columns are not the person (QA round 11, PSC liver): CELLxGENE adds
donor_age, donor_cause_of_death, donor_living_at_sample_collection, sample_preservation_method
to every Discover dataset. With donor_id as the replicate column, the repeated-donor warning
took donor_age as the person ("use 'donor_age' as the replicate column", "Fewer than 3
'donor_age' values on a side"), which would pool unrelated people of one age bin."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scview.core import replicates
from scview.core.composition import composition_test
from scview.core.learned_gate import pick_sample_column
from scview.core.replicates import donor_candidates, is_attribute_column, repeated_donors
from scview.core.selection_facts import composition_columns

# Shared with the frontend's lib/de.test.ts: both sides read the one list.
NAMES = json.loads((Path(__file__).parent / "fixtures" / "replicate_column_names.json").read_text())


@pytest.mark.parametrize("name", NAMES["attribute"])
def test_attribute_names(name):
    assert is_attribute_column(name)


@pytest.mark.parametrize("name", NAMES["person"])
def test_person_names(name):
    assert not is_attribute_column(name)


def _liver(seed: int = 0) -> pd.DataFrame:
    """CELLxGENE-shaped obs: 6 normal and 8 disease donors, one library each, donor_age
    bins shared by several donors, attributes listed BEFORE donor_id."""
    rng = np.random.default_rng(seed)
    donors = [f"N{i}" for i in range(6)] + [f"D{i}" for i in range(8)]
    ages = ["<30", "<30", "30-60", "30-60", "30-60", "30-60"] + [">0"] * 6 + ["30-60", ">60"]
    rows = []
    for d, age in zip(donors, ages):
        for _ in range(60):
            rows.append({
                "donor_age": age, "donor_cause_of_death": "Head Injury" if d[0] == "N" else "unknown",
                "donor_living_at_sample_collection": d[0] == "D",
                "sample_preservation_method": "fresh" if d in ("N0", "N1") else "frozen",
                "donor_BMI": 21.5 + int(d[1]) * 1.3,
                "donor_id": d, "disease": "normal" if d[0] == "N" else "PSC",
                "cell_type": rng.choice(["Kupffer", "Monocyte", "LAM"], p=[0.4, 0.4, 0.2]),
            })
    obs = pd.DataFrame(rows)
    for c in obs.columns:
        if obs[c].dtype == object:
            obs[c] = obs[c].astype("category")
    obs.index = [f"c{i}" for i in range(len(obs))]
    return obs


def test_donor_id_wins_and_attributes_never_count():
    obs = _liver()
    assert donor_candidates(obs) == ["donor_id"]
    # Even listed first, an attribute is not a candidate; a measured BMI never is.
    assert "donor_BMI" not in donor_candidates(obs.assign(donor_BMI=obs["donor_BMI"].astype(float)))
    # The person columns of the repeated-donor check: nothing once donor_id is the sample.
    sides = [(obs["disease"] == "normal").to_numpy(), (obs["disease"] == "PSC").to_numpy()]
    assert repeated_donors(obs, "donor_id", sides) is None
    # Selection facts and learned gates name the sample by the same rule.
    assert "donor_age" not in composition_columns(obs)
    assert pick_sample_column(obs) == "donor_id"


def test_id_named_column_beats_a_bare_match_of_its_pattern():
    obs = pd.DataFrame({"donor_split": list("aabb") * 5, "donor_id": list("abcd") * 5})
    assert donor_candidates(obs)[0] == "donor_id"
    # A name with no attribute word stays a candidate, after the id-named one.
    assert donor_candidates(obs) == ["donor_id", "donor_split"]


def test_composition_without_donor_key_says_nothing_about_donor_age():
    obs = _liver()
    res = composition_test(obs, "disease", "donor_id", "cell_type", conditions=["normal", "PSC"])
    assert not any("donor_age" in w for w in res.warnings)
    assert res.repeated_donors is None


def test_kang_names_keep_their_donor():
    # Kang 2018: Donor (8 people) beats orig_ident (CTRL/STIM).
    obs = pd.DataFrame({"orig_ident": ["CTRL", "STIM"] * 8, "stim": ["CTRL", "STIM"] * 8,
                        "Donor": [f"d{i}" for i in range(8) for _ in range(2)]})
    assert donor_candidates(obs) == ["Donor", "orig_ident"]
    assert replicates.PERSON_PATTERNS[0].search("Donor")


# --- the one ranking (QA round 13): a 2-value Resample flag was taken as the donors ----------


def _obs_of(columns: list[list], n_cells: int | None = None) -> pd.DataFrame:
    """One categorical column per [name, distinct values], the values cycled over the rows
    (``n_cells`` of them; unsaid, several cells for every value)."""
    n = n_cells or 4 * max(k for _, k in columns) + 6
    return pd.DataFrame({name: pd.Categorical([f"{name}_{i % k}" for i in range(n)]) for name, k in columns})


@pytest.mark.parametrize("case", NAMES["picks"], ids=[c["case"][:60] for c in NAMES["picks"]])
def test_shared_picks(case):
    """The ranking on the shared cases (the frontend's suggestReplicateColumn takes the same pick)."""
    ranked = donor_candidates(_obs_of(case["columns"], case.get("n_cells")))
    assert ranked == case["ranked"]
    assert (ranked[0] if ranked else "") == case["pick"]


def test_a_resample_flag_is_never_the_sample_whatever_reads_it():
    obs = _obs_of([["Resample", 2], ["sample_id", 48], ["donor_id", 40], ["Site", 3]])
    assert is_attribute_column("Resample") and not is_attribute_column("resample_id")
    assert donor_candidates(obs) == ["donor_id", "sample_id"]
    # Selection facts and learned gates take the ranking's first, not their own regex.
    assert pick_sample_column(obs) == "donor_id"
    cols = composition_columns(obs)
    assert "donor_id" in cols and "Resample" not in cols and "sample_id" not in cols


def test_few_values_only_reorder_the_sample_named_columns():
    """Two values under a sample-like name are a flag or a condition more often than two samples
    (sample = tumour / normal beside 12 orig.idents). Under a person's name they are two donors,
    and the donor is the unit: nothing sample-named goes before it."""
    assert donor_candidates(_obs_of([["sample", 2], ["orig.ident", 12]])) == ["orig.ident", "sample"]
    assert donor_candidates(_obs_of([["replicate", 2], ["sample", 8]])) == ["sample", "replicate"]
    assert donor_candidates(_obs_of([["donor", 2], ["sample", 2]])) == ["donor", "sample"]
    for person in ("donor", "patient", "individual", "ind", "subject_id", "participant"):
        obs = _obs_of([["library_sample", 60], ["orig.ident", 12], [person, 2]])
        assert donor_candidates(obs) == [person, "library_sample", "orig.ident"], person


def _two_donor_design(paired: bool) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Two donors, two conditions, a sample per donor x condition (``paired``), or a donor per
    condition with two samples each."""
    n = 80
    cond = np.repeat(["ctrl", "treated"], n // 2)
    donor = np.tile(["D1", "D2"], n // 2) if paired else np.where(cond == "ctrl", "D1", "D2")
    rep = np.tile(np.repeat(["a", "b"], 2), n // 4)
    sample = [f"{d}_{c}" for d, c in zip(donor, cond)] if paired else [f"{d}_{r}" for d, r in zip(donor, rep)]
    obs = pd.DataFrame({"sample": sample, "condition": cond, "donor": donor})
    return obs, [(cond == v) for v in ("treated", "ctrl")]


def test_two_donors_with_a_sample_each_per_condition_are_keyed_by_the_donor():
    """Review of v0.99: with `donor` (2) and `sample` (donor x condition, 4) the 2-value donor
    column was ranked after the 4 samples, so DE, composition, Milo, the planner and the per-donor
    plots keyed a paired comparison by the sample. The donor is the unit."""
    from scview.api.v1.de import _detect_replicate_key

    obs, sides = _two_donor_design(paired=True)
    assert obs["donor"].nunique() == 2 and obs["sample"].nunique() == 4
    assert donor_candidates(obs, {"condition"}) == ["donor", "sample"]
    assert replicates.pick_donor(obs, donor_candidates(obs, {"condition"}), sides) == "donor"
    assert _detect_replicate_key(obs, {"condition"}) == "donor"
    assert _detect_replicate_key(obs, {"condition"}, *sides) == "donor"
    # A donor per condition, two samples each: no replicates among the donors, so the samples are
    # taken (as before), and the repeated-donor warning says they are not independent.
    obs, sides = _two_donor_design(paired=False)
    assert _detect_replicate_key(obs, {"condition"}, *sides) == "sample"
    assert repeated_donors(obs, "sample", sides)["donor_key"] == "donor"


def test_a_column_with_about_a_value_per_cell_is_never_a_candidate():
    """A barcode named like a sample (sample_barcode, sample_index) is per cell. No reader may
    take it for the samples, with or without a limit of its own."""
    n = 600
    obs = pd.DataFrame({"sample_barcode": [f"AAAC{i:05d}-1" for i in range(n)],
                        "donor": np.tile(["D1", "D2"], n // 2),
                        "condition": np.repeat(["ctrl", "treated"], n // 2)})
    assert donor_candidates(obs) == ["donor"]
    sides = [(obs["condition"] == v).to_numpy() for v in ("treated", "ctrl")]
    assert replicates.pick_donor(obs, donor_candidates(obs), sides) == "donor"
    assert pick_sample_column(obs) == "donor"
    assert donor_candidates(obs.drop(columns="donor")) == []
    assert pick_sample_column(obs.drop(columns="donor")) is None
    # Nearly per cell counts too; a sample of two cells each does not (tiny pilots, plates).
    obs["sample_index"] = [f"i{i * 3 // 4}" for i in range(n)]  # 450 values over 600 cells
    obs["sample_well"] = [f"w{i // 2}" for i in range(n)]  # 300 values, 2 cells each
    assert donor_candidates(obs) == ["donor", "sample_well"]
    # Values on a few cells only, each its own: per cell among the cells that have one.
    obs["sample_note"] = pd.Series([f"n{i}" if i < 20 else None for i in range(n)], dtype=object)
    assert "sample_note" not in donor_candidates(obs)


# --- who the people behind the samples are (pilot round 5) -----------------------------------


def _donors_with(**columns) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """12 donors, 6 per condition, 10 cells each; ``columns`` maps a name to donor index -> value."""
    donor = np.repeat(np.arange(12), 10)
    obs = pd.DataFrame({"donor_id": [f"D{d}" for d in donor],
                        "disease": np.where(donor < 6, "normal", "infection"),
                        **{k.replace("__", "."): [f(d) for d in donor] for k, f in columns.items()}})
    return obs, [(obs["disease"] == v).to_numpy() for v in ("normal", "infection")]


@pytest.mark.parametrize("name", ["subject.cmv", "donor_category", "DonorPool", "donor_xyz", "scvi_leiden_donorassay_full"])
def test_what_the_donors_are_is_never_who_they_are(name):
    """A grouping of the donors, named for the donor by a word no list holds (donor_xyz): with
    donor_id as the sample it was taken for the person ("use 'subject.cmv' as the replicate column")."""
    obs, sides = _donors_with(**{name: lambda d: "AB"[d % 2]})
    assert repeated_donors(obs, "donor_id", sides) is None
    assert replicates.person_columns(obs, sample_key="donor_id") == []
    # Keyed by a sample column: donor_id is judged (one sample each), and nothing after it.
    obs["sample_id"] = "s_" + obs["donor_id"]
    assert replicates.person_columns(obs, sample_key="sample_id") == ["donor_id"]
    assert repeated_donors(obs, "sample_id", sides) is None


def test_a_second_identifier_of_the_person_still_counts():
    """donorID_unified (169 people) beside donor_id (195): the same people under two ids, truly repeated."""
    obs, sides = _donors_with(donorID_unified=lambda d: f"U{d // 2}")
    rep = repeated_donors(obs, "donor_id", sides)
    assert rep["donor_key"] == "donorID_unified" and rep["n_donors"] == 6


def test_a_person_column_without_an_identifier_counts_when_it_is_the_only_one():
    obs, sides = _donors_with(donor_xyz=lambda d: f"P{d // 2}")
    obs = obs.rename(columns={"donor_id": "sample_id"})
    assert replicates.person_columns(obs, sample_key="sample_id") == ["donor_xyz"]
    assert repeated_donors(obs, "sample_id", sides)["donor_key"] == "donor_xyz"
    # An explicit donor_key is the user's word, whatever its name.
    obs, sides = _donors_with(subject__cmv=lambda d: "AB"[d % 2])
    assert repeated_donors(obs, "donor_id", sides, donor_key="subject.cmv")["donor_key"] == "subject.cmv"


def test_samples_per_person_are_not_counted_by_an_attribute():
    """The coincidence check reads the person of each sample by the same rule."""
    from scview.core.confounding import _person_of

    obs, _ = _donors_with(DonorPool=lambda d: "AB"[d % 2])
    obs["sample_id"] = [f"s{i % 7}" for i in range(len(obs))]  # pooled: no donor nests the samples
    obs["DonorPool"] = obs["sample_id"].map(lambda s: "AB"[int(s[1]) % 2])
    codes, _names = pd.factorize(obs["sample_id"])
    got = _person_of(obs, np.arange(len(obs)), codes, np.arange(7), "sample_id", {"sample_id"})
    assert got == (None, None)
