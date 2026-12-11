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


def _obs_of(columns: list[list]) -> pd.DataFrame:
    """One categorical column per [name, distinct values], the values cycled over the rows."""
    n = 2 * max(k for _, k in columns) + 6
    return pd.DataFrame({name: pd.Categorical([f"{name}_{i % k}" for i in range(n)]) for name, k in columns})


@pytest.mark.parametrize("case", NAMES["picks"], ids=[c["case"][:60] for c in NAMES["picks"]])
def test_shared_picks(case):
    """The ranking on the shared cases (the frontend's suggestReplicateColumn takes the same pick)."""
    ranked = donor_candidates(_obs_of(case["columns"]))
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


def test_few_values_rank_last_but_still_stand_alone():
    many = _obs_of([["sample", 2], ["orig.ident", 12]])
    assert donor_candidates(many) == ["orig.ident", "sample"]
    assert donor_candidates(_obs_of([["donor", 2], ["sample", 2]])) == ["donor", "sample"]
    # pick_donor still wants replicates in every group: a 3-value sample column that repeats the
    # condition loses to the two donors each condition has.
    obs = pd.DataFrame({"orig.ident": list("aabbcc") * 4, "condition": list("aabbcc") * 4,
                        "donor": ["d1", "d2"] * 12})
    assert donor_candidates(obs) == ["orig.ident", "donor"]
    masks = [(obs["condition"] == v).to_numpy() for v in "abc"]
    assert replicates.pick_donor(obs, donor_candidates(obs), masks) == "donor"
