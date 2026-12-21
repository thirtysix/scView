"""A design blocked on the person is said as such, and the default says how to block
(core/composition.py, the DE trend route).

QA round 14 (a vaccine time course, samples = donor x visit): with covariates [donor_id] the
composition result said design "unpaired", pairing.paired false, while the same model run as
sample_key donor_id with paired true gave identical numbers and said "paired". And the default
("paired when every donor is in every condition") never fires when the sample column is donor x
visit, the case of every longitudinal study. Layout from tests/test_level_schedules.py."""

from __future__ import annotations

import numpy as np
import pytest

from scview.core.composition import composition_test
from tests.test_level_schedules import _obs

LATE = ["V4", "V5", "V6"]


def _late():
    obs = _obs()
    keep = obs["Visit"].isin(LATE).to_numpy()
    return obs.loc[keep].apply(lambda c: c.cat.remove_unused_categories())


def test_blocked_on_the_donor_is_labelled_and_matches_pairing_by_it():
    obs = _late()
    blocked = composition_test(obs, "Visit", "sample", "celltypes", conditions=LATE,
                               trend="linear+quadratic", covariates=["donor_id"])
    assert blocked.design == "blocked on donor_id"
    assert blocked.pairing["blocked_on"] == "donor_id" and blocked.pairing["paired"] is False
    assert blocked.to_dict()["design"] == "blocked on donor_id"
    by_donor = composition_test(obs, "Visit", "donor_id", "celltypes", conditions=LATE,
                                trend="linear+quadratic", paired=True)
    assert by_donor.design == "paired"
    a = {g.group: (g.stat, g.quad_stat) for g in blocked.groups}
    b = {g.group: (g.stat, g.quad_stat) for g in by_donor.groups}
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-9)
    assert not any(n.startswith("Not paired") for n in blocked.notes)


def test_a_covariate_that_is_not_the_person_keeps_unpaired():
    obs = _late()
    r = composition_test(obs, "Visit", "sample", "celltypes", conditions=LATE, covariates=["sex"])
    assert r.design == "unpaired" and "blocked_on" not in r.pairing


def test_the_default_says_how_to_block_on_the_donor():
    obs = _late()
    r = composition_test(obs, "Visit", "sample", "celltypes", conditions=LATE, trend="linear")
    assert r.design == "unpaired"
    note = [n for n in r.notes if n.startswith("Not paired")]
    assert len(note) == 1
    assert "each 'sample' value is on one level" in note[0]
    assert "nest in 'donor_id', which spans the levels (12 of 12 'donor_id' values" in note[0]
    assert "covariates: ['donor_id']" in note[0]
    two = composition_test(obs, "Visit", "sample", "celltypes", conditions=["V4", "V5"])
    assert any("spans the conditions" in n for n in two.notes)
    # stats unchanged by default: the same as asking for unpaired
    asked = composition_test(obs, "Visit", "sample", "celltypes", conditions=LATE, trend="linear",
                             paired=False)
    assert [g.stat for g in r.groups] == [g.stat for g in asked.groups]


def test_no_note_when_the_sample_is_the_donor():
    obs = _late()
    r = composition_test(obs, "Visit", "donor_id", "celltypes", conditions=LATE)
    assert r.design == "paired" and not any(n.startswith("Not paired") for n in r.notes)
    assert np.isfinite(r.groups[0].stat)
