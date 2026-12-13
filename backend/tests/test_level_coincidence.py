"""Site / batch columns that coincide with some of three or more levels
(core/confounding.py ``level_coincidence``, in ``technology_warnings``).

QA round 13 (six ordered severity levels over three centres): 8 of 9 asymptomatic donors
came from one centre and one centre had no healthy donor, and the six-level composition
test said nothing about the site. Same shape here, generic names."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scview.core import confounding
from scview.core.composition import composition_test

LEVELS = ["healthy", "asym", "mild", "moderate", "severe", "critical"]
# level -> donors per site (siteA, siteB, siteC)
LAYOUT = {"healthy": (6, 6, 0), "asym": (4, 1, 0), "mild": (3, 3, 2), "moderate": (3, 4, 2),
          "severe": (2, 3, 2), "critical": (2, 2, 2)}


def _obs(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for lv, per_site in LAYOUT.items():
        for site, n in zip(("siteA", "siteB", "siteC"), per_site):
            for _ in range(n):
                k += 1
                for _c in range(40):
                    rows.append((lv, f"donor{k}", site, "T" if rng.random() < 0.6 else "B",
                                 "female" if k % 2 else "male"))
    obs = pd.DataFrame(rows, columns=["status", "donor_id", "Site", "cell_type", "sex"])
    obs.index = [f"c{i}" for i in range(len(obs))]
    return obs.astype("category")


def _sides(obs):
    return {lv: (obs["status"] == lv).to_numpy() for lv in LEVELS}


def test_dominated_level_and_missing_value_named():
    obs = _obs()
    hits = confounding.level_coincidence(obs, _sides(obs), skip=["status"], sample_key="donor_id",
                                         what="composition")
    assert [h["column"] for h in hits] == ["Site"]
    h = hits[0]
    assert list(h["dominated"]) == ["asym"]
    assert h["dominated"]["asym"][:3] == ["siteA", 4, 5]
    assert h["missing"] == {"siteC": ["healthy", "asym"]}
    assert "asym: 4 of 5 'donor_id' values are 'siteA'" in h["message"]
    assert "no 'siteC' samples in healthy or asym" in h["message"]
    assert "a difference in composition along the levels" in h["message"]


def test_balanced_levels_say_nothing():
    obs = _obs()
    site = obs["donor_id"].cat.codes.map(lambda c: f"site{'ABC'[c % 3]}")
    obs["Site"] = pd.Categorical(site.to_numpy())
    assert confounding.level_coincidence(obs, _sides(obs), skip=["status"], sample_key="donor_id") == []


def test_two_sides_and_no_sample_key_are_not_this_check():
    obs = _obs()
    two = {k: v for k, v in _sides(obs).items() if k in ("healthy", "mild")}
    assert confounding.level_coincidence(obs, two, sample_key="donor_id") == []
    assert confounding.level_coincidence(obs, _sides(obs), sample_key=None) == []


def test_six_level_composition_warns_and_the_covariate_quiets_it():
    obs = _obs()
    r = composition_test(obs, "status", "donor_id", "cell_type", conditions=LEVELS, trend="linear")
    site = [w for w in r.warnings if w.startswith("'Site' and the levels coincide")]
    assert len(site) == 1 and "asym: 4 of 5" in site[0]
    f = composition_test(obs, "status", "donor_id", "cell_type", conditions=LEVELS)  # the F test too
    assert any(w.startswith("'Site' and the levels coincide") for w in f.warnings)
    adj = composition_test(obs, "status", "donor_id", "cell_type", conditions=LEVELS, trend="linear",
                           covariates=["Site"])
    assert not any("'Site'" in w for w in adj.warnings)
    assert adj.covariates == ["Site"]


def test_trend_wording_for_genes():
    obs = _obs()
    out = confounding.technology_warnings(obs, _sides(obs), skip=["status"], sample_key="donor_id",
                                          what="trend")
    assert any("a gene's trend along the levels is then partly a 'Site' difference" in w for w in out)
