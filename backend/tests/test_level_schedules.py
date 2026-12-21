"""Levels that only some groups of donors were sampled on (core/confounding.py
``level_coincidence``): the column that explains the gaps is named, the columns nested in it
are folded in, and the advice can be followed.

QA round 14 (a vaccine time course): 3 vaccineA donors sampled at V1, V2, V3; 12 vaccineB /
vaccineC donors at V1, V2, V4, V5, V6; samples = donor x visit; hashing pools nested in donors,
libraries nested in pools (each sample's cells spread over its pool's libraries). The six-level
composition test said the gaps for 'library', all 29 values one by one in 1,770 characters, and
advised adding 'library' as a covariate (it varies within a sample, so that is refused), while
the gaps follow from 'Vaccine'. Same layout here, generic names."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scview.core import confounding
from scview.core.composition import CompositionError, composition_test

LEVELS = ["V1", "V2", "V3", "V4", "V5", "V6"]
SCHEDULE = {"vaccineA": ["V1", "V2", "V3"], "vaccineB": ["V1", "V2", "V4", "V5", "V6"],
            "vaccineC": ["V1", "V2", "V4", "V5", "V6"]}
DONORS = {"vaccineA": 3, "vaccineB": 6, "vaccineC": 6}


def _obs(seed: int = 0, cells: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for vaccine, n in DONORS.items():
        for i in range(n):
            k += 1
            donor = f"donor{k}"
            # vaccineA: a pool per donor; vaccineB/C: two donors per pool, vaccinated alike
            pool = f"pool{vaccine[-1]}{i if vaccine == 'vaccineA' else i // 2}"
            libraries = [f"{pool}-lib{j}" for j in (1, 2, 3)]
            for visit in SCHEDULE[vaccine]:
                bump = 0.25 if visit in ("V2", "V5") else 0.0
                for c in range(cells):
                    rows.append((visit, donor, f"{donor}|{visit}", vaccine, pool, libraries[c % 3],
                                 "mono" if rng.random() < 0.2 + bump else rng.choice(["T", "B", "NK"]),
                                 "female" if k % 3 else "male"))
    obs = pd.DataFrame(rows, columns=["Visit", "donor_id", "sample", "Vaccine", "pool", "library",
                                      "celltypes", "sex"])
    obs.index = [f"c{i}" for i in range(len(obs))]
    return obs.astype("category")


def _sides(obs, levels=LEVELS):
    return {lv: (obs["Visit"] == lv).to_numpy() for lv in levels}


def test_the_column_that_explains_the_gaps_is_named_and_the_nested_ones_folded():
    obs = _obs()
    hits = confounding.level_coincidence(obs, _sides(obs), skip=["Visit", "celltypes"],
                                         sample_key="sample", what="composition")
    assert [h["column"] for h in hits] == ["Vaccine"]
    h = hits[0]
    assert h["missing"] == {"vaccineA": ["V4", "V5", "V6"], "vaccineB": ["V3"], "vaccineC": ["V3"]}
    assert set(h["explains"]) == {"library"}
    assert h["shared_levels"] == ["V1", "V2"]
    msg = h["message"]
    assert "no 'vaccineB' or 'vaccineC' samples in V3" in msg
    assert "no 'vaccineA' samples in V4, V5 or V6" in msg
    assert "'library' has gaps at the same levels, which follow from 'Vaccine'" in msg
    assert "test only the levels every 'Vaccine' value has (V1 and V2)" in msg
    assert "Add 'library'" not in msg and "lib1" not in msg
    # donors are sampled on several visits and each has one vaccine: blocking on the donor holds it
    assert "A 'Vaccine' covariate adds nothing once the design blocks on 'donor_id'" in msg
    assert len(msg) < 700


def test_cross_sectional_gaps_offer_the_covariate_first():
    obs = _obs()
    obs["sample"] = obs["sample"].astype(str)  # every sample its own person: no donor column
    obs = obs.drop(columns=["donor_id"]).astype("category")
    h = confounding.level_coincidence(obs, _sides(obs), skip=["Visit", "celltypes"],
                                      sample_key="sample")[0]
    assert h["column"] == "Vaccine" and "Add 'Vaccine' as a covariate (it can be fitted" in h["message"]


def test_without_the_explaining_column_the_listing_is_capped_and_no_covariate_advice():
    obs = _obs().drop(columns=["Vaccine"])
    hits = confounding.level_coincidence(obs, _sides(obs), skip=["Visit", "celltypes"],
                                         sample_key="sample", what="composition")
    assert [h["column"] for h in hits] == ["library"]
    msg = hits[0]["message"]
    # 12 vaccineB/C pools x 3 libraries miss V3; 3 vaccineA pools x 3 miss V4-V6
    assert "no samples of 18 'library' values in V3 (" in msg and "and 15 more)" in msg
    assert "no samples of 9 'library' values in V4, V5 or V6" in msg
    assert msg.count("-lib") == 6
    # 'library' varies within a sample: a covariate of it is refused, so it is not advised
    assert "covariate" not in msg
    assert len(msg) < 700


def test_six_level_composition_names_vaccine_and_says_it_once():
    obs = _obs()
    r = composition_test(obs, "Visit", "sample", "celltypes", conditions=LEVELS)
    level = [w for w in r.warnings if "and the levels coincide" in w]
    assert len(level) == 1 and level[0].startswith("'Vaccine' and the levels coincide")
    trend = composition_test(obs, "Visit", "sample", "celltypes", conditions=["V4", "V5", "V6"],
                             trend="linear")
    assert not any("and the levels coincide" in w for w in trend.warnings)  # one schedule only


def test_a_grouping_that_varies_within_the_donor_is_not_a_coincidence():
    obs = _obs()
    obs["dose"] = pd.Categorical(np.where(obs["Visit"].isin(["V4", "V5", "V6"]), "dose2", "dose1"))
    hits = confounding.level_coincidence(obs, _sides(obs), skip=["Visit", "celltypes"],
                                         sample_key="sample", what="composition")
    assert "dose" not in {h["column"] for h in hits}
    assert "dose" not in hits[0]["explains"]


def test_a_chance_gap_in_a_donor_attribute_is_not_said():
    obs = _obs()
    # one vaccineB donor is the only 'smoker': missing V3 (3 samples) is likely by chance
    smoker = np.where(obs["donor_id"] == "donor4", "yes", "no")
    obs["smoker"] = pd.Categorical(smoker)
    obs = obs.drop(columns=["Vaccine", "library", "pool"])
    assert confounding.level_coincidence(obs, _sides(obs), skip=["Visit", "celltypes"],
                                         sample_key="sample") == []


def test_trend_wording_for_genes():
    obs = _obs()
    out = confounding.technology_warnings(obs, _sides(obs), skip=["Visit", "celltypes"],
                                          sample_key="sample", what="trend")
    hit = [w for w in out if "and the levels coincide" in w]
    assert len(hit) == 1 and "a gene's trend along the levels is then partly a 'Vaccine' difference" in hit[0]


def test_vaccine_as_a_covariate_quiets_it():
    obs = _obs()
    r = composition_test(obs, "Visit", "sample", "celltypes", conditions=LEVELS, covariates=["Vaccine"])
    assert not any("'Vaccine' and the levels" in w for w in r.warnings)
    with pytest.raises(CompositionError, match="varies within a sample"):
        composition_test(obs, "Visit", "sample", "celltypes", conditions=LEVELS, covariates=["library"])


async def test_de_trend_route_says_vaccine_once():
    """The same check in a pseudobulk trend (api/v1/de.py ``/de/trend``), blocked on the donor."""
    import anndata as ad
    import scipy.sparse as sp

    from scview.api.v1.de import DETrendRequest, differential_expression_trend
    from tests.test_de_trend_api import _DM

    obs = _obs(cells=30)
    rng = np.random.default_rng(3)
    a = ad.AnnData(X=sp.csr_matrix(rng.poisson(3.0, (len(obs), 30)).astype(np.float32)), obs=obs)
    a.var_names = [f"G{i}" for i in range(30)]
    req = DETrendRequest(split_by="Visit", levels=LEVELS, replicate_key="sample", covariates=["donor_id"])
    r = await differential_expression_trend("x", req, _DM(a))
    hit = [w for w in r.technology_warnings if "and the levels coincide" in w]
    assert len(hit) == 1 and hit[0].startswith("'Vaccine' and the levels coincide")
    assert "a gene's trend along the levels" in hit[0] and "Add 'library'" not in hit[0]
    assert r.trend["blocked_on"] == "donor_id"
