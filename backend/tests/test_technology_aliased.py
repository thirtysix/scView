"""A technology that lines up with the compared groups exactly (QA round 11, PSC liver: every
normal donor 10x 5' v1 with enzymatic dissociation, every PSC donor 5' v2 with added mechanical
dissociation). Cell-level DE and composition advised an 'assay' covariate that the same tools
refuse as confounded, and pseudobulk DE and per-donor values said nothing. Every route now
says the same thing (core/confounding.py technology_warnings): the comparison cannot separate
them, with no covariate or leave-out advice."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scview.api.v1.de import differential_expression_compare
from scview.core import donor_expression as dx
from scview.core import milo
from scview.core.composition import composition_test
from scview.core.confounding import aliased_columns, technology_warnings
from tests.test_milo import synthetic
from tests.test_pseudobulk_covariates import _req
from tests.test_pseudobulk_voom import _DM, _counts

PSC = [f"p{i}" for i in range(4)]
NORMAL = [f"n{i}" for i in range(4)]
LINES_UP = "lines up with the compared groups"


def _liver(a):
    """CELLxGENE-shaped design columns on ``a`` (A = PSC, B = normal)."""
    psc = (a.obs["cond"] == "A").to_numpy()
    a.obs["assay"] = pd.Categorical(np.where(psc, "10x 5' v2", "10x 5' v1"))
    a.obs["assay_ontology_term_id"] = pd.Categorical(np.where(psc, "EFO:0009900", "EFO:0011025"))
    a.obs["suspension_derivation_process"] = pd.Categorical(
        np.where(psc, "enzymatic dissociation,mechanical dissociation", "enzymatic dissociation"))
    a.obs["sequencing_platform"] = pd.Categorical(np.where(psc, "unknown", "Illumina HiSeq 2500"))
    # Listed first in CELLxGENE files: the technology still leads the warning.
    a.obs["donor_living_at_sample_collection"] = pd.Categorical(np.where(psc, "True", "False"))
    a.obs = a.obs[["donor_living_at_sample_collection", *a.obs.columns[:-1]]]
    return a


def _sides(obs):
    return {"A": (obs["cond"] == "A").to_numpy(), "B": (obs["cond"] == "B").to_numpy()}


def test_aliased_columns_and_one_message():
    a = _liver(_counts(PSC, NORMAL, seed=3))
    hits = aliased_columns(a.obs, _sides(a.obs), skip=["cond"])
    # The term-id twin is not said twice; an 'unknown' platform on one side says nothing.
    assert [h["column"] for h in hits] == ["assay", "donor_living_at_sample_collection",
                                           "suspension_derivation_process"]
    assert hits[0]["values"] == {"A": ["10x 5' v2"], "B": ["10x 5' v1"]}
    w = technology_warnings(a.obs, _sides(a.obs), skip=["cond"], sample_key="donor")
    assert len(w) == 1
    assert w[0].startswith("'assay' lines up with the compared groups ('10x 5' v2' only in A; "
                           "'10x 5' v1' only in B), and so do 'donor_living_at_sample_collection' and "
                           "'suspension_derivation_process'.")
    assert "cannot separate" in w[0]
    assert "Add 'assay' as a covariate" not in w[0] and "leave those samples out" not in w[0]


def test_crossed_or_one_sided_technology_is_not_aliased():
    a = _counts(PSC, NORMAL, seed=3)
    # p0 shares the normal side's chemistry: separable, the one-sided value is said as before.
    a.obs["assay"] = pd.Categorical(np.where(a.obs["donor"].isin(PSC[1:]), "5p v2", "5p v1"))
    assert aliased_columns(a.obs, _sides(a.obs), skip=["cond"]) == []
    w = technology_warnings(a.obs, _sides(a.obs), skip=["cond"], sample_key="donor")
    assert len(w) == 1 and "'assay' value '5p v2' is only in A" in w[0]
    # Two chemistries on one side, one on the other, none shared: still aliased.
    a.obs["assay"] = pd.Categorical(np.where(a.obs["donor"].isin(["p0", "p1"]), "3p v3",
                                             np.where(a.obs["cond"] == "A", "5p v2", "5p v1")))
    hit = aliased_columns(a.obs, _sides(a.obs), skip=["cond"])
    assert hit and hit[0]["values"] == {"A": ["3p v3", "5p v2"], "B": ["5p v1"]}


@pytest.mark.asyncio
async def test_cell_level_and_pseudobulk_de_say_the_same():
    a = _liver(_counts(PSC, NORMAL, seed=5))
    cell = await differential_expression_compare("x", _req(method="wilcoxon"), _DM(a))
    pb = await differential_expression_compare("x", _req(), _DM(a))
    for res in (cell, pb):
        assert len(res.technology_warnings) == 1, res.technology_warnings
        assert LINES_UP in res.technology_warnings[0]
        assert "as a covariate" not in res.technology_warnings[0]


def test_composition_says_it_without_covariate_advice():
    rows = []
    for d in PSC + NORMAL:
        for i in range(60):
            psc = d in PSC
            rows.append({"donor": d, "cond": "PSC" if psc else "normal",
                         "assay": "10x 5' v2" if psc else "10x 5' v1",
                         "group": "Kupffer" if i % (4 if psc else 2) == 0 else "Monocyte"})
    obs = pd.DataFrame(rows)
    obs.index = obs.index.astype(str)
    r = composition_test(obs, "cond", "donor", "group")
    lines = [w for w in r.warnings if LINES_UP in w]
    assert len(lines) == 1 and "a difference in composition is equally a difference in 'assay'." in lines[0]
    assert not any("'assay' as a covariate" in w for w in r.warnings)


def test_per_donor_values_say_it():
    a = _liver(_counts(PSC, NORMAL, seed=6))
    a.obs["cell_type"] = pd.Categorical(["Kupffer"] * a.n_obs)
    r = dx.per_donor_expression(a, "G0", "cell_type", sample_key="donor", condition_key="cond")
    w = r["technology_warnings"]
    assert len(w) == 1 and LINES_UP in w[0] and "difference between the donors' values" in w[0]
    # Without a condition there is nothing to line up with.
    r = dx.per_donor_expression(a, "G0", "cell_type", sample_key="donor")
    assert r["technology_warnings"] == []


def test_milo_says_it():
    a = synthetic()
    a.obs["assay"] = pd.Categorical(np.where(a.obs["cond"] == "A", "5p v2", "5p v1"))
    p = milo.plan(a, "cond", "donor")
    assert any(LINES_UP in w for w in p.warnings)
