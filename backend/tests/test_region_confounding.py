"""A region or tissue that lines up with the compared groups (QA round 12, a fetal brain atlas:
every donor with ganglionic-eminence samples was male, so pseudobulk female vs male called the
GE genes DLX2/DLX5/ASCL1 "male" genes, with no word of the tissue). The technology check
(core/confounding.py technology_warnings) now covers region / tissue columns with the same
aliased and one-sided rules. And a comparison of sex itself no longer carries the empty "every
difference here is also a sex difference" warning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scview.api.v1.de import differential_expression_compare
from scview.core import donor_expression as dx
from scview.core.composition import composition_test
from scview.core.confounding import is_region_column, region_warnings, technology_warnings
from scview.core.sex_check import compares_sex
from tests.test_pseudobulk_covariates import _req
from tests.test_pseudobulk_voom import _DM, _counts

MALE = [f"m{i}" for i in range(6)]
FEMALE = [f"f{i}" for i in range(6)]
REGION = "region or tissue difference"


def _atlas(ge_donors, seed=3):
    """A = male, B = female donors, 30 cells each; ``ge_donors`` have half their cells from the
    ganglionic eminence, the rest of the cells are cortex."""
    a = _counts(MALE, FEMALE, seed=seed)
    a.obs["sex"] = pd.Categorical(np.where(a.obs["cond"] == "A", "male", "female"))
    half = a.obs.groupby("donor", observed=True).cumcount().to_numpy() < 15
    ge = a.obs["donor"].isin(ge_donors).to_numpy() & half
    a.obs["tissue"] = pd.Categorical(np.where(ge, "ganglionic eminence", "cortex"))
    return a


def _sides(obs, col="cond", a="A", b="B"):
    return {a: (obs[col] == a).to_numpy(), b: (obs[col] == b).to_numpy()}


def test_region_columns_by_name():
    for name in ("tissue", "tissue_ontology_term_id", "brain_region", "anatomical_site", "tissue_type",
                 "organ", "BiopsySite", "dissection"):
        assert is_region_column(name), name
    # Visium's flag, the species, the person's own attributes, technologies and batches are not.
    for name in ("in_tissue", "organism", "donor_region", "patient_site", "assay", "library", "cell_type"):
        assert not is_region_column(name), name


def test_region_on_one_side_names_the_value_side_and_donors():
    a = _atlas(MALE[:4])
    w = region_warnings(a.obs, _sides(a.obs, "sex", "male", "female"), skip=["sex"], sample_key="donor",
                        what="pseudobulk")
    assert len(w) == 1, w
    assert w[0].startswith("'tissue' value 'ganglionic eminence' is only in male (33% of its cells, "
                           "from 4 of its 6 'donor' values)")
    assert REGION in w[0] and "compare within one 'tissue' value" in w[0]


def test_a_site_that_is_a_centre_is_not_called_a_region_or_tissue():
    """QA round 13: a COVID-19 cohort's 'Site' (hospitals and a lab) was "a region or tissue difference".
    A name with a body word keeps that wording; a bare site or a centre is said by what it is."""
    from scview.core.confounding import place_difference

    a = _atlas(MALE[:4])
    a.obs["Site"] = a.obs["tissue"].cat.rename_categories({"ganglionic eminence": "centreA", "cortex": "centreB"})
    a.obs = a.obs.drop(columns=["tissue"])
    w = region_warnings(a.obs, _sides(a.obs, "sex", "male", "female"), skip=["sex"], sample_key="donor",
                        what="pseudobulk")
    assert len(w) == 1 and REGION not in w[0], w
    assert "may be a 'Site' difference ('centreA' vs other 'Site')" in w[0]
    for name in ("tissue", "BiopsySite", "anatomical_site", "brain_region", "body_site", "tissue_ontology_term_id"):
        assert place_difference(name) == "a region or tissue difference", name
    for name in ("hospital_site", "collection_site", "centre_site"):
        assert place_difference(name) == "a difference between centres", name
    assert place_difference("Site") == "a 'Site' difference"


def test_balanced_region_is_quiet():
    a = _atlas([MALE[0], MALE[1], FEMALE[0], FEMALE[1]])
    assert technology_warnings(a.obs, _sides(a.obs), skip=["cond"], sample_key="donor") == []
    # Without a sample column there is no telling a confound from cell-type biology: no check.
    a = _atlas(MALE[:4])
    assert region_warnings(a.obs, _sides(a.obs), skip=["cond"]) == []
    # Adjusted for: a covariate is not warned about.
    assert technology_warnings(a.obs, _sides(a.obs), skip=["cond"], sample_key="donor",
                               covariates=["tissue"]) == []


def test_cell_types_sharing_their_samples_are_not_a_region_confound():
    """Hepatocytes are nearly all liver, T cells come from liver AND blood: liver is (by cells)
    on the hepatocyte side only, but each liver sample holds both, so it is biology."""
    rows = []
    for d in ("d0", "d1", "d2"):
        rows += [{"donor": d, "tissue": "liver", "cell_type": "hep"}] * 600
        rows += [{"donor": d, "tissue": "liver", "cell_type": "T"}] * 10
    for d in ("d3", "d4", "d5"):
        rows += [{"donor": d, "tissue": "blood", "cell_type": "hep"}] * 100
        rows += [{"donor": d, "tissue": "blood", "cell_type": "T"}] * 300
    obs = pd.DataFrame(rows)
    obs.index = obs.index.astype(str)
    sides = _sides(obs, "cell_type", "hep", "T")
    assert region_warnings(obs, sides, skip=["cell_type"], sample_key="donor") == []
    # Comparing the regions themselves: the region difference is the comparison.
    assert region_warnings(obs, _sides(obs, "tissue", "liver", "blood"), skip=["tissue"],
                           sample_key="donor") == []


@pytest.mark.asyncio
async def test_de_cell_level_and_pseudobulk_say_it():
    a = _atlas(MALE[:4], seed=5)
    for method in ("wilcoxon", "pseudobulk"):
        res = await differential_expression_compare(
            "x", _req(split_by="sex", group_a="male", group_b="female", method=method), _DM(a))
        hits = [w for w in res.technology_warnings if REGION in w]
        assert len(hits) == 1, res.technology_warnings
        assert "'ganglionic eminence' is only in male" in hits[0]


@pytest.mark.asyncio
async def test_aliased_region_in_de_and_composition():
    a = _atlas([])
    a.obs["tissue"] = pd.Categorical(np.where(a.obs["cond"] == "A", "ganglionic eminence", "cortex"))
    for method in ("wilcoxon", "pseudobulk"):
        res = await differential_expression_compare("x", _req(method=method), _DM(a))
        assert len(res.technology_warnings) == 1, res.technology_warnings
        w = res.technology_warnings[0]
        assert w.startswith("'tissue' lines up with the compared groups ('ganglionic eminence' only in A; "
                            "'cortex' only in B)")
        assert REGION in w and "cannot separate" in w
    obs = a.obs.copy()
    obs["group"] = np.where(np.arange(len(obs)) % 3 == 0, "t1", "t2")
    r = composition_test(obs, "cond", "donor", "group")
    assert any("'tissue' lines up" in w and "a difference in composition" in w for w in r.warnings)


def test_per_donor_values_say_it():
    a = _atlas(MALE[:4], seed=6)
    a.obs["cell_type"] = pd.Categorical(["neuron"] * a.n_obs)
    r = dx.per_donor_expression(a, "G0", "cell_type", sample_key="donor", condition_key="sex")
    assert any(REGION in w and "between the donors' values" in w for w in r["technology_warnings"])


def test_compares_sex():
    a = _atlas([])
    assert compares_sex(a.obs, "sex", ("male", "female"))
    a.obs["donor_sex_code"] = pd.Categorical(np.where(a.obs["cond"] == "A", "M", "F"))
    assert compares_sex(a.obs, "donor_sex_code", ("M", "F"))
    a.obs["grp"] = a.obs["sex"]  # an unnamed copy: its compared values still read as sex
    assert compares_sex(a.obs, "grp", ("female", "male"))
    assert not compares_sex(a.obs, "cond", ("A", "B"))  # lines up with sex, but is not sex


@pytest.mark.asyncio
async def test_sex_vs_sex_has_no_sex_warning_but_another_column_does():
    a = _atlas([], seed=7)
    res = await differential_expression_compare(
        "x", _req(split_by="sex", group_a="female", group_b="male"), _DM(a))
    assert res.sex is None
    res = await differential_expression_compare("x", _req(), _DM(a))
    assert res.sex is not None and res.sex["kind"] == "confounded"
    assert "differs completely" in res.sex["message"]
