"""Numeric covariates read from text (v0.97, QA round 12): CELLxGENE's development_stage mixes
"15th week post-fertilization stage" with "15-year-old stage", and both were fitted as 15 with
nothing in the result saying so. Mixed units are refused; one unit runs as before, and the
result lists the number each text value was read as."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from scview.api.v1.de import differential_expression_compare
from scview.core import pseudobulk
from scview.core.pseudobulk import PseudobulkError, read_numbers, value_unit
from tests.test_mcp import _call, msigdb_dir, test_settings  # noqa: F401 - fixtures
from tests.test_mcp_designs import _register
from tests.test_pseudobulk_covariates import A, B, _req
from tests.test_pseudobulk_voom import _DM, _counts


@pytest.mark.parametrize("text, unit", [
    ("54-year-old stage", "year"),
    ("80 year-old and over stage", "year"),
    ("2-month-old stage", "month"),
    ("15th week post-fertilization stage", "week post-fertilization"),
    ("38th week post-fertilization stage and over", "week post-fertilization"),
    ("GW18", "week post-fertilization"),
    ("9-week-old stage", "week"),
    ("newborn stage (0-28 days)", "day"),
    ("E14.5", "day post-fertilization"),
    ("embryonic day 12", "day post-fertilization"),
    ("P7", "day"),
    ("Carnegie stage 18", "Carnegie stage"),
    ("54", pseudobulk.NO_UNIT),
])
def test_value_units(text, unit):
    assert value_unit(text) == unit


def test_mixed_units_are_refused_with_each_unit_and_an_example():
    s = pd.Series(["15th week post-fertilization stage"] * 3 + ["15-year-old stage"] * 4
                  + ["54-year-old stage"] * 2 + ["2-month-old stage"], dtype="category")
    with pytest.raises(PseudobulkError) as e:
        read_numbers(s, "development_stage")
    msg = str(e.value)
    assert msg.startswith("Covariate 'development_stage' mixes units")
    # Units by how many values hold them, each with its most common value.
    assert ("year (2 values, such as '15-year-old stage'); week post-fertilization (1 value, such as "
            "'15th week post-fertilization stage'); month (1 value, such as '2-month-old stage')") in msg
    assert "'15-year-old stage' and '15th week post-fertilization stage' are both 15" in msg
    assert "set_labels or combine_columns" in msg and "in covariates, as a category" in msg
    # A pair read as one number is shown even when it is not each unit's commonest value (live check).
    s2 = pd.Series(["60-year-old stage"] * 3 + ["15-year-old stage", "20th week post-fertilization stage"] * 2
                   + ["15th week post-fertilization stage"], dtype="category")
    with pytest.raises(PseudobulkError) as e:
        read_numbers(s2, "development_stage")
    assert "'15-year-old stage' and '15th week post-fertilization stage' are both 15" in str(e.value)
    # A number with no unit word next to one with a unit is two scales too.
    with pytest.raises(PseudobulkError, match="no unit \\(1 value, such as '54'\\)"):
        read_numbers(pd.Series(["54-year-old stage", "60-year-old stage", "54"]), "age")


def test_one_unit_reads_as_before():
    numbers, unit = read_numbers(pd.Series(["54-year-old stage", "80 year-old and over stage"]), "age")
    assert numbers.tolist() == [54.0, 80.0] and unit == "year"
    numbers, unit = read_numbers(pd.Series(["54", "61.5"]), "age")
    assert numbers.tolist() == [54.0, 61.5] and unit == pseudobulk.NO_UNIT
    numbers, unit = read_numbers(pd.Series([54, 61], dtype="int64"), "age")
    assert numbers.tolist() == [54.0, 61.0] and unit is None
    with pytest.raises(PseudobulkError, match="'infant stage' holds no number"):
        read_numbers(pd.Series(["54-year-old stage", "infant stage"]), "age")


def test_reading_lists_values_by_number_and_caps_them():
    texts = np.array([f"{i}-year-old stage" for i in range(70)] + ["3-year-old stage"])
    numbers = np.array([float(i) for i in range(70)] + [3.0])
    got = pseudobulk.numeric_reading(texts[::-1], numbers[::-1], "year")
    assert got["unit"] == "year" and got["n_values"] == 70
    assert len(got["rows"]) == pseudobulk.READING_ROWS
    assert got["rows"][:4] == [
        {"value": "0-year-old stage", "number": 0.0, "n_samples": 1},
        {"value": "1-year-old stage", "number": 1.0, "n_samples": 1},
        {"value": "2-year-old stage", "number": 2.0, "n_samples": 1},
        {"value": "3-year-old stage", "number": 3.0, "n_samples": 2}]
    assert pseudobulk.numeric_reading(texts[:2], numbers[:2], pseudobulk.NO_UNIT)["unit"] is None


def _with_stage(a, stage):
    a.obs["development_stage"] = a.obs["donor"].astype(str).map(stage).astype("category")
    return a


@pytest.mark.asyncio
async def test_api_refuses_mixed_units_and_reports_the_reading():
    donors = A + B
    years = {d: f"{20 + 3 * i}-year-old stage" for i, d in enumerate(donors)}
    a = _with_stage(_counts(A, B, seed=12), years)
    res = await differential_expression_compare(
        "x", _req(numeric_covariates=["development_stage"]), _DM(a))
    assert res.design == "~development_stage + condition"
    r = res.numeric_readings["development_stage"]
    assert r.unit == "year" and r.n_values == 12
    assert [(x.value, x.number, x.n_samples) for x in r.rows[:2]] == [
        ("20-year-old stage", 20.0, 1), ("23-year-old stage", 23.0, 1)]
    assert res.model_dump()["numeric_readings"]["development_stage"]["rows"][0]["value"] == "20-year-old stage"
    # Before: weeks post-fertilization and years both entered as their number, silently.
    fetal = {**years, "a0": "15th week post-fertilization stage", "b0": "17th week post-fertilization stage"}
    a = _with_stage(_counts(A, B, seed=12), fetal)
    with pytest.raises(HTTPException) as e:
        await differential_expression_compare("x", _req(numeric_covariates=["development_stage"]), _DM(a))
    assert e.value.status_code == 400
    assert "mixes units" in e.value.detail and "week post-fertilization (2 values" in e.value.detail
    # A covariate given as a category is untouched: no reading.
    a.obs["batch"] = pd.Categorical(np.where(a.obs["donor"].isin(["a0", "a1", "b0", "b1"]), "x", "y"))
    res = await differential_expression_compare("x", _req(covariates=["batch"]), _DM(a))
    assert res.covariates == ["batch"] and res.numeric_readings == {}


async def test_mcp_returns_the_reading(client, dataset_manager):
    def edit(a):
        lib = a.obs["donor_id"].astype(str) + "_" + a.obs["stim"].astype(str)
        a.obs["sample"] = pd.Categorical(lib)
        a.obs["age"] = pd.Categorical(a.obs["donor_id"].astype(str).map(
            {"D0": "30-year-old stage", "D1": "41-year-old stage", "D2": "52-year-old stage",
             "D3": "67-year-old stage"}))

    did = _register(dataset_manager, "pbnum", edit)
    r = await _call("differential_expression", {
        "dataset_id": did, "column": "stim", "group_a": "STIM", "group_b": "CTRL", "method": "pseudobulk",
        "replicate_key": "sample", "numeric_covariates": ["age"]})
    assert r["design"] == "~age + condition"
    got = r["numeric_readings"]["age"]
    assert got["unit"] == "year" and got["n_values"] == 4 and got["columns"] == ["value", "number", "n_samples"]
    assert got["rows"][0] == ["30-year-old stage", 30, 2]
