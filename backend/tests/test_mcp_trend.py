"""MCP trends over ordered conditions: composition_test(trend=...) and
differential_expression(levels=[...]) (QA round 13 friction 3: severity had to be binned into
four labels by hand and tested in pairs). Same in-process client as tests/test_mcp.py."""

from __future__ import annotations

import pandas as pd

from tests.test_mcp import _call, msigdb_dir, test_settings  # noqa: F401 — fixtures
from tests.test_mcp_designs import _register

# One sample per donor x stim; three ordered doses over the eight samples. STIM raises G10-G19.
DOSE = {"D0_CTRL": "low", "D1_CTRL": "low", "D2_CTRL": "low", "D3_CTRL": "mid", "D0_STIM": "mid",
        "D1_STIM": "high", "D2_STIM": "high", "D3_STIM": "high"}


def _with_dose(a) -> None:
    s = a.obs["donor_id"].astype(str) + "_" + a.obs["stim"].astype(str)
    a.obs["sample"] = pd.Categorical(s)
    a.obs["dose"] = pd.Categorical(s.map(DOSE), categories=["high", "low", "mid"])


async def test_de_trend_through_mcp(client, dataset_manager):
    did = _register(dataset_manager, "trd", _with_dose)
    base = {"dataset_id": did, "column": "dose", "levels": ["low", "mid", "high"], "replicate_key": "sample",
            "within_column": "cluster", "within_value": "A"}
    r = await _call("differential_expression", {**base, "genes": ["G10"]})
    assert r["method"] == "pseudobulk" and r["note_method"].startswith("method: pseudobulk")
    assert r["trend"]["levels"] == ["low", "mid", "high"] and r["trend"]["n_samples"] == {"low": 3, "mid": 2, "high": 3}
    assert "n_b" not in r and "up = rises along low < mid < high" in r["rule"]
    up = [row[0] for row in r["up"]]
    assert "G10" in up and r["asked_genes"][0]["status"] == "tested"
    assert r["result_id"] and r["label"] == "low < mid < high (A)"
    edger = await _call("differential_expression", {**base, "method": "pseudobulk", "pb_method": "edger_ql",
                                                    "scores": [0, 1, 3]})
    assert edger["pb_method"] == "edger_ql" and edger["trend"]["effect"] == "log2 change per unit of score"
    text = await _call("differential_expression", {**base, "group_a": "low"}, error=True)
    assert "leave out group_a" in text
    text = await _call("differential_expression", {**base, "method": "logreg"}, error=True)
    assert "use method='pseudobulk'" in text
    text = await _call("differential_expression", {**base, "pb_method": "deseq2"}, error=True)
    assert "DESeq2 does not take it" in text
    text = await _call("differential_expression", {"dataset_id": did, "column": "dose", "group_a": "low",
                                                   "group_b": "high", "scores": [1, 2]}, error=True)
    assert "give `levels` too" in text


async def test_composition_trend_through_mcp(client, dataset_manager):
    did = _register(dataset_manager, "trc", _with_dose)
    r = await _call("composition_test", {"dataset_id": did, "condition_key": "dose", "group_key": "cluster",
                                         "sample_key": "sample", "conditions": ["low", "mid", "high"],
                                         "trend": "linear+quadratic"})
    assert r["trend"] == "linear+quadratic" and r["test"] == "moderated t (linear trend)"
    assert r["comparison"].startswith("'cluster' by 'dose' (linear+quadratic trend over low < mid < high)")
    assert {"ratio_per_step", "points_per_step", "quad_fdr"} <= set(r["groups"]["columns"])
    plain = await _call("composition_test", {"dataset_id": did, "condition_key": "dose", "group_key": "cluster",
                                             "sample_key": "sample"})
    assert "trend" not in plain and not {"ratio_per_step", "quad_fdr"} & set(plain["groups"]["columns"])
