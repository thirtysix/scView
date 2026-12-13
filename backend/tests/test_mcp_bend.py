"""MCP differential_expression(levels=[...], trend="linear+quadratic"): the bend beside the linear
trend (v1.02). Same in-process client and dose fixture as tests/test_mcp_trend.py."""

from __future__ import annotations

from tests.test_mcp import _call, msigdb_dir, test_settings  # noqa: F401 — fixtures
from tests.test_mcp_designs import _register
from tests.test_mcp_trend import _with_dose


async def test_de_bend_through_mcp(client, dataset_manager):
    did = _register(dataset_manager, "bnd", _with_dose)
    base = {"dataset_id": did, "column": "dose", "levels": ["low", "mid", "high"], "replicate_key": "sample",
            "within_column": "cluster", "within_value": "A"}
    plain = await _call("differential_expression", base)
    r = await _call("differential_expression", {**base, "trend": "linear+quadratic", "genes": ["G10"],
                                                "padj_max": 1.0})
    assert "bend" not in plain and r["up"] == plain["up"] and r["n_up"] == plain["n_up"]
    b = r["bend"]
    assert b["columns"] == ["gene", "bend", "pval_adj", "pval"] and "+ = peak" in b["rule"]
    assert b["n_peak"] + b["n_dip"] == r["n_genes_tested"]  # padj_max 1: every tested gene
    assert all(row[1] > 0 for row in b["peak"]) and all(row[1] < 0 for row in b["dip"])
    assert [row[1] for row in b["peak"]] == sorted((row[1] for row in b["peak"]), reverse=True)
    assert r["trend"]["test"] == "linear+quadratic" and "bend" in r["asked_genes"][0]
    assert r["label"] == "low < mid < high (A)"
    text = await _call("differential_expression", {"dataset_id": did, "column": "dose", "group_a": "low",
                                                   "group_b": "high", "trend": "linear+quadratic"}, error=True)
    assert "give `levels` too" in text
