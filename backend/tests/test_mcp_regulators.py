"""The MCP tools v1.01 added for routes agents reached by REST (QA round 13): TF and pathway
activity (per group, per cell, from a DE result), cytokine response, TF motif candidates, cluster
QC and sample pseudobulk QC; each answer checked against the route it wraps. Called through the
SDK's client in process, as test_mcp.py does."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scview.core import tf_motifs as tm
from scview.mcp import tools
from tests import test_activity as ta
from tests import test_cytokine_activity as tc
from tests import test_tf_motifs as tt
from tests.test_mcp import _call, _register  # noqa: F401
from tests.test_mcp import msigdb_dir, test_settings  # noqa: F401 — fixtures

API = "/api/v1"
NEW_TOOLS = {"tf_pathway_activity", "tf_pathway_activity_de", "cytokine_response", "tf_motif_candidates",
             "cluster_qc", "sample_pseudobulk_qc"}

small_networks = ta.small_networks  # the fixture networks are far smaller than the real ones
networks = ta.networks
small_signature = tc.small_signature
signature = tc.signature


async def test_the_new_tools_are_listed_with_described_arguments():
    from mcp import Client

    from scview.mcp.server import INSTRUCTIONS, SERVER

    async with Client(SERVER) as c:
        listed = (await c.list_tools()).tools
    names = {t.name for t in listed}
    assert NEW_TOOLS <= names and len(names) == len(tools.TOOLS)
    for t in listed:
        if t.name in NEW_TOOLS:
            assert all(p.get("description") for p in t.input_schema["properties"].values()), t.name
    assert all(n in INSTRUCTIONS for n in NEW_TOOLS)


async def test_activity_by_group_and_per_cell_match_the_routes(client, dataset_manager, networks):
    did = ta._register(dataset_manager, ta._lognorm(ta._cells()), "mact")
    rest = (await client.get(f"{API}/datasets/{did}/activity/collectri", params={"groupby": "stim"})).json()
    r = await _call("tf_pathway_activity", {"dataset_id": did, "network": "collectri", "groupby": "stim",
                                            "sources": ["stat1", "NOPE"]})
    assert r["n_sources"] == len(rest["sources"]) and r["n_groups"] == 2 and r["groupby"] == "stim"
    cols = r["sources_by_spread"]["columns"]
    first = dict(zip(cols, r["sources_by_spread"]["rows"][0]))
    j = rest["sources"].index(first["source"])
    spreads = np.std(np.asarray(rest["mean"]), axis=0)
    assert spreads[j] == pytest.approx(spreads.max(), rel=1e-3)  # most varying source first, as the UI ranks
    row = r["sources_by_spread"]["rows"][[x[0] for x in r["sources_by_spread"]["rows"]].index("STAT1")]
    assert dict(zip(cols, row))["top_group"] == "STIM"
    by = {x[0]: dict(zip(r["by_group"]["columns"], x)) for x in r["by_group"]["rows"]}
    k = rest["sources"].index("STAT1")
    assert by["STIM"]["STAT1"] == pytest.approx(rest["mean"][0][k], rel=1e-3) and by["STIM"]["n_cells"] == 100
    assert "NOPE" in r["not_scored"]

    cells = (await client.get(f"{API}/datasets/{did}/activity/progeny/cells", params={"source": "JAK-STAT"})).json()
    one = await _call("tf_pathway_activity", {"dataset_id": did, "groupby": "stim", "source": "JAK-STAT",
                                              "save": True})
    assert one["source"] == "JAK-STAT" and one["n_cells"] == 200 and one["saved_column"]
    stim = next(x for x in one["by_group"]["rows"] if x["group"] == "STIM")
    assert stim["mean"] == pytest.approx(float(np.mean(cells["scores"][100:])), abs=2e-3)
    assert "save" in await _call("tf_pathway_activity", {"dataset_id": did, "save": True}, error=True)


async def test_activity_from_a_de_result_is_the_route_answer(client, dataset_manager, networks):
    did = ta._register(dataset_manager, ta._lognorm(ta._cells()), "mactde")
    de = (await client.post(f"{API}/datasets/{did}/de", json={"indices": list(range(100, 200))})).json()
    rid = de["result_id"]
    rest = (await client.post(f"{API}/datasets/{did}/activity/collectri/de", json={"result_id": rid})).json()
    r = await _call("tf_pathway_activity_de", {"dataset_id": did, "result_id": rid, "network": "collectri"})
    got = [dict(zip(r["sources"]["columns"], x)) for x in r["sources"]["rows"]]
    assert [g["source"] for g in got] == [x["source"] for x in rest["results"]][: len(got)]
    assert got[0]["score"] == pytest.approx(rest["results"][0]["score"], rel=1e-3)
    assert r["n_significant"] == sum(x["padj"] < 0.05 for x in rest["results"]) and r["de_method"]
    assert "no longer kept" in await _call("tf_pathway_activity_de", {"dataset_id": did, "result_id": "nope"},
                                           error=True)


async def test_cytokine_response_matches_the_route(client, dataset_manager, signature):
    did = tc._register(dataset_manager, tc._cells(), "mcyto")
    body = {"mode": "conditions", "groupby": "cell_type", "condition": "stim", "a": "STIM", "b": "CTRL"}
    rest = (await client.post(f"{API}/datasets/{did}/cytokines/activity", json=body)).json()
    r = await _call("cytokine_response", {"dataset_id": did, "groupby": "cell_type", "condition": "stim",
                                          "test": "STIM", "baseline": "CTRL"})
    assert (r["mode"], r["test"], r["baseline"], r["n_groups"]) == ("conditions", "STIM", "CTRL", 2)
    assert r["reused"] is True  # the route's kept answer, as the UI asking again gets
    top = dict(zip(r["strongest"]["columns"], r["strongest"]["rows"][0]))
    assert top["cytokine"] == "IFN1"
    g = rest["groups"].index(top["group"])
    assert top["z"] == pytest.approx(rest["z"][g][rest["cytokines"].index("IFN1")], rel=1e-3)
    assert all(t["cytokines"][0].startswith("IFN1 z") for t in r["top_per_group"])
    assert "test and baseline" in await _call("cytokine_response", {"dataset_id": did, "condition": "stim"},
                                              error=True)
    groups = await _call("cytokine_response", {"dataset_id": did, "groupby": "cell_type"})
    assert groups["mode"] == "groups" and groups["reference"] == "rest"


async def test_tf_motif_candidates_status_prepare_hint_run_and_last(client, dataset_manager, test_settings,
                                                                    monkeypatch):
    tt._species_human(monkeypatch)
    a = tt._dataset()
    a.obs["half"] = np.where(np.arange(a.n_obs) % 2, "odd", "even")  # no markers stored for it
    did = tt._register(dataset_manager, a, "mtf")
    st = await _call("tf_motif_candidates", {"dataset_id": did})
    assert st["table_built"] is False and st["assembly"] == "hg38" and "prepare=True" in st["note"]
    assert "prepare=True" in await _call("tf_motif_candidates", {"dataset_id": did, "column": "cluster"},
                                         error=True)
    tm.save_table(tt._dataset_table(), tm.table_path(Path(test_settings.DATA_DIR) / "tf_motifs", "hg38"))
    r = await _call("tf_motif_candidates", {"dataset_id": did, "column": "cluster", "n_markers": 50})
    a = next(g for g in r["groups"] if g["group"] == "A")
    assert a["top"][0]["motif"] in ("TFA", "TFB::TFC") and a["top"][0]["padj"] < 0.05
    assert {m["motif"]: m for m in a["top"]}["TFA"]["tf_expressed"]["gene"] == "TFA"
    rest = (await client.get(f"{API}/datasets/{did}/tf-motifs")).json()
    assert r["result_id"] == rest["result_id"] and r["table_built"] is True
    assert "get_markers" in await _call("tf_motif_candidates", {"dataset_id": did, "column": "half"}, error=True)
    last = await _call("tf_motif_candidates", {"dataset_id": did})
    assert last["last_run"]["result_id"] == rest["result_id"]


async def test_cluster_qc_and_sample_pseudobulk_qc_match_the_routes(client, dataset_manager):
    did = _register(dataset_manager, "mqc")
    rest = (await client.get(f"{API}/datasets/{did}/cluster-qc", params={"groupby": "cluster"})).json()
    r = await _call("cluster_qc", {"dataset_id": did, "groupby": "cluster"})
    assert r["column"] == "cluster" and r["n_groups"] == rest["n_groups"] == 2
    got = {x[0]: dict(zip(r["clusters"]["columns"], x)) for x in r["clusters"]["rows"]}
    for c in rest["clusters"]:
        assert got[c["group"]]["n_cells"] == c["n_cells"]
    assert r["n_flagged"] == sum(bool(c["flags"]) for c in rest["clusters"])

    rest = (await client.get(f"{API}/datasets/{did}/qc/pseudobulk", params={"sample_column": "donor_id"})).json()
    p = await _call("sample_pseudobulk_qc", {"dataset_id": did, "sample_column": "donor_id"})
    assert p["sample_column"] == "donor_id" and p["n_profiles"] == len(rest["profiles"]) > 0
    assert p["explained_variance"] == pytest.approx(rest["explained_variance"], rel=1e-3)
    assert p["split_by"] == rest["split_by"] and p["association"]["n_total"] == len(rest["association"])
    bad = await _call("sample_pseudobulk_qc", {"dataset_id": did, "sample_column": "nope"}, error=True)
    assert "nope" in bad
