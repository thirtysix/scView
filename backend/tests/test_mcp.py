"""The MCP server at /mcp (scview/mcp/): tools over the /api/v1 routes, jobs, plots, guards.

Tools are called with the SDK's own client, in process (``Client(SERVER)``); they
reach the routes through the whole FastAPI app with the test's dependency
overrides. The guards (MCP_ENABLED, ACCESS_TOKEN, Origin / Host) are checked over
HTTP on the /mcp route itself, the session manager running as in the app's lifespan.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import io
import json
from pathlib import Path

import anndata as ad
import httpx
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from mcp import Client

from scview.config import Settings
from scview.dependencies import get_settings_dep
from scview.main import app
from scview.mcp import compact, jobs, server as mcp_server, tools
from scview.mcp.server import SERVER
from tests.test_public_import import fake  # noqa: F401, F811 — the Discover stand-in (no network)

T_SET = [f"G{i}" for i in range(0, 10)]  # type A's markers
S_SET = [f"G{i}" for i in range(10, 20)]  # up in STIM
GENES = [f"G{i}" for i in range(40)]
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture()
def msigdb_dir(tmp_path: Path) -> Path:
    d = tmp_path / "msigdb"
    d.mkdir()
    (d / "h.all.v2026.1.Hs.json").write_text(json.dumps({
        "HALLMARK_A_PROGRAM": {"geneSymbols": T_SET},
        "HALLMARK_STIM_PROGRAM": {"geneSymbols": S_SET},
    }))
    return d


@pytest.fixture()
def test_settings(tmp_data_dir: Path, msigdb_dir: Path) -> Settings:
    return Settings(DATA_DIR=str(tmp_data_dir), DEEPINFRA_API_KEY="", RAG_DATABASE_URL="",
                    MSIGDB_DIR=str(msigdb_dir))


@functools.lru_cache(maxsize=1)
def _adata() -> ad.AnnData:
    """4 donors x CTRL/STIM x types A/B, 30 cells each: A has G0-G9 high, STIM has
    G10-G19 high in every cell; a PCA, neighbour graph and a UMAP stand-in."""
    import scanpy as sc

    rng = np.random.default_rng(0)
    rows, obs = [], []
    for d in range(4):
        for cond in ("CTRL", "STIM"):
            for typ in ("A", "B"):
                for _ in range(30):
                    rate = np.full(len(GENES), 2.0)
                    if typ == "A":
                        rate[0:10] = 12
                    else:
                        rate[20:30] = 12
                    if cond == "STIM":
                        rate[10:20] = 12
                    rows.append(rng.poisson(rate))
                    obs.append({"donor_id": f"D{d}", "stim": cond, "cluster": typ,
                                "day": 9 if cond == "CTRL" else 11, "is_primary_data": True,
                                "sex": "female" if d < 2 else "male"})
    counts = np.asarray(rows, dtype=np.float32)
    obs = pd.DataFrame(obs, index=[f"c{i}" for i in range(len(rows))])
    for c in ("donor_id", "stim", "cluster"):
        obs[c] = obs[c].astype("category")
    a = ad.AnnData(sp.csr_matrix(np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)), obs=obs)
    a.var_names = GENES
    a.layers["counts"] = sp.csr_matrix(counts)
    sc.pp.pca(a, n_comps=8)
    sc.pp.neighbors(a, n_neighbors=10, use_rep="X_pca")
    a.obsm["X_umap"] = a.obsm["X_pca"][:, :2].copy()
    return a


def _register(dm, did: str = "mcpds") -> str:
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    _adata().write_h5ad(d / "data.h5ad")
    return did


async def _call(name: str, args: dict, error: bool = False):
    async with Client(SERVER) as c:
        r = await c.call_tool(name, args)
    assert r.is_error == error, r.content
    text = "".join(getattr(b, "text", "") for b in r.content)
    if error:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return r.content


# --- listing and schemas --------------------------------------------------------------------

async def test_tools_listed_with_descriptions_strict_schemas_and_hints():
    async with Client(SERVER) as c:
        listed = (await c.list_tools()).tools
    names = {t.name for t in listed}
    assert len(listed) == len(tools.TOOLS) >= 25
    assert {"list_datasets", "run_pipeline", "differential_expression", "per_donor_expression",
            "composition_test", "enrichment", "plot", "job_status", "cancel_job", "set_labels"} <= names
    for t in listed:
        assert t.description and len(t.description) > 30, t.name
        for arg, prop in t.input_schema.get("properties", {}).items():
            assert prop.get("description"), f"{t.name}.{arg} has no description"
        assert t.input_schema["type"] == "object" and t.input_schema["additionalProperties"] is False, t.name
        assert t.annotations is not None and t.annotations.destructive_hint is False, t.name
    by = {t.name: t for t in listed}
    assert by["list_datasets"].annotations.read_only_hint is True
    for w in ("run_pipeline", "set_labels", "subcluster", "import_public_dataset", "annotate_celltypist"):
        assert by[w].annotations.read_only_hint is False, w
    # run_pipeline documents every pipeline parameter with its default, and refuses others.
    params = by["run_pipeline"].input_schema["properties"]["params"]["anyOf"][0]
    assert params["additionalProperties"] is False
    assert "Default: 2000" in params["properties"]["n_top_genes"]["description"]
    assert "batch_key" in params["properties"] and "explicit" not in params["properties"]


async def test_unknown_arguments_steps_and_pipeline_params_are_refused(client, dataset_manager):
    did = _register(dataset_manager)
    text = await _call("memory_status", {"bogus": 1}, error=True)
    assert "bogus" in text
    text = await _call("run_pipeline", {"dataset_id": did, "steps": ["pca"], "params": {"n_pcs": 30}},
                       error=True)
    assert "'n_pcs'" in text and "n_comps" in text
    text = await _call("run_pipeline", {"dataset_id": did, "steps": ["umap"]}, error=True)
    assert "embeddings" in text
    text = await _call("run_pipeline", {"dataset_id": did, "steps": ["pca"],
                                        "params": {"n_comps": "many"}}, error=True)
    assert "n_comps" in text
    assert not jobs.running()


# --- data tools --------------------------------------------------------------------------------

async def test_data_tools(client, dataset_manager):
    did = _register(dataset_manager)
    r = await _call("list_datasets", {})
    assert [d["id"] for d in r["datasets"]] == [did]
    r = await _call("get_dataset", {"dataset_id": did})
    assert r["n_cells"] == 480 and r["n_genes"] == 40 and "X_umap" in r["available_embeddings"]
    assert r["obs_columns"]["columns"] == ["name", "dtype", "n_unique"]
    assert ["stim", "category", 2] in r["obs_columns"]["rows"] and r["obs_columns"]["n_total"] == 6
    assert r["column_values"]["stim"] == ["CTRL", "STIM"] and r["large_mode"] is False
    assert r["column_values"]["is_primary_data"] == ["True"]  # only the value present
    r = await _call("describe_column", {"dataset_id": did, "column": "donor_id"})
    assert r["kind"] == "categories" and r["counts"][0][1] == 120
    r = await _call("describe_column", {"dataset_id": did, "column": "day"})
    assert r["kind"] == "categories"  # two values: a category, not a distribution
    r = await _call("crosstab", {"dataset_id": did, "row": "donor_id", "col": "stim"})
    assert r["dataset_id"] == did and "D0" in json.dumps(r)
    r = await _call("memory_status", {})
    assert "limit_gb" in r and "available_bytes" in r
    r = await _call("sex_check", {"dataset_id": did, "column": "donor_id"})
    assert r["column"] == "donor_id" and r["metadata_column"] == "sex"
    assert r["samples"]["rows"][0][0] == "D0" and "metadata" in r["samples"]["columns"]
    assert any("sex marker genes" in n for n in r["notes"])  # no XIST / Y genes in this data
    r = await _call("assess_dataset", {"dataset_id": did})
    assert "pca" in r["done"] and "species" in r
    r = await _call("qc_filter_preview", {"dataset_id": did, "mode": "fixed", "min_genes": 30})
    assert r["n_cells"] == 480 and r["n_removed"] > 0
    # MAD mode: each sample's genes cut says whether its MAD bound or the genes floor set it.
    mt = (await _call("qc_filter_preview", {"dataset_id": did, "sample_column": "donor_id",
                                             "genes_floor": 0}))["mad_thresholds"]
    col = mt["columns"].index
    assert mt["n_total"] == 4 and "genes_floor" not in mt and "min_genes_by" not in mt["columns"]  # no floor
    floor = int(max(row[col("min_genes")] for row in mt["rows"])) + 1
    mt = (await _call("qc_filter_preview", {"dataset_id": did, "sample_column": "donor_id",
                                             "genes_floor": floor}))["mad_thresholds"]
    col = mt["columns"].index
    assert mt["genes_floor"] == floor
    for row in mt["rows"]:  # the floor set each cut, or was skipped as it would take most of the sample
        assert row[col("min_genes_by")] == "floor" or row[col("floor_skipped")] is not None
        if row[col("min_genes_by")] == "floor":
            assert row[col("min_genes")] == floor and row[col("min_genes_mad")] < floor
    r = await _call("preflight", {"dataset_id": did, "steps": ["pca", "neighbors"]})
    assert r["verdict"]["level"] in ("fits", "tight", "wont_fit") and r["steps"]["rows"][0][0] == "pca"
    text = await _call("describe_column", {"dataset_id": did, "column": "nope"}, error=True)
    assert "Column 'nope' not found." in text and "donor_id" in text  # names the columns
    text = await _call("describe_column", {"dataset_id": did, "column": "donor"}, error=True)
    assert "Closest: donor_id" in text
    text = await _call("crosstab", {"dataset_id": did, "row": "donor_id", "col": "condition"}, error=True)
    assert "Column 'condition' not found." in text and "stim" in text
    text = await _call("plot", {"dataset_id": did, "color_by": "clusters"}, error=True)
    assert "Closest: cluster" in text
    text = await _call("get_dataset", {"dataset_id": "missing"}, error=True)
    assert "not found" in text.lower()


async def test_get_dataset_names_every_column(client, dataset_manager):
    """Yang 2021: 45 obs columns, 22 shown and no paging (the author labels were hidden).
    Every name and type comes back; the small columns' values while they fit."""
    did = _register(dataset_manager, "manycols")
    a = _adata().copy()
    rng = np.random.default_rng(1)
    for i in range(60):
        words = [f"{'ontology_term_' * 3}{i}_{k}" for k in range(25)]
        a.obs[f"meta_{i:02d}"] = pd.Categorical(rng.choice(words, a.n_obs))
    a.obs["cellID2"] = pd.Categorical(np.where(a.obs["cluster"] == "A", "Microglia", "Astro"))
    a.write_h5ad(Path(dataset_manager.data_dir) / "uploads" / did / "data.h5ad")
    async with Client(SERVER) as c:
        r = await c.call_tool("get_dataset", {"dataset_id": did})
    text = r.content[0].text
    d = json.loads(text)
    names = [row[0] for row in d["obs_columns"]["rows"]]
    assert len(names) == d["obs_columns"]["n_total"] == 67 and "cellID2" in names and "meta_59" in names
    assert "truncated" not in d and len(text) < 2 * compact.MAX_CHARS
    assert d["column_values"]["cellID2"] == ["Astro", "Microglia"]  # small ones first
    assert "describe_column" in d["column_values_left_out"]


async def test_get_dataset_reads_no_whole_column(client, dataset_manager, monkeypatch):
    """The value present in a one-valued bool column came from the whole column as JSON: 0.7 s
    each, the event loop blocked, on 355k cells (six such columns: 5 s). Its counts name it."""
    did = _register(dataset_manager, "onevalued")
    a = _adata().copy()
    a.obs["is_control"] = False
    a.obs["kept"] = np.arange(a.n_obs) % 2 == 0
    a.obs["passed/qc"] = True  # a "/" matched no /metadata/{column} route: the whole tool failed
    a.write_h5ad(Path(dataset_manager.data_dir) / "uploads" / did / "data.h5ad")
    calls, get = [], tools.api.get

    async def recorded(path, **query):
        calls.append((path, query))
        return await get(path, **query)

    monkeypatch.setattr(tools.api, "get", recorded)
    values = (await _call("get_dataset", {"dataset_id": did}))["column_values"]
    assert values["is_primary_data"] == ["True"] and values["is_control"] == ["False"]
    assert values["kept"] == ["False", "True"] and values["passed/qc"] == ["True"]
    asked = [(p, q) for p, q in calls if "/metadata" in p]
    assert {p for p, _ in asked} == {f"/datasets/{did}/metadata/summary"}
    assert sorted(q["groupby"] for _, q in asked) == ["is_control", "is_primary_data", "passed/qc"]


def test_steps_done_writes_repeats_once():
    assert tools._runs(["qc_metrics", "label_cells", "label_cells", "label_cells", "pca", "label_cells"]) == [
        "qc_metrics", "label_cells x3", "pca", "label_cells"]


async def test_describe_column_per_group(client, dataset_manager):
    """A numeric column per donor x condition (Jäkel, Yang, Otero-Garcia, Liu: depth or %
    mito per sample needed set_labels or crosstab proxies)."""
    did = _register(dataset_manager)
    r = await _call("describe_column", {"dataset_id": did, "column": "day", "groupby": ["donor_id", "stim"]})
    assert r["groupby"] == ["donor_id", "stim"] and r["n_total"] == 8
    cols = r["columns"]
    first = dict(zip(cols, r["rows"][0]))
    assert first["donor_id"] == "D0" and first["stim"] == "CTRL" and first["n"] == 60
    assert first["median"] == 9 and first["iqr"] == 0 and first["mean"] == 9
    r = await _call("describe_column", {"dataset_id": did, "column": "day", "groupby": ["donor_id"],
                                        "limit": 2, "offset": 2})
    assert [row[0] for row in r["rows"]] == ["D2", "D3"] and r["n_total"] == 4 and "next_offset" not in r
    assert dict(zip(r["columns"], r["rows"][0]))["median"] == 10  # half day 9, half day 11
    text = await _call("describe_column", {"dataset_id": did, "column": "stim", "groupby": ["donor_id"]},
                       error=True)
    assert "not numeric" in text and "crosstab" in text
    text = await _call("describe_column", {"dataset_id": did, "column": "day", "groupby": ["donr"]},
                       error=True)
    assert "Closest: donor_id" in text


def test_by_group_leaves_out_missing_values_and_groups():
    v = pd.Series([1.0, 2.0, None, 4.0, 10.0], dtype=object)
    g = pd.Series(["a", "a", "a", None, "b"], dtype=object)
    recs = tools._by_group(v, [g], ["s"])
    assert recs[0] == {"s": "a", "n": 3, "n_missing": 1, "mean": 1.5, "median": 1.5, "q25": 1.25,
                       "q75": 1.75, "iqr": 0.5, "min": 1.0, "max": 2.0}
    assert recs[1]["s"] == "b" and recs[1]["n"] == 1 and len(recs) == 2


async def test_markers_labels_by_filter_and_subcluster(client, dataset_manager):
    did = _register(dataset_manager)
    r = await _call("get_markers", {"dataset_id": did, "column": "cluster", "n_genes": 5})
    assert r["columns"][0] == "gene" and set(r["markers"]) == {"A", "B"}
    assert r["markers"]["A"][0][0] in T_SET
    # A sample column from donor AND day, as for a donor sampled twice.
    flt = {"op": "and", "items": [{"kind": "category", "column": "donor_id", "values": ["D0"]},
                                  {"kind": "range", "column": "day", "min": 11, "max": 11}]}
    r = await _call("set_labels", {"dataset_id": did, "column": "sample", "label": "D0_d11",
                                   "filter": flt, "new_column": True})
    assert r["n_labelled"] == 60 and r["created"] is True
    r = await _call("describe_column", {"dataset_id": did, "column": "sample"})
    assert dict(r["counts"]) == {"Unassigned": 420, "D0_d11": 60}
    text = await _call("set_labels", {"dataset_id": did, "column": "sample", "label": "x", "filter": {
        "op": "and", "items": [{"kind": "category", "column": "donor_id", "values": ["nobody"]}]}}, error=True)
    assert "No cell matches" in text
    # An unknown filter key is refused (Otero-Garcia: "negate" was ignored and relabelled
    # the cells it meant to leave out); nothing is written.
    text = await _call("set_labels", {"dataset_id": did, "column": "sample", "label": "x", "filter": {
        "op": "and", "items": [{"kind": "category", "column": "donor_id", "values": ["D0"],
                                "negate": True}]}}, error=True)
    assert "negate" in text
    r = await _call("describe_column", {"dataset_id": did, "column": "sample"})
    assert dict(r["counts"]) == {"Unassigned": 420, "D0_d11": 60}
    r = await _call("subcluster", {"dataset_id": did, "column": "cluster", "group": "A", "resolution": 0.3})
    assert r["column"] == "cluster_sub"
    r = await _call("get_recipe", {"dataset_id": did})
    assert [s["step"] for s in r["steps"]][:2] == ["label_cells", "subcluster"]
    script = await _call("get_replay_script", {"dataset_id": did, "max_chars": 500})
    text = script[0].text if isinstance(script, list) else str(script)
    assert text.startswith("# scView replay script, characters 0-500 of") and "next page: offset=500" in text


# --- statistics --------------------------------------------------------------------------------

async def test_expression_by_group_pages_through_the_groups(client, dataset_manager):
    """Liu 2021: 197 genes x 100 groups came back as 25 groups, no offset. Every group
    once, each whole, a page at a time."""
    did = _register(dataset_manager)
    seen, offset = [], 0
    while True:
        r = await _call("expression_by_group", {"dataset_id": did, "genes": GENES, "groupby": "donor_id",
                                                "limit": 3, "offset": offset})
        assert "truncated" not in r and r["n_groups"] == 4
        assert len(r["mean"]) == len(r["fraction"]) == len(r["groups"]) and len(r["mean"][0]) == 40
        seen += r["groups"]
        if "next_offset" not in r:
            break
        offset = r["next_offset"]
    assert seen == ["D0", "D1", "D2", "D3"]


async def test_expression_by_group_page_holds_fewer_groups_when_genes_are_many(client, dataset_manager,
                                                                                monkeypatch):
    did = _register(dataset_manager)
    monkeypatch.setattr(compact, "MAX_CHARS", 1500)  # a page of about two groups of 40 genes
    r = await _call("expression_by_group", {"dataset_id": did, "genes": GENES, "groupby": "donor_id"})
    assert 1 <= len(r["groups"]) < 4 and r["next_offset"] == len(r["groups"]) and "truncated" not in r


async def test_score_gene_set_per_sample_with_the_donor_level_test(client, dataset_manager):
    """Liu 2021: a hallmark score per sample within each cell type took ~200 calls. One
    call: each sample's mean score per group, and per group the donor-level test."""
    did = _register(dataset_manager)
    r = await _call("score_gene_set", {"dataset_id": did, "genes": S_SET, "groupby": "cluster",
                                       "sample": "donor_id", "condition": "stim"})
    assert r["conditions"] == ["CTRL", "STIM"] and r["direction"] == "mean_diff = STIM minus CTRL"
    assert r["design"]["paired"] is True and r["design"]["n_pairs"] == 4
    assert r["values"]["n_total"] == 16 and r["values"]["columns"] == [
        "group", "condition", "sample", "n_cells", "mean_score"]
    tests = {row[0]: dict(zip(r["tests"]["columns"], row)) for row in r["tests"]["rows"]}
    assert set(tests) == {"A", "B"} and all(t["n_pairs"] == 4 and t["mean_diff"] > 0 for t in tests.values())
    assert tests["A"]["ttest_p"] < 0.05 and "descriptive" in tests["A"]["caution"]  # 4 pairs
    # The per-sample means are the cells' scores averaged (the route's own scores).
    d = await tools._post(f"/datasets/{did}/genesets/score", {"gene_set": S_SET, "method": "score_genes"})
    a = _adata()
    m = (a.obs["cluster"] == "A") & (a.obs["stim"] == "STIM") & (a.obs["donor_id"] == "D1")
    row = next(x for x in r["values"]["rows"] if x[:3] == ["A", "STIM", "D1"])
    assert row[3] == 30 and abs(row[4] - float(np.mean(np.asarray(d["scores"])[m.to_numpy()]))) < 1e-3
    # The order is the caller's: [reference, tested]; a page of rows with next_offset.
    r = await _call("score_gene_set", {"dataset_id": did, "genes": S_SET, "groupby": "cluster",
                                       "sample": "donor_id", "condition": "stim",
                                       "conditions": ["STIM", "CTRL"], "limit": 5})
    assert r["direction"] == "mean_diff = CTRL minus STIM" and r["next_offset"] == 5
    assert all(row[r["tests"]["columns"].index("mean_diff")] < 0 for row in r["tests"]["rows"])
    # Per sample with no condition: values only.
    r = await _call("score_gene_set", {"dataset_id": did, "genes": T_SET, "groupby": "cluster",
                                       "sample": "donor_id"})
    assert r["values"]["n_total"] == 8 and "tests" not in r
    text = await _call("score_gene_set", {"dataset_id": did, "genes": T_SET, "condition": "stim"}, error=True)
    assert "give sample" in text
    text = await _call("score_gene_set", {"dataset_id": did, "genes": T_SET, "groupby": "cluster",
                                          "sample": "donor_id", "condition": "donor_id"}, error=True)
    assert "4 values" in text and "conditions=[reference, tested]" in text
    text = await _call("score_gene_set", {"dataset_id": did, "genes": T_SET, "groupby": "cluster",
                                          "sample": "donor_id", "condition": "stim",
                                          "conditions": ["CTRL", "nope"]}, error=True)
    assert "'nope'" in text


async def test_score_gene_set_with_a_name_saves_and_remove_saved_score_drops_it(client, dataset_manager):
    did = _register(dataset_manager)
    r = await _call("score_gene_set", {"dataset_id": did, "genes": S_SET, "groupby": "cluster"})
    assert "saved_column" not in r  # no name: nothing saved
    r = await _call("score_gene_set", {"dataset_id": did, "genes": S_SET, "name": "My set", "method": "aucell"})
    assert r["saved_column"] == "score_My_set" and r["method"] == "aucell"
    info = await tools._get(f"/datasets/{did}")
    assert {c["name"]: c.get("saved_score") for c in info["obs_columns"]}["score_My_set"]["name"] == "My set"
    r = await _call("remove_saved_score", {"dataset_id": did, "column": "score_My_set"})
    assert r["removed"] == "score_My_set"
    text = await _call("remove_saved_score", {"dataset_id": did, "column": "cluster"}, error=True)
    assert "not a saved score" in text


async def test_de_per_donor_composition_and_enrichment(client, dataset_manager):
    did = _register(dataset_manager)
    de = await _call("differential_expression", {
        "dataset_id": did, "column": "stim", "group_a": "STIM", "group_b": "CTRL",
        "within_column": "cluster", "within_value": "A", "method": "pseudobulk",
        "replicate_key": "donor_id"})
    assert de["method"] == "pseudobulk" and de["n_samples_a"] == 4 and de["result_id"]
    assert {g[0] for g in de["up"]} >= set(S_SET[:5]) and de["n_up"] >= 8
    cell = await _call("differential_expression", {"dataset_id": did, "column": "cluster", "group": "A",
                                                   "limit": 5})
    assert cell["method"] == "wilcoxon" and cell["n_a"] == 240 and len(cell["up"]) == 5
    assert all(g[0] in T_SET for g in cell["up"])
    flt = {"op": "and", "items": [{"kind": "gene", "gene": "G25", "op": ">", "value": 2.0}]}
    r = await _call("differential_expression", {"dataset_id": did, "filter": flt, "method": "t-test"})
    assert r["method"] == "t-test"
    text = await _call("differential_expression", {"dataset_id": did, "column": "stim", "group_a": "STIM"},
                       error=True)
    assert "group_b" in text

    r = await _call("per_donor_expression", {"dataset_id": did, "gene": "G12", "groupby": "cluster",
                                             "condition": "stim", "sample": "donor_id", "groups": ["A"]})
    assert r["design"]["paired"] is True and set(r["paired_tests"]) == {"A"}
    assert r["groups"] == ["A"]
    assert len(r["values_by_group"]["A"]["STIM"]) == 4
    r = await _call("composition_test", {"dataset_id": did, "condition_key": "stim", "group_key": "cluster",
                                         "sample_key": "donor_id"})
    assert r["groups"]["n_total"] == 2 and "fdr" in r["groups"]["columns"]
    r = await _call("expression_by_group", {"dataset_id": did, "genes": ["G0", "G25", "NOPE"],
                                            "groupby": "cluster"})
    assert r["groups"] == ["A", "B"] and r["genes_missing"] == ["NOPE"]
    assert r["mean"][0][0] > r["mean"][1][0]
    r = await _call("score_gene_set", {"dataset_id": did, "genes": T_SET, "groupby": "cluster"})
    assert r["rows"][0]["group"] == "A" and "scores" not in r

    r = await _call("enrichment", {"dataset_id": did, "de_result_id": de["result_id"],
                                   "collections": ["h.all"]})
    assert r["up"]["terms"]["rows"][0][0] == "HALLMARK_STIM_PROGRAM"
    r = await _call("enrichment", {"dataset_id": did, "genes": T_SET[:6], "collections": ["h.all"]})
    assert r["up"]["terms"]["rows"][0][0] == "HALLMARK_A_PROGRAM"
    text = await _call("enrichment", {"dataset_id": did, "column": "cluster", "group": "A",
                                      "collections": ["h.all"]}, error=True)
    assert "get_markers" in text
    await _call("get_markers", {"dataset_id": did, "column": "cluster"})
    r = await _call("enrichment", {"dataset_id": did, "column": "cluster", "group": "A", "n_genes": 10,
                                   "collections": ["h.all"]})
    assert r["terms"]["rows"][0][0] == "HALLMARK_A_PROGRAM"
    r = await _call("enrichment", {"dataset_id": did, "de_result_id": cell["result_id"], "method": "gsea",
                                   "collections": ["h.all"], "min_size": 5})
    assert r["method"] == "gsea" and "up" in r
    text = await _call("enrichment", {"dataset_id": did}, error=True)
    assert "exactly one" in text

    res = await _call("list_results", {"dataset_id": did})
    kinds = {row["kind"] for row in res["rows"]}
    assert {"de", "composition"} <= kinds
    r = await _call("get_result", {"dataset_id": did, "result_id": de["result_id"], "limit": 3,
                                   "sort_by": "pval_adj"})
    assert r["kind"] == "de" and len(r["rows"]) == 3 and r["n_rows"] == de["n_genes_tested"]


async def test_compare_de_results(client, dataset_manager):
    did = _register(dataset_manager)
    scope = {"dataset_id": did, "column": "stim", "group_a": "STIM", "group_b": "CTRL",
             "within_column": "cluster", "within_value": "A", "replicate_key": "donor_id"}
    cell = await _call("differential_expression", scope)
    pb = await _call("differential_expression", {**scope, "method": "pseudobulk"})
    # A cell-level test across donors says its p values are optimistic; pseudobulk does not.
    assert any(w.startswith("cell-level test across donors") for w in cell["warnings"])
    assert not any(w.startswith("cell-level test") for w in pb["warnings"])
    r = await _call("compare_de_results", {"dataset_id": did, "result_a": cell["result_id"],
                                           "result_b": pb["result_id"], "limit": 5})
    assert r["a"]["method"] == "wilcoxon" and r["b"]["method"] == "pseudobulk"
    assert r["a"]["n"] == cell["n_up"] + cell["n_down"] and r["b"]["n"] == pb["n_up"] + pb["n_down"]
    both = r["both_same_sign"] + r["both_opposite_sign"]
    assert both == r["both_any_sign"] and "same direction" in r["both_note"]
    assert both + r["only_a"]["n"] == r["a"]["n"] and both + r["only_b"]["n"] == r["b"]["n"]
    assert r["both_same_sign"] >= 8 and r["both_opposite_sign"] == 0 and r["sign_agreement"] == 1.0
    assert r["only_a"]["columns"] == ["gene", "lfc_a", "lfc_b"] and len(r["only_a"]["rows"]) <= 5
    text = await _call("compare_de_results", {"dataset_id": did, "result_a": cell["result_id"],
                                              "result_b": "gone"}, error=True)
    assert "DE" in text or "result" in text


async def test_large_dataset_refusal_is_a_tool_error(client, dataset_manager, monkeypatch):
    from scview.core import large_mode

    did = _register(dataset_manager)

    def refuse(adaptor, what, why):
        raise large_mode.LargeDatasetError(what, why)

    monkeypatch.setattr(large_mode, "check", refuse)
    text = await _call("differential_expression", {"dataset_id": did, "column": "cluster", "group": "A"},
                       error=True)
    assert "Refused on a large dataset:" in text and "Differential expression" in text


# --- plots -------------------------------------------------------------------------------------

def _png_size(data: bytes) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return im.size


@pytest.mark.parametrize("args", [
    {"color_by": "cluster"}, {"gene": "G3"}, {"kind": "violin", "gene": "G3", "groupby": "cluster"},
    {"kind": "dotplot", "genes": ["G0", "G12", "G25"], "groupby": "cluster"},
])
async def test_plot_is_a_png_within_the_caps(client, dataset_manager, args):
    did = _register(dataset_manager)
    content = await _call("plot", {"dataset_id": did, **args})
    image = next(b for b in content if b.type == "image")
    data = base64.b64decode(image.data)
    assert image.mime_type == "image/png" and data.startswith(PNG)
    assert len(data) < 300_000 and max(_png_size(data)) <= 1600


@pytest.mark.parametrize("args", [
    {"color_by": "donor_id"}, {"kind": "violin", "gene": "G12", "groupby": "donor_id"},
    {"kind": "dotplot", "genes": ["G0", "G12"], "groupby": "donor_id"},
])
async def test_plot_within_one_subgroup(client, dataset_manager, args):
    did = _register(dataset_manager)
    content = await _call("plot", {"dataset_id": did, "within_column": "cluster", "within_value": "A", **args})
    text = next(b.text for b in content if b.type == "text")
    assert "cluster = A" in text
    if args.get("kind") != "dotplot":
        assert "240" in text  # type A's cells
    data = base64.b64decode(next(b for b in content if b.type == "image").data)
    assert data.startswith(PNG)
    text = await _call("plot", {"dataset_id": did, "within_column": "cluster", "within_value": "Z",
                                "color_by": "stim"}, error=True)
    assert "No cell has cluster = 'Z'" in text
    text = await _call("plot", {"dataset_id": did, "within_column": "cluster"}, error=True)
    assert "both" in text


async def test_dotplot_within_is_the_subgroups_cells(client, dataset_manager):
    did = _register(dataset_manager)
    d = await tools._dotplot_within(did, ["G0", "G12"], "stim", "", "cluster", "B")
    assert d["groups"] == ["CTRL", "STIM"] and d["genes"] == ["G0", "G12"]
    a = _adata()
    b_ctrl = ((a.obs["cluster"] == "B") & (a.obs["stim"] == "CTRL")).to_numpy()
    x = a[b_ctrl, ["G0", "G12"]].X.toarray()
    assert np.allclose(d["fraction"][0], (x > 0).mean(axis=0), atol=1e-3)
    assert d["mean"][1][1] > d["mean"][0][1]  # G12 up in STIM


def test_labels_skip_tiny_groups_and_move_off_each_other():
    from scview.mcp import plots

    rng = np.random.default_rng(0)
    xy = np.vstack([rng.normal(0, 0.01, (500, 2)), rng.normal(0, 0.01, (500, 2)),
                    rng.normal(5, 0.01, (1, 2)), rng.normal(10, 1, (500, 2))])
    codes = np.repeat([0, 1, 2, 3], [500, 500, 1, 500])
    spots = plots._label_spots(xy, codes, ["IgA PB", "IgG PB", "pDC", "T"])
    names = [n for n, _, _ in spots]
    assert "pDC" not in names and {"IgA PB", "IgG PB", "T"} == set(names)
    (_, _, ya), (_, _, yb) = [s for s in spots if s[0] in ("IgA PB", "IgG PB")]
    assert abs(ya - yb) > 0.2  # the two labels on one spot were moved apart


async def test_plot_draws_only_the_cells_an_embedding_places(client, dataset_manager):
    """A CELLxGENE embedding can leave cells out (NaN rows; Jäkel 2019: 4,903 of 17,799):
    colouring by a column with small groups failed in the label placement."""
    did = _register(dataset_manager, "nanumap")
    path = Path(dataset_manager.data_dir) / "uploads" / did / "data.h5ad"
    a = _adata().copy()
    a.obs["typ"] = pd.Categorical(np.where(np.arange(a.n_obs) < 4, "rare", a.obs["cluster"].astype(str)))
    a.obsm["X_umap"] = a.obsm["X_umap"].copy()
    a.obsm["X_umap"][100:200] = np.nan
    a.write_h5ad(path)
    content = await _call("plot", {"dataset_id": did, "color_by": "typ"})
    text = next(b.text for b in content if b.type == "text")
    assert "380 of 480 cells placed on X_umap (100 have no coordinates" in text
    assert base64.b64decode(next(b for b in content if b.type == "image").data).startswith(PNG)
    content = await _call("plot", {"dataset_id": did, "color_by": "donor_id",
                                   "within_column": "cluster", "within_value": "A"})
    assert "with cluster = A placed" in next(b.text for b in content if b.type == "text")


def test_label_spots_ignore_cells_without_coordinates():
    from scview.mcp import plots

    rng = np.random.default_rng(0)
    xy = np.vstack([rng.normal(0, 1, (1000, 2)), rng.normal(5, 0.1, (8, 2))])
    xy[::7] = np.nan  # in both groups: the small one (under 1%) failed on its empty core
    codes = np.repeat([0, 1], [1000, 8])
    names = [n for n, _, _ in plots._label_spots(xy, codes, ["big", "small"])]
    assert names == ["big", "small"]
    assert plots._label_spots(np.full((5, 2), np.nan), np.zeros(5, int), ["x"]) == []


async def test_plot_samples_a_big_dataset_and_says_so(client, dataset_manager, monkeypatch):
    from scview.mcp import plots

    did = _register(dataset_manager)
    monkeypatch.setattr(plots, "MAX_POINTS", 100)
    content = await _call("plot", {"dataset_id": did, "color_by": "stim"})
    assert "random 100 of 480 cells" in next(b.text for b in content if b.type == "text")
    text = await _call("plot", {"dataset_id": did, "embedding": "X_tsne"}, error=True)
    assert "X_umap" in text


# --- jobs ----------------------------------------------------------------------------------------

async def _finish(job_id: str) -> dict:
    for _ in range(40):
        r = await _call("job_status", {"job_id": job_id, "wait_seconds": 5})
        if r["status"] != "running":
            return r
    raise AssertionError("job did not finish")


async def test_pipeline_job_runs_to_complete(client, dataset_manager):
    did = _register(dataset_manager)
    r = await _call("run_pipeline", {"dataset_id": did, "steps": ["pca", "neighbors", "clustering"],
                                     "params": {"n_comps": 5, "clustering_resolution": 0.3}})
    assert r["status"] == "running" and r["job_id"]
    text = await _call("run_pipeline", {"dataset_id": did, "steps": ["pca"]}, error=True)
    assert "still running" in text
    done = await _finish(r["job_id"])
    assert done["status"] == "complete", done
    assert done["result"]["steps_run"] == ["pca", "neighbors", "clustering"]
    r = await _call("get_recipe", {"dataset_id": did})
    pca = next(s for s in r["steps"] if s["step"] == "pca")
    assert pca["params"]["n_comps"] == 5
    text = await _call("job_status", {"job_id": "nope"}, error=True)
    assert "No job" in text


async def test_cancel_leaves_a_stream_without_a_cancel_route(monkeypatch):
    left = asyncio.Event()

    async def stream(path, body, on_event, disconnect=None):
        await on_event("progress", {"message": "working"})
        await disconnect.wait()
        left.set()

    monkeypatch.setattr(jobs.api, "stream", stream)
    job = jobs.new("milo", "x", "/x", {}, progress_line=tools._line, finish=lambda j: {})
    await asyncio.sleep(0)
    r = await _call("job_status", {"job_id": job.id, "wait_seconds": 0})
    assert r["status"] == "running" and r["progress"] == "progress: working"
    r = await _call("cancel_job", {"job_id": job.id})
    assert r["status"] == "cancelled" and left.is_set()


async def test_cancel_uses_the_runs_cancel_route(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager)
    calls = []

    async def stream(path, body, on_event, disconnect=None):
        await on_event("step_start", {"step": "pca", "index": 0, "total": 1})
        while not calls:
            await asyncio.sleep(0.01)
        await on_event("complete", {"status": "cancelled", "steps_run": []})

    async def post(path, body=None, **q):
        calls.append(path)
        return {"cancelling": True}

    monkeypatch.setattr(jobs.api, "stream", stream)
    monkeypatch.setattr(tools.api, "post", post)
    r = await _call("run_pipeline", {"dataset_id": did, "steps": ["pca"]})
    r = await _call("cancel_job", {"job_id": r["job_id"]})
    assert calls == [f"/datasets/{did}/assessment/cancel"] and r["status"] == "cancelled"


async def test_celltypist_runs_the_annotation_step_as_a_job(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager)
    sent = {}

    async def stream(path, body, on_event, disconnect=None):
        sent.update(path=path, body=body)
        await on_event("complete", {"status": "complete", "steps_run": ["cell_type_annotation"]})

    monkeypatch.setattr(jobs.api, "stream", stream)
    r = await _call("annotate_celltypist", {"dataset_id": did, "model": "Immune_All_High.pkl"})
    done = await _finish(r["job_id"])
    assert done["status"] == "complete" and sent["body"]["steps"] == ["cell_type_annotation"]
    assert sent["body"]["params"]["annotation_method"] == "celltypist"
    assert sent["body"]["params"]["celltypist_model"] == "Immune_All_High.pkl"
    assert "celltypist" in done["result"]  # the route's summary (None: no such run on this data)


async def test_milo_job_on_the_graph(client, dataset_manager):
    did = _register(dataset_manager)
    r = await _call("milo", {"dataset_id": did, "condition_key": "stim", "sample_key": "donor_id",
                             "label_key": "cluster", "prop": 0.2})
    assert r["plan"]["design"] and r["job_id"]
    done = await _finish(r["job_id"])
    assert done["status"] == "complete", done
    res = done["result"]
    assert res["n_nhoods"] > 0 and res["top_neighbourhoods"]["columns"][0] == "label"
    assert "layouts" not in res and len(json.dumps(done)) < compact.MAX_CHARS


async def test_public_search_and_import_job(client, dataset_manager, fake):  # noqa: F811
    from tests.test_public_import import LIVER_B

    r = await _call("search_public_datasets", {"query": "liver", "limit": 5})
    assert r["datasets"][0]["dataset_version_id"] == LIVER_B and "size_mb" in r["datasets"][0]
    r = await _call("import_public_dataset", {"dataset_version_id": LIVER_B})
    done = await _finish(r["job_id"])
    assert done["status"] == "complete", done
    new = done["result"]["dataset_id"]
    assert done["dataset_id"] == new
    r = await _call("list_datasets", {})
    assert new in {d["id"] for d in r["datasets"]}


async def test_public_search_pages_with_offset_and_says_what_it_shows(client, fake, monkeypatch):  # noqa: F811
    first = await _call("search_public_datasets", {"limit": 2})
    assert first["n_total"] == 4 and first["n_shown"] == 2 and first["next_offset"] == 2
    rest = await _call("search_public_datasets", {"limit": 2, "offset": 2})
    assert rest["offset"] == 2 and rest["n_shown"] == 2 and "next_offset" not in rest
    ids = [d["dataset_version_id"] for d in first["datasets"] + rest["datasets"]]
    assert len(set(ids)) == 4
    # A page that does not fit the reply holds whole records, and the next page starts after them.
    monkeypatch.setattr(compact, "MAX_CHARS", 1200)
    small = await _call("search_public_datasets", {"limit": 4})
    assert 1 <= small["n_shown"] < 4 == small["n_total"] and len(small["datasets"]) == small["n_shown"]
    assert small["next_offset"] == small["n_shown"] and "truncated" not in small


# --- compact results -----------------------------------------------------------------------------

def test_numbers_keep_four_significant_digits_and_tiny_p_values():
    assert compact.num(1.23456789e-300) == 1.235e-300
    assert compact.num(0.000123456) == 0.0001235
    assert compact.num(float("nan")) is None and compact.num(np.float32(2.5)) == 2.5
    assert compact.num(True) is True and compact.num(7) == 7


def test_long_results_are_cut_to_fit_and_say_so():
    data = {"a": 1, "rows": [{"gene": f"G{i}", "p": 1e-5 * i} for i in range(2000)]}
    text = compact.dumps(data, max_chars=3000)
    out = json.loads(text)
    assert len(text) <= 3200 and out["a"] == 1
    assert out["truncated"]["rows"].endswith("of 2000 shown")


def test_long_results_are_cut_when_a_name_has_a_full_stop():
    """get_markers failed on groups such as C06.0-CD8 or an age of 6.5."""
    data = {"markers": {"C06.0-CD8": [["G", 1.0]] * 900, "6.5": [["G", 1.0]] * 800, "B": [["G", 1.0]]}}
    out = json.loads(compact.dumps(data, max_chars=2000))
    assert out["truncated"]["markers.C06.0-CD8"].endswith("of 900 shown")
    assert out["truncated"]["markers.6.5"].endswith("of 800 shown")
    assert len(out["markers"]["B"]) == 1
    nested = json.loads(compact.dumps({"a": [{"x.y": list(range(900))}, {}]}, max_chars=500))
    assert nested["truncated"]["a.0.x.y"].endswith("of 900 shown")


# --- guards over HTTP -----------------------------------------------------------------------------

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}}
HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


async def _post_init(settings: Settings, headers: dict | None = None, host: str = "127.0.0.1:8080"):
    app.dependency_overrides[get_settings_dep] = lambda: settings
    try:
        async with mcp_server.lifespan():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=f"http://{host}") as c:
                return await c.post("/mcp", json=INIT, headers={**HEADERS, **(headers or {})})
    finally:
        app.dependency_overrides.pop(get_settings_dep, None)


def _rpc(r: httpx.Response) -> dict:
    if r.headers.get("content-type", "").startswith("application/json"):
        return r.json()
    data = [ln[5:].strip() for ln in r.text.splitlines() if ln.startswith("data:")]
    return json.loads(data[-1])


async def test_initialize_over_http_sends_the_instructions(tmp_data_dir):
    r = await _post_init(Settings(DATA_DIR=str(tmp_data_dir)))
    assert r.status_code == 200, r.text
    result = _rpc(r)["result"]
    assert result["serverInfo"]["name"] == "scview"
    text = result["instructions"]
    assert "list_datasets" in text and "pseudobulk" in text and "/api/v1/datasets/upload" in text
    assert 10 <= len(text.splitlines()) <= 20


async def test_disabled_in_public_mode_unless_turned_on(tmp_data_dir):
    r = await _post_init(Settings(DATA_DIR=str(tmp_data_dir), DEPLOYMENT_MODE="public"))
    assert r.status_code == 404
    r = await _post_init(Settings(DATA_DIR=str(tmp_data_dir), DEPLOYMENT_MODE="public", MCP_ENABLED=True))
    assert r.status_code == 200
    r = await _post_init(Settings(DATA_DIR=str(tmp_data_dir), MCP_ENABLED=False))
    assert r.status_code == 404


async def test_access_token_is_required_when_set(tmp_data_dir):
    s = Settings(DATA_DIR=str(tmp_data_dir), ACCESS_TOKEN="s3cret")
    assert (await _post_init(s)).status_code == 401
    assert (await _post_init(s, {"authorization": "Bearer wrong"})).status_code == 401
    assert (await _post_init(s, {"authorization": "Bearer s3cret"})).status_code == 200
    assert (await _post_init(s, {"x-access-token": "s3cret"})).status_code == 200


async def test_hostile_origin_and_host_are_refused(tmp_data_dir):
    s = Settings(DATA_DIR=str(tmp_data_dir))
    r = await _post_init(s, {"origin": "http://evil.example"})
    assert r.status_code == 403 and "MCP_ALLOWED_ORIGINS" in r.json()["detail"]
    assert (await _post_init(s, {"origin": "http://localhost:3000"})).status_code == 200
    assert (await _post_init(s, {"origin": "http://127.0.0.1:8080"})).status_code == 200
    assert (await _post_init(s, host="evil.example")).status_code == 421  # DNS rebinding
    assert (await _post_init(s, host="localhost")).status_code == 200
    lan = Settings(DATA_DIR=str(tmp_data_dir), MCP_ALLOWED_ORIGINS="http://192.168.1.5:8080")
    assert (await _post_init(lan, {"origin": "http://192.168.1.5:8080"}, host="192.168.1.5:8080")).status_code == 200
    assert (await _post_init(lan, {"origin": "http://192.168.1.6:8080"}, host="192.168.1.5:8080")).status_code == 403


async def test_any_route_missing_column_names_the_closest(client, dataset_manager):
    did = _register(dataset_manager)
    text = await _call("per_donor_expression", {"dataset_id": did, "gene": "G1", "groupby": "clustr"},
                       error=True)
    assert "Column 'clustr' not found." in text and "Closest: cluster" in text
