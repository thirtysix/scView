"""The MCP tools QA round 10 had to reach by REST (scview/mcp/checks.py): copy number as a
job + get_cnv, the count-split, merge and variable-gene checks as jobs. Called through the
SDK's client in process, as test_mcp.py does."""

from __future__ import annotations

import pytest

from scview.core import cnv as cnv_core
from scview.mcp import jobs, tools
from tests.test_cnv import STEP, WINDOW, _tumour
from tests.test_hvg_sensitivity import _processed as _hvg_processed
from tests.test_hvg_sensitivity import _register
from tests.test_mcp import _call, _finish, msigdb_dir, test_settings  # noqa: F401 — fixtures
from tests.test_mcp import _register as _register_mcp
from tests.test_merge_check import _processed, _types

NEW_TOOLS = {"cnv", "get_cnv", "count_split_check", "merge_check", "variable_gene_check", "rename_category",
             "coexpression", "deconvolution", "deconvolution_check", "get_deconvolution"}


async def _done(r: dict) -> dict:
    """A job tool's reply: the result when it ended within its wait, else the finished job's."""
    if r.get("status") == "running":
        r = await _finish(r["job_id"])
    assert r["status"] == "complete", r
    return r["result"]


@pytest.fixture(autouse=True)
def _no_jobs_left():
    yield
    assert not jobs.running()


async def test_the_new_tools_are_listed():
    from mcp import Client

    from scview.mcp.server import SERVER

    async with Client(SERVER) as c:
        listed = {t.name: t for t in (await c.list_tools()).tools}
    assert NEW_TOOLS <= set(listed) and len(listed) == len(tools.TOOLS)
    assert listed["get_cnv"].annotations.read_only_hint is True
    assert listed["cnv"].annotations.read_only_hint is False
    from scview.mcp.server import INSTRUCTIONS

    named = set(INSTRUCTIONS.replace("(", " ").replace(",", " ").replace(".", " ").replace(":", " ").split())
    assert NEW_TOOLS - {"get_deconvolution"} <= named  # the agent's first read names them


async def test_cnv_is_a_job_and_get_cnv_reads_it_back(client, dataset_manager):
    did = _register(dataset_manager, _tumour(), "mcn")
    before = await _call("get_cnv", {"dataset_id": did})
    assert before["available"] is False and before["runnable"]["ok"] is True and before["estimate"]["seconds"] > 0
    r = await _done(await _call("cnv", {"dataset_id": did, "reference_column": "cell_type",
                                        "reference_groups": ["T", "B"], "window": WINDOW, "step": STEP}))
    cols = r["clusters"]["columns"]
    rows = [dict(zip(cols, row)) for row in r["clusters"]["rows"]]
    # QA round 12: the table read "high true" beside "called false". One status column, explained
    assert {"high", "called", "candidate"}.isdisjoint(cols) and {"status", "rule"} <= set(cols)
    high = [c for c in rows if c["status"] == "candidate"]  # no tumour in the metadata: nothing called
    assert high and all(c["rule"] == "ratio" for c in high) and not any(c["status"] == "called" for c in rows)
    assert "'candidate' = passes the CNV-high rule but is NOT called" in r["note"] and "tumour=true" in r["note"]
    assert "cnv_leiden" in r["note"] and "cnv_cluster" not in r["note"]
    assert any("chr7" in c["gains"] for c in high) and any("chr10" in c["losses"] for c in high)
    assert r["reference_groups"] == ["T", "B"] and r["n_reference_cells"] == 240 and "chromosomes" not in r
    groups = {row[0]: row for row in r["by_group"]["rows"]}
    assert set(groups) == {"T", "B", "Epi"} and r["by_group"]["column"] == "cell_type"
    again = await _call("get_cnv", {"dataset_id": did, "groupby": "cell_type"})
    assert again["clusters"] == r["clusters"]
    adata = (await dataset_manager.get_or_load_dataset(did)).adata
    assert {cnv_core.SCORE_COL, cnv_core.CLUSTER_COL} <= set(adata.obs.columns)


async def test_cnv_refusals_are_the_routes_words(client, dataset_manager):
    did = _register(dataset_manager, _tumour(), "mcn2")
    r = await _call("cnv", {"dataset_id": did, "reference_column": "cell_type", "reference_groups": ["Nope"],
                            "window": WINDOW, "step": STEP})
    if r.get("status") == "running":
        r = await _finish(r["job_id"])
    assert r["status"] == "error" and "Nope" in r["error"]


async def test_count_split_check_job(client, dataset_manager):
    did = _register(dataset_manager, _processed(), "mcs")
    r = await _done(await _call("count_split_check", {"dataset_id": did, "limit": 50}))
    assert r["groups"]["n_total"] == r["n_groups"] and "kept" in r["groups"]["columns"]
    assert "double dipping" in r["note"]
    plain = _register(dataset_manager, _types(), "mcs2")
    text = await _call("count_split_check", {"dataset_id": plain}, error=True)
    assert "cannot run here" in text


async def test_merge_check_job_then_merge_pairs_saves(client, dataset_manager):
    did = _register(dataset_manager, _processed(), "mmc")
    r = await _done(await _call("merge_check", {"dataset_id": did}))
    cols = r["pairs"]["columns"]
    pair = next(dict(zip(cols, row)) for row in r["pairs"]["rows"] if dict(zip(cols, row))["candidate"])
    assert r["n_candidates"] >= 1 and r["train"]["n_clusters"] > 0
    saved = await _call("merge_check", {"dataset_id": did, "merge_pairs": [[pair["a"], pair["b"]]]})
    assert saved["column"] == "scview_leiden_r2.0_merged"
    d = await _call("get_dataset", {"dataset_id": did})
    assert "scview_leiden_r2.0_merged" in [row[0] for row in d["obs_columns"]["rows"]]
    text = await _call("merge_check", {"dataset_id": did, "merge_pairs": [["0"]]}, error=True)
    assert "pairs of two" in text


async def test_variable_gene_check_keeps_every_setting(client, dataset_manager):
    did = _register(dataset_manager, _hvg_processed(), "mhv")
    settings = [{"flavor": "seurat", "n_top_genes": 200}, {"flavor": "cell_ranger", "n_top_genes": 200}]
    r = await _done(await _call("variable_gene_check", {"dataset_id": did, "settings": settings}))
    rows = [dict(zip(r["settings"]["columns"], row)) for row in r["settings"]["rows"]]
    assert [x["key"] for x in rows] == ["seurat_200", "cell_ranger_200"] and rows[0]["is_current"] is True
    assert rows[0]["ari"] == 1.0
    text = await _call("variable_gene_check", {"dataset_id": did, "settings": [{"flavor": "seurat"}]}, error=True)
    assert "n_top_genes" in text


# --- rename / merge a category, co-expression ----------------------------------------------------

async def test_rename_category_renames_then_merges(client, dataset_manager):
    did = _register_mcp(dataset_manager, "mrn")
    r = await _call("rename_category", {"dataset_id": did, "column": "cluster", "old": "A", "new": "T"})
    assert r["merged"] is False and r["n_cells_renamed"] == 240 and r["new"] == "T"
    r = await _call("rename_category", {"dataset_id": did, "column": "cluster", "old": "T", "new": "B"})
    assert r["merged"] is True and r["n_cells_now"] == 480
    d = await _call("describe_column", {"dataset_id": did, "column": "cluster"})
    assert d["counts"] == [["B", 480]]
    text = await _call("rename_category", {"dataset_id": did, "column": "cluster", "old": "Z", "new": "Y"},
                       error=True)
    assert "'Z' is not a value of 'cluster'" in text and "B" in text
    text = await _call("rename_category", {"dataset_id": did, "column": "clustr", "old": "Z", "new": "Y"},
                       error=True)
    assert "cluster" in text  # the closest column named


async def test_coexpression_over_all_cells_and_one_group(client, dataset_manager):
    did = _register_mcp(dataset_manager, "mco")
    r = await _call("coexpression", {"dataset_id": did, "gene": "G0", "limit": 9})
    top = {row[0] for row in r["positive"]["rows"]}
    assert top == {f"G{i}" for i in range(1, 10)} and r["n_cells"] == 480 and r["scope"] == "all cells"
    r = await _call("coexpression", {"dataset_id": did, "gene": "G0", "column": "cluster", "value": "A"})
    assert r["n_cells"] == 240 and r["scope"] == "cluster = A"
    flt = {"op": "and", "items": [{"kind": "category", "column": "stim", "values": ["STIM"]}]}
    r = await _call("coexpression", {"dataset_id": did, "gene": "G10", "filter": flt})
    assert r["n_cells"] == 240 and r["scope"] == "selection"
    text = await _call("coexpression", {"dataset_id": did, "gene": "NOPE"}, error=True)
    assert "NOPE" in text


# --- bulk deconvolution -----------------------------------------------------------------------------

async def test_deconvolution_from_a_server_path_rerun_and_read_back(client, dataset_manager, tmp_path,
                                                                    monkeypatch):
    import gzip

    from scview.mcp import api
    from tests.test_deconvolution import TYPES, _bulk_file, synthetic
    from tests.test_deconvolution import _register as _register_dc

    a, bulk, names = synthetic()
    did = _register_dc(dataset_manager, a, "mdc")
    empty = await _call("get_deconvolution", {"dataset_id": did})
    assert empty["available"] is False and empty["defaults"]["n_donors"] == 4
    text = await _call("deconvolution", {"dataset_id": did}, error=True)
    assert "No earlier deconvolution" in text
    share = tmp_path / "share"
    share.mkdir()
    (share / "bulk.tsv.gz").write_bytes(gzip.compress(_bulk_file(bulk, names)))
    text = await _call("deconvolution", {"dataset_id": did, "path": str(share / "bulk.tsv.gz")}, error=True)
    assert "MCP_IMPORT_DIRS" in text  # off until the server allows a folder
    monkeypatch.setattr(api.settings(), "MCP_IMPORT_DIRS", str(share))
    text = await _call("deconvolution", {"dataset_id": did, "path": str(tmp_path / "x.tsv")}, error=True)
    assert "does not exist" in text
    r = await _call("deconvolution", {"dataset_id": did, "path": str(share / "bulk.tsv.gz")})
    assert r["method"] == "weighted" and r["n_samples"] == 3 and r["filename"] == "bulk.tsv.gz"
    cols = r["cell_fractions"]["columns"]
    assert cols[1:1 + len(TYPES)] == TYPES
    s1 = dict(zip(cols, r["cell_fractions"]["rows"][0]))
    assert s1["sample"] == "s1" and abs(s1["B cell"] - 0.4) < 0.05 and s1["converged"] is True
    again = await _call("deconvolution", {"dataset_id": did, "method": "nnls"})
    assert again["method"] == "nnls" and again["filename"] == "bulk.tsv.gz"
    last = await _call("get_deconvolution", {"dataset_id": did})
    assert last["result_id"] == again["result_id"]


async def test_deconvolution_check_is_a_job(client, dataset_manager):
    from tests.test_deconvolution import _register as _register_dc
    from tests.test_deconvolution import synthetic

    a, _, _ = synthetic(seed=2)
    did = _register_dc(dataset_manager, a, "mdc2")
    r = await _done(await _call("deconvolution_check", {"dataset_id": did, "n_mixtures": 5, "seed": 3}))
    assert r["methods"] == ["weighted", "nnls"] and r["n_donors"] == 4 and r["overall"]["n_total"] == 2
    assert "points" not in r and r["per_type"]["n_total"] >= 4
    last = await _call("get_deconvolution", {"dataset_id": did, "kind": "check"})
    assert last["result_id"] == r["result_id"]
