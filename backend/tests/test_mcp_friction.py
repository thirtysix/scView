"""MCP friction from QA round 10 (v0.92): replies cut with no way past (cluster_evidence,
describe_column, cell_ontology_ids, a job's result read through job_status), asked genes in
differential_expression, argument names, and the dataset's storage state in get_dataset."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import cluster_evidence as CE
from scview.mcp import jobs, tools
from tests.test_cell_ontology_ids import _adata as _labels_adata
from tests.test_cell_ontology_ids import _register as _register_labels
from tests.test_cell_ontology_ids import cl_dir  # noqa: F401 — fixture
from tests.test_cluster_evidence import _planted_register
from tests.test_mcp import _call, _register, msigdb_dir, test_settings  # noqa: F401 — fixtures


# --- paging --------------------------------------------------------------------------------------

async def test_cluster_evidence_pages_and_names_every_group(client, dataset_manager, monkeypatch):
    did = _planted_register(dataset_manager, "evp")
    monkeypatch.setattr(CE, "_on_disk", lambda: (None, None))
    r = await _call("cluster_evidence", {"dataset_id": did, "limit": 3})
    groups = [row[0] for row in r["all_groups"]["rows"]]
    assert len(groups) == 7 and [c["group"] for c in r["clusters"]] == groups[:3]
    assert r["next_offset"] == 3 and "offset=3" in r["more"] and "3 of 7" in r["n_shown"]
    r2 = await _call("cluster_evidence", {"dataset_id": did, "limit": 3, "offset": 6})
    assert [c["group"] for c in r2["clusters"]] == groups[6:] and "next_offset" not in r2
    r3 = await _call("cluster_evidence", {"dataset_id": did, "clusters": ["5"]})
    assert [c["group"] for c in r3["clusters"]] == ["5"] and any("low quality" in t for t in r3["clusters"][0]["evidence"])
    text = await _call("cluster_evidence", {"dataset_id": did, "clusters": ["99"]}, error=True)
    assert "No group '99'" in text and "0" in text


async def test_cluster_evidence_page_ends_on_a_whole_group_when_the_size_bites(client, dataset_manager,
                                                                              monkeypatch):
    """QA-10: 14 of 29 groups shown, cut by size with no offset; the page now ends where it
    fits and says where the next starts, so no group is skipped between pages."""
    did = _planted_register(dataset_manager, "evq")
    monkeypatch.setattr(CE, "_on_disk", lambda: (None, None))
    monkeypatch.setattr(tools, "EVIDENCE_CHARS", 1500)
    seen, offset = [], 0
    for _ in range(10):
        r = await _call("cluster_evidence", {"dataset_id": did, "offset": offset})
        assert "truncated" not in r
        seen += [c["group"] for c in r["clusters"]]
        if "next_offset" not in r:
            break
        assert len(r["clusters"]) < 7
        offset = r["next_offset"]
    assert seen == [row[0] for row in r["all_groups"]["rows"]]


async def test_describe_column_pages_the_values(client, dataset_manager):
    did = _register(dataset_manager)
    r = await _call("describe_column", {"dataset_id": did, "column": "donor_id", "limit": 3})
    assert len(r["counts"]) == 3 and r["next_offset"] == 3
    r = await _call("describe_column", {"dataset_id": did, "column": "donor_id", "limit": 3, "offset": 3})
    assert len(r["counts"]) == 1 and "next_offset" not in r


async def test_cell_ontology_ids_pages(client, dataset_manager, cl_dir):  # noqa: F811
    did = _register_labels(dataset_manager, _labels_adata(["B", "NK", "CD14 Mono"]), "clpage")
    r = await _call("cell_ontology_ids", {"dataset_id": did, "column": "cell_type", "limit": 2})
    assert len(r["labels"]) == 2 and r["next_offset"] == 2 and r["n_labels"] == 3
    r = await _call("cell_ontology_ids", {"dataset_id": did, "column": "cell_type", "offset": 2})
    assert len(r["labels"]) == 1 and "next_offset" not in r


async def test_job_status_gives_a_result_at_its_starting_tools_size():
    rows = [{"gene": f"G{i}", "value": i} for i in range(400)]
    job = jobs.Job(id="bigjob", kind="t", dataset_id=None, path="", body={}, progress_line=lambda e, d: None,
                   finish=lambda j: {}, status="complete", result={"rows": rows}, max_chars=10**6)
    job.done.set()
    jobs._jobs[job.id] = job
    try:
        r = await _call("job_status", {"job_id": "bigjob", "wait_seconds": 0})
        assert len(r["result"]["rows"]) == 400 and "truncated" not in r
    finally:
        jobs._jobs.pop("bigjob", None)


# --- differential_expression genes=[...] --------------------------------------------------------

def _many_samples() -> ad.AnnData:
    """42 donor samples (21 per condition), 12 cells each, 40 genes: G0-G9 up in STIM."""
    rng = np.random.default_rng(1)
    rows, obs = [], []
    for d in range(42):
        cond = "STIM" if d % 2 else "CTRL"
        for _ in range(12):
            rate = np.full(40, 3.0)
            if cond == "STIM":
                rate[:10] = 9
            rows.append(rng.poisson(rate))
            obs.append({"donor_id": f"D{d}", "stim": cond})
    counts = np.asarray(rows, dtype=np.float32)
    obs = pd.DataFrame(obs, index=[f"c{i}" for i in range(len(rows))]).astype("category")
    a = ad.AnnData(sp.csr_matrix(np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)), obs=obs)
    a.var_names = [f"G{i}" for i in range(40)]
    a.layers["counts"] = sp.csr_matrix(counts)
    return a


def _register_adata(dm, a: ad.AnnData, did: str) -> str:
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")
    return did


async def test_pseudobulk_asked_genes_come_back_whole(client, dataset_manager):
    """QA-10: genes=[10 genes] gave 5 of 10 (each row carried 42 samples' counts)."""
    did = _register_adata(dataset_manager, _many_samples(), "mpb42")
    asked = [f"G{i}" for i in range(0, 20, 2)]
    r = await _call("differential_expression", {
        "dataset_id": did, "column": "stim", "group_a": "STIM", "group_b": "CTRL", "method": "pseudobulk",
        "replicate_key": "donor_id", "genes": asked})
    assert [g["gene"] for g in r["asked_genes"]] == asked and "asked_genes" not in r.get("truncated", {})
    g0 = r["asked_genes"][0]
    assert g0["status"] == "tested" and "counts" not in g0 and "per_donor_expression" in r["asked_genes_note"]
    assert {side["n_samples"] for side in g0["counts_per_side"].values()} == {21}


async def test_few_asked_genes_keep_every_samples_counts(client, dataset_manager):
    did = _register_adata(dataset_manager, _many_samples(), "mpb42b")
    r = await _call("differential_expression", {
        "dataset_id": did, "column": "stim", "group_a": "STIM", "group_b": "CTRL", "method": "pseudobulk",
        "replicate_key": "donor_id", "genes": ["G1"]})
    (g,) = r["asked_genes"]
    assert sum(len(v) for v in g["counts"].values()) == 42 and "asked_genes_note" not in r


# --- argument names ----------------------------------------------------------------------------

async def test_the_common_names_are_taken_and_others_name_the_argument_meant(client, dataset_manager):
    did = _register(dataset_manager)
    by_col = await _call("crosstab", {"dataset_id": did, "row": "donor_id", "col": "stim"})
    by_column = await _call("crosstab", {"dataset_id": did, "row": "donor_id", "column": "stim"})
    assert by_column == by_col
    r = await _call("sex_check", {"dataset_id": did, "sample_column": "donor_id"})
    assert r["column"] == "donor_id"
    # A family name: library_concordance's sample_column given as replicate_key.
    a = await _call("library_concordance", {"dataset_id": did, "replicate_key": "donor_id"})
    assert a == await _call("library_concordance", {"dataset_id": did, "sample_column": "donor_id"})
    text = await _call("cell_ontology_ids", {"dataset_id": did, "colum": "stim"}, error=True)
    assert "Unknown argument 'colum' for cell_ontology_ids. Did you mean 'column'?" in text
    text = await _call("memory_status", {"limit": 5}, error=True)
    assert "Unknown argument 'limit' for memory_status" in text
    # The tool's own name and an alias both given: refused, never one silently dropped.
    text = await _call("crosstab", {"dataset_id": did, "row": "donor_id", "col": "stim", "column": "sex"},
                       error=True)
    assert "Unknown argument 'column'" in text


# --- get_dataset: how the matrices are held ------------------------------------------------------

async def test_get_dataset_says_in_memory_backed_or_large_and_what_that_allows(client, dataset_manager,
                                                                             monkeypatch):
    from scview.core import anndata_adaptor, large_mode
    from tests.large_fixture import counts_adata, make_large

    did = _register(dataset_manager)
    s = (await _call("get_dataset", {"dataset_id": did}))["storage"]
    assert s["state"] == "in_memory" and "copy-number inference" in s["if_converted"]
    assert "available_gb" in s and "read_in_gb" not in s

    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    did_b = _register_adata(dataset_manager, _many_samples(), "mbacked")
    s = (await _call("get_dataset", {"dataset_id": did_b}))["storage"]
    assert s["state"] == "backed" and s["read_in_gb"] >= 0 and s["read_in_fits_now"] is True
    assert "read_in_gb" in s["text"] and "if_converted" in s

    folder = Path(dataset_manager.data_dir) / "uploads" / "mlarge"
    make_large(folder, counts_adata())
    (folder / "metadata.json").write_text(json.dumps({"id": "mlarge", "name": "mlarge", "status": "ready"}))
    d = await _call("get_dataset", {"dataset_id": "mlarge"})
    assert d["large_mode"] is True and d["storage"]["state"] == "large_mode"
    assert d["storage"]["off_in_large_mode"] == list(large_mode.OFF_IN_LARGE_MODE)
    assert "if_converted" not in d["storage"]


@pytest.fixture(autouse=True)
def _no_jobs_left():
    yield
    assert not jobs.running()
