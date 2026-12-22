"""Long MCP calls as jobs (v1.01, QA round 13 friction 2): score_gene_set, set_labels,
rename_category, combine_columns, remove_saved_score and import_labels answer at once when
quick and with a job id past ``jobs.QUICK_SECONDS``; the job goes on when the client goes away;
label edits of one dataset land in the order asked. And the label table upload that lets an
atlas-sized table reach import_labels by id."""

from __future__ import annotations

import asyncio
import gzip
import os
import re
import threading
import time

import pytest

from scview.core import label_tables
from scview.mcp import jobs
from tests.test_mcp import _call, _finish, _register  # noqa: F401
from tests.test_mcp import msigdb_dir, test_settings  # noqa: F401 — fixtures
from tests.test_public_import import fake  # noqa: F401 — fixture

API = "/api/v1"
D0 = {"op": "and", "items": [{"kind": "category", "column": "donor_id", "values": ["D0"]}]}


def _held(monkeypatch, target: str):
    """``target`` (module path + name) waits for the gate before it runs; (reached, gate)."""
    import importlib

    mod, name = target.rsplit(".", 1)
    module = importlib.import_module(mod)
    real = getattr(module, name)
    reached, gate = threading.Event(), threading.Event()

    def held(*args, **kw):
        reached.set()
        gate.wait(30)
        return real(*args, **kw)

    monkeypatch.setattr(module, name, held)
    return reached, gate


def _held_post(monkeypatch, suffix: str):
    """The MCP tools' route calls ending in ``suffix`` wait for the gate (a slow save, whatever
    the route does underneath); (reached, gate) as asyncio events."""
    from scview.mcp import tools

    real = tools._post
    reached, gate = asyncio.Event(), asyncio.Event()

    async def held(path, *args, **kw):
        if path.endswith(suffix):
            reached.set()
            await asyncio.wait_for(gate.wait(), 30)
        return await real(path, *args, **kw)

    monkeypatch.setattr(tools, "_post", held)
    return reached, gate


async def test_score_gene_set_is_a_job_past_the_wait_with_the_same_answer(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager, "lscore")
    args = {"dataset_id": did, "genes": [f"G{i}" for i in range(10)], "groupby": "cluster"}
    quick = await _call("score_gene_set", args)
    assert "job_id" not in quick and quick["rows"][0]["group"] == "A"
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    reached, gate = _held(monkeypatch, "scview.api.v1.genesets._score_genes")
    r = await _call("score_gene_set", args)
    try:
        assert r["status"] == "running" and r["kind"] == "score_gene_set" and "job_status" in r["next"]
        assert await asyncio.to_thread(reached.wait, 30)
        # the same call again while it runs is refused; another set is not
        assert "with these arguments" in await _call("score_gene_set", args, error=True)
        assert "cannot be stopped" in await _call("cancel_job", {"job_id": r["job_id"]}, error=True)
    finally:
        gate.set()
    done = await _finish(r["job_id"])
    assert done["status"] == "complete" and done["result"] == quick


async def test_label_edits_as_jobs_land_in_the_order_asked(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager, "ledits")
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    reached, gate = _held_post(monkeypatch, "/labels")
    first = await _call("set_labels", {"dataset_id": did, "column": "sample", "label": "first", "filter": D0,
                                       "new_column": True})
    try:
        assert first["status"] == "running" and first["kind"] == "set_labels" and "saves" in first["note"]
        await asyncio.wait_for(reached.wait(), 30)
        # Asked while the first one saves: its filter reads the first one's labels, so it waits for it.
        second = await _call("set_labels", {"dataset_id": did, "column": "sample", "label": "second", "filter": {
            "op": "and", "items": [{"kind": "category", "column": "sample", "values": ["first"]},
                                   {"kind": "category", "column": "stim", "values": ["STIM"]}]}})
        renamed = await _call("rename_category", {"dataset_id": did, "column": "sample", "old": "second",
                                                  "new": "D0 STIM"})
        await asyncio.sleep(0.3)
        assert "waiting for job" in (await _call("job_status", {"job_id": second["job_id"],
                                                                "wait_seconds": 0}))["progress"]
    finally:
        gate.set()
    assert (await _finish(first["job_id"]))["result"]["n_labelled"] == 120
    assert (await _finish(second["job_id"]))["result"]["n_labelled"] == 60
    assert (await _finish(renamed["job_id"]))["result"]["n_cells_renamed"] == 60
    counts = dict((await _call("describe_column", {"dataset_id": did, "column": "sample"}))["counts"])
    assert counts == {"Unassigned": 360, "first": 60, "D0 STIM": 60}
    combined = await _call("combine_columns", {"dataset_id": did, "columns": ["donor_id", "stim"], "name": "ds"})
    done = combined if "job_id" not in combined else (await _finish(combined["job_id"]))["result"]
    assert done["dataset_id"] == did
    # an error past the wait is the job's error
    bad = await _call("rename_category", {"dataset_id": did, "column": "sample", "old": "nope", "new": "x"})
    assert (await _finish(bad["job_id"]))["status"] == "error"
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 20.0)
    assert "not a value" in await _call("rename_category", {"dataset_id": did, "column": "sample", "old": "nope",
                                                             "new": "x"}, error=True)


async def test_a_job_goes_on_when_the_call_that_started_it_is_cancelled(client, dataset_manager, monkeypatch):
    """A client that goes away mid-call (the tool call is cancelled): the save still lands."""
    from mcp import Client

    from scview.mcp.server import SERVER

    did = _register(dataset_manager, "lgone")
    reached, gate = _held_post(monkeypatch, "/labels")

    async def call():
        async with Client(SERVER) as c:
            await c.call_tool("set_labels", {"dataset_id": did, "column": "gone", "label": "kept", "filter": D0,
                                             "new_column": True})

    task = asyncio.create_task(call())
    await asyncio.wait_for(reached.wait(), 30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()
    # the call was cut before its job id came back: job_status lists the dataset's jobs
    listed = await _call("job_status", {"dataset_id": did})
    assert [(j["kind"], j["status"]) for j in listed["jobs"]] == [("set_labels", "running")]
    job = jobs.get(listed["jobs"][0]["job_id"])
    await asyncio.wait_for(job.done.wait(), 30)
    assert job.status == "complete" and job.result["n_labelled"] == 120
    counts = dict((await _call("describe_column", {"dataset_id": did, "column": "gone"}))["counts"])
    assert counts == {"Unassigned": 360, "kept": 120}


async def test_an_uploaded_label_table_is_imported_by_id(client, dataset_manager, test_settings):
    did = _register(dataset_manager, "ltable")
    names = [f"c{i}" for i in range(480)]
    text = "barcode\tauthor\n" + "".join(f"{n}\t{'T' if i % 2 else 'B'}\n" for i, n in enumerate(names))
    r = await client.post(f"{API}/datasets/{did}/labels/upload-table",
                          files={"file": ("my labels.tsv.gz", gzip.compress(text.encode()))})
    assert r.status_code == 200, r.text
    up = r.json()
    assert up["columns"] == ["barcode", "author"] and up["n_rows"] == 480 and up["filename"] == "my_labels.tsv.gz"
    tid = up["table_id"]
    dry = await _call("import_labels", {"dataset_id": did, "column": "author", "table_id": tid, "dry_run": True})
    assert dry["n_matched"] == 480 and dry["dry_run"] is True
    done = await _call("import_labels", {"dataset_id": did, "column": "author", "table_id": tid})
    assert done["n_matched"] == 480 and "crosstab" in done["next"]
    counts = dict((await _call("describe_column", {"dataset_id": did, "column": "author"}))["counts"])
    assert counts == {"B": 240, "T": 240}
    assert "not a table id" in await _call("import_labels", {"dataset_id": did, "column": "x",
                                                             "table_id": "../etc"}, error=True)
    assert "upload it again" in await _call("import_labels", {"dataset_id": did, "column": "x",
                                                              "table_id": "0" * 32}, error=True)
    assert (await client.post(f"{API}/datasets/nope/labels/upload-table",
                              files={"file": ("a.tsv", b"a\tb\n")})).status_code == 404
    assert (await client.post(f"{API}/datasets/{did}/labels/upload-table",
                              files={"file": ("a.tsv", b"  ")})).status_code == 400
    recipe = await _call("upload_instructions", {})
    recipe = recipe[0].text if isinstance(recipe, list) else str(recipe)
    assert "/labels/upload-table" in recipe
    # each route's answer as the route gives it: the plain upload says "id", the session commit "dataset_id"
    from scview.api.v1.datasets import DatasetUploadResponse

    upload = next(line for line in recipe.splitlines() if "/datasets/upload " in line)
    assert set(DatasetUploadResponse.model_fields) <= set(re.findall(r'"(\w+)"', upload))
    assert '{"dataset_id"' in next(line for line in recipe.splitlines() if "/commit" in line)


def test_label_tables_expire(tmp_path):
    kept = label_tables.store(tmp_path, b"barcode\tlabel\nc1\tA\n", "t.tsv")
    old = label_tables.root(tmp_path) / kept["table_id"]
    past = time.time() - (label_tables.TTL_HOURS + 1) * 3600
    os.utime(old, (past, past))
    assert label_tables.sweep(tmp_path) == 1 and not old.exists()
    with pytest.raises(label_tables.TableNotFound):
        label_tables.read(tmp_path, kept["table_id"])


async def test_a_cut_scoring_request_ends_its_hold_with_the_work_and_settles_its_read_in(
        client, dataset_manager, monkeypatch):
    """Bug 6 (QA round 13): a scoring request whose client went away (uvicorn / the MCP SDK cancel
    its task) holds its read until the scoring thread ends, then lets go AND settles the backed
    read-in, as a finished request does. On 1.0.0 the settle was skipped: the read-in copy stayed
    on the adaptor (3.8 GB at the atlas) until the next scoring call. A raw ASGI call."""
    from scview.api.v1 import genesets
    from scview.core import memory_budget
    from scview.mcp import api

    did = _register(dataset_manager, "lcut")
    gb = 1 << 30
    monkeypatch.setattr(memory_budget, "read_budget",  # CI runners have no container limit
                        lambda *a, **k: memory_budget.MemoryBudget(8 * gb, 1 * gb, True, "container limit"))
    monkeypatch.setattr(genesets, "_scoring_need", lambda adaptor, method: 1000)
    monkeypatch.setattr(genesets, "_read_in_bytes", lambda adaptor: 500)  # as read in from a backed file
    settled: list[tuple[str, bool]] = []

    async def settle(dataset_id):
        settled.append((dataset_id, dataset_id in dataset_manager._reading))
        return False

    monkeypatch.setattr(dataset_manager, "settle_read_in", settle)
    reached, gate = _held(monkeypatch, "scview.api.v1.genesets._score_genes")
    body = {"gene_set": [f"G{i}" for i in range(10)], "score_name": "cut", "save": True}
    task = asyncio.ensure_future(api._call("POST", f"/datasets/{did}/genesets/score", None, body, None, None))
    try:
        assert await asyncio.to_thread(reached.wait, 30)
        assert did in dataset_manager._reading
        task.cancel()  # the client went away
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)
        assert did in dataset_manager._reading and settled == []  # the scoring still runs: still held
        act = (await client.get(f"{API}/datasets/{did}/activity")).json()
        assert [c["kind"] for c in act["compute"]] == ["geneset_score"]
    finally:
        gate.set()
    for _ in range(100):
        if settled:
            break
        await asyncio.sleep(0.05)
    assert settled == [(did, False)]  # once the work ended and its hold was let go
    assert did not in dataset_manager._reading
    assert (await client.get(f"{API}/datasets/{did}/activity")).json()["compute"] == []
    # A call that ends normally settles in the request, once.
    settled.clear()
    r = await client.post(f"{API}/datasets/{did}/genesets/score", json={**body, "save": False})
    assert r.status_code == 200 and settled == [(did, False)]


async def test_differential_expression_and_sex_check_past_the_wait_are_jobs_with_the_same_answer(
        client, dataset_manager, monkeypatch):
    """Pseudobulk DE (34 s) and the sex check (35 s) passed 20 s on the atlas (v1.01 check)."""
    did = _register(dataset_manager, "ljobs")
    de = {"dataset_id": did, "column": "stim", "group_a": "STIM", "group_b": "CTRL", "genes": ["G0", "nope"]}
    sex = {"dataset_id": did, "column": "donor_id"}
    quick = [await _call("differential_expression", de), await _call("sex_check", sex)]
    assert "job_id" not in quick[0] and quick[0]["result_id"] and len(quick[0]["asked_genes"]) == 2
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    for (tool, args), before in zip((("differential_expression", de), ("sex_check", sex)), quick):
        r = await _call(tool, args)
        assert r["status"] == "running" and r["kind"] == tool
        done = (await _finish(r["job_id"]))["result"]
        if tool == "differential_expression":  # a new result id, the same genes
            assert done["result_id"] != before["result_id"]
            assert done["asked_genes"] == before["asked_genes"] and done["n_up"] == before["n_up"]
        else:
            assert done == before


# --- v1.05: reads that passed 20 s on large data answer as jobs (QA round 14) --------------------

def _held_get(monkeypatch, suffix: str):
    """The MCP tools' GET calls ending in ``suffix`` wait for the gate; (reached, gate)."""
    from scview.mcp import tools

    real = tools._get
    reached, gate = asyncio.Event(), asyncio.Event()

    async def held(path, *args, **kw):
        if path.endswith(suffix):
            reached.set()
            await asyncio.wait_for(gate.wait(), 30)
        return await real(path, *args, **kw)

    monkeypatch.setattr(tools, "_get", held)
    return reached, gate


async def quick_then_job(monkeypatch, tool: str, args: dict) -> tuple[dict, dict]:
    """``tool`` answered at once (no job id) within the wait, then, past it, as a running job whose
    ``job_status`` result is checked complete; (the quick answer, the job's result)."""
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 20.0)
    quick = await _call(tool, args)
    assert "job_id" not in quick, quick
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    r = await _call(tool, args)
    assert r["status"] == "running" and r["kind"] == tool and "job_status" in r["next"], r
    done = await _finish(r["job_id"])
    assert done["status"] == "complete", done
    return quick, done["result"]


async def test_slow_reads_past_the_wait_are_jobs_with_the_same_answer(client, dataset_manager, monkeypatch):
    """QA round 14: cluster_evidence took 39.9 s on 355k cells and answered directly; get_markers,
    expression_by_group, per_donor_expression (and the others below) read the matrix too."""
    did = _register(dataset_manager, "lreads")
    for tool, args in (
            ("get_markers", {"dataset_id": did, "column": "cluster", "n_genes": 5}),
            ("expression_by_group", {"dataset_id": did, "genes": ["G0", "G25", "NOPE"], "groupby": "cluster"}),
            ("per_donor_expression", {"dataset_id": did, "gene": "G12", "groupby": "cluster", "condition": "stim",
                                      "sample": "donor_id", "groups": ["A"]}),
            ("subset_dataset", {"dataset_id": did, "column": "cluster", "values": ["A"], "dry_run": True})):
        quick, done = await quick_then_job(monkeypatch, tool, args)
        assert done == quick, tool
    # the same call again while it runs is refused; another call of the tool is not
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    reached, gate = _held_get(monkeypatch, "/expression/by-group")
    args = {"dataset_id": did, "genes": ["G0"], "groupby": "cluster"}
    r = await _call("expression_by_group", args)
    try:
        assert "with these arguments" in await _call("expression_by_group", args, error=True)
        other = await _call("expression_by_group", {**args, "genes": ["G1"]})
        assert other["status"] == "running"
    finally:
        gate.set()
    assert (await _finish(r["job_id"]))["result"]["genes"] == ["G0"]
    assert (await _finish(other["job_id"]))["result"]["genes"] == ["G1"]


async def test_subset_and_subcluster_past_the_wait_are_jobs(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager, "lwrites")
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    r = await _call("subset_dataset", {"dataset_id": did, "column": "cluster", "values": ["A"], "name": "lsub"})
    assert r["status"] == "running" and "saves" in r["note"]
    done = (await _finish(r["job_id"]))["result"]
    assert done["n_cells"] > 0 and done["parent_id"] == did
    assert done["dataset_id"] in {d["id"] for d in (await _call("list_datasets", {}))["datasets"]}
    r = await _call("subcluster", {"dataset_id": did, "column": "cluster", "group": "A", "resolution": 0.3})
    assert r["status"] == "running" and r["kind"] == "subcluster" and "saves" in r["note"]
    assert (await _finish(r["job_id"]))["result"]["column"] == "cluster_sub"
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 20.0)
    r = await _call("subcluster", {"dataset_id": did, "column": "cluster", "group": "A", "resolution": 0.3})
    assert "job_id" not in r and r["column"] == "cluster_sub"


async def test_public_search_and_check_past_the_wait_are_jobs(client, dataset_manager, fake,  # noqa: F811
                                                              monkeypatch):
    """A cold Discover listing took 21-33 s (QA rounds 10-14); the check reads the file's header remotely."""
    from tests.test_public_import import LIVER_B

    quick, done = await quick_then_job(monkeypatch, "search_public_datasets", {"query": "liver", "limit": 5})
    # the author note follows the Crossref lookup running beside it, the rest is the same
    done.pop("authors_note", None), quick.pop("authors_note", None)
    assert done == quick and quick["datasets"][0]["dataset_version_id"] == LIVER_B
    quick, done = await quick_then_job(monkeypatch, "check_public_dataset", {"dataset_version_id": LIVER_B})
    # free disk moves while other tests (xdist workers) write: compare everything else
    for r in (quick, done):
        r.get("disk", {}).pop("free_bytes", None)
    assert done == quick and quick["memory"]


async def test_cluster_evidence_past_the_wait_is_a_job(client, dataset_manager, monkeypatch):
    from scview.core import cluster_evidence as CE
    from tests.test_cluster_evidence import _planted_register

    did = _planted_register(dataset_manager, "ljobev")
    monkeypatch.setattr(CE, "_on_disk", lambda: (None, None))
    quick, done = await quick_then_job(monkeypatch, "cluster_evidence", {"dataset_id": did})
    assert done == quick and quick["column"] == "leiden" and len(quick["clusters"]) == 7
    # an error of the tool's own past the wait is the job's error
    r = await _call("cluster_evidence", {"dataset_id": did, "clusters": ["nope"]})
    bad = await _finish(r["job_id"])
    assert bad["status"] == "error" and "No group 'nope'" in bad["error"]


# --- v1.08: opening a large dataset --------------------------------------------------------------

async def test_get_dataset_past_the_wait_is_a_job_and_asking_again_joins_it(client, dataset_manager, monkeypatch):
    """A cold open in memory takes about 11 s per GB of file (v1.07: 17-18 s at 1.41 GB)."""
    did = _register(dataset_manager, "lopen")
    quick, done = await quick_then_job(monkeypatch, "get_dataset", {"dataset_id": did})
    drop = ("storage",)  # holds the memory free at the moment
    assert {k: v for k, v in done.items() if k not in drop} == {k: v for k, v in quick.items() if k not in drop}

    real = dataset_manager.get_or_load_dataset
    gate, asked, opens = asyncio.Event(), asyncio.Event(), []

    async def slow(dataset_id):
        opens.append(dataset_id)
        asked.set()
        await asyncio.wait_for(gate.wait(), 30)
        return await real(dataset_id)

    await dataset_manager.close_dataset(did)
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    monkeypatch.setattr(dataset_manager, "get_or_load_dataset", slow)
    first = await _call("get_dataset", {"dataset_id": did})
    again = await _call("get_dataset", {"dataset_id": did})
    assert first["status"] == "running" and again["job_id"] == first["job_id"]
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 20.0)
    waiting = asyncio.ensure_future(_call("get_dataset", {"dataset_id": did}))
    await asyncio.wait_for(asked.wait(), 30)
    await asyncio.sleep(0.05)
    assert opens == [did]  # three calls, one open
    gate.set()
    assert (await waiting)["id"] == did  # the same open, answered in time
    kept = await _call("job_status", {"job_id": first["job_id"]})  # the first caller has the id
    assert kept["status"] == "complete" and kept["result"]["id"] == did


async def test_get_dataset_after_an_edit_does_not_join_a_read_begun_before(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager, "ledit")
    await _call("get_dataset", {"dataset_id": did})  # open
    reached, gate = _held_get(monkeypatch, f"/{did}")
    before = asyncio.ensure_future(_call("get_dataset", {"dataset_id": did}))
    await asyncio.wait_for(reached.wait(), 10)
    monkeypatch.setattr(jobs, "QUICK_SECONDS", 0.0)
    after = await _call("get_dataset", {"dataset_id": did})
    running = {j.id for j in jobs.running("get_dataset")}
    assert after["job_id"] in running and len(running) == 2
    gate.set()
    assert (await before)["id"] == did
    assert (await _finish(after["job_id"]))["status"] == "complete"


async def test_quick_get_dataset_pushes_no_result_out(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager, "lkeep")
    monkeypatch.setattr(jobs, "_jobs", type(jobs._jobs)())
    for i in range(jobs.KEEP):
        jobs._jobs[f"done{i}"] = jobs.Job(id=f"done{i}", kind="de", dataset_id=did, path="", body={},
                                          progress_line=lambda _e, _d: None, finish=lambda j: {}, status="complete")
    await _call("get_dataset", {"dataset_id": did})
    assert len(jobs._jobs) == jobs.KEEP and "done0" in jobs._jobs


async def test_get_dataset_answered_in_time_leaves_no_job(client, dataset_manager, monkeypatch):
    did = _register(dataset_manager, "lnojob")
    monkeypatch.setattr(jobs, "_jobs", type(jobs._jobs)())  # other tests' jobs may be due to go
    before = set(jobs._jobs)
    await _call("get_dataset", {"dataset_id": did})
    await _call("get_dataset", {"dataset_id": "missing"}, error=True)
    assert set(jobs._jobs) == before
