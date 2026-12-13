"""Long computations in GET /datasets/{id}/activity (core/activity_registry.py, v0.93).

v0.92 live check: a copy-number run computed for minutes holding neither a pipeline run nor
the edit lock, so /activity said run null, edit false, and the header said "ready".
"""

from __future__ import annotations

import ast
import asyncio
import re
import threading
from pathlib import Path

import pytest

from scview.core import activity_registry as ar
from scview.core import cnv
from scview.core.sse import keepalive
from tests.test_cnv import STEP, WINDOW, _tumour
from tests.test_hvg_sensitivity import _events, _register

API = "/api/v1"


def test_enter_and_leave_with_several_at_once():
    leave_a = ar.enter("reg-a", "cnv")
    leave_b = ar.enter("reg-a", "merge_check")
    leave_c = ar.enter("reg-other", "wnn")
    try:
        got = ar.running("reg-a")
        assert [(c["kind"], c["label"]) for c in got] == [("cnv", "Copy number"), ("merge_check", "Merge check")]
        assert got[0]["started"] <= got[1]["started"] and got[0]["started"].endswith("+00:00")
        leave_a()
        leave_a()  # a second leave does nothing, and never drops another entry
        assert [c["kind"] for c in ar.running("reg-a")] == ["merge_check"]
        assert [c["kind"] for c in ar.running("reg-other")] == ["wnn"]
    finally:
        leave_b()
        leave_c()
    assert ar.running("reg-a") == [] and ar.running("reg-other") == []
    with pytest.raises(KeyError):
        ar.enter("reg-a", "not-a-kind")  # every kind has a label
    assert ar.running("reg-a") == []


def test_leave_from_another_thread():
    leave = ar.enter("reg-thread", "motif_scan")
    t = threading.Thread(target=leave)
    t.start()
    t.join()
    assert ar.running("reg-thread") == []


def test_computing_leaves_on_an_error():
    with pytest.raises(RuntimeError):
        with ar.computing("reg-ctx", "cnv"):
            assert len(ar.running("reg-ctx")) == 1
            raise RuntimeError("boom")
    assert ar.running("reg-ctx") == []


async def _events_of(did: str, log: list[str], fail: bool = False, gate: asyncio.Event | None = None):
    try:
        log.append("start")
        yield "event: start\n\n"
        if gate is not None:
            await gate.wait()
        if fail:
            raise ValueError("compute failed")
        yield "event: complete\n\n"
    finally:
        # the route's own clean-up runs before the entry goes
        log.append(f"cleanup:{len(ar.running(did))}")


async def test_tracked_is_entered_at_the_first_event_and_left_at_the_end():
    log: list[str] = []
    gen = ar.tracked("reg-end", "cnv", _events_of("reg-end", log))
    assert ar.running("reg-end") == []  # nothing before the stream starts
    first = await anext(gen)
    assert first.startswith("event: start") and [c["kind"] for c in ar.running("reg-end")] == ["cnv"]
    rest = [item async for item in gen]
    assert rest == ["event: complete\n\n"]
    assert ar.running("reg-end") == [] and log == ["start", "cleanup:1"]


async def test_tracked_leaves_when_the_compute_fails():
    log: list[str] = []
    gen = ar.tracked("reg-fail", "cnv", _events_of("reg-fail", log, fail=True))
    with pytest.raises(ValueError):
        async for _ in gen:
            pass
    assert ar.running("reg-fail") == [] and log == ["start", "cleanup:1"]


async def test_tracked_leaves_when_the_client_goes_away():
    """A client that goes away: Starlette cancels the response's read of keepalive, which
    closes the tracked stream, which closes the route's events."""
    log: list[str] = []
    gate = asyncio.Event()
    stream = keepalive(ar.tracked("reg-gone", "cnv", _events_of("reg-gone", log, gate=gate)), interval=60)

    async def read() -> None:
        async for _ in stream:
            pass

    task = asyncio.ensure_future(read())
    for _ in range(100):
        if ar.running("reg-gone"):
            break
        await asyncio.sleep(0.01)
    assert [c["kind"] for c in ar.running("reg-gone")] == ["cnv"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ar.running("reg-gone") == [] and log == ["start", "cleanup:1"]


async def test_tracked_leaves_when_closed_mid_stream():
    log: list[str] = []
    gen = ar.tracked("reg-close", "cnv", _events_of("reg-close", log, gate=asyncio.Event()))
    await anext(gen)
    await gen.aclose()
    assert ar.running("reg-close") == [] and log == ["start", "cleanup:1"]


async def test_activity_reports_a_copy_number_run_in_progress(client, dataset_manager, monkeypatch):
    """Fails on v0.92: the response had no ``compute`` and said nothing ran."""
    did = _register(dataset_manager, _tumour(n_t=60, n_b=60, n_epi=60), "act-cnv")
    url = f"{API}/datasets/{did}/activity"
    assert (await client.get(url)).json() == {"dataset_id": did, "run": None, "edit": False, "compute": []}

    reached, gate = threading.Event(), threading.Event()
    real = cnv.iter_cnv

    def held(plan, stop=None):  # the real run, held after its first block
        gen = real(plan, stop=stop)
        first = next(gen)
        reached.set()
        gate.wait(30)
        yield first
        yield from gen

    monkeypatch.setattr(cnv, "iter_cnv", held)
    body = {"reference_column": "cell_type", "reference_groups": ["T", "B"], "window": WINDOW, "step": STEP}
    task = asyncio.ensure_future(client.post(f"{API}/datasets/{did}/cnv/run", json=body))
    try:
        assert await asyncio.to_thread(reached.wait, 30)
        now = (await asyncio.wait_for(client.get(url), 5)).json()
        assert now["run"] is None and now["edit"] is False  # it holds no lock while it computes
        assert [(c["kind"], c["label"]) for c in now["compute"]] == [("cnv", "Copy number")]
    finally:
        gate.set()
    r = await task
    assert [e for e, _ in _events(r.text)][-2:] == ["result", "complete"]
    assert (await client.get(url)).json()["compute"] == []


# Streamed routes on a dataset that need not say themselves in /activity, and why.
EXEMPT = {
    "assessment.py:run_assessment_pipeline_stream": "a pipeline run: /activity says it as run",
    "assessment.py:run_mito_refilter": "a pipeline run: /activity says it as run",
    "assessment.py:stream_qc_report": "the LLM writes a report from facts read before the stream",
    "assistant.py:assistant_chat_stream": "a co-pilot answer, not a computation on the dataset",
}
_STREAM_MARKS = ("keepalive(", "_stream(")


def _routes():
    """(file:function, source, tracked) for each route on a dataset that streams. Tracked: it
    names the registry, or calls a helper that does (its module's, or one it imports from
    another route module: ``from scview.api.v1.atac import _events``, ``atac_api._events(``)."""
    root = Path(__file__).resolve().parents[1] / "src" / "scview" / "api" / "v1"
    modules = {}
    for path in sorted(root.glob("*.py")):
        text = path.read_text()
        modules[path.stem] = (text, ast.parse(text))
    helpers: dict[str, set[str]] = {}
    for stem, (text, tree) in modules.items():
        helpers[stem] = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and "activity_registry." in (ast.get_source_segment(text, n) or "")}
    found = []
    for stem, (text, tree) in modules.items():
        bare = set(helpers[stem])  # called as name(...), not as other_module.name(...)
        qualified: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "scview.api.v1":  # a module by its alias
                for alias in node.names:
                    qualified |= {f"{alias.asname or alias.name}.{h}(" for h in helpers.get(alias.name, ())}
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("scview.api.v1."):
                other = node.module.rsplit(".", 1)[-1]
                bare |= {alias.asname or alias.name for alias in node.names if alias.name in helpers.get(other, ())}
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            route = next((d for d in node.decorator_list if isinstance(d, ast.Call)
                          and isinstance(d.func, ast.Attribute) and d.func.attr in ("get", "post")
                          and d.args and isinstance(d.args[0], ast.Constant)
                          and "{dataset_id}" in d.args[0].value), None)
            src = ast.get_source_segment(text, node) or ""
            if route is None or not any(m in src for m in _STREAM_MARKS):
                continue
            via = (any(re.search(rf"(?<![\w.]){re.escape(h)}\(", src) for h in bare)
                   or any(q in src for q in qualified))
            found.append((f"{stem}.py:{node.name}", "activity_registry." in src or via))
    return found


def test_every_streamed_dataset_route_says_itself_in_activity_or_is_exempt():
    """A new long streamed route must enter the registry (or be listed here with a reason)."""
    routes = _routes()
    assert len(routes) > 40
    untracked = sorted(name for name, tracked in routes if not tracked and name not in EXEMPT)
    assert untracked == []
    assert set(EXEMPT) <= {name for name, _ in routes}


def test_every_kind_used_has_a_label():
    root = Path(__file__).resolve().parents[1] / "src" / "scview"
    used: set[str] = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "activity_registry"
                    and node.func.attr in ("enter", "computing", "tracked") and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)):
                used.add(node.args[1].value)
            if isinstance(node, ast.Call):  # working_copy.reading(..., kind="...")
                used |= {k.value.value for k in node.keywords
                         if k.arg == "kind" and isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)
                         and "reading" in ast.unparse(node.func)}
    from scview.api.v1 import atac

    used |= set(atac._ACTIVITY.values())
    used |= {"spatial_domains", "nhood_enrichment", "spatial_niches", "cooccurrence", "spot_composition",
             "spot_composition_check"}  # passed through the modules' _stream helpers
    assert len(used) > 30 and used <= set(ar.LABELS)


async def test_activity_reports_gene_set_scoring_while_it_runs(client, dataset_manager, monkeypatch):
    """Fails on 1.0.0: gene-set scoring read the atlas for 100 s and /activity said nothing ran
    (QA round 13). Listed from the hold, so it stays listed until the work itself ends."""
    from scview.api.v1 import genesets
    from tests.test_mcp import _register as _register_mcp

    did = _register_mcp(dataset_manager, "act-score")
    url = f"{API}/datasets/{did}/activity"
    reached, gate = threading.Event(), threading.Event()
    real = genesets._score_genes

    def held(*args, **kw):
        reached.set()
        gate.wait(30)
        return real(*args, **kw)

    monkeypatch.setattr(genesets, "_score_genes", held)
    body = {"gene_set": [f"G{i}" for i in range(10)], "groupby": "cluster"}
    task = asyncio.ensure_future(client.post(f"{API}/datasets/{did}/genesets/score", json=body))
    try:
        assert await asyncio.to_thread(reached.wait, 30)
        now = (await asyncio.wait_for(client.get(url), 5)).json()
        assert [(c["kind"], c["label"]) for c in now["compute"]] == [("geneset_score", "Gene-set scoring")]
    finally:
        gate.set()
    assert (await task).status_code == 200
    assert (await client.get(url)).json()["compute"] == []
