"""v1.08: a stored result the user deleted is gone for every reader, not only the co-pilot.
Copies held in process memory (a module's last result, results kept by id) are not served
after the delete: a kind falls back to the newest remaining run, as after a reload, else
answers as when nothing was run. A run that was never stored stays readable."""

from __future__ import annotations

import dataclasses
import uuid
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from scview.api.v1.enrichment import GseaRequest, _gsea_ranking
from scview.core import (
    atac,
    atac_chromvar,
    atac_links,
    atac_motifs,
    ccc,
    ccc_compare,
    composition,
    cytokine_activity,
    de_results,
    deconvolution,
    gwas_catalog,
    milo,
    mixscape,
    offtarget,
    ppi,
    results_store,
    spatial_autocorr,
    spot_deconvolution,
    study_planner,
)
from tests import test_milo, test_mixscape
from tests.test_copilot_all_results import _register, _StoredAdaptor
from tests.test_copilot_every_kind import _ask, _change_data, _chromvar, _mine

API = "/api/v1/datasets/k"


def _make(cls, **fields):
    """A dataclass with only the fields the test is about (the rest empty)."""
    obj = cls.__new__(cls)
    for f in dataclasses.fields(cls):
        object.__setattr__(obj, f.name, fields.get(f.name))
    return obj


def _ids(kind: str) -> list[str]:
    """The kind's stored ids, newest first."""
    results_store.flush()
    return [e["id"] for e in results_store.entries("k", kind)]


def _served(monkeypatch, dataset_manager, adata):
    adaptor = _StoredAdaptor(dataset_manager.data_dir, "k", adata)
    _register(dataset_manager, "k")

    async def get(_id):
        return adaptor

    monkeypatch.setattr(dataset_manager, "get_or_load_dataset", get)
    return adaptor


async def _delete(client, rid: str) -> None:
    r = await client.delete(f"{API}/results/{rid}")
    assert r.status_code == 200, r.text


# --- the four cases seen in v1.07, through the routes --------------------------------


async def test_milo_cells_fall_back_to_the_remaining_run_then_to_none(client, dataset_manager, monkeypatch):
    adata = test_milo.synthetic()
    adaptor = _served(monkeypatch, dataset_manager, adata)
    first, second = (test_milo._run(adata, prop=p) for p in (0.3, 0.1))
    old, new = milo.remember(adaptor, first), milo.remember(adaptor, second)
    results_store.flush()

    async def cells(**body):
        r = await client.post(f"{API}/milo/cells", json={"nhoods": [0], **body})
        return r.status_code, r.json()

    want = {k: milo.nhood_cells(r, [0]).tolist() for k, r in ((old, first), (new, second))}
    assert want[old] != want[new]
    assert (await cells())[1]["cells"] == want[new]
    assert (await cells(result_id=old))[1]["cells"] == want[old]  # the run on screen, not the last one
    await _delete(client, new)
    assert (await cells())[1]["cells"] == want[old]
    status, body = await cells(result_id=new)  # never another run's cells under its numbers
    assert status == 404 and body["detail"] == "No Milo result for this dataset: run it again."
    await _delete(client, old)
    assert await cells() == (status, body)


async def test_the_mixscape_tab_shows_the_classes_saved_in_the_file_only(client, dataset_manager, monkeypatch):
    adata = test_mixscape.planted()[0]
    adaptor = _served(monkeypatch, dataset_manager, adata)
    res, cols = mixscape.run(adata, mixscape.Params(labels="perturbation", control="NT", lda=False))
    mixscape.save(adata, res, cols)
    mixscape.remember(adaptor, res)
    rid, = _ids("mixscape")
    assert (await client.get(f"{API}/perturbation")).json()["mixscape"] is not None
    await _delete(client, rid)
    out = (await client.get(f"{API}/perturbation")).json()
    assert out["mixscape"] is None and out["mixscape_saved"] is not None  # as after a reload
    assert mixscape.last_result(adaptor) is None


async def test_a_deleted_de_result_is_not_found_by_id(client, dataset_manager, monkeypatch):
    de_results.clear()  # kept by dataset id: other test files use "k" too
    adaptor = _served(monkeypatch, dataset_manager, test_milo.synthetic())
    row = SimpleNamespace(gene="G0", logfoldchange=1.0, pval=0.001, pval_adj=0.001, stat=2.0)
    a, b = (de_results.remember("k", [row], adaptor=adaptor, comparison={"mode": "groups", "group_a": g})
            for g in "xy")
    results_store.flush()
    overlap = {"result_ids": [a, b]}
    assert (await client.post(f"{API}/de/overlap", json=overlap)).status_code == 200
    await _delete(client, a)
    assert (await client.post(f"{API}/de/overlap", json=overlap)).status_code == 404
    listed = (await client.get(f"{API}/de/results")).json()["results"]
    assert [r["result_id"] for r in listed] == [b]
    assert de_results.recall("k", a) is None and de_results.recall("k", b) is not None
    with pytest.raises(HTTPException) as gsea:
        _gsea_ranking("k", adaptor, GseaRequest(de_result_id=a))
    assert gsea.value.status_code == 404


def test_the_cluster_report_cites_the_remaining_composition_test(tmp_path):
    adata = test_milo.synthetic()
    adaptor = _StoredAdaptor(tmp_path, "k", adata)
    runs = [composition.composition_test(adata.obs, "cond", "donor", "type", robust=r) for r in (True, False)]
    old, new = (composition.remember(adaptor, r) for r in runs)
    results_store.flush()

    def robust():
        r = composition._last_result(adaptor, adata.obs, group_key="type")
        return None if r is None else r.robust

    assert robust() is False
    results_store.delete("k", new)
    assert robust() is True
    results_store.delete("k", old)
    assert robust() is None


# --- a module's last result (results_store.remembered) -------------------------------


def _group_result(i: int) -> dict:
    return {"n": i, "column": "type", "reference": "type", "result_id": uuid.uuid4().hex}


def _spatial(i: int, cells: str):
    return _make(spatial_autocorr.Result, id=uuid.uuid4().hex, n_genes=i, cells=cells, genes_choice="all",
                 matrix_source="X", libraries=["s"], section_run=False, table=pd.DataFrame({"gene": ["G0"]}))


LAST = {  # kind: (keep run i, the number of the run served now)
    "gwas": (gwas_catalog.KIND, lambda a, i, c: gwas_catalog.remember(a, _group_result(i)),
             lambda a: (gwas_catalog.last(a) or {}).get("n")),
    "spot_check": (spot_deconvolution.CHECK_KIND,
                   lambda a, i, c: spot_deconvolution.remember_check(
                       a, {"id": uuid.uuid4().hex, "n": i, "reference": {"name": "r"}}),
                   lambda a: (spot_deconvolution.last_check(a) or {}).get("n")),
    "bulk_check": (deconvolution.CHECK_KIND,
                   lambda a, i, c: deconvolution.remember_check(
                       a, _make(deconvolution.CheckResult, id=uuid.uuid4().hex, donors=["d"] * i, cells=c)),
                   lambda a: getattr(deconvolution.last_check(a), "donors", None)
                   and len(deconvolution.last_check(a).donors)),
    "spatial": (spatial_autocorr.KIND, lambda a, i, c: spatial_autocorr.remember(a, _spatial(i, c)),
                lambda a: getattr(spatial_autocorr.last(a), "n_genes", None)),
}


@pytest.mark.parametrize("name", list(LAST))
def test_the_last_result_falls_back_when_deleted(name, tmp_path):
    kind, run, served = LAST[name]
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    cells = results_store.cells_hash(adaptor.adata)
    for i in (1, 2, 3):
        run(adaptor, i, cells)
    assert served(adaptor) == 3
    third, second, first = _ids(kind)
    results_store.delete("k", second)  # an older one: the last stays
    assert served(adaptor) == 3
    results_store.delete("k", third)
    assert served(adaptor) == 1
    results_store.delete("k", first)  # read back from disk, then deleted
    assert served(adaptor) is None
    run(adaptor, 4, cells)  # before its write lands
    assert served(adaptor) == 4


def test_a_run_never_stored_is_not_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(results_store, "MAX_BYTES", 10)
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    gwas_catalog.remember(adaptor, _group_result(1))
    assert _ids(gwas_catalog.KIND) == [] and gwas_catalog.last(adaptor)["n"] == 1


def test_a_result_stored_again_under_its_id_is_not_deleted_any_more(tmp_path):
    """GSEA's id comes from the run's settings: the same run after a delete has the same id."""
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    rid = "f" * 32
    results_store.keep(adaptor, "gsea", {"n": 1}, result_id=rid)
    results_store.flush()
    results_store.delete("k", rid)
    assert results_store.was_deleted(rid)
    results_store.keep(adaptor, "gsea", {"n": 1}, result_id=rid)
    assert not results_store.was_deleted(rid) and results_store.unlisted("k", rid) is not None


# --- results kept by id --------------------------------------------------------------


def _by_id(kind: str, adaptor, rid: str):
    table = pd.DataFrame({"gene": ["G0"], "group": ["t0"], "p": [0.1]})
    if kind == "ccc":
        r = _make(ccc.Result, id=rid, dataset_id="k", groupby="type", table=table)
        ccc.keep(r)
        ccc.remember(adaptor, r)
        return lambda: ccc.recall("k", rid)
    if kind == "ccc_compare":
        r = _make(ccc_compare.CompareResult, id=rid, dataset_id="k", groupby="type", condition="cond", a="A",
                  b="B", table=table)
        ccc_compare.keep(r)
        ccc_compare.remember(adaptor, r)
        return lambda: ccc_compare.recall("k", rid)
    if kind == "atac_da":
        atac.remember_da(adaptor, "k", _make(atac.DaResult, result_id=rid, column="type", groups=["t0"],
                                             table=table, params={}))
        return lambda: atac.recall_da("k", rid)
    if kind == "atac_motifs":
        atac_motifs.remember(adaptor, "k", _make(atac_motifs.MotifEnrichment, result_id=rid, column="type",
                                                 groups=["t0"], table=table, params={}))
        return lambda: atac_motifs.recall("k", rid)
    atac_links.remember(adaptor, "k", _make(atac_links.LinksResult, result_id=rid, table=table, counts={},
                                            params={"genes": "all"}))
    return lambda: atac_links.recall("k", rid)


@pytest.mark.parametrize("kind", ["ccc", "ccc_compare", "atac_da", "atac_motifs", "atac_links"])
def test_a_deleted_result_is_not_recalled_by_id(kind, tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    rid, other = uuid.uuid4().hex, uuid.uuid4().hex
    get, get_other = _by_id(kind, adaptor, rid), _by_id(kind, adaptor, other)
    results_store.flush()
    assert get() is not None
    assert results_store.delete("k", rid)
    assert get() is None and get_other() is not None


# --- several last results at a time (a plan per kind, a group each, a request each) ---


def test_a_deleted_plan_gives_way_to_the_one_before_it(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    for i, kind in enumerate(("de", "composition", "composition")):
        study_planner.remember(adaptor, {"kind": kind, "group_key": "type", "n": i})

    def plans():
        return {k: p["n"] for k, p in study_planner.last_plans(adaptor).items()}

    assert plans() == {"de": 0, "composition": 2}
    newest, before, _ = _ids(study_planner.KIND)
    results_store.delete("k", newest)
    assert plans() == {"de": 0, "composition": 1}
    results_store.delete("k", before)
    assert plans() == {"de": 0}


def test_a_deleted_cytokine_run_is_computed_again_not_reused(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    run = {"mode": "groups", "groupby": "type", "reference": "rest"}
    cytokine_activity.remember(adaptor, ("q",), run)
    rid, = _ids(cytokine_activity.KIND)
    assert cytokine_activity.recall(adaptor, ("q",)) == run
    results_store.delete("k", rid)
    assert cytokine_activity.recall(adaptor, ("q",)) is None
    cytokine_activity.remember(adaptor, ("q",), dict(run))
    rid, = _ids(cytokine_activity.KIND)
    cytokine_activity._results.clear()  # a reload: the copy now comes from the store
    assert cytokine_activity.recall(adaptor, ("q",)) == run
    results_store.delete("k", rid)
    assert cytokine_activity.recall(adaptor, ("q",)) is None


def test_a_deleted_offtarget_group_goes_and_the_others_stay(tmp_path):
    adata = test_milo.synthetic()
    adaptor = _StoredAdaptor(tmp_path, "k", adata)
    counts = {"broad": 1, "restricted": 0, "enhanced": 0, "not_in_hpa": 0}
    for group, n in (("t0", 11), ("t1", 22), ("t0", 33)):
        offtarget.remember(adaptor, {"group_col": "type", "group": group, "genes": [],
                                     "summary": {"counts": counts, "n_genes": n, "n_flagged": 0}})

    def text():
        return "\n".join(offtarget.grounding_lines(adaptor, adata.obs)[0])

    results_store.flush()
    assert "/33 " in text() and "/22 " in text()
    t0_new, _t1, t0_old = _ids(offtarget.KIND)
    results_store.delete("k", t0_new)
    assert "/11 " in text() and "/22 " in text() and "/33 " not in text()
    results_store.delete("k", t0_old)
    assert "/22 " in text() and "t0" not in text()


def test_a_deleted_ppi_summary_does_not_come_back_with_the_next_query(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    result = {"score": 700, "n_proteins": 3, "n_links": 2, "expected_links": 1.0, "p_value": 0.01, "n_draws": 100,
              "hubs": [], "n_communities": 1, "n_unmapped": 0}

    def query(label):
        ppi.remember(adaptor.adata, label, result, adaptor=adaptor)

    def text():
        return "\n".join(ppi.grounding_lines(adaptor.adata, adaptor=adaptor)[0])

    query("first list")
    query("second list")
    results_store.delete("k", _ids("ppi")[0])
    assert "first list" in text() and "second list" not in text()
    query("third list")
    assert "first list" in text() and "third list" in text() and "second list" not in text()
    for rid in _ids("ppi"):
        results_store.delete("k", rid)
    assert text() == ""


def test_the_ids_noted_for_copies_do_not_keep_a_dataset_alive(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    results_store.note_copy(adaptor, np.empty(1), "x")
    n = len(results_store._copies)
    del adaptor
    assert len(results_store._copies) == n - 1


def test_a_deleted_copy_stays_deleted_after_many_other_results(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    study_planner.remember(adaptor, {"kind": "de", "group_key": "type"})
    rid, = _ids(study_planner.KIND)
    others = [object() for _ in range(2000)]
    for i, value in enumerate(others):
        results_store.note_copy(adaptor, value, f"other{i}")
    results_store.delete("k", rid)
    assert study_planner.last_plans(adaptor) == {}


def _plan(adaptor, i, _cells):
    study_planner.remember(adaptor, {"kind": "de", "group_key": "type", "n": i})


def _ppi(adaptor, i, _cells):
    ppi.remember(adaptor.adata, f"list {i}", dict.fromkeys((
        "score", "n_proteins", "n_links", "expected_links", "p_value", "n_draws", "hubs", "n_communities",
        "n_unmapped")), adaptor=adaptor)


def _milo(adaptor, i, _cells):
    milo.remember(adaptor, test_milo._run(adaptor.adata, prop=0.1 * i))


@pytest.mark.parametrize("name", [*LAST, "milo", "planner", "ppi"])
def test_a_new_run_read_before_it_is_stored_is_kept(name, tmp_path, monkeypatch):
    """A module caches a run, then stores it. Another request can read in between, and the new
    value may sit at the address of a deleted one: its own id must be noted before it is cached."""
    run = {"milo": _milo, "planner": _plan, "ppi": _ppi}.get(name) or LAST[name][1]
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    seen = []
    keep = results_store.keep

    def reads_first(target, kind, value, **kw):
        seen.append((results_store.copy_id(target, value), kw.get("result_id")))
        return keep(target, kind, value, **kw)

    monkeypatch.setattr(results_store, "keep", reads_first)
    run(adaptor, 1, results_store.cells_hash(adaptor.adata))
    (noted, stored), = seen
    assert noted is not None and noted == stored


def test_a_new_milo_run_at_a_deleted_ones_address_is_served(tmp_path, monkeypatch):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    old, new = (test_milo._run(adaptor.adata, prop=p) for p in (0.3, 0.1))
    milo.remember(adaptor, old)
    results_store.flush()
    results_store.note_copy(adaptor, new, "gone")  # what a deleted run at this address left
    monkeypatch.setattr(results_store, "_deleted", {"gone"})
    keep = results_store.keep

    def reads_first(*args, **kw):
        assert milo.last_result(adaptor) is new
        return keep(*args, **kw)

    monkeypatch.setattr(results_store, "keep", reads_first)
    milo.remember(adaptor, new)
    assert milo.last_result(adaptor) is new


# --- a run that is also a file outside the store (chromVAR), after a restart ----------


def _restart(root, adaptor):
    """The process's memory of deletes and results gone, the files as they are."""
    results_store.flush()
    for held in (results_store._deleted, results_store._handed, results_store._copies):
        held.clear()
    return _StoredAdaptor(root, "k", adaptor.adata)


def test_a_deleted_chromvar_run_does_not_come_back_after_a_restart(tmp_path, monkeypatch):
    from scview.config import get_settings

    monkeypatch.setattr(get_settings(), "DATA_DIR", tmp_path)
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())

    def known():
        context, sources = _ask(adaptor)
        run = atac_chromvar.read_summary(tmp_path, "k")  # what the tab's routes read
        return (run or {}).get("run_id"), "CVTF" in context, len(_mine(sources, atac_chromvar.TAG))

    first = _chromvar(adaptor, tmp_path)["run_id"]
    adaptor = _restart(tmp_path, adaptor)
    assert known() == (first, True, 1)
    _change_data(adaptor.adata)  # an earlier, stale run is not named in the deleted one's place
    first = _chromvar(adaptor, tmp_path)["run_id"]
    assert known() == (first, True, 1)
    assert results_store.delete("k", first)
    results_store.keep(adaptor, "gsea", {"n": 1})  # another kind's write keeps the mark
    results_store.flush()
    assert known() == (None, False, 0)
    adaptor = _restart(tmp_path, adaptor)
    assert known() == (None, False, 0)
    second = _chromvar(adaptor, tmp_path)["run_id"]
    adaptor = _restart(tmp_path, adaptor)
    assert known() == (second, True, 1) and results_store._read_deleted("k") == {}


def test_a_chromvar_run_dropped_by_the_size_cap_is_not_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(results_store, "MAX_BYTES", 10)
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    run = _chromvar(adaptor, tmp_path)["run_id"]
    assert _ids("atac_chromvar") == []
    _restart(tmp_path, adaptor)
    assert atac_chromvar.read_summary(tmp_path, "k")["run_id"] == run

