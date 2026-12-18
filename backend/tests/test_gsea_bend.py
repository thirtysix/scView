"""GSEA ranked by a DE trend's bend (``ranking="bend"`` on POST .../enrichment/gsea, v1.04).

A stored trend result whose linear ranking puts TOP_SET first and BOTTOM_SET last, and whose
bend ranking does the reverse: BOTTOM_SET peaks at the middle levels and TOP_SET dips. The
NES signs say which ranking a run used. Same MSigDB fixture as tests/test_gsea.py.
"""

from __future__ import annotations

from types import SimpleNamespace

from scview.core import de_results, gsea, results_store
from tests.test_gsea import (  # noqa: F401 — fixtures
    BOTTOM_SET,
    GENES,
    TOP_SET,
    _de_genes,
    _fresh_cache,
    _gsea,
    _register,
    _terms,
    msigdb_dir,
    prerank_calls,
    test_settings,
)

TREND = {"mode": "trend", "levels": ["low", "mid", "high"], "column": "dose", "trend": "linear+quadratic",
         "pb_method": "voom"}


def _linear_rows() -> list[SimpleNamespace]:
    """G0 rises most along the levels .. G299 falls most (pseudobulk: ranked by signed p)."""
    return [SimpleNamespace(gene=r["gene"], logfoldchange=r["logfoldchange"], pval=r["pval"],
                            pval_adj=r["pval_adj"], stat=r["score"]) for r in _de_genes()]


def _bend_rows(stat: bool = True) -> list[SimpleNamespace]:
    """The reverse order: G299 peaks most at the middle levels .. G0 dips most."""
    n = len(GENES)
    out = []
    for i, g in enumerate(GENES):
        z = -10 + 20 * i / (n - 1)
        out.append(SimpleNamespace(gene=g, bend=z / 10, stat=z if stat else None, pval=float(10 ** -abs(z)),
                                   pval_adj=0.5))
    return out


def _trend_result(did: str, *, bend: bool = True, stat: bool = True) -> str:
    return de_results.remember(did, _linear_rows(), method="pseudobulk",
                               comparison=TREND if bend else {**TREND, "trend": "linear"},
                               bend=_bend_rows(stat) if bend else None)


# --- ranking --------------------------------------------------------------------


def test_bend_ranking_puts_peaks_first_by_the_statistic():
    stored = de_results.recall("x", _trend_result("x"))
    r = gsea.ranking_from_bend(stored.bend, exclude_ribo_mito=True)
    assert r.metric == "bend_stat" and r.genes[0] == "G299" and r.genes[-1] == "G0"
    assert r.values[0] > 0 > r.values[-1]
    assert "peak" in gsea.RANK_LABELS[r.metric]
    assert r.n_excluded_ribo_mito == 3


def test_bend_ranking_without_a_statistic_uses_signed_p():
    stored = de_results.recall("x", _trend_result("x", stat=False))
    r = gsea.ranking_from_bend(stored.bend)
    assert r.metric == "bend_signed_log10_p" and r.genes[0] == "G299" and r.genes[-1] == "G0"
    forced = gsea.ranking_from_bend(de_results.recall("x", _trend_result("x")).bend, rank_by="signed_p")
    assert forced.metric == "bend_signed_log10_p"


# --- the endpoint -----------------------------------------------------------------


async def test_ranking_by_bend_flips_the_nes_signs(client, dataset_manager):
    did = _register(dataset_manager)
    rid = _trend_result(did)
    linear = (await _gsea(client, did, de_result_id=rid)).json()
    bend = await _gsea(client, did, de_result_id=rid, ranking="bend")
    assert bend.status_code == 200, bend.text
    bend = bend.json()
    assert linear["ranking"] == "linear" and linear["rank_metric"] == "signed_log10_p"
    assert bend["ranking"] == "bend" and bend["rank_metric"] == "bend_stat"
    assert _terms(linear["up"])["HALLMARK_TOP"]["nes"] > 0 and _terms(linear["down"])["HALLMARK_BOTTOM"]["nes"] < 0
    # Bend: the peak set comes out positive, the dip set negative, each led by its strongest gene.
    peak, dip = _terms(bend["up"])["HALLMARK_BOTTOM"], _terms(bend["down"])["HALLMARK_TOP"]
    assert peak["nes"] > 1.5 and peak["fdr"] < 0.05 and peak["leading_edge"][0] == "G299"
    assert dip["nes"] < -1.5 and dip["fdr"] < 0.05 and set(dip["leading_edge"]) <= set(TOP_SET)
    assert set(peak["leading_edge"]) <= set(BOTTOM_SET)
    assert not bend["cached"]  # a linear run is never served for a bend one


async def test_bend_needs_a_trend_with_a_bend(client, dataset_manager):
    did = _register(dataset_manager)
    plain = _trend_result(did, bend=False)
    for body in ({"de_result_id": plain}, {"genes": _de_genes()}, {"column": "cell_type", "group": "T"}):
        r = await _gsea(client, did, ranking="bend", **body)
        assert r.status_code == 422, r.text
        assert "tested a bend" in r.json()["detail"]
    # The linear ranking of the same result still runs.
    assert (await _gsea(client, did, de_result_id=plain)).status_code == 200


async def test_linear_and_bend_are_two_stored_results(client, dataset_manager, prerank_calls):
    """Stored under one key, the newer run would supersede the other one."""
    did = _register(dataset_manager)
    rid = _trend_result(did)
    a = (await _gsea(client, did, de_result_id=rid)).json()
    b = (await _gsea(client, did, de_result_id=rid, ranking="bend")).json()
    again = (await _gsea(client, did, de_result_id=rid, ranking="bend")).json()
    results_store.flush()
    assert a["result_id"] != b["result_id"] and again["result_id"] == b["result_id"] and again["cached"]
    assert len(prerank_calls) == 2
    entries = {e["id"]: e for e in results_store.entries(did, "gsea")}
    assert set(entries) == {a["result_id"], b["result_id"]}
    assert {e["status"] for e in entries.values()} == {"primary"}
    assert "ranked by bend" in entries[b["result_id"]]["label"]
    assert "ranked by bend" not in entries[a["result_id"]]["label"]
    assert entries[b["result_id"]]["params"]["ranking"] == "bend"


def test_the_feature_guide_names_the_choice():
    from scview.core import feature_guide

    assert "Unified View > DE > Ordered (trend) > GSEA > Rank by" in feature_guide.full_guide()
    assert "Rank by" not in feature_guide.compact_guide()  # its parent is in the full guide only
