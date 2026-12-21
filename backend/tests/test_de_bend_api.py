"""``POST /de/trend`` with trend="linear+quadratic": the bend beside the linear trend through the
route, stored beside (never in) the linear result, and every reader of a stored DE result still
reading the linear statistic (api/v1/de.py, core/de_results.py)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from scview.api.v1.de import differential_expression_trend
from scview.core import de_overlap, de_results, gsea, ppi, pseudobulk, reactome, screen_facts
from tests.test_de_trend_api import _DM, _req
from tests.test_pseudobulk_trend import _adata


def _peaked():
    """The trend fixture with G100-G109 three times higher on the middle levels (a peak)."""
    a = _adata()
    X = a.X.toarray()
    mid = a.obs["level"].astype(str).isin(["L2", "L3", "L4"]).to_numpy()
    for i in range(100, 110):
        X[mid, list(a.var_names).index(f"G{i}")] *= 3
    a.X = type(a.X)(X)
    return a


@pytest.mark.parametrize("method", ["voom", "edger_ql"])
async def test_bend_through_the_route(method):
    a = _peaked()
    lin = await differential_expression_trend("x", _req(pb_method=method), _DM(a))
    dm = _DM(a)
    r = await differential_expression_trend("x", _req(pb_method=method, trend="linear+quadratic",
                                                      genes=["G100"]), dm)
    assert lin.bend is None and "test" not in lin.trend
    # the linear rows are those of a linear-only run, gene for gene
    assert [g.model_dump() for g in r.genes] == [g.model_dump() for g in lin.genes]
    assert [b.gene for b in r.bend] == [g.gene for g in r.genes]  # in the order of genes
    by = {b.gene: b for b in r.bend}
    assert all(by[f"G{i}"].bend > 0.5 and by[f"G{i}"].pval_adj < 0.05 and by[f"G{i}"].stat > 0
               for i in range(100, 110))
    assert r.trend["test"] == "linear+quadratic" and "+ = a peak" in r.trend["bend_effect"]
    sig = [b for b in r.bend if b.pval_adj < 0.05]
    assert r.trend["n_bend_peak"] == sum(b.bend > 0 for b in sig) >= 10
    assert r.trend["n_bend_dip"] == sum(b.bend < 0 for b in sig)
    assert r.asked_genes[0]["bend"] == pytest.approx(by["G100"].bend)
    stored = de_results.recall("x", r.result_id)
    assert stored.label.endswith("trend + bend over L1 < L2 < L3 < L4 < L5 (pseudobulk "
                                 + ("limma-voom)" if method == "voom" else "edgeR QL)"))
    assert list(stored.bend["genes"]) == [b.gene for b in r.bend]
    assert stored.bend["bend"] == pytest.approx([b.bend for b in r.bend])
    assert stored.comparison["trend"] == "linear+quadratic" and "trend" not in de_results.recall(
        "x", lin.result_id).comparison
    _lines, cites = pseudobulk.grounding_lines(dm.adaptor)
    detail = cites[0][1]  # the newest run: the one with the bend
    assert "with a linear trend at adj. p < 0.05" in detail and "genes peak and" in detail


async def test_readers_of_a_stored_result_read_the_linear_statistic(monkeypatch):
    """GSEA, activity, overlap / compare_de_results, PPI, pathway diagrams and the co-pilot facts
    give the same answer for a trend stored with its bend as for the same result without it."""
    a = _peaked()
    r = await differential_expression_trend("x", _req(trend="linear+quadratic"), _DM(a))
    with_bend = de_results.recall("x", r.result_id)
    without = dataclasses.replace(with_bend, bend=None)
    assert with_bend.bend is not None
    assert with_bend.rows() == without.rows()
    assert with_bend.profile() == without.profile()
    for rank_by in ("auto", "signed_p"):  # pseudobulk rows carry no score
        one = gsea.ranking_from_de(with_bend.rows(), rank_by=rank_by, score_metric=with_bend.score_metric)
        two = gsea.ranking_from_de(without.rows(), rank_by=rank_by, score_metric=without.score_metric)
        assert one.genes == two.genes and np.array_equal(one.values, two.values) and one.metric == two.metric
    for direction in ("up", "down", "both"):
        kw = dict(direction=direction, padj_max=0.05, lfc_min=0.0)
        assert de_overlap.significant(with_bend, **kw) == de_overlap.significant(without, **kw)
    assert ppi.from_de(with_bend, 50, "both") == ppi.from_de(without, 50, "both")
    assert reactome.table_from_result(with_bend) == reactome.table_from_result(without)
    # the screen facts: the linear lines first, unchanged; the bend lines after them
    monkeypatch.setattr("scview.core.results_store.dataset_id_of", lambda _a: "x")
    lines, short = screen_facts._de_lines(object(), r.result_id)
    lin = await differential_expression_trend("x", _req(), _DM(a))
    lin_lines, lin_short = screen_facts._de_lines(object(), lin.result_id)
    assert short.rsplit(":", 1)[1] == lin_short.rsplit(":", 1)[1]
    assert lines[2:4] == lin_lines[2:4] and len(lines) == len(lin_lines) + 3
    assert "genes peak and" in lines[-3] and "Peaking most (log2 above the line): G10" in lines[-2]


async def test_a_bend_needs_three_levels_and_takes_three():
    a = _adata()
    r = await differential_expression_trend("x", _req(levels=["L1", "L2", "L3"], trend="linear+quadratic"),
                                            _DM(a))
    assert r.trend["levels"] == ["L1", "L2", "L3"] and len(r.bend) == r.n_genes_tested
    with pytest.raises(Exception, match="at least 3"):
        _req(levels=["L1", "L2"], trend="linear+quadratic")


async def test_bend_survives_the_results_store_and_older_results_read_as_none():
    from scview.core import results_store

    r = await differential_expression_trend("x", _req(trend="linear+quadratic"), _DM(_peaked()))
    stored = de_results.recall("x", r.result_id)
    enc = results_store._Parts()
    back = results_store._decode(results_store._encode(stored, enc), enc.tables, enc.arrays)
    assert list(back.bend["genes"]) == list(stored.bend["genes"])
    assert np.array_equal(back.bend["pvals_adj"], stored.bend["pvals_adj"])
    # a result stored by 1.1.0 has no "bend" field: it reads as None (screen facts add no bend lines)
    enc = results_store._Parts()
    raw = results_store._encode(dataclasses.replace(stored, bend=None), enc)
    raw["f"].pop("bend")
    old = results_store._decode(raw, enc.tables, enc.arrays)
    assert old.bend is None and old.rows() == stored.rows()
