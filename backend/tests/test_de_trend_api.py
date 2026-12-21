"""``POST /de/trend``: a pseudobulk trend over ordered levels through the route; the stored
result as GSEA / activity / the co-pilot read it, and the refusals (api/v1/de.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from scview.api.v1.de import DEAuditRequest, DETrendRequest, _audit_scope, differential_expression_trend
from scview.core import de_results, pseudobulk, screen_facts
from tests.test_pseudobulk_trend import LEVELS, _adata


class _Adaptor:
    def __init__(self, adata):
        self.adata = adata


class _DM:
    def __init__(self, adata):
        self.adaptor = _Adaptor(adata)

    async def get_or_load_dataset(self, _id):
        return self.adaptor

    def dataset_name(self, dataset_id):
        return dataset_id

    async def reserve(self, *_a, **_k):
        return None

    def hold_read(self, *_a, **_k):
        return lambda: None


def _req(**kw):
    return DETrendRequest(**{"split_by": "level", "levels": LEVELS, "replicate_key": "donor", **kw})


async def test_trend_route_stores_a_result_named_as_a_trend():
    a = _adata()
    dm = _DM(a)
    r = await differential_expression_trend("x", _req(genes=["G0"]), dm)
    assert r.method == "pseudobulk" and r.pb_method == "voom" and r.n_rest == 0
    assert r.trend["levels"] == LEVELS and r.trend["n_samples"] == {lv: 4 for lv in LEVELS}
    assert r.trend["effect"] == "log2 change per level step" and r.design == "~L1 < L2 < L3 < L4 < L5 (ordered)"
    assert r.label == "L1 < L2 < L3 < L4 < L5"
    g0 = next(g for g in r.genes if g.gene == "G0")
    assert g0.logfoldchange > 0.2 and g0.pval_adj < 0.05 and g0.stat > 0
    assert r.asked_genes[0]["status"] == "tested"
    stored = de_results.recall("x", r.result_id)
    assert stored.label == "All cells: trend over L1 < L2 < L3 < L4 < L5 (pseudobulk limma-voom)"
    assert stored.comparison["mode"] == "trend" and stored.comparison["levels"] == LEVELS
    genes, stats = stored.profile()  # what activity scores on: the moderated t
    assert len(genes) == r.n_genes_tested and np.isfinite(stats).all()
    rows = stored.rows()  # what GSEA ranks (signed -log10 p for pseudobulk)
    assert rows[0]["logfoldchange"] == pytest.approx(r.genes[0].logfoldchange)
    lines, cites = pseudobulk.grounding_lines(dm.adaptor)
    detail = cites[0][1]
    assert "with a linear trend at adj. p < 0.05" in detail and "L1 4" in detail


async def test_screen_facts_word_a_trend(monkeypatch):
    a = _adata()
    r = await differential_expression_trend("x", _req(), _DM(a))
    monkeypatch.setattr("scview.core.results_store.dataset_id_of", lambda _a: "x")
    lines, short = screen_facts._de_lines(object(), r.result_id)
    text = "\n".join(lines)
    assert "linear trend over L1 < L2 < L3 < L4 < L5" in text and "rise and" in text
    assert "Rising most (log2FC per step): G" in text and "up in" not in text


async def test_edger_ql_and_scores():
    a = _adata()
    r = await differential_expression_trend("x", _req(pb_method="edger_ql", scores=[0, 1, 2, 4, 8]), _DM(a))
    assert r.pb_method == "edger_ql" and r.trend["scores"] == [0, 1, 2, 4, 8]
    assert r.trend["effect"] == "log2 change per unit of score"


@pytest.mark.parametrize("kw,code,msg", [
    ({"pb_method": "deseq2"}, 400, "DESeq2 does not take it"),
    ({"levels": ["L1", "L2", "L9"]}, 400, "'L9' is not a value of 'level'"),
    ({"levels": ["L1", "L2", "L2"]}, 400, "Each level once"),
    ({"scores": [3, 2, 1, 0, -1]}, 400, "must increase"),
    ({"covariates": ["level"]}, 400, "cannot also be a covariate"),
    ({"split_by": "nope"}, 404, "'nope' not found"),
])
async def test_refusals(kw, code, msg):
    with pytest.raises(HTTPException) as e:
        await differential_expression_trend("x", _req(**kw), _DM(_adata()))
    assert e.value.status_code == code and msg in e.value.detail


async def test_site_that_coincides_with_levels_is_named_and_covariate_quiets_it():
    a = _adata()
    donor = a.obs["donor"].astype(str).str.removeprefix("donor").astype(int).to_numpy()
    # L1 all siteA (siteA 20% of all samples); siteC only from L3 on
    site = np.where(donor <= 4, "siteA", np.where((donor > 8) & (donor % 2 == 1), "siteC", "siteB"))
    a.obs["Site"] = pd.Categorical(site)
    r = await differential_expression_trend("x", _req(), _DM(a))
    hit = [w for w in r.technology_warnings if w.startswith("'Site' and the levels coincide")]
    assert len(hit) == 1 and "L1: 4 of 4 'donor' values are 'siteA'" in hit[0]
    assert "no 'siteC' samples in L1 or L2" in hit[0] and "a gene's trend along the levels" in hit[0]
    region = [w for w in r.technology_warnings if w.startswith("'Site' value 'siteA' is only in L1")]
    assert len(region) == 1 and "not one along the levels" in region[0]
    assert "'siteA' is on one level only, so 'Site' cannot be a covariate here" in hit[0]
    with pytest.raises(HTTPException, match="confounded with the condition"):
        await differential_expression_trend("x", _req(covariates=["Site"]), _DM(a))
    site[donor == 15] = "siteA"  # siteA now on two levels: a covariate can be fitted
    a.obs["Site"] = pd.Categorical(site)
    r = await differential_expression_trend("x", _req(), _DM(a))
    hit = [w for w in r.technology_warnings if w.startswith("'Site' and the levels coincide")]
    assert len(hit) == 1 and "Add 'Site' as a covariate" in hit[0]
    adj = await differential_expression_trend("x", _req(covariates=["Site"]), _DM(a))
    assert adj.covariates == ["Site"] and not any("'Site'" in w for w in adj.technology_warnings)


async def test_donors_on_some_levels_are_said():
    a = _adata()
    d = a.obs["donor"].astype(str).replace({"donor5": "donor1"})  # donor1 on L1 and L2
    a.obs["donor"] = pd.Categorical(d)
    r = await differential_expression_trend("x", _req(), _DM(a))
    assert any("'donor' value is on more than one level but not on every one (donor1)" in w
               for w in r.replicate_warnings)


async def test_people_with_samples_on_several_levels_are_worded_for_levels():
    """Lead live check (v1.01): the repeated-donor warning in a trend said "samples on both sides" and
    "summed per side and paired", two-group wording."""
    a = _adata()
    n = a.obs["donor"].astype(str).str.removeprefix("donor").astype(int)
    a.obs["person"] = pd.Categorical("p" + ((n - 1) % 10).astype(str))  # donorN and donorN+10: one person
    r = await differential_expression_trend("x", _req(donor_key="person"), _DM(a))
    w = next(x for x in r.replicate_warnings if x.startswith("Samples are not independent"))
    assert ("The levels vary within 'person' (10 of them have samples on more than one level), so block on "
            "it: add 'person' as a covariate") in w
    assert w.endswith("or use 'person' as the replicate column (its cells are then summed per level).")
    assert "both sides" not in w and "paired" not in w


async def test_audit_refuses_a_trend_with_a_sentence():
    r = await differential_expression_trend("x", _req(), _DM(_adata()))
    with pytest.raises(HTTPException) as e:
        _audit_scope("x", DEAuditRequest(result_id=r.result_id))
    assert "trend over ordered levels" in e.value.detail


async def test_a_person_blocked_as_a_covariate_is_said_as_blocked():
    """QA round 14: replicate_key donor x visit with covariates [donor_id] printed "paired: false"
    in the trend block although the person was in the design."""
    a = _adata()
    n = a.obs["donor"].astype(str).str.removeprefix("donor").astype(int)
    a.obs["person"] = pd.Categorical("p" + ((n - 1) % 4).astype(str))  # one sample per level each
    r = await differential_expression_trend("x", _req(donor_key="person", covariates=["person"]), _DM(a))
    assert r.trend["paired"] is False and r.trend["blocked_on"] == "person"
    assert r.design.startswith("~person + ")
    plain = await differential_expression_trend("x", _req(), _DM(a))
    assert plain.trend["blocked_on"] is None
