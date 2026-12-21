"""Composition over ordered conditions: a linear (and quadratic) trend test
(core/composition.py ``trend``, core/trend.py).

The reference numbers come from ``fixtures/composition_trend/limma_trend.R`` (R limma 3.68.1):
an ordered factor (``contr.poly``, with scores where given), the per-sample logit /
arcsin-sqrt shares, ``lmFit`` + ``eBayes(robust = TRUE)``, the ``.L`` and ``.Q`` terms.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scview.core import trend
from scview.core.composition import CompositionError, composition_test

FIX = Path(__file__).parent / "fixtures" / "composition_trend"


def _obs(tag: str) -> pd.DataFrame:
    """One row per cell, with the level, donor, site and group (fixture table: samples x groups)."""
    m = pd.read_csv(FIX / f"{tag}.tsv", sep="\t", index_col=0)
    rows = []
    for name, row in m.iterrows():
        lv, d = name.split("__")
        for g in m.columns[1:]:
            rows += [(lv, d, row["site"], g)] * int(row[g])
    obs = pd.DataFrame(rows, columns=["level", "donor", "site", "group"])
    obs.index = [f"c{i}" for i in range(len(obs))]
    return obs.astype("category")


def _ref(tag, tr, cov, scores):
    ref = pd.read_csv(FIX / "limma_trend.tsv", sep="\t")
    ref = ref[(ref.tag == tag) & (ref.tr == tr) & (ref["cov"] == cov) & (ref.scores == scores)]
    assert len(ref) == 12
    return ref.set_index("g")


def test_contr_poly_is_rs():
    # R: contr.poly(4)
    want = np.array([[-0.6708204, 0.5, -0.2236068], [-0.2236068, -0.5, 0.6708204],
                     [0.2236068, -0.5, -0.6708204], [0.6708204, 0.5, 0.2236068]])
    assert trend.contr_poly(np.arange(1, 5.0)) == pytest.approx(want, abs=1e-7)
    P = trend.contr_poly(np.array([0, 1, 2, 4, 8.0]))
    assert P.T @ P == pytest.approx(np.eye(4), abs=1e-12)
    assert P.sum(axis=0) == pytest.approx(np.zeros(4), abs=1e-12)
    assert np.all(np.diff(P[:, 0]) > 0)  # the linear column rises with the score


CASES = [("unpaired", "logit", False, None), ("unpaired", "logit", True, None),
         ("unpaired", "asin", False, [0, 1, 2, 4, 8]), ("unpaired", "logit", True, [0, 1, 2, 4, 8]),
         ("paired", "logit", False, None)]


@pytest.mark.parametrize("tag,tr,cov,scores", CASES)
def test_trend_matches_limma(tag, tr, cov, scores):
    obs = _obs(tag)
    levels = sorted(obs["level"].cat.categories)
    ref = _ref(tag, tr, cov, "rank" if scores is None else ",".join(map(str, scores)))
    r = composition_test(obs, "level", "donor", "group", conditions=levels, transform=tr,
                         covariates=["site"] if cov else None, trend="linear+quadratic", scores=scores)
    assert r.tested and r.test == "moderated t (linear trend)"
    assert r.design == ("paired" if tag == "paired" else "unpaired")
    x = trend.level_scores(len(levels), scores)
    for g in r.groups:
        row = ref.loc[g.group]
        assert g.stat == pytest.approx(row.tL, rel=1e-6)
        assert g.pval == pytest.approx(row.pL, rel=1e-6)
        assert g.quad_stat == pytest.approx(-row.tQ, rel=1e-6)  # + = a peak: R's .Q t flipped
        assert g.quad_pval == pytest.approx(row.pQ, rel=1e-6)
        if np.isfinite(row.dfp):
            assert g.df_prior == pytest.approx(row.dfp, rel=1e-6)
        if tr == "logit":
            assert g.ratio_per_step == pytest.approx(np.exp(row.coefL / np.sqrt(((x - x.mean()) ** 2).sum())),
                                                     rel=1e-6)
        else:
            assert g.ratio_per_step is None
        assert g.fold_change is None
    # BH within each term
    lin = np.array([g.pval for g in r.groups])
    from scipy import stats
    assert [g.fdr for g in r.groups] == pytest.approx(list(stats.false_discovery_control(lin)), rel=1e-9)
    assert r.n_significant == int((np.array([g.fdr for g in r.groups]) < 0.05).sum())
    assert r.n_significant_quadratic == int((np.array([g.quad_fdr for g in r.groups]) < 0.05).sum())


def test_planted_trends_found_and_effects_read_per_step():
    r = composition_test(_obs("unpaired"), "level", "donor", "group",
                         conditions=["L1", "L2", "L3", "L4", "L5"], trend="linear")
    by = {g.group: g for g in r.groups}
    assert by["g1"].ratio_per_step > 1 and by["g1"].fdr < 0.05  # planted rise
    assert by["g2"].ratio_per_step < 1 and by["g2"].fdr < 0.05  # planted fall
    assert by["g1"].quad_stat is None and r.n_significant_quadratic is None  # not asked
    # points per step: the slope of the level mean shares (percentage points), descriptive
    means = [by["g1"].props[k] for k in r.conditions]
    xc = np.arange(5) - 2.0
    assert by["g1"].points_per_step == pytest.approx(100 * (xc * means).sum() / (xc**2).sum())
    d = r.to_dict()
    assert d["trend"] == "linear" and d["scores"] is None
    assert d["comparison"].startswith("'group' by 'level' (linear trend over L1 < L2 < L3 < L4 < L5)")


def test_the_order_given_is_the_order_tested():
    obs = _obs("unpaired")
    up = composition_test(obs, "level", "donor", "group", conditions=["L1", "L2", "L3", "L4", "L5"], trend="linear")
    down = composition_test(obs, "level", "donor", "group", conditions=["L5", "L4", "L3", "L2", "L1"], trend="linear")
    for a, b in zip(up.groups, down.groups):
        assert a.stat == pytest.approx(-b.stat, rel=1e-9)
        assert a.pval == pytest.approx(b.pval, rel=1e-9)
    assert down.conditions == ["L5", "L4", "L3", "L2", "L1"]


def test_unnamed_order_is_the_columns_and_said():
    obs = _obs("unpaired")
    obs["level"] = obs["level"].cat.reorder_categories(["L3", "L1", "L2", "L4", "L5"])
    r = composition_test(obs, "level", "donor", "group", trend="linear")
    assert r.conditions == ["L3", "L1", "L2", "L4", "L5"]
    assert any("order of 'level' itself" in n for n in r.notes)


@pytest.mark.parametrize("kw,msg", [
    ({"conditions": ["L1", "L2"], "trend": "linear"}, "at least 3 ordered levels"),
    ({"conditions": ["L1", "L2", "L3"], "trend": "linear", "scores": [1, 2]}, "one score per level"),
    ({"conditions": ["L1", "L2", "L3"], "trend": "linear", "scores": [1, 3, 2]}, "must increase"),
    ({"conditions": ["L1", "L2", "L3"], "trend": "cubic"}, "Unknown trend"),
    ({"conditions": ["L1", "L2", "L3"], "trend": "linear", "reference": "L2"}, "leave the reference out"),
    ({"conditions": ["L1", "L2", "L3"], "scores": [1, 2, 3]}, "set trend to linear"),
])
def test_refusals(kw, msg):
    with pytest.raises(CompositionError, match=msg):
        composition_test(_obs("unpaired"), "level", "donor", "group", **kw)


def test_reference_first_is_accepted():
    r = composition_test(_obs("unpaired"), "level", "donor", "group", conditions=["L1", "L2", "L3"],
                         trend="linear", reference="L1")
    assert r.tested and r.conditions == ["L1", "L2", "L3"]


def test_route_and_co_pilot_line():
    from scview.api.v1.composition import CompositionRequest, composition_test as route
    from scview.core import composition as comp

    obs = _obs("unpaired")

    class _A:
        def __init__(self):
            self.adata = type("X", (), {"obs": obs, "uns": {}})()

    class _DM:
        a = _A()

        async def get_or_load_dataset(self, _id):
            return self.a

    body = CompositionRequest(condition_key="level", group_key="group", sample_key="donor",
                              conditions=["L1", "L2", "L3", "L4", "L5"], trend="linear+quadratic",
                              scores=[0, 1, 2, 4, 8])
    d = asyncio.run(route("ds", body, _DM()))
    assert d["trend"] == "linear+quadratic" and d["scores"] == [0, 1, 2, 4, 8]
    assert d["test"] == "moderated t (linear trend)"
    g1 = next(g for g in d["groups"] if g["group"] == "g1")
    assert g1["ratio_per_step"] > 1 and g1["quad_fdr"] is not None
    comp._last[_DM.a] = comp.composition_test(obs, "level", "donor", "group",
                                              conditions=["L1", "L2", "L3", "L4", "L5"], trend="linear")
    lines, cites = comp.grounding_lines(_DM.a, obs)
    detail = cites[0][1]
    assert "linear trend over L1 < L2 < L3 < L4 < L5" in detail
    assert any("per step" in ln and "linear trend FDR" in ln for ln in lines)


def test_a_mean_share_slope_against_the_trend_s_direction_is_said():
    """Lead live check (v1.01): CD14 with Site + sex read points_per_step +0.74 beside t -0.52. The
    points are the slope of the mean shares (one sample with many pulls it up); t is the trend on each
    sample's log-odds. As with two conditions, the rows whose two directions differ are named."""
    from tests.test_composition import _obs as obs_of

    samples = ([f"low__d{i}" for i in range(1, 5)] + [f"mid__d{i}" for i in range(5, 9)]
               + [f"high__d{i}" for i in range(9, 13)])
    # rare: 2% in every low sample, 1.5% at mid, 0.5% in three high samples and 15% in one (mean 4.1%)
    counts = [[20, 300, 680]] * 4 + [[15, 380, 605]] * 4 + [[5, 450, 545]] * 3 + [[150, 450, 400]]
    r = composition_test(obs_of(samples, counts, ["rare", "up", "rest"]), "cond", "donor", "group",
                         conditions=["low", "mid", "high"], trend="linear")
    by = {g.group: g for g in r.groups}
    rare = by["rare"]
    assert rare.points_per_step > 0 and rare.stat < 0 and rare.ratio_per_step < 1 and rare.direction_differs
    assert by["up"].points_per_step > 0 and by["up"].stat > 0 and not by["up"].direction_differs
    note = next(n for n in r.notes if "opposite directions" in n)
    assert note.startswith("For rare, points_per_step (the slope of the mean shares along the levels) and the "
                           "test's t point in opposite directions.")
    assert "log-odds scale, where" in note and note.endswith("read the direction from t and ratio_per_step.")
    assert r.to_dict()["groups"][0]["direction_differs"] is True


def test_people_with_samples_on_several_levels_are_worded_for_levels():
    obs = _obs("unpaired")
    n = obs["donor"].astype(str).str.extract(r"(\d+)$")[0].astype(int)
    obs["person"] = pd.Categorical("p" + (n % 5).astype(str))
    r = composition_test(obs, "level", "donor", "group", trend="linear", donor_key="person")
    w = next(x for x in r.warnings if x.startswith("Samples are not independent"))
    assert "The levels vary within 'person'" in w and "on more than one level" in w and "both sides" not in w
    unordered = composition_test(obs, "level", "donor", "group", donor_key="person")
    w = next(x for x in unordered.warnings if x.startswith("Samples are not independent"))
    assert "The conditions vary within 'person'" in w and "on more than one condition" in w
