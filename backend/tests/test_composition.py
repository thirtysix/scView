"""Replicate-aware composition testing (core/composition.py, api/v1/composition.py).

The reference numbers come from R limma 3.x run on the same tables: per-sample
logit / arcsin-sqrt shares, ``lmFit(y, model.matrix(~cond [+ donor]))``, then
``eBayes(robust=FALSE)``; for three conditions the F-test of the condition
coefficients. With five groups limma's robust fit is the plain one, so these
tables check both. The robust fit proper (10+ groups, an outlying group) is
checked against ``fixtures/composition_robust`` (``eBayes(robust=TRUE)``).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scview.core import composition as comp
from scview.core import provenance
from scview.core.composition import CompositionError, composition_test

MAIN = threading.main_thread()

# Five groups, samples named "<condition>__<donor>" (rows) as limma saw them.
T2_SAMPLES = ["A__d1", "A__d2", "A__d3", "A__d4", "B__d1", "B__d2", "B__d3", "B__d4"]
T2 = [[144, 153, 59, 31, 17], [139, 93, 64, 26, 3], [261, 183, 66, 33, 10],
      [330, 66, 35, 18, 2], [241, 112, 62, 21, 9], [66, 106, 55, 15, 7],
      [232, 137, 68, 31, 16], [213, 73, 44, 16, 10]]
T3_SAMPLES = ["A__d1", "A__d2", "A__d3", "B__d1", "B__d2", "B__d3", "C__d1", "C__d2", "C__d3"]
T3 = [[172, 157, 78, 21, 13], [138, 84, 95, 11, 10], [193, 135, 107, 66, 19],
      [134, 215, 77, 15, 15], [157, 63, 35, 8, 13], [201, 130, 54, 56, 10],
      [82, 242, 102, 19, 5], [240, 93, 74, 39, 34], [135, 89, 22, 42, 11]]

# limma: group -> (statistic, p), and the prior df (None = Inf).
LIMMA_T2 = {
    ("logit", "paired"): (4.91124, {"g4": (1.728276, 0.122624), "g2": (0.896849, 0.39627),
                                    "g3": (-0.660180, 0.527887), "g0": (-0.461590, 0.656802),
                                    "g1": (0.184679, 0.858127)}),
    ("logit", "unpaired"): (12.407, {"g4": (1.697619, 0.106422), "g2": (0.611098, 0.548607),
                                     "g3": (-0.495360, 0.626208), "g0": (-0.350570, 0.729891),
                                     "g1": (0.142604, 0.888152)}),
    ("asin", "paired"): (2.76761, {"g2": (1.158117, 0.292513), "g4": (1.102195, 0.314232),
                                   "g3": (-0.707660, 0.506729), "g0": (-0.464481, 0.659317),
                                   "g1": (0.165629, 0.874101)}),
    ("asin", "unpaired"): (2.30283, {"g4": (1.139474, 0.28631), "g2": (0.700582, 0.502721),
                                     "g3": (-0.677260, 0.516664), "g0": (-0.302765, 0.769516),
                                     "g1": (0.123219, 0.904865)}),
}
LIMMA_T3 = {
    ("logit", "paired"): (None, {"g2": (1.840748, 0.158699), "g3": (1.079269, 0.339844),
                                 "g0": (0.390525, 0.676701), "g1": (0.217482, 0.804542),
                                 "g4": (0.007535, 0.992494)}),
    ("logit", "unpaired"): (None, {"g2": (0.855686, 0.424992), "g3": (0.501706, 0.605497),
                                   "g0": (0.181538, 0.833986), "g1": (0.101098, 0.903844),
                                   "g4": (0.003502, 0.996504)}),
    ("asin", "paired"): (1754.25, {"g2": (2.238498, 0.106922), "g0": (0.709215, 0.492171),
                                   "g3": (0.517439, 0.596136), "g1": (0.506161, 0.602893),
                                   "g4": (0.016409, 0.983725)}),
    ("asin", "unpaired"): (8.07185, {"g2": (1.339195, 0.29349), "g3": (0.259536, 0.775022),
                                     "g0": (0.254117, 0.779085), "g1": (0.176748, 0.839823),
                                     "g4": (0.011935, 0.988146)}),
}


def _obs(samples: list[str], counts, groups: list[str] | None = None,
         cond_col: str = "cond", donor_col: str = "donor") -> pd.DataFrame:
    """One row per cell: ``counts[i][j]`` cells of group j in sample i."""
    groups = groups or [f"g{j}" for j in range(len(counts[0]))]
    rows = []
    for name, row in zip(samples, counts):
        c, d = name.split("__")
        for g, n in zip(groups, row):
            rows += [(c, d, g)] * int(n)
    obs = pd.DataFrame(rows, columns=[cond_col, donor_col, "group"])
    obs.index = [f"c{i}" for i in range(len(obs))]
    return obs.astype("category")


@pytest.mark.parametrize("transform", ["logit", "asin"])
@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_two_conditions_match_limma(transform, design):
    r = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group",
                         transform=transform, paired=design == "paired")
    df_prior, expected = LIMMA_T2[(transform, design)]
    assert r.tested and r.design == design and r.test == "moderated t"
    assert r.df_residual == (3 if design == "paired" else 6)
    assert r.df_prior == pytest.approx(df_prior, rel=1e-4)
    for g in r.groups:
        stat, p = expected[g.group]
        assert g.stat == pytest.approx(stat, abs=2e-6)
        assert g.pval == pytest.approx(p, rel=1e-4)


@pytest.mark.parametrize("transform", ["logit", "asin"])
@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_three_conditions_match_limma_f_test(transform, design):
    r = composition_test(_obs(T3_SAMPLES, T3), "cond", "donor", "group",
                         transform=transform, paired=design == "paired")
    df_prior, expected = LIMMA_T3[(transform, design)]
    assert r.tested and r.test == "moderated F" and r.conditions == ["A", "B", "C"]
    if df_prior is None:
        assert r.df_prior is None  # variances pooled completely (limma: Inf)
    else:
        assert r.df_prior == pytest.approx(df_prior, rel=1e-4)
    for g in r.groups:
        stat, p = expected[g.group]
        assert g.stat == pytest.approx(stat, abs=2e-6)
        assert g.pval == pytest.approx(p, rel=1e-4)
        assert g.fold_change is None  # no single ratio for three conditions


ROBUST = Path(__file__).parent / "fixtures" / "composition_robust"


def _table_obs(tag: str) -> pd.DataFrame:
    m = pd.read_csv(ROBUST / f"{tag}.tsv", sep="\t", index_col=0)
    return _obs(list(m.index), m.to_numpy().tolist(), list(m.columns))


@pytest.mark.parametrize("tag", ["t2", "t3", "t2b"])
@pytest.mark.parametrize("transform", ["logit", "asin"])
@pytest.mark.parametrize("design", ["paired", "unpaired"])
def test_robust_matches_limma(tag, transform, design):
    ref = pd.read_csv(ROBUST / "limma_robust.tsv", sep="\t")
    ref = ref[(ref.tag == tag) & (ref.tr == transform) & (ref.des == design)].set_index("g")
    r = composition_test(_table_obs(tag), "cond", "donor", "group",
                         transform=transform, paired=design == "paired")
    assert r.tested and r.robust and r.design == design
    for g in r.groups:
        row = ref.loc[g.group]
        assert g.stat == pytest.approx(row.stat, rel=1e-6)
        assert g.pval == pytest.approx(row.p, rel=1e-6)
        if np.isfinite(row.dfp):
            assert g.df_prior == pytest.approx(row.dfp, rel=1e-6)
        else:
            assert g.df_prior is None
    common = ref.dfp.max()
    assert r.n_outliers == int((ref.dfp < common).sum())
    assert r.df_prior == (None if not np.isfinite(common) else pytest.approx(common, rel=1e-6))


def test_the_outlying_group_is_shrunk_less():
    obs = _table_obs("t2")
    robust = composition_test(obs, "cond", "donor", "group")
    plain = composition_test(obs, "cond", "donor", "group", robust=False)
    assert not plain.robust and plain.n_outliers == 0
    assert len({g.df_prior for g in plain.groups}) == 1
    g3 = next(g for g in robust.groups if g.group == "g3")  # the planted noisy group
    assert g3.df_prior == min(g.df_prior or np.inf for g in robust.groups)
    assert robust.n_outliers >= 1


def test_reported_shares_fold_change_and_fdr():
    r = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group", reference="B")
    assert r.conditions == ["B", "A"]  # the reference first
    props = np.array(T2) / np.array(T2).sum(axis=1, keepdims=True)
    g0 = next(g for g in r.groups if g.group == "g0")
    assert g0.props["A"] == pytest.approx(props[:4, 0].mean())
    assert g0.props["B"] == pytest.approx(props[4:, 0].mean())
    assert g0.fold_change == pytest.approx(props[:4, 0].mean() / props[4:, 0].mean())
    assert g0.n_cells == {"A": 144 + 139 + 261 + 330, "B": 241 + 66 + 232 + 213}
    # BH over the five groups; the stat flips sign with the reference.
    p = np.array([g.pval for g in r.groups])
    assert [g.fdr for g in r.groups] == pytest.approx(
        list(stats.false_discovery_control(p, method="bh")))
    assert g0.stat == pytest.approx(0.461590, abs=2e-6)
    assert r.n_samples == {"B": 4, "A": 4} and len(r.samples) == 8


def test_a_fold_change_against_the_test_s_direction_is_said():
    """QA round 13: pDC fold 1.53 with t -0.21 read as an error. fold_change is the ratio of mean shares (one
    sample with many pulls it up); the test's t is on each sample's log-odds. The odds ratio is the test's own
    estimate, and the rows whose two directions differ are named."""
    samples = [f"A__d{i}" for i in range(1, 5)] + [f"B__d{i}" for i in range(5, 9)]
    # rare: 2% in every A sample; 0.5% in three B samples and 10% in one (mean 2.9%)
    counts = [[20, 300, 680]] * 4 + [[5, 450, 545]] * 3 + [[100, 450, 450]]
    r = composition_test(_obs(samples, counts, ["rare", "up", "rest"]), "cond", "donor", "group",
                         reference="A", paired=False)
    by = {g.group: g for g in r.groups}
    rare = by["rare"]
    assert rare.fold_change > 1.4 and rare.stat < 0 and rare.odds_ratio < 1 and rare.direction_differs
    assert by["up"].fold_change > 1 and by["up"].stat > 0 and by["up"].odds_ratio > 1
    assert not by["up"].direction_differs and not by["rest"].direction_differs
    note = next(n for n in r.notes if "opposite directions" in n)
    assert note.startswith("For rare, fold_change (the ratio of the mean shares) and the test's t point in "
                           "opposite directions.")
    assert "log-odds scale, where" in note and note.endswith("read the direction from t and odds_ratio.")
    assert r.to_dict()["groups"][0]["odds_ratio"] == rare.odds_ratio
    asin = composition_test(_obs(samples, counts, ["rare", "up", "rest"]), "cond", "donor", "group",
                            reference="A", transform="asin")
    g = next(g for g in asin.groups if g.group == "rare")
    assert g.odds_ratio is None and g.direction_differs
    assert any(n.endswith("read the direction from t.") and "arcsine square root" in n for n in asin.notes)
    # agreeing directions: no note
    agree = composition_test(_obs(samples, [[20, 300, 680]] * 4 + [[40, 450, 510]] * 4, ["rare", "up", "rest"]),
                             "cond", "donor", "group", reference="A")
    assert not any("opposite directions" in n for n in agree.notes)


# --- planted shift vs a cell-level chi-square ---------------------------------


def _simulate(rng, shift: float = 1.0, n_donors: int = 6, cells: int = 3000) -> pd.DataFrame:
    """Kang-like: every donor in both conditions, donor-to-donor and
    sample-to-sample variation in make-up, and no condition effect except
    ``shift`` times more of the rare group g6 (4%) in STIM, which dilutes every
    other group's share by only ~4% at 2x."""
    base = np.array([0.30, 0.20, 0.15, 0.12, 0.10, 0.07, 0.04, 0.02])
    samples, counts = [], []
    for d in range(n_donors):
        donor = np.exp(rng.normal(0, 0.3, len(base)))
        for cond in ("CTRL", "STIM"):
            p = base * donor * np.exp(rng.normal(0, 0.15, len(base)))
            if cond == "STIM":
                p[6] *= shift
            samples.append(f"{cond}__D{d}")
            counts.append(rng.multinomial(int(cells * rng.uniform(0.7, 1.3)), p / p.sum()))
    return _obs(samples, counts, cond_col="stim", donor_col="Donor")


def test_cells_as_replicates_call_noise_significant_but_donors_do_not():
    """No real shift: sample-to-sample variation alone. A chi-square on the
    pooled cells (cells as replicates) calls many groups significant; the
    replicate-aware test calls (almost) none."""
    rng = np.random.default_rng(11)
    replicate = cell_level = 0
    for _ in range(8):
        r = composition_test(_simulate(rng), "stim", "Donor", "group", reference="CTRL")
        assert r.tested and r.design == "paired" and r.n_samples == {"CTRL": 6, "STIM": 6}
        replicate += r.n_significant
        cell_level += r.n_significant_cell_level
    assert replicate <= 1  # of 64 null groups
    assert cell_level >= 20  # a third or more of them, at the same FDR


def test_a_planted_shift_is_found():
    rng = np.random.default_rng(3)
    others = 0
    for _ in range(5):
        r = composition_test(_simulate(rng, shift=2.0), "stim", "Donor", "group",
                             reference="CTRL")
        g6 = next(g for g in r.groups if g.group == "g6")
        assert g6.fold_change > 1.5 and g6.stat > 0 and g6.fdr < comp.FDR
        others += sum(g.fdr < comp.FDR for g in r.groups if g.group != "g6")
    assert others <= 2  # of 35 groups that only got diluted by ~4%


# --- design detection and guard rails -----------------------------------------


def test_pairing_follows_the_donors():
    kang_like = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group")
    assert kang_like.design == "paired" and kang_like.df_residual == 3
    nested = [s.replace("__d", "__e") if s.startswith("B") else s for s in T2_SAMPLES]
    r = composition_test(_obs(nested, T2), "cond", "donor", "group")
    assert r.design == "unpaired" and not r.notes
    partial = T2_SAMPLES[:7] + ["B__d9"]
    r = composition_test(_obs(partial, T2), "cond", "donor", "group")
    assert r.design == "unpaired" and "independent" in r.notes[0]
    # Asked to pair: the donors in every condition are paired, the rest left out (was an error).
    r = composition_test(_obs(partial, T2), "cond", "donor", "group", paired=True)
    assert r.design == "paired" and r.pairing["n_pairs"] == 3 and r.pairing["n_dropped"] == 2
    assert any("2 left out because they lack a condition" in n for n in r.notes)


def test_paired_donors_get_a_signed_rank_test_on_their_shares():
    r = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group")
    assert r.pairing == {"paired": True, "n_pairs": 4, "conditions": ["A", "B"]}
    t = r.groups[0].paired_test
    shares = {(s.condition, s.sample): s.props[0] * 100 for s in r.samples}
    a = [shares[("A", d)] for d in ("d1", "d2", "d3", "d4")]
    b = [shares[("B", d)] for d in ("d1", "d2", "d3", "d4")]
    assert t["n_pairs"] == 4
    assert t["mean_diff"] == pytest.approx(np.mean(np.array(b) - np.array(a)))
    assert t["wilcoxon_p"] == pytest.approx(stats.wilcoxon(b, a, zero_method="wilcox").pvalue)
    assert t["ttest_p"] == pytest.approx(stats.ttest_rel(b, a).pvalue)
    assert "4 pairs" in t["caution"]
    assert r.to_dict()["groups"][0]["paired_test"] == t and r.to_dict()["pairing"] == r.pairing
    # Disjoint donors: no pairing, no per-group paired test.
    nested = [s.replace("__d", "__e") if s.startswith("B") else s for s in T2_SAMPLES]
    r = composition_test(_obs(nested, T2), "cond", "donor", "group")
    assert r.pairing["paired"] is False and r.groups[0].paired_test is None
    # Three conditions: paired, lines only, no test.
    r = composition_test(_obs(T3_SAMPLES, T3), "cond", "donor", "group")
    assert r.pairing == {"paired": True, "n_pairs": 3, "conditions": ["A", "B", "C"]}
    assert r.groups[0].paired_test is None
    # No sample column: nothing to pair.
    r = composition_test(_obs(T2_SAMPLES, T2), "cond", None, "group")
    assert r.pairing["paired"] is False


def test_one_sample_per_condition_gives_proportions_only():
    # A "sample" column that just repeats the condition (Kang's orig_ident).
    obs = _obs(T2_SAMPLES, T2)
    obs["orig_ident"] = obs["cond"]
    r = composition_test(obs, "cond", "orig_ident", "group")
    assert not r.tested and r.n_samples == {"A": 1, "B": 1}
    assert all(g.pval is None and g.fdr is None for g in r.groups)
    assert all(g.props["A"] > 0 for g in r.groups)
    assert "at least 2 per condition" in r.warnings[0]
    r = composition_test(obs, "cond", None, "group")
    assert not r.tested and "No sample or donor column" in r.warnings[0]


def test_small_samples_are_left_out_and_can_leave_too_few():
    counts = [row[:] for row in T2]
    counts[4] = [3, 2, 1, 1, 0]  # B__d1: 7 cells
    r = composition_test(_obs(T2_SAMPLES, counts), "cond", "donor", "group")
    assert r.dropped_samples == ["d1 (B, 7 cells)"]
    assert r.n_samples == {"A": 4, "B": 3} and r.design == "unpaired"
    for row in (5, 6):
        counts[row] = [2, 2, 1, 0, 0]
    r = composition_test(_obs(T2_SAMPLES, counts), "cond", "donor", "group")
    assert not r.tested and r.n_samples["B"] == 1
    counts[7] = [1, 1, 1, 1, 1]
    r = composition_test(_obs(T2_SAMPLES, counts), "cond", "donor", "group")
    assert r.n_samples["B"] == 0 and r.n_cells["B"] == 0
    assert all(g.props["B"] is None and g.fold_change is None for g in r.groups)


def test_conditions_that_are_batches_are_flagged():
    obs = _obs(T2_SAMPLES, T2)
    obs["batch"] = obs["cond"].map({"A": "run1", "B": "run2"}).astype("category")
    r = composition_test(obs, "cond", "donor", "group")
    assert r.tested and any("can't be told apart" in w for w in r.warnings)
    # Crossed with the condition: nothing to say.
    obs["batch"] = obs["donor"].map({"d1": "x", "d2": "x", "d3": "y", "d4": "y"}).astype("category")
    assert composition_test(obs, "cond", "donor", "group").warnings == []


def test_correcting_for_the_condition_is_flagged():
    obs = _obs(T2_SAMPLES, T2)
    obs["scview_leiden_r0.5"] = obs["group"]
    # A clustering made on the corrected embedding: a warning.
    r = composition_test(obs, "cond", "donor", "scview_leiden_r0.5", batch_key="cond")
    assert any("batch-corrected for 'cond', which is the condition" in w for w in r.warnings)
    # Labels that may predate it (imported, per-cell annotation): a note.
    r = composition_test(obs, "cond", "donor", "group", batch_key="cond")
    assert r.warnings == [] and "if 'group' was built on that embedding" in r.notes[0]
    r = composition_test(obs, "cond", "donor", "scview_leiden_r0.5", batch_key="donor")
    assert r.warnings == [] and r.notes == []  # donors span both conditions


def test_clusters_made_of_one_condition_are_flagged():
    """Kang clustered without integration: the IFN response splits monocytes into
    a CTRL cluster and a STIM cluster, a change of state rather than abundance."""
    counts = [row[:] for row in T2]
    for i in range(4):  # g3 and g4 only in A
        counts[i][4] = 40
        counts[i + 4][3] = counts[i + 4][4] = 0
    r = composition_test(_obs(T2_SAMPLES, counts), "cond", "donor", "group")
    assert r.tested and len(r.warnings) == 1
    assert r.warnings[0].startswith("2 of 5 groups are almost only in one condition")
    assert "g3, g4" in r.warnings[0]
    assert composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group").warnings == []
    assert "change of state" in r.warnings[0]
    # Cell-type labels (not a clustering): a label called differently is the other reading.
    r = composition_test(_obs(T2_SAMPLES, counts), "cond", "donor", "group", group_is_clustering=False)
    assert r.warnings[0].startswith("2 of 5 groups are almost only in one condition")
    assert "change of state" not in r.warnings[0]
    assert "called differently in each condition; check their markers per condition" in r.warnings[0]


def test_which_columns_are_clusterings():
    import anndata as ad

    from scview.core.composition import is_clustering_column

    a = ad.AnnData(np.zeros((2, 1)))
    a.uns["scview_active_clustering"] = "my_groups"
    for col in ("leiden", "scview_leiden_r0.5", "louvain", "seurat_clusters", "cell_type_sub", "my_groups"):
        assert is_clustering_column(a, col), col
    for col in ("cell_type", "cell.type.fine", "cluster", "predicted_labels"):
        assert not is_clustering_column(a, col), col


def test_bad_requests():
    obs = _obs(T2_SAMPLES, T2)
    with pytest.raises(CompositionError, match="different"):
        composition_test(obs, "cond", "cond", "group")
    with pytest.raises(CompositionError, match="not a value"):
        composition_test(obs, "cond", "donor", "group", conditions=["A", "Z"])
    with pytest.raises(CompositionError, match="at least two"):
        composition_test(obs, "cond", "donor", "group", conditions=["A"])
    with pytest.raises(CompositionError, match="reference"):
        composition_test(obs, "cond", "donor", "group", reference="Z")
    with pytest.raises(CompositionError, match="transform"):
        composition_test(obs, "cond", "donor", "group", transform="sqrt")
    obs["many"] = [f"x{i % 150}" for i in range(len(obs))]
    with pytest.raises(CompositionError, match="at most 100"):
        composition_test(obs, "cond", "donor", "many")


def test_missing_values_and_a_subset_of_conditions():
    obs = _obs(T3_SAMPLES, T3)
    obs["group"] = obs["group"].where(np.arange(len(obs)) % 50 != 0)
    r = composition_test(obs, "cond", "donor", "group", conditions=["C", "A"])
    assert r.conditions == ["C", "A"] and r.test == "moderated t"
    assert sum(r.n_cells.values()) == int(obs["group"].notna()[obs["cond"].isin(["A", "C"])].sum())


# --- endpoint -----------------------------------------------------------------


def _dataset(data_dir: Path, obs: pd.DataFrame, did: str = "ds") -> None:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a = ad.AnnData(np.zeros((len(obs), 3), dtype="float32"), obs=obs)
    a.var_names = ["G0", "G1", "G2"]
    a.write_h5ad(d / "data.h5ad")


async def test_endpoint_detects_the_donor_column_and_runs_off_the_loop(
        client, dataset_manager, monkeypatch):
    obs = _obs(T2_SAMPLES, T2, cond_col="stim", donor_col="Donor")
    obs["orig_ident"] = obs["stim"]  # sample-like by name, but one per condition
    _dataset(Path(dataset_manager.data_dir), obs)
    threads: list[threading.Thread] = []
    real = comp.composition_test

    def spy(*args, **kwargs):
        threads.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(comp, "composition_test", spy)
    resp = await client.post("/api/v1/datasets/ds/composition/test",
                             json={"condition_key": "stim", "group_key": "group"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sample_key"] == "Donor" and body["sample_key_detected"] is True
    assert body["tested"] and body["design"] == "paired" and body["reference"] == "A"
    assert {g["group"] for g in body["groups"]} == {f"g{i}" for i in range(5)}
    assert body["n_significant_cell_level"] is not None
    assert len(threads) == 1 and threads[0] is not MAIN

    # A named sample column is used as given.
    resp = await client.post("/api/v1/datasets/ds/composition/test",
                             json={"condition_key": "stim", "group_key": "group",
                                   "sample_key": "orig_ident"})
    assert resp.status_code == 200
    assert resp.json()["sample_key_detected"] is False and not resp.json()["tested"]


def _nested_obs() -> pd.DataFrame:
    """Jäkel-like: samples nested in people. Controls C1-C4 one sample each; patients P1, P2
    give two lesion samples each and P3 one. Groups g0/g1 are 'T', g2/g3 'M'."""
    samples = ["Ctrl__C1_s", "Ctrl__C2_s", "Ctrl__C3_s", "Ctrl__C4_s",
               "MS__P1_a", "MS__P1_b", "MS__P2_a", "MS__P2_b", "MS__P3_a"]
    counts = [[40, 60, 100, 50], [50, 50, 90, 60], [45, 55, 110, 40], [55, 45, 95, 55],
              [80, 20, 100, 50], [85, 15, 90, 60], [75, 25, 110, 40], [90, 10, 95, 55],
              [70, 30, 100, 50]]
    obs = _obs(samples, counts, cond_col="cond", donor_col="Sample").astype(str)
    obs["donor_id"] = obs["Sample"].str.split("_").str[0]
    obs["klass"] = obs["group"].map({"g0": "T", "g1": "T", "g2": "M", "g3": "M"})
    return obs.astype("category")


def test_shares_within_a_subset_and_samples_left_out():
    obs = _nested_obs()
    r = composition_test(obs, "cond", "Sample", "group", reference="Ctrl",
                         within_column="klass", within_values=["T"])
    assert [g.group for g in r.groups] == ["g0", "g1"] and r.tested
    assert r.within == {"column": "klass", "values": ["T"], "n_cells": 900}
    assert all(abs(sum(s.props) - 1) < 1e-6 for s in r.samples)  # shares of T cells
    g0 = r.groups[0]
    assert g0.props["Ctrl"] == pytest.approx(np.mean([0.4, 0.5, 0.45, 0.55]))
    assert g0.fdr < comp.FDR  # 48% -> 80% of T cells; among all cells it is diluted
    assert "within klass = T" in r.comparison()
    out = composition_test(obs, "cond", "Sample", "group", reference="Ctrl",
                           exclude_samples=["P1_a", "P1_b"])
    assert out.n_samples == {"Ctrl": 4, "MS": 3} and out.excluded_samples == ["P1_a", "P1_b"]
    assert "without P1_a, P1_b" in out.to_dict()["comparison"]
    with pytest.raises(CompositionError, match="'nope' is not a value of 'Sample'"):
        composition_test(obs, "cond", "Sample", "group", exclude_samples=["nope"])
    with pytest.raises(CompositionError, match="'X' is not a value of 'klass'"):
        composition_test(obs, "cond", "Sample", "group", within_column="klass", within_values=["X"])
    with pytest.raises(CompositionError, match="must differ"):
        composition_test(obs, "cond", "Sample", "group", within_column="group", within_values=["g0"])


def test_samples_nested_in_donors_are_named_and_few_donors_warned():
    obs = _nested_obs()
    r = composition_test(obs, "cond", "Sample", "group", reference="Ctrl")
    rep = r.repeated_donors
    assert rep["donor_key"] == "donor_id" and rep["donors"] == {"P1": 2, "P2": 2}
    assert rep["n_samples"] == 9 and rep["n_donors"] == 7
    assert any("Samples are not independent: 2 of 7 'donor_id' values" in w and "P1: 2, P2: 2" in w
               for w in r.warnings)
    # MS has 5 samples but 3 people: no few-donor warning; drop P3 and it has 2.
    assert not any("Fewer than 3" in w for w in r.warnings)
    two = composition_test(obs, "cond", "Sample", "group", reference="Ctrl", exclude_samples=["P3_a"])
    assert any("Fewer than 3 'donor_id' values on a side (MS: 2)" in w for w in two.warnings)
    # By donor: each person once, nothing to warn about.
    by_donor = composition_test(obs, "cond", "donor_id", "group", reference="Ctrl")
    assert by_donor.repeated_donors is None and not any("not independent" in w for w in by_donor.warnings)
    # Kang-like (the donor is the sample column, in both conditions): no warning.
    kang = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group")
    assert kang.repeated_donors is None


async def test_each_comparison_is_stored_with_its_own_id_and_label(client, dataset_manager):
    from scview.core import results_store

    obs = _nested_obs()
    obs["lesion"] = obs["cond"].astype(str).where(~obs["Sample"].astype(str).str.endswith("_b"), "Active")
    obs["lesion"] = obs["lesion"].astype("category")
    _dataset(Path(dataset_manager.data_dir), obs, "jk")
    url = "/api/v1/datasets/jk/composition/test"
    base = {"condition_key": "lesion", "group_key": "group", "sample_key": "Sample", "reference": "Ctrl"}
    one = (await client.post(url, json={**base, "conditions": ["Ctrl", "MS"]})).json()
    two = (await client.post(url, json={**base, "conditions": ["Ctrl", "Active"]})).json()
    sub = (await client.post(url, json={**base, "conditions": ["Ctrl", "MS"], "within_column": "klass",
                                        "within_value": "T", "exclude_samples": ["P3_a"]})).json()
    assert one["result_id"] and two["result_id"] and one["result_id"] != two["result_id"]
    assert one["comparison"] == "'group' by 'lesion' (MS vs Ctrl)"
    assert sub["comparison"] == "'group' by 'lesion' (MS vs Ctrl); within klass = T; without P3_a"
    results_store.flush()
    entries = {e["id"]: e for e in results_store.entries("jk", "composition")}
    assert {e["status"] for e in entries.values()} == {"primary"}  # none supersedes another
    assert entries[two["result_id"]]["label"] == "Composition of 'group' by 'lesion' (Active vs Ctrl)"
    got = results_store.load("jk", sub["result_id"])
    assert got is not None and got[1].within["values"] == ["T"]


def test_a_result_stored_before_the_subset_fields_still_opens():
    r = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group")
    for name in ("within", "excluded_samples", "repeated_donors"):
        del r.__dict__[name]  # as decoded from an older store: no such attribute set
    d = r.to_dict()
    assert d["within"] is None and d["excluded_samples"] is None and d["comparison"]


async def test_endpoint_errors(client, dataset_manager):
    _dataset(Path(dataset_manager.data_dir), _obs(T2_SAMPLES, T2))
    url = "/api/v1/datasets/ds/composition/test"
    r = await client.post(url, json={"condition_key": "nope", "group_key": "group"})
    assert r.status_code == 404
    r = await client.post(url, json={"condition_key": "cond", "group_key": "group",
                                     "conditions": ["A"]})
    assert r.status_code == 400 and "at least two" in r.json()["detail"]
    r = await client.post("/api/v1/datasets/missing/composition/test",
                          json={"condition_key": "cond", "group_key": "group"})
    assert r.status_code == 404


async def test_endpoint_warns_when_clusters_were_corrected_for_the_condition(
        client, dataset_manager):
    obs = _obs(T2_SAMPLES, T2).rename(columns={"group": "leiden"})
    a = ad.AnnData(np.zeros((len(obs), 3), dtype="float32"), obs=obs)
    provenance.record_step(a, step="batch_correction", tool="harmony",
                           params={"batch_key": "cond", "batch_method": "harmony"})
    d = Path(dataset_manager.data_dir) / "uploads" / "ds"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"id": "ds", "name": "ds", "status": "ready"}))
    a.var_names = ["G0", "G1", "G2"]
    a.write_h5ad(d / "data.h5ad")
    r = await client.post("/api/v1/datasets/ds/composition/test",
                          json={"condition_key": "cond", "group_key": "leiden"})
    assert r.status_code == 200
    assert any("batch-corrected for 'cond'" in w for w in r.json()["warnings"])


# --- co-pilot grounding -------------------------------------------------------


async def test_the_last_test_reaches_the_copilot(client, dataset_manager):
    from scview.core.assistant import build_grounding_context

    obs = _obs(T2_SAMPLES, T2, cond_col="stim", donor_col="Donor")
    _dataset(Path(dataset_manager.data_dir), obs)
    adaptor = await dataset_manager.get_or_load_dataset("ds")
    context, sources = build_grounding_context(adaptor, {"groups"})
    # Before any test: only the caution (the dataset has a condition column).
    assert "Never suggest a chi-square or Fisher test" in context
    assert "Composition tests (samples as replicates" not in context

    r = await client.post("/api/v1/datasets/ds/composition/test",
                          json={"condition_key": "stim", "group_key": "group"})
    assert r.status_code == 200
    context, sources = build_grounding_context(adaptor, {"groups"})
    assert "Composition tests (samples as replicates" in context
    assert ("B vs A by 'group', samples from 'Donor' (A 4, B 4); shares of all cells; paired: each "
            "'Donor' value is in every condition and is a term in the model (4 of them)") in context
    assert any(s.ref.startswith("result:composition") for s in sources)
    # Not part of a markers-only question.
    context, _ = build_grounding_context(adaptor, {"markers"})
    assert "Composition" not in context


def test_grounding_drops_a_result_whose_groups_changed():
    obs = _obs(T2_SAMPLES, T2)

    class Adaptor:
        pass

    a = Adaptor()
    comp.remember(a, composition_test(obs, "cond", "donor", "group"))
    lines, cites = comp.grounding_lines(a, obs)
    assert len(cites) == 1 and "of 5 groups" in cites[0][1]
    renamed = obs.copy()
    renamed["group"] = renamed["group"].cat.rename_categories({"g0": "T cells"})
    lines, cites = comp.grounding_lines(a, renamed)
    assert cites == [] and not any("Composition tests" in x for x in lines)


async def test_grounding_walks_back_to_the_newest_valid_tested_run(dataset_manager):
    """The newest run on a column that is gone, or one that was not tested, does not
    hide an earlier valid test: the fact uses that one and says which run it is."""
    import dataclasses

    from scview.core import results_store

    obs = _obs(T2_SAMPLES, T2)
    _dataset(Path(dataset_manager.data_dir), obs)
    a = await dataset_manager.get_or_load_dataset("ds")
    good = composition_test(a.adata.obs, "cond", "donor", "group")
    comp.remember(a, good)
    gone = dataclasses.replace(good, group_key="leiden_old")  # a column since removed
    comp.remember(a, gone)
    results_store.flush()
    lines, cites = comp.grounding_lines(a, a.adata.obs)
    text = "\n".join(lines)
    (ref, detail, _ev, stale), (_, _, _, gone_stale) = cites
    assert "of 5 groups" in detail and "(run: 'group' by 'cond')" in detail
    assert (stale, gone_stale) == (False, True)
    assert "STALE, its columns or groups changed after this result; numbers not given" in text
    # reloaded (nothing in memory): the stored runs are walked the same way
    comp._last.clear()
    assert comp.grounding_lines(a, a.adata.obs)[1][0][:2] == (ref, detail)
    # a newer untested run on the same columns: listed, and the tested one keeps its numbers
    comp.remember(a, dataclasses.replace(good, tested=False, n_significant=0))
    results_store.flush()
    lines, cites = comp.grounding_lines(a, a.adata.obs)
    assert [c[0] for c in cites][1] == ref and cites[1][1] == detail
    assert "proportions only, not tested" in cites[0][1]
    # the cluster report asks for a run on its own column
    assert comp._last_result(a, a.adata.obs, group_key="group") is not None
    assert comp._last_result(a, a.adata.obs, group_key="cond") is None


def test_few_cell_donors_names_donors_under_a_third_of_the_median():
    from scview.core.replicates import few_cell_donors

    # Wilson 2022 kidney: diabetic_5 has 884 nuclei against a median donor of 2,996
    sizes = {"control_1": 3605, "control_2": 2552, "control_3": 5278, "diabetic_1": 2996, "diabetic_2": 2468,
             "diabetic_3": 2587, "diabetic_4": 2574, "diabetic_5": 884, "healthy_4": 3707, "healthy_5": 3819,
             "healthy_6": 8706}
    msg = few_cell_donors(sizes)
    assert msg and "This donor has under a third of the median donor's 2,996 cells: diabetic_5 (884 cells)" in msg
    assert few_cell_donors({k: v for k, v in sizes.items() if k != "diabetic_5"}) is None
    assert few_cell_donors({"a": 10, "b": 1000}) is None  # two donors: no median to judge by
    two = few_cell_donors({"a": 10, "b": 20, "c": 1000, "d": 1000, "e": 1000}, "sample")
    assert two.startswith("These samples have") and "a (10 cells), b (20 cells)" in two


def test_composition_warns_about_a_sample_with_few_cells():
    counts = [list(r) for r in T2]
    counts[3] = [max(1, n // 6) for n in counts[3]]  # A__d4: 77 cells against a median of ~370
    r = composition_test(_obs(T2_SAMPLES, counts), "cond", "donor", "group", paired=True)
    hit = [w for w in r.warnings if "under a third of the median sample" in w]
    assert len(hit) == 1 and "d4 (A) (" in hit[0]
    r = composition_test(_obs(T2_SAMPLES, T2), "cond", "donor", "group", paired=True)
    assert not any("under a third" in w for w in r.warnings)
