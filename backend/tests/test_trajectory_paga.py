"""PAGA group graph (core/trajectory.py compute_paga / paga_view + /trajectory/paga)."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.core import provenance
from scview.core.trajectory import (
    PAGA_KEY,
    TrajectoryError,
    compute_dpt,
    compute_paga,
    paga_view,
    read_paga,
)
from tests.test_trajectory_dpt import N_ISLAND, N_PATH, _path_adata, _register

API = "/api/v1"


def _with_graph() -> tuple[ad.AnnData, np.ndarray]:
    import scanpy as sc

    a, t = _path_adata()
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca")
    a.obsm["X_umap"] = a.obsm["X_pca"][:, :2].astype("float32")
    a.obsm["X_umap_3d"] = a.obsm["X_pca"][:, :3].astype("float32")
    return a, t


def _weights(record) -> dict[tuple[str, str], float]:
    g = record["groups"]
    return {(g[i], g[j]): w for i, j, w in record["edges"]}


def test_paga_links_neighbouring_stages_only_and_leaves_the_graph_alone():
    a, _ = _with_graph()
    graph = a.obsp["connectivities"].copy()
    record = compute_paga(a, "stage")

    assert record["groups"] == ["early", "island", "late", "mid"]
    assert record["sizes"] == [
        int((a.obs["stage"] == g).sum()) for g in record["groups"]
    ] and sum(record["sizes"]) == N_PATH + N_ISLAND
    w = _weights(record)
    # The path runs early -> mid -> late; nothing reaches the island. On a thin
    # path only the cells at a boundary link two stages, hence the small weights.
    assert w[("early", "mid")] > 0.02 and w[("late", "mid")] > 0.02
    assert ("early", "late") not in w
    assert not any("island" in pair for pair in w)
    g = record["groups"]
    assert sorted((g[i], g[j]) for i, j in record["tree"]) == [("early", "mid"), ("late", "mid")]
    assert record["graph"] == "existing neighbour graph (use_rep=X_pca, k=15)"

    # Saved as one uns record + provenance; the dataset's own graph is untouched
    # (same edges, same weights) and scanpy's uns['paga'] stays on the scratch copy.
    assert read_paga(a) == record and isinstance(a.uns[PAGA_KEY], str)
    assert (a.obsp["connectivities"] != graph).nnz == 0
    assert "paga" not in a.uns and "stage_sizes" not in a.uns
    assert provenance.read_provenance(a)["history"][-1]["step"] == "paga"


def test_paga_builds_a_graph_from_the_pca_when_there_is_none():
    a, _ = _path_adata()
    record = compute_paga(a, "stage")
    assert record["graph"] == "kNN graph on X_pca (k=15)"
    assert _weights(record)[("early", "mid")] > 0.02
    assert "neighbors" not in a.uns and "connectivities" not in a.obsp


def test_paga_leaves_out_unlabelled_cells_and_refuses_what_it_cannot_group():
    a, _ = _with_graph()
    stage = a.obs["stage"].astype(object)
    stage.iloc[:10] = np.nan
    a.obs["stage_gaps"] = pd.Categorical(stage)
    record = compute_paga(a, "stage_gaps")
    assert record["n_cells"] == a.n_obs - 10 and sum(record["sizes"]) == a.n_obs - 10

    a.obs["one"] = "x"
    a.obs["score"] = np.linspace(0, 1, a.n_obs)
    a.obs["barcode"] = [f"b{i}" for i in range(a.n_obs)]
    for column, match in [
        ("nope", "not found"),
        ("one", "at least two groups"),
        ("score", "continuous"),
        ("barcode", "at most 100"),
    ]:
        with pytest.raises(TrajectoryError, match=match):
            compute_paga(a, column)
    del a.obsm["X_pca"], a.uns["neighbors"]
    with pytest.raises(TrajectoryError, match="PCA"):
        compute_paga(a, "stage")


def test_paga_view_places_groups_and_notices_a_changed_grouping():
    a, _ = _with_graph()
    assert paga_view(a, "X_umap") == {"paga": None, "positions": None, "stale": None, "root_group": None}
    compute_paga(a, "stage")

    view = paga_view(a, "X_umap")
    assert view["stale"] is None and view["root_group"] is None
    for g, pos in zip(view["paga"]["groups"], view["positions"]):
        expected = np.median(a.obsm["X_umap"][(a.obs["stage"] == g).to_numpy()], axis=0)
        assert np.allclose(pos, expected, atol=1e-3)
    assert all(len(p) == 3 for p in paga_view(a, "X_umap_3d")["positions"])
    assert paga_view(a)["positions"] is None
    with pytest.raises(KeyError):
        paga_view(a, "X_tsne")

    # A branch starts at the group holding the pseudotime root cell.
    compute_dpt(a, "stage", "early")
    assert paga_view(a, "X_umap")["root_group"] == "early"

    # Relabelled cells: the drawn graph no longer describes the column.
    a.obs["stage"] = a.obs["stage"].cat.rename_categories({"late": "end"})
    assert "changed" in paga_view(a, "X_umap")["stale"]
    del a.obs["stage"]
    assert "gone" in paga_view(a, "X_umap")["stale"]


async def test_endpoints_save_paga_and_serve_it_placed(client, dataset_manager):
    a, _ = _with_graph()
    a.layers["spliced"] = a.X.copy()
    did, original = _register(dataset_manager, a)
    url = f"{API}/datasets/{did}/trajectory/paga"

    r = await client.get(url, params={"embedding": "X_umap"})
    assert r.status_code == 200, r.text  # not taken for a pseudotime column named "paga"
    assert r.json()["paga"] is None
    listed = (await client.get(f"{API}/datasets/{did}/trajectory")).json()
    assert listed["velocity_layers"] is False  # spliced alone is not enough

    r = await client.post(url, json={"groupby": "stage"})
    assert r.status_code == 200, r.text
    assert r.json()["groups"] == ["early", "island", "late", "mid"]

    body = (await client.get(url, params={"embedding": "X_umap"})).json()
    assert body["paga"]["groupby"] == "stage" and len(body["positions"]) == 4
    assert body["stale"] is None
    r = await client.get(url, params={"embedding": "X_nope"})
    assert r.status_code == 404

    # Written to the derived file; the upload is never touched.
    derived = Path(dataset_manager.data_dir) / "derived" / did / "data.h5ad"
    saved = ad.read_h5ad(derived)
    assert json.loads(saved.uns[PAGA_KEY])["groupby"] == "stage"
    assert PAGA_KEY not in ad.read_h5ad(original).uns
    assert not list(derived.parent.glob("*.partial"))


async def test_endpoint_rejects_bad_requests(client, dataset_manager):
    a, _ = _path_adata()
    a.obs["one"] = "x"
    did, _ = _register(dataset_manager, a)
    url = f"{API}/datasets/{did}/trajectory/paga"
    assert (await client.post(url, json={"groupby": "nope"})).status_code == 404
    r = await client.post(url, json={"groupby": "one"})
    assert r.status_code == 400 and "two groups" in r.json()["detail"]
    assert (await client.get(f"{API}/datasets/missing/trajectory/paga")).status_code == 404


async def test_listing_flags_velocity_layers(client, dataset_manager):
    a, _ = _path_adata()
    a.layers["spliced"] = a.X.copy()
    a.layers["unspliced"] = a.X.copy()
    did, _ = _register(dataset_manager, a)
    listed = (await client.get(f"{API}/datasets/{did}/trajectory")).json()
    assert listed["velocity_layers"] is True


# --- ties in PAGA's tree ---------------------------------------------------------------------

def test_group_links_capped_are_scanpys_connectivities():
    import scanpy as sc
    import scipy.sparse as sp

    from scview.core.trajectory import group_links

    a, _ = _with_graph()
    sc.tl.paga(a, groups="stage")
    _, ratio = group_links(a.obsp["distances"], a.obs["stage"].cat.codes.to_numpy(),
                           len(a.obs["stage"].cat.categories))
    assert np.allclose(np.minimum(ratio, 1), sp.csr_matrix(a.uns["paga"]["connectivities"]).toarray(), atol=1e-9)


def _picks_adata(picks: dict[str, dict[str, float]], n: int = 100, k: int = 10, seed: int = 3,
                 sizes: dict[str, int] | None = None) -> ad.AnnData:
    """Groups of ``n`` cells (``sizes`` per group) on a hand-made kNN graph (``k`` recorded as
    its neighbours): ``picks[g][h]`` neighbours each cell of g takes among h's cells (under 1:
    that share of g's cells take one)."""
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    names = list(picks)
    size = {g: (sizes or {}).get(g, n) for g in names}
    start = dict(zip(names, np.cumsum([0] + [size[g] for g in names])[:-1].tolist()))
    rows, cols = [], []
    for g in names:
        for c in range(start[g], start[g] + size[g]):
            for h, m in picks[g].items():
                m = int(m) if m >= 1 else int(rng.random() < m)
                pool = [x for x in range(start[h], start[h] + size[h]) if x != c]
                for x in rng.choice(pool, size=m, replace=False):
                    rows.append(c)
                    cols.append(int(x))
    total = sum(size.values())
    dist = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(total, total))
    a = ad.AnnData(np.zeros((total, 2), dtype="float32"))
    a.obs_names = [f"c{i}" for i in range(total)]
    a.obs["grp"] = pd.Categorical(np.repeat(names, [size[g] for g in names]))
    a.obsp["distances"] = dist
    a.obsp["connectivities"] = ((dist + dist.T) > 0).astype(np.float64)
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                          "params": {"n_neighbors": k, "method": "umap", "use_rep": "X_pca"}}
    return a


def _tie_adata() -> ad.AnnData:
    """Four groups of 100 cells (k = 10): A, B and C all link more than random wiring would
    (uncapped A-B 1.2, A-C 1.6, B-C 2.0: every one capped at 1), D hangs on C."""
    return _picks_adata({"A": {"A": 3, "B": 3, "C": 4}, "B": {"B": 2, "A": 3, "C": 5},
                         "C": {"C": 1, "A": 4, "B": 5}, "D": {"D": 9, "C": 1}})


def test_tied_tree_edges_are_broken_by_the_uncapped_ratio_and_reported():
    a = _tie_adata()
    record = compute_paga(a, "grp")
    g = record["groups"]
    w = _weights(record)
    assert w[("A", "B")] == w[("A", "C")] == w[("B", "C")] == 1.0  # saturated: a three-way tie
    assert sorted((g[i], g[j]) for i, j in record["tree"]) == [("A", "C"), ("B", "C"), ("C", "D")]
    assert record["tie_break"] == "uncapped ratio"
    ties = [((g[t["kept"][0]], g[t["kept"][1]]), (g[t["instead_of"][0]], g[t["instead_of"][1]]), t["close"])
            for t in record["ties"]]
    # closest first: A - C (about 1.6) beat A - B (1.2) by under 1.5 times; B - C (2.0) clearly
    assert ties == [(("A", "C"), ("A", "B"), True), (("B", "C"), ("A", "B"), False)]
    assert all(t["ratio_kept"] > t["ratio_instead_of"] for t in record["ties"])
    (warning,) = record["warnings"]
    assert warning.startswith("The tree depends on 1 close tie: each tied pair has the same connectivity")
    assert "'A - C' over 'A - B' (" in warning and "'B - C'" not in warning
    assert warning.endswith("Read those steps of the tree as uncertain.")


def test_ties_broken_by_a_clear_margin_are_kept_but_not_warned_about():
    from scview.core.trajectory import ties_warning

    clear = [{"kept": [0, 1], "instead_of": [1, 2], "connectivity": 1.0, "ratio_kept": 8.0,
              "ratio_instead_of": 1.07, "close": False}]
    assert ties_warning(["a", "b", "c"], clear) is None and ties_warning(["a"], []) is None


def test_a_tree_without_ties_is_scanpys_and_says_nothing():
    import scanpy as sc
    import scipy.sparse as sp

    a, _ = _with_graph()
    record = compute_paga(a, "stage")
    assert record["ties"] == [] and record["warnings"] == []
    sc.tl.paga(a, groups="stage")
    tree = sp.coo_matrix(a.uns["paga"]["connectivities_tree"])
    assert [list(e) for e in record["tree"]] == sorted(
        [min(i, j), max(i, j)] for i, j in zip(tree.row.tolist(), tree.col.tolist()))


def test_spanning_tree_prefers_the_capped_connectivity_then_the_ratio():
    from scview.core.trajectory import spanning_tree, tree_ties

    capped = np.array([[0, 1.0, 0.5], [1.0, 0, 1.0], [0.5, 1.0, 0]])
    ratio = np.array([[0, 3.0, 0.5], [3.0, 0, 1.5], [0.5, 1.5, 0]])
    assert spanning_tree(3, capped, ratio) == [(0, 1), (1, 2)]
    assert tree_ties([(0, 1), (1, 2)], capped, ratio) == []  # 0-2 is weaker: no tie
    ratio[0, 1] = ratio[1, 0] = 1.2  # the order of ratios never beats a lower capped value
    assert spanning_tree(3, capped, ratio) == [(0, 1), (1, 2)]
    split = np.zeros((3, 3))
    split[0, 1] = split[1, 0] = 0.4
    assert spanning_tree(3, split, split) == [(0, 1)]  # a graph in two parts: a forest


# --- DPT across lineages -----------------------------------------------------------------------

def _two_lineages() -> ad.AnnData:
    """A path P1 - P2 - P3 and a second population Q joined to P3 by a handful of edges."""
    return _picks_adata({"P1": {"P1": 8, "P2": 2}, "P2": {"P2": 6, "P1": 2, "P3": 2},
                         "P3": {"P3": 8, "P2": 2}, "Q": {"Q": 10, "P3": 0.05}}, n=120)


def test_dpt_warns_when_groups_sit_off_the_roots_lineage():
    a = _two_lineages()
    got = compute_dpt(a, "grp", "P1")
    lineage = got["root_checks"]["lineage"]
    assert lineage["lineage"] == ["P1", "P2", "P3"] and lineage["column"] == "grp"
    (q,) = lineage["off_lineage"]
    assert q["group"] == "Q" and q["n_cells"] == 120 and q["widest_share"] < 0.01
    (w,) = [x for x in got["warnings"] if "not on a path" in x]
    assert w.startswith("1 groups of grp (120 of 480 cells, 25%) are not on a path from 'P1'")
    assert f"'Q' ({q['median_pseudotime']:.2g})" in w and "'P1', 'P2', 'P3'" in w
    assert "New dataset…" in w and "subset_dataset" in w  # how to make the lineage's own dataset
    # ... and what that dataset is without (QA round 12: the subset dropped the cells the user was
    # following the process to, with no word of it)
    assert w.endswith("That dataset leaves out the groups above: a process that ends in one of them is not linked "
                      "to the root on this graph, and neither this pseudotime nor the lineage's dataset shows "
                      "that step.")
    # Q's own root: P1 - P3 are off its lineage the same way
    other = compute_dpt(a, "grp", "Q")
    assert [x["group"] for x in other["root_checks"]["lineage"]["off_lineage"]] == ["P1", "P2", "P3"]


def test_a_cell_root_s_lineage_warning_names_the_cell():
    a = _two_lineages()
    compute_paga(a, "grp")
    (w,) = [x for x in compute_dpt(a, root_cell="c5")["warnings"] if "not on a path" in x]
    assert "are not on a path from the root (cell 'c5', in 'P1'): every route" in w


def test_a_target_off_the_roots_lineage_is_said_and_no_subset_is_advised():
    """QA round 12 (OPC -> oligodendrocyte): every mature oligodendrocyte sat off the root's
    lineage, and the reply advised a subset of the lineage, i.e. without the cells the question
    was about. Told the target, the run says it is not reachable and advises no subset."""
    a = _two_lineages()
    got = compute_dpt(a, "grp", "P1", target_value="Q")  # the target's column: the root's, when not given
    assert got["root_checks"]["target"] == {
        "column": "grp", "value": "Q", "n_cells": 120, "lineage_column": "grp", "reachable": "no", "on_share": 0.0,
        "n_on_lineage": 0, "n_off_lineage": 120, "n_unordered": 0, "on_groups": [],
        "off_groups": [{"group": "Q", "n_cells": 120}]}
    (w,) = [x for x in got["warnings"] if x.startswith("The target")]
    assert w.startswith("The target (grp = 'Q', 120 cells) is not on a path from the root: 120 of its cells (100%) "
                        "are in groups of grp the root reaches only through a narrow link ('Q' 120); none is on "
                        "the root's lineage. DPT cannot follow the step from the root to this target on this graph")
    assert w.endswith("A dataset of the root's lineage would leave the target out, so none is suggested.")
    (lin,) = [x for x in got["warnings"] if "not on a path from 'P1'" in x]
    assert "subset_dataset" not in lin and "New dataset" not in lin
    # The target is not part of the recipe: it changes no value
    assert "target" not in str({k: v for k, v in provenance.read_provenance(a)["history"][-1]["params"].items()
                                if k != "warnings"})
    # A target on the lineage: nothing said, and the lineage's dataset is still advised
    on = compute_dpt(a, "grp", "P1", target_value="P3")
    assert on["root_checks"]["target"]["reachable"] == "yes" and on["root_checks"]["target"]["on_share"] == 1.0
    assert not any(x.startswith("The target") for x in on["warnings"])
    assert any("subset_dataset" in x for x in on["warnings"])
    # A target of another column, half of it on the lineage (P3) and half off (Q)
    a.obs["kind"] = np.where(a.obs["grp"].isin(["P3", "Q"]), "b", "a")
    part = compute_dpt(a, "grp", "P1", target_column="kind", target_value="b")
    t = part["root_checks"]["target"]
    assert t["reachable"] == "partly" and t["on_share"] == 0.5 and t["n_cells"] == 240
    assert t["on_groups"] == [{"group": "P3", "n_cells": 120}] and t["off_groups"] == [{"group": "Q", "n_cells": 120}]
    (w,) = [x for x in part["warnings"] if x.startswith("The target")]
    assert w.startswith("The target (kind = 'b', 240 cells) is only partly on a path from the root: 120 of its cells "
                        "(50%) are in groups of grp the root reaches only through a narrow link ('Q' 120); 120 (50%) "
                        "are on the root's lineage (in 'P3').")
    assert any("subset_dataset" in x for x in part["warnings"])


def test_a_target_the_root_cannot_reach_at_all_and_a_target_that_is_no_value():
    a, _ = _path_adata()
    got = compute_dpt(a, "stage", "early", target_value="island")
    t = got["root_checks"]["target"]
    assert t["reachable"] == "no" and t["n_unordered"] == N_ISLAND and t["n_off_lineage"] == 0
    (w,) = [x for x in got["warnings"] if x.startswith("The target")]
    assert f"{N_ISLAND} of its cells (100%) have no pseudotime" in w and "none is on the root's lineage" in w
    assert compute_dpt(a, "stage", "early", target_value="late")["warnings"] == []
    # A cell root with no PAGA graph has no groups to read a lineage in: said, not guessed
    cell = compute_dpt(a, root_cell="c3", target_column="stage", target_value="late")
    assert "skipped" in cell["root_checks"]["target"] and cell["root_checks"]["target"]["n_cells"] > 0
    # Before anything is computed: a typo is told it is a typo
    with pytest.raises(TrajectoryError, match="'lat' is not a value of 'stage'. Closest: late"):
        compute_dpt(a, "stage", "early", target_value="lat")
    with pytest.raises(TrajectoryError, match="Column 'nope' not found"):
        compute_dpt(a, "stage", "early", target_column="nope", target_value="late")
    for kw in ({"root_cell": "c3", "target_value": "late"}, {"root_column": "stage", "root_value": "early",
                                                              "target_column": "stage"}):
        with pytest.raises(TrajectoryError, match="target_value"):
            compute_dpt(a, **kw)


def test_a_small_group_between_two_lineages_does_not_join_them():
    """QA-7 (B4): 33 cycling myeloid cells linked macrophages to 734 mast cells; measured against
    the smaller group the bridge passed the 1% rule and DPT put mast cells last with no warning.
    Here B (12 cells) links P3 and Q (300 cells): a third of B's cells take one Q neighbour, and
    Q's own edges barely reach B."""
    picks = {"P1": {"P1": 8, "P2": 2}, "P2": {"P2": 6, "P1": 2, "P3": 2}, "P3": {"P3": 8, "P2": 2},
             "B": {"B": 5, "P3": 4, "Q": 1}, "Q": {"Q": 10, "B": 0.01}}
    a = _picks_adata(picks, n=120, sizes={"B": 12, "Q": 300})
    got = compute_dpt(a, "grp", "P1")
    lineage = got["root_checks"]["lineage"]
    (q,) = lineage["off_lineage"]
    assert q["group"] == "Q" and q["via"] == "B" and q["widest_share"] < 0.01
    assert "B" in lineage["lineage"]  # the bridge itself hangs on P3: on the lineage
    assert any("not on a path from 'P1'" in w and "small group in between" in w for w in got["warnings"])
    # Against the smaller group (before v0.81.0) the same route passed
    from scview.core.trajectory import group_links
    codes = a.obs["grp"].cat.codes.to_numpy()
    both, _ = group_links(a.obsp["distances"], codes, 5)
    out_edges = np.bincount(codes, weights=np.diff(a.obsp["distances"].tocsr().indptr), minlength=5)
    b, qi = list(a.obs["grp"].cat.categories).index("B"), list(a.obs["grp"].cat.categories).index("Q")
    assert both[b, qi] / (2 * min(out_edges[b], out_edges[qi])) >= 0.01


def test_widest_routes_take_the_best_weakest_link_and_small_groups_are_pipes():
    from scview.core.trajectory import widest_routes

    out = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    both = np.zeros((4, 4))
    for (i, j), e in {(0, 1): 1000, (1, 3): 600, (3, 2): 1800, (0, 2): 40}.items():
        both[i, j] = both[j, i] = e
    best, prev = widest_routes(both, out, 0)
    assert best[0] == np.inf and best[1] == 0.5 and best[3] == 0.3
    assert best[2] == 0.3 and prev[2] == 3  # 0 -> 1 -> 3 -> 2 beats the direct 0.02
    # Group 1 shrunk to a 40-edge group in between: a pipe of min(1000, 600) edges against 1000
    out[1] = 40.0
    both[0, 2] = both[2, 0] = 0
    best, _ = widest_routes(both, out, 0)
    assert np.isclose(best[3], 600 / 2000)
    both[1, 3] = both[3, 1] = 12  # 15% of the small group's edges, 0.6% of group 3's
    best, prev = widest_routes(both, out, 0)
    assert np.isclose(best[3], 12 / 2000) and best[3] < 0.01  # before v0.81.0: 12 / 80 = 0.15
    assert np.isclose(best[2], 12 / 2000) and prev[2] == 3
    # A small ROOT is no pipe: its links count against itself
    best, _ = widest_routes(both, out, 1)
    assert np.isclose(best[0], 1000 / 80)
    assert widest_routes(np.zeros((2, 2)), np.ones(2), 0)[0][1] == 0


def test_dpt_along_one_lineage_says_nothing():
    a, _ = _path_adata()
    got = compute_dpt(a, "stage", "early")
    lineage = got["root_checks"]["lineage"]
    assert lineage["off_lineage"] == [] and set(lineage["lineage"]) == {"early", "mid", "late"}
    assert lineage["weakest_on"]["widest_share"] >= 0.01  # how close the check came
    assert not any("not on a path" in w for w in got["warnings"])


def test_a_root_whose_tree_position_rests_on_a_close_tie_is_not_judged_inside():
    from scview.core.trajectory import tied_links

    rec = {"groups": ["MEP", "Ery", "GMP", "Mk"], "sizes": [100, 400, 400, 50],
           "tree": [[0, 1], [0, 2], [2, 3]],
           "ties": [{"kept": [2, 3], "instead_of": [0, 3], "close": True},
                    {"kept": [0, 2], "instead_of": [1, 2], "close": False}]}
    assert tied_links(rec, "MEP") == ["GMP - Mk over MEP - Mk"]  # the clear tie is not listed
    assert tied_links(rec, "Ery") == [] and tied_links(rec, "nope") == []
    a = _tie_adata()
    compute_paga(a, "grp")  # A - C kept over A - B by under 1.5x: B's and C's place is open
    got = compute_dpt(a, "grp", "B")
    assert got["root_checks"]["paga"]["close_ties"] == ["A - C over A - B"]
    assert not any("sits inside the PAGA tree" in w for w in got["warnings"])


async def test_a_backed_dataset_s_paga_and_pseudotime_are_saved_without_reading_it_in(client, dataset_manager,
                                                                                      monkeypatch):
    # PAGA (uns) and pseudotime (obs and uns) read the graph alone: a backed dataset is used as
    # it is and saved into a copy of its file (v0.93; it was read in whole before).
    from scview.core.trajectory import DPT_COLUMN
    from tests.backed_saves import forbid_read_in, open_backed, saved_backed

    open_backed(monkeypatch)
    a, _ = _with_graph()
    did, _original = _register(dataset_manager, a)
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked
    forbid_read_in(monkeypatch)
    r = await client.post(f"{API}/datasets/{did}/trajectory/paga", json={"groupby": "stage"})
    assert r.status_code == 200, r.text
    r = await client.post(f"{API}/datasets/{did}/trajectory/dpt", json={"root_column": "stage", "root_value": "early"})
    assert r.status_code == 200, r.text
    assert r.json()["n_unreachable"] == N_ISLAND
    saved = await saved_backed(dataset_manager, did, a, obs=[DPT_COLUMN], uns=[PAGA_KEY])
    assert json.loads(saved.uns[PAGA_KEY])["groupby"] == "stage"
    assert not np.isfinite(saved.obs[DPT_COLUMN].to_numpy()[N_PATH:]).any()  # the island: unreachable
    assert "connectivities" in saved.obsp  # the graph copied with the rest
