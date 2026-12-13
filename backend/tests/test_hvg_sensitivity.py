"""Variable-gene sensitivity check (core/hvg_sensitivity.py + /clustering/hvg-sensitivity)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from scview.core import hvg_sensitivity as hs
from scview.core import normalization, provenance
from scview.core.pipeline import PipelineParams, run_pipeline

API = "/api/v1"
STEPS = ["normalization", "log_transform", "highly_variable_genes", "scaling", "pca", "neighbors",
         "clustering"]


def _counts(n: int = 300, g: int = 400, dtype: str = "float64", seed: int = 0) -> ad.AnnData:
    """Three cell types, each with 40 marker genes, plus a random batch."""
    rng = np.random.default_rng(seed)
    types = np.repeat(np.arange(3), n // 3)
    mu = np.tile(rng.gamma(2.0, 0.5, g), (n, 1))
    for t in range(3):
        mu[types == t, 40 * t:40 * t + 40] *= 6
    a = ad.AnnData(sp.csr_matrix(rng.poisson(mu).astype(dtype)))
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["type"] = pd.Categorical([f"T{t}" for t in types])
    a.obs["batch"] = pd.Categorical(np.where(rng.random(n) < 0.5, "b1", "b2"))
    return a


def _processed(steps=STEPS, **params) -> ad.AnnData:
    a, res = run_pipeline(_counts(), steps, PipelineParams(
        n_top_genes=200, n_comps=20, clustering_resolution=0.5, **params))
    assert not res.errors
    return a


@pytest.fixture(autouse=True)
def _empty_cache():
    hs._cache.clear()
    yield
    hs._cache.clear()


# --- what the dataset recorded -------------------------------------------------


def test_recorded_reads_the_pipelines_settings():
    a = _processed()
    rec = hs.recorded(a)
    assert rec.reference == "scview_leiden_r0.5"
    assert (rec.method, rec.resolution) == ("leiden", 0.5)
    assert (rec.flavor, rec.n_top_genes, rec.n_comps, rec.n_neighbors) == ("seurat", 200, 20, 15)
    assert rec.batch_key is None and rec.hvg_batch_key is None and rec.notes == []
    assert rec.current == hs.Setting("seurat", 200)


def test_recorded_takes_the_reference_columns_own_method_and_resolution():
    a = _processed()
    a.obs["scview_louvain_r1.2"] = a.obs["scview_leiden_r0.5"]
    rec = hs.recorded(a, "scview_louvain_r1.2")
    assert (rec.method, rec.resolution) == ("louvain", 1.2)
    # A column scView didn't make is re-clustered as the dataset's own clustering was.
    rec = hs.recorded(a, "type")
    assert (rec.method, rec.resolution) == ("leiden", 0.5) and rec.notes


def test_recorded_says_where_the_reference_and_the_pcs_came_from():
    a = _processed()
    rec = hs.recorded(a)
    assert not rec.reference_from_file and not rec.pcs_older
    assert rec.pcs_made_by == provenance._scview_version() and rec.pcs_made_on
    assert hs.recorded(a, "type").reference_from_file
    # PCs made by an earlier release: the re-runs build them with this one's pipeline.
    hist = provenance.read_provenance(a)["history"]
    next(e for e in reversed(hist) if e["step"] == "pca")["scview_version"] = "0.1.0"
    a.uns[provenance.UNS_KEY] = json.dumps({**provenance.read_provenance(a), "history": hist})
    rec = hs.recorded(a)
    assert rec.pcs_older and rec.pcs_made_by == "0.1.0"


def _merge_by_rename(a: ad.AnnData, column: str, old: str, new: str) -> None:
    """As POST /metadata/{column}/rename does when the new name is another group's."""
    col = a.obs[column].copy()
    col[col == old] = new
    a.obs[column] = col.cat.remove_unused_categories()
    provenance.record_step(a, step="rename_category", tool="scView label rename",
                           params={"column": column, "old": old, "new": new, "merge": True})


def test_recorded_names_hand_edits_to_the_reference():
    a = _processed()
    ref = "scview_leiden_r0.5"
    assert hs.recorded(a).reference_edits == []
    groups = list(a.obs[ref].cat.categories)
    # A plain rename and an edit to another column change nothing the control can see.
    provenance.record_step(a, step="rename_category", tool="t",
                           params={"column": ref, "old": groups[0], "new": "x", "merge": False})
    provenance.record_step(a, step="rename_category", tool="t",
                           params={"column": "type", "old": "T0", "new": "T1", "merge": True})
    assert hs.recorded(a).reference_edits == []
    _merge_by_rename(a, ref, groups[1], groups[2])
    assert hs.recorded(a).reference_edits == ["1 group merged into another by renaming"]
    # A pipeline re-run clusters again: earlier edits no longer apply.
    provenance.record_step(a, step="clustering", tool="t", params={"clustering_resolution": 0.5})
    assert hs.recorded(a).reference_edits == []


def test_recorded_names_a_merged_or_sub_clustered_reference():
    a = _processed()
    a.obs["scview_leiden_r0.5_merged"] = a.obs["scview_leiden_r0.5"]
    provenance.record_step(a, step="merge_clusters", tool="t", params={
        "column": "scview_leiden_r0.5", "target": "scview_leiden_r0.5_merged", "merges": [["0", "1"], ["2", "3"]]})
    rec = hs.recorded(a, "scview_leiden_r0.5_merged")
    assert rec.reference_edits == ["made from 'scview_leiden_r0.5' by merging 2 pairs of clusters"]
    a.obs["scview_leiden_r0.5_sub"] = a.obs["scview_leiden_r0.5"]
    provenance.record_step(a, step="subcluster", tool="t", params={
        "column": "scview_leiden_r0.5", "group": "0", "target": "scview_leiden_r0.5_sub"})
    assert hs.recorded(a, "scview_leiden_r0.5_sub").reference_edits == [
        "group '0' of 'scview_leiden_r0.5' was sub-clustered"]
    assert hs.recorded(a).reference_edits == []


def test_the_control_misses_a_merged_reference_and_says_why():
    """QA, v0.92: on a 20k-cell tumour subset the control was ARI 0.895 after groups were merged
    by renaming; on the clusters as made it is 1.0. The record says which edit it cannot see."""
    a = _processed()
    ref = "scview_leiden_r0.5"
    groups = list(a.obs[ref].cat.categories)
    assert len(groups) >= 3
    _merge_by_rename(a, ref, groups[0], groups[1])
    rec = hs.recorded(a)
    assert rec.reference_edits == ["1 group merged into another by renaming"]
    _, labels = hs.run_setting(hs._inputs(a, rec), rec.current, rec)
    assert adjusted_rand_score(a.obs[ref], labels) < 1


def test_recorded_follows_pearson_residuals_and_harmony():
    a = _processed(steps=[*STEPS[:5], "batch_correction", *STEPS[5:]], batch_key="batch",
                   normalization_method="pearson_residuals")
    rec = hs.recorded(a)
    assert rec.flavor == "pearson_residuals" and rec.batch_key == "batch"


def test_recorded_explains_what_it_cannot_compare():
    a = _counts()
    with pytest.raises(hs.SensitivityError, match="no clustering"):
        hs.recorded(a)
    a.obs["one"] = "x"
    with pytest.raises(hs.SensitivityError, match="has 1 group;"):
        hs.recorded(a, "one")
    with pytest.raises(hs.SensitivityError, match="not found"):
        hs.recorded(a, "nope")


def test_recorded_falls_back_for_a_dataset_processed_elsewhere():
    a = _processed()
    del a.uns[provenance.UNS_KEY]
    rec = hs.recorded(a)
    # The column's name, the HVG mask, the PCA and scanpy's own records.
    assert (rec.method, rec.resolution, rec.n_top_genes, rec.n_comps) == ("leiden", 0.5, 200, 20)
    assert rec.flavor == "seurat"


# --- settings -------------------------------------------------------------------


def _wide(n_genes: int = 3500) -> ad.AnnData:
    a = ad.AnnData(sp.random(60, n_genes, density=0.05, format="csr", random_state=0,
                             data_rvs=lambda k: np.ones(k)))
    a.var_names = [f"G{i}" for i in range(n_genes)]
    return a


def _rec(**kw) -> hs.Recorded:
    base = dict(reference="c", method="leiden", resolution=0.5, flavor="seurat", n_top_genes=2000,
                hvg_batch_key=None, target_sum=1e4, n_comps=50, n_neighbors=15, batch_key=None)
    return hs.Recorded(**{**base, **kw})


def test_default_settings_are_the_control_two_counts_and_the_other_flavours(monkeypatch):
    monkeypatch.setattr(hs, "seurat_v3_available", lambda: False)
    keys = [s.key for s in hs.default_settings(_wide(), _rec())]
    assert keys == ["seurat_2000", "seurat_1000", "seurat_3000", "cell_ranger_2000",
                    "pearson_residuals_2000", "seurat_2000_k10", "seurat_2000_k30", "seurat_2000_louvain"]
    monkeypatch.setattr(hs, "seurat_v3_available", lambda: True)
    assert "seurat_v3_2000" in [s.key for s in hs.default_settings(_wide(), _rec())]
    # Neighbours other than the recorded k, and the other algorithm.
    keys = [s.key for s in hs.default_settings(_wide(), _rec(n_neighbors=10, method="louvain"))]
    assert "seurat_2000_k10" not in keys and "seurat_2000_k30" in keys and keys[-1] == "seurat_2000_leiden"
    # From Pearson residuals, the counts are halved and raised in that flavour.
    keys = [s.key for s in hs.default_settings(_wide(), _rec(flavor="pearson_residuals"))]
    assert keys[:3] == ["pearson_residuals_2000", "pearson_residuals_1000", "pearson_residuals_3000"]
    assert "seurat_2000" in keys


def test_without_counts_only_the_log_flavours_run():
    a = _wide()
    a.X = a.X * 0.5  # not counts
    available = hs.flavors_available(a)
    assert available["seurat"] is None and available["cell_ranger"] is None
    assert "counts" in available["pearson_residuals"]
    keys = [s.key for s in hs.default_settings(a, _rec())]
    assert not any(k.startswith(("pearson", "seurat_v3")) for k in keys)


def test_clean_settings_validates_and_dedupes(monkeypatch):
    monkeypatch.setattr(hs, "seurat_v3_available", lambda: False)
    a, rec = _wide(), _rec()
    got = hs.clean_settings(a, rec, [{"flavor": "seurat", "n_top_genes": 500},
                                     {"flavor": "seurat", "n_top_genes": 500}])
    assert got == [hs.Setting("seurat", 500)]
    assert hs.clean_settings(a, rec, None) == hs.default_settings(a, rec)
    bad = [
        ([{"flavor": "magic", "n_top_genes": 500}], "Unknown flavour"),
        ([{"flavor": "seurat", "n_top_genes": 50}], "between"),
        ([{"flavor": "seurat", "n_top_genes": 3600}], "too many"),
        ([{"flavor": "seurat_v3", "n_top_genes": 500}], "scikit-misc"),
        ([{"flavor": "seurat", "n_top_genes": 300 + 100 * i} for i in range(11)], "at most"),
        ([{"flavor": "seurat", "n_top_genes": 500, "n_neighbors": 2}], "Neighbours must be between"),
        ([{"flavor": "seurat", "n_top_genes": 500, "n_neighbors": 80}], "60 cells"),
        ([{"flavor": "seurat", "n_top_genes": 500, "method": "kmeans"}], "Unknown clustering method"),
    ]
    for values, message in bad:
        with pytest.raises(hs.SensitivityError, match=message):
            hs.clean_settings(a, rec, values)


def test_clean_settings_reads_neighbours_and_algorithm_as_changes_from_the_record():
    a, rec = _wide(), _rec()
    got = hs.clean_settings(a, rec, [
        {"flavor": "seurat", "n_top_genes": 2000, "n_neighbors": 15, "method": "leiden"},  # the record
        {"flavor": "seurat", "n_top_genes": 2000, "n_neighbors": 30},
        {"flavor": "seurat", "n_top_genes": 2000, "method": "louvain"},
    ])
    assert got == [hs.Setting("seurat", 2000), hs.Setting("seurat", 2000, n_neighbors=30),
                   hs.Setting("seurat", 2000, method="louvain")]
    assert got[0] == rec.current
    assert [s.label for s in got[1:]] == ["Seurat, 2,000 genes, 30 neighbours", "Seurat, 2,000 genes, Louvain"]
    eff = got[1].effective(rec)
    assert eff.n_neighbors == 30 and eff.method == "leiden" and got[2].effective(rec).method == "louvain"
    assert hs.column_name(rec, got[1]) == "scview_leiden_r0.5_hvg_seurat_2000_k30"
    assert hs.column_name(rec, got[2]) == "scview_leiden_r0.5_hvg_seurat_2000_louvain"


def test_estimate_grows_with_cells_settings_and_harmony():
    one = hs.estimate_seconds(10_000, 1, _rec())
    assert hs.estimate_seconds(20_000, 1, _rec()) > one
    assert hs.estimate_seconds(10_000, 5, _rec()) > 4 * one
    assert hs.estimate_seconds(10_000, 1, _rec(batch_key="b")) > one
    # Settings sharing their genes cost only the graph and the clustering.
    assert one < hs.estimate_seconds(10_000, 3, _rec(), 1) < hs.estimate_seconds(10_000, 3, _rec())


def test_estimate_follows_the_measured_warm_runs():
    # 2 CPUs with 2 BLAS threads, warm (2026-11-07): Kang one setting 8.6 s, three 26.5 s,
    # the 9 defaults (6 with their own PCs) 67 s; 8,000 of its cells 30 s; paul15 (2,730
    # cells, dense) 15.5 s; Kang by stimulation (Harmony) 82 s. The old model said 122 s.
    for n, settings, pcs, measured, kw in [(13_836, 1, 1, 8.6, {}), (13_836, 3, 3, 26.5, {}),
                                           (13_836, 9, 6, 67.1, {}), (8_000, 9, 6, 30.4, {}),
                                           (4_000, 9, 6, 19.0, {}), (2_730, 9, 6, 15.5, {}),
                                           (13_836, 9, 6, 81.6, {"batch_key": "stim"})]:
        est = hs.estimate_seconds(n, settings, _rec(**kw), pcs)
        assert abs(est - measured) <= 0.2 * measured, (n, settings, est, measured)


def test_estimate_follows_the_clustering_method_and_passes():
    full = hs.estimate_seconds(13_836, 1, _rec())
    assert hs.estimate_seconds(13_836, 1, _rec(leiden_iterations=2)) < full
    assert hs.estimate_seconds(13_836, 1, _rec(method="louvain")) < hs.estimate_seconds(
        13_836, 1, _rec(leiden_iterations=2))
    assert hs.estimate_seconds(13_836, 1, _rec(resolution=2.0)) > full
    # Kang's clustering alone (2026-11-07): Leiden 3.4-11 s at 0.25-2, two passes 2.8 s,
    # Louvain 0.2-0.6 s
    assert 3 < hs.cluster_seconds(13_836, "leiden", 0.5) < 8
    assert abs(hs.cluster_seconds(13_836, "leiden", 2.0, 2) - 2.8) < 0.5
    assert hs.cluster_seconds(13_836, "louvain", 1.0) < 1
    # the neighbour search: pynndescent from SEARCH_MIN_CELLS, exact (and quick) below
    assert hs.graph_seconds(8_000) < 0.5 < hs.graph_seconds(13_836) < 2.5


def test_check_caps_the_cells(monkeypatch):
    a = _processed()
    monkeypatch.setattr(hs, "MAX_CELLS", 100)
    with pytest.raises(hs.SensitivityError, match="at most 100 cells"):
        hs.check(a)


# --- one setting ------------------------------------------------------------------


def test_the_log_matrix_is_the_pipelines_own_in_the_counts_dtype():
    """float32 instead of Kang's float64 counts moved the PCA by 1e-5, and the
    control lost a 24-cell cluster (ARI 0.990 instead of 1.0)."""
    a = _processed()
    assert a.layers["counts"].dtype == np.float64
    inp = hs._inputs(a, hs.recorded(a))
    assert inp.log.dtype == a.raw.X.dtype
    assert (inp.log != a.raw.X).nnz == 0  # bit for bit


def test_the_control_reproduces_the_dataset():
    """Bit for bit: on Kang, a PCA one float32 step off (row-major input) changed
    a Harmony-corrected Leiden partition (ARI 0.85)."""
    a = _processed()
    rec = hs.recorded(a)
    inp = hs._inputs(a, rec)
    mask, labels = hs.run_setting(inp, rec.current, rec)
    assert (mask == a.var["highly_variable"].to_numpy()).all()
    X = hs._pcs(inp, mask, rec.current, rec)
    assert np.array_equal(X, a.obsm["X_pca"])
    assert adjusted_rand_score(a.obs[rec.reference], np.asarray(labels)) == 1.0


def test_the_fast_leiden_control_reproduces_the_dataset(monkeypatch):
    """A dataset clustered with fast Leiden: the re-runs make the same two passes."""
    from scview.core import leiden

    a = _processed(leiden_iterations=2)
    rec = hs.recorded(a)
    assert rec.leiden_iterations == 2
    seen: list[int] = []
    real = leiden.membership

    def spy(adjacency, resolution, random_state=0, n_iterations=-1):
        seen.append(n_iterations)
        return real(adjacency, resolution, random_state, n_iterations)

    monkeypatch.setattr(leiden, "membership", spy)
    _, labels = hs.run_setting(hs._inputs(a, rec), rec.current, rec)
    assert seen == [2]
    assert adjusted_rand_score(a.obs[rec.reference], np.asarray(labels)) == 1.0
    # Another setting of the passes is another fingerprint (the cached labels differ)
    assert hs.fingerprint(a, rec) != hs.fingerprint(a, hs.Recorded(**{**rec.to_dict(),
                                                                       "leiden_iterations": -1}))
    out = hs.keep(a, hs.Setting("seurat", 100), rec)
    assert provenance.read_provenance(a)["history"][-1]["params"]["leiden_iterations"] == 2
    assert out["created"]


def test_the_pearson_control_reproduces_the_dataset():
    a = _processed(normalization_method="pearson_residuals")
    rec = hs.recorded(a)
    inp = hs._inputs(a, rec)
    mask, labels = hs.run_setting(inp, rec.current, rec)
    assert (mask == a.var["highly_variable"].to_numpy()).all()
    assert np.array_equal(hs._pcs(inp, mask, rec.current, rec), a.obsm["X_pca"])
    assert adjusted_rand_score(a.obs[rec.reference], np.asarray(labels)) == 1.0


def test_the_harmony_control_reproduces_the_dataset():
    a = _processed(steps=[*STEPS[:5], "batch_correction", *STEPS[5:]], batch_key="batch")
    rec = hs.recorded(a)
    inp = hs._inputs(a, rec)
    mask, labels = hs.run_setting(inp, rec.current, rec)
    X = hs._harmony(hs._pcs(inp, mask, rec.current, rec), inp, rec)
    assert np.array_equal(X, a.obsm["X_pca_harmony"])
    assert adjusted_rand_score(a.obs[rec.reference], np.asarray(labels)) == 1.0


def test_pearson_residuals_of_some_columns_use_every_genes_totals():
    counts = _counts().X
    idx = np.array([3, 50, 7, 399])
    full = normalization.pearson_residuals(counts)
    assert np.array_equal(normalization.pearson_residuals(counts, columns=idx), full[:, idx])


# --- comparison ---------------------------------------------------------------------


def test_compare_names_what_became_of_each_cluster():
    # A kept; B split in two; C and D merged; E spread over clusters that hold others.
    ref = ["A"] * 20 + ["B"] * 20 + ["C"] * 20 + ["D"] * 10 + ["E"] * 10 + [None] * 4
    new = (["a"] * 20 + ["b1"] * 10 + ["b2"] * 10 + ["cd"] * 30 + ["a"] * 5 + ["b1"] * 5
           + ["a", "b1", "b2", "cd"])
    obs = pd.DataFrame({"r": pd.Categorical(ref)})
    codes, names = hs._reference_codes(ad.AnnData(obs=obs), "r")
    out = hs.compare(codes, names, pd.Categorical(new))
    by = {c["cluster"]: c for c in out["clusters"]}
    assert by["A"]["status"] == "stable" and by["A"]["match"] == "a"
    assert by["A"]["jaccard"] == pytest.approx(20 / 25)
    assert by["B"]["status"] == "splits" and by["B"]["parts"] == 2
    assert by["C"]["status"] == "merges" and by["C"]["contained"] == 1.0
    assert by["C"]["purity"] == pytest.approx(20 / 30, abs=1e-4)
    assert by["D"]["status"] == "merges"
    assert by["E"]["status"] == "dissolves" and by["E"]["n_cells"] == 10
    # Cells without a reference label are left out of every number.
    keep = np.array([r is not None for r in ref])
    r = np.asarray(ref, dtype=object)[keep]
    c = np.asarray(new, dtype=object)[keep]
    assert out["ari"] == pytest.approx(adjusted_rand_score(r, c), abs=1e-4)
    assert out["ami"] == pytest.approx(adjusted_mutual_info_score(r, c), abs=1e-4)
    assert out["n_clusters"] == 4 and sum(out["sizes"]) == len(new)


def test_iter_sensitivity_streams_each_setting_and_leaves_the_dataset_alone():
    a = _processed()
    before = (list(a.obs.columns), sorted(a.uns.keys()), a.X.copy(), a.uns[provenance.UNS_KEY])
    rec = hs.recorded(a)
    settings = [rec.current, hs.Setting("seurat", 300), hs.Setting("pearson_residuals", 200)]
    rows = list(hs.iter_sensitivity(a, settings, rec))
    head, results = rows[0], rows[1:]
    assert head["reference"] == rec.reference and head["n_current_hvgs"] == 200
    assert [s["key"] for s in head["settings"]] == ["seurat_200", "seurat_300", "pearson_residuals_200"]
    assert head["estimate_seconds"] > 0
    assert [r["key"] for r in results] == [s.key for s in settings]
    control = results[0]
    assert control["is_current"] and control["ari"] == 1.0 and control["shared_hvgs"] == 200
    assert {c["status"] for c in control["clusters"]} == {"stable"}
    assert [c["cluster"] for c in control["clusters"]] == list(a.obs[rec.reference].cat.categories)
    assert results[1]["n_hvgs"] == 300 and results[1]["shared_hvgs"] == 200
    assert results[2]["column"] == "scview_leiden_r0.5_hvg_pearson_residuals_200"
    assert not any(r["exists"] for r in results)
    # The three planted types survive every setting.
    for r in results:
        assert {c["status"] for c in r["clusters"]} == {"stable"}, r["key"]
    after = (list(a.obs.columns), sorted(a.uns.keys()), a.X, a.uns[provenance.UNS_KEY])
    assert before[0] == after[0] and before[1] == after[1] and before[3] == after[3]
    dense = lambda M: M.toarray() if sp.issparse(M) else np.asarray(M)  # noqa: E731 - X stays sparse now
    assert np.array_equal(dense(before[2]), dense(after[2]))


def test_neighbour_and_algorithm_settings_share_the_pcs_and_change_only_the_graph(monkeypatch):
    import scanpy as sc

    from scview.core import resolution_sweep as rs

    a = _processed()
    rec = hs.recorded(a)
    embedded, graphs = [], []
    real_embed, real_neighbors = hs._embed, sc.pp.neighbors
    monkeypatch.setattr(hs, "_embed", lambda *x, **k: embedded.append(x[1].key) or real_embed(*x, **k))
    monkeypatch.setattr(sc.pp, "neighbors", lambda ad_, n_neighbors, **k: graphs.append(n_neighbors)
                        or real_neighbors(ad_, n_neighbors=n_neighbors, **k))
    methods = []
    real_cluster = rs.cluster
    monkeypatch.setattr(rs, "cluster", lambda ad_, m, r, *it: methods.append(m) or real_cluster(ad_, m, r, *it))
    settings = [rec.current, hs.Setting("seurat", 200, n_neighbors=30), hs.Setting("seurat", 200, method="louvain")]
    rows = list(hs.iter_sensitivity(a, settings, rec))[1:]
    assert embedded == ["seurat_200"]  # one PCA for the three
    assert graphs == [15, 30, 15] and methods == ["leiden", "leiden", "louvain"]
    assert [r["key"] for r in rows] == ["seurat_200", "seurat_200_k30", "seurat_200_louvain"]
    assert rows[0]["is_current"] and not rows[1]["is_current"]
    assert rows[1]["n_neighbors"] == 30 and rows[2]["method"] == "louvain"
    assert rows[1]["column"] == "scview_leiden_r0.5_hvg_seurat_200_k30"
    # The three planted types survive a different graph and algorithm.
    for r in rows:
        assert {c["status"] for c in r["clusters"]} == {"stable"}, r["key"]
    # Kept: the effective k and algorithm go into provenance, which the replay script reads.
    hs.keep(a, settings[2], rec)
    params = provenance.read_provenance(a)["history"][-1]["params"]
    assert params["clustering_method"] == "louvain" and params["n_neighbors"] == 15
    hs.keep(a, settings[1], rec)
    assert provenance.read_provenance(a)["history"][-1]["params"]["n_neighbors"] == 30


def test_a_stop_ends_the_run_before_its_next_substep(monkeypatch):
    a = _processed()
    rec = hs.recorded(a)
    stop = threading.Event()
    clustered = []
    real = hs._cluster
    monkeypatch.setattr(hs, "_cluster", lambda X, r: clustered.append(1) or real(X, r))
    real_pcs = hs._pcs

    def pcs_then_stop(*args):
        out = real_pcs(*args)
        stop.set()
        return out

    monkeypatch.setattr(hs, "_pcs", pcs_then_stop)
    gen = hs.iter_sensitivity(a, [rec.current], rec, stop=stop.is_set)
    next(gen)
    with pytest.raises(hs.Cancelled):
        next(gen)
    assert clustered == []


# --- keep -------------------------------------------------------------------------------


def test_keep_saves_the_labels_the_run_showed(monkeypatch):
    a = _processed()
    rec = hs.recorded(a)
    s = hs.Setting("cell_ranger", 200)
    shown = list(hs.iter_sensitivity(a, [s], rec))[1]
    monkeypatch.setattr(hs, "run_setting", lambda *a, **k: pytest.fail("not from the cache"))
    out = hs.keep(a, s, rec)
    assert out == {"column": shown["column"], "created": True, "n_clusters": shown["n_clusters"]}
    assert a.uns["scview_active_clustering"] == "scview_leiden_r0.5"  # unchanged
    assert provenance.read_provenance(a)["history"][-1]["step"] == "keep_hvg_setting"
    assert hs.keep(a, s, rec)["created"] is False
    # Saving a column changes nothing the clusters depend on: a second keep is cached too.
    assert hs.fingerprint(a, rec) == next(iter(hs._cache))[0]


def test_keep_computes_again_when_the_run_is_gone():
    a = _processed()
    rec = hs.recorded(a)
    s = hs.Setting("seurat", 300)
    shown = list(hs.iter_sensitivity(a, [s], rec))[1]
    cached = hs._cache[(hs.fingerprint(a, rec), s.key)]
    hs._cache.clear()
    hs.keep(a, s, rec)
    assert np.array_equal(np.asarray(a.obs[shown["column"]]), np.asarray(cached))


def test_the_fingerprint_follows_the_counts_not_saved_columns():
    a = _processed()
    rec = hs.recorded(a)
    fp = hs.fingerprint(a, rec)
    a.obs["scview_leiden_r0.5_hvg_seurat_300"] = a.obs["scview_leiden_r0.5"]
    provenance.record_step(a, step="keep_hvg_setting", tool="t", params={})
    assert hs.fingerprint(a, rec) == fp
    a.layers["counts"] = a.layers["counts"] * 2
    assert hs.fingerprint(a, rec) != fp


# --- endpoints -----------------------------------------------------------------------------


def _register(dm, a: ad.AnnData, did: str = "hv") -> str:
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")
    return did


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        # ": keepalive" comments (core/sse.py) come every 15 s: a slow or capped run has some.
        lines = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        if lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_events_skip_keepalive_comments():
    from scview.core import sse

    text = f'event: start\ndata: {{}}\n\n{sse.COMMENT}event: complete\ndata: {{"n": 1}}\n\n'
    assert _events(text) == [("start", {}), ("complete", {"n": 1})]


async def test_info_endpoint_gives_the_recorded_settings_and_defaults(client, dataset_manager):
    did = _register(dataset_manager, _processed())
    info = (await client.get(f"{API}/datasets/{did}/clustering/hvg-sensitivity")).json()
    assert info["available"] is True and info["reason"] is None
    assert info["recorded"]["reference"] == "scview_leiden_r0.5"
    assert info["current"]["key"] == "seurat_200"
    assert info["default_settings"][0]["key"] == "seurat_200"
    assert {f["flavor"] for f in info["flavors"]} == set(hs.FLAVORS)
    assert info["estimate_seconds"] > 0 and info["max_settings"] == hs.MAX_SETTINGS


async def test_info_endpoint_explains_a_dataset_without_clusters(client, dataset_manager):
    did = _register(dataset_manager, _counts())
    info = (await client.get(f"{API}/datasets/{did}/clustering/hvg-sensitivity")).json()
    assert info["available"] is False and "no clustering" in info["reason"]
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity", json={})
    assert r.status_code == 400 and "no clustering" in r.json()["detail"]


async def test_run_endpoint_streams_one_result_per_setting(client, dataset_manager):
    did = _register(dataset_manager, _processed())
    body = {"settings": [{"flavor": "seurat", "n_top_genes": 200}, {"flavor": "cell_ranger", "n_top_genes": 200}]}
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity", json=body)
    assert r.status_code == 200, r.text
    events = _events(r.text)
    assert [e for e, _ in events] == ["start", "result", "result", "complete"]
    assert [d["key"] for e, d in events if e == "result"] == ["seurat_200", "cell_ranger_200"]
    assert events[1][1]["is_current"] is True
    assert not (Path(dataset_manager.data_dir) / "derived" / did).exists()
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity",
                          json={"settings": [{"flavor": "magic", "n_top_genes": 200}]})
    assert r.status_code == 400 and "Unknown flavour" in r.json()["detail"]


async def test_endpoints_take_neighbours_and_algorithm(client, dataset_manager):
    did = _register(dataset_manager, _processed(), "hk")
    info = (await client.get(f"{API}/datasets/{did}/clustering/hvg-sensitivity")).json()
    assert {"seurat_200_k10", "seurat_200_k30", "seurat_200_louvain"} <= {s["key"] for s in info["default_settings"]}
    assert 0 < info["seconds_per_graph_setting"] < info["seconds_per_setting"]
    setting = {"flavor": "seurat", "n_top_genes": 200, "n_neighbors": 30}
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity", json={"settings": [setting]})
    row = _events(r.text)[1][1]
    assert row["key"] == "seurat_200_k30" and row["n_neighbors"] == 30
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity/keep", json=setting)
    assert r.status_code == 200, r.text
    assert r.json()["column"] == "scview_leiden_r0.5_hvg_seurat_200_k30"


async def test_keep_endpoint_saves_and_reloads(client, dataset_manager):
    did = _register(dataset_manager, _processed())
    setting = {"flavor": "seurat", "n_top_genes": 300}
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity", json={"settings": [setting]})
    shown = _events(r.text)[1][1]
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity/keep", json=setting)
    assert r.status_code == 200, r.text
    assert r.json() == {"column": shown["column"], "created": True, "n_clusters": shown["n_clusters"]}
    derived = ad.read_h5ad(Path(dataset_manager.data_dir) / "derived" / did / "data.h5ad")
    assert isinstance(derived.obs[shown["column"]].dtype, pd.CategoricalDtype)
    info = (await client.get(f"{API}/datasets/{did}")).json()
    assert shown["column"] in [c["name"] for c in info["obs_columns"]]
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity", json={"settings": [setting]})
    assert _events(r.text)[1][1]["exists"] is True
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity/keep", json=setting)
    assert r.json()["created"] is False
    r = await client.post(f"{API}/datasets/{did}/clustering/hvg-sensitivity/keep",
                          json={"flavor": "seurat", "n_top_genes": 5})
    assert r.status_code == 400


async def test_a_client_going_away_stops_the_run_and_releases_it_when_the_thread_ends(
    tmp_path, monkeypatch,
):
    from scview.api.v1 import clustering
    from scview.api.v1.clustering import HvgSensitivityRequest, run_hvg_sensitivity
    from scview.core.dataset_manager import DatasetManager

    dm = DatasetManager(str(tmp_path))
    did = _register(dm, _processed())
    entered, release = threading.Event(), threading.Event()
    clustered: list[int] = []
    real_pcs, real_cluster = hs._pcs, hs._cluster

    def held_pcs(*args):
        entered.set()
        release.wait(10)
        return real_pcs(*args)

    monkeypatch.setattr(hs, "_pcs", held_pcs)
    monkeypatch.setattr(hs, "_cluster", lambda X, r: clustered.append(1) or real_cluster(X, r))
    body = HvgSensitivityRequest(settings=[{"flavor": "seurat", "n_top_genes": 200},
                                           {"flavor": "seurat", "n_top_genes": 300}])
    resp = await run_hvg_sensitivity(did, body, dm)
    chunks: list[str] = []

    async def consume():
        async for chunk in resp.body_iterator:
            chunks.append(chunk)

    task = asyncio.create_task(consume())
    assert await asyncio.to_thread(entered.wait, 10)
    task.cancel()  # the client goes away mid-setting
    with pytest.raises(asyncio.CancelledError):
        await task
    assert did in clustering._hvg_running  # the thread still works on the setting
    release.set()
    for _ in range(500):
        if did not in clustering._hvg_running:
            break
        await asyncio.sleep(0.01)
    assert did not in clustering._hvg_running
    assert clustered == []  # stopped after the PCA, before the graph and the clustering
    assert [c.split("\n")[0] for c in chunks] == ["event: start"]


async def test_the_run_leaves_the_loop_free(client, dataset_manager, monkeypatch):
    from tests.test_event_loop import _worst_stall

    did = _register(dataset_manager, _processed())
    real = hs._pcs

    def slow_pcs(*args):
        threading.Event().wait(0.6)
        return real(*args)

    monkeypatch.setattr(hs, "_pcs", slow_pcs)
    resp, stall = await _worst_stall(client.post(
        f"{API}/datasets/{did}/clustering/hvg-sensitivity",
        json={"settings": [{"flavor": "seurat", "n_top_genes": 200}]},
    ))
    assert "event: complete" in resp.text
    assert stall < 0.3



def test_a_file_processed_elsewhere_compares_with_the_clustering_the_app_shows():
    # No scView provenance and no active-clustering record, but a `cluster`
    # column, as in Kang's upload: the app shows it as the clustering, so the
    # check compares with it rather than refusing.
    from scview.core.hvg_sensitivity import active_clustering

    a = ad.AnnData(np.zeros((6, 3), dtype="float32"))
    a.obs["cluster"] = pd.Categorical(["a", "a", "b", "b", "c", "c"])
    assert active_clustering(a) == "cluster"
    a.obs["leiden"] = pd.Categorical(["0", "1", "0", "1", "0", "1"])
    assert active_clustering(a) == "leiden"  # the same order as the app's own pick
    del a.obs["cluster"], a.obs["leiden"]
    assert active_clustering(a) is None


# -- a dataset opened backed: why, and the way forward (QA round 11) --------------------------


def _backed(tmp_path: Path) -> ad.AnnData:
    path = tmp_path / "data.h5ad"
    _counts().write_h5ad(path)
    return ad.read_h5ad(path, backed="r")


def test_a_backed_file_over_the_size_says_its_size_and_offers_a_subset(tmp_path, monkeypatch):
    from scview.core import anndata_adaptor

    a = _backed(tmp_path)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 1024)
    with pytest.raises(hs.SensitivityError) as e:
        hs.check(a)
    text = str(e.value)
    assert "its file is 0.0 GB, over the 0.0 GB scView opens in memory" in text
    assert "New dataset" in text and "subset_dataset" in text and "over 2 GB" not in text
    assert "SCVIEW_MEMORY_GB" not in text  # more memory would not open it in memory


def test_a_file_opened_backed_for_memory_says_so_and_offers_more_memory(tmp_path, monkeypatch):
    # A 1.26 GB file at 6 GB was told "over 2 GB": it was backed because 4.2 GB in memory
    # does not fit beside the working reserve.
    from scview.core import anndata_adaptor, dataset_manager, memory_budget

    a = _backed(tmp_path)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 2 * 1024**3)
    monkeypatch.setattr(dataset_manager, "load_plan",
                        lambda path: dataset_manager.LoadPlan(int(4.2 * 1024**3), 10**8))
    monkeypatch.setattr(memory_budget, "read_budget", lambda *x, **k: memory_budget.MemoryBudget(
        6 * 1024**3, 1024**3, True, "container limit"))
    with pytest.raises(hs.SensitivityError) as e:
        hs.check(a)
    text = str(e.value)
    assert "in memory it needs about 4.2 GB, which does not fit beside the working reserve" in text
    assert "6.0 GB limit" in text and "New dataset" in text and "SCVIEW_MEMORY_GB" in text


# --- immune receptor genes (core/receptor_genes.py) -------------------------------------------


def _with_v_genes(mode: str) -> ad.AnnData:
    """Type T0's first 6 marker genes named as V genes: variable, so the rule has genes to leave out."""
    a = _counts()
    names = list(a.var_names)
    names[:6] = ["IGHV3-23", "IGKV3-15", "IGHV1-69", "IGLV2-14", "TRBV20-1", "IGKV1-5"]
    a.var_names = names
    a, res = run_pipeline(a, STEPS, PipelineParams(n_top_genes=200, n_comps=20, clustering_resolution=0.5,
                                                   hvg_exclude_receptor=mode))
    assert not res.errors
    return a


@pytest.mark.parametrize("mode", ["vdj", "off"])
def test_the_control_follows_the_runs_receptor_rule(mode):
    a = _with_v_genes(mode)
    rec = hs.recorded(a)
    assert rec.receptor_mode == mode
    assert any("left out of every setting" in n for n in rec.notes) == (mode == "vdj")
    inp = hs._inputs(a, rec)
    mask, labels = hs.run_setting(inp, rec.current, rec)
    assert (mask == a.var["highly_variable"].to_numpy()).all()
    assert bool(mask[:6].any()) == (mode == "off")
    assert adjusted_rand_score(a.obs[rec.reference], np.asarray(labels)) == 1.0
    # another setting leaves the same genes out
    other, _ = hs.run_setting(inp, hs.Setting("cell_ranger", 150), rec)
    if mode == "vdj":
        assert not other[:6].any()


def test_a_run_recorded_before_the_rule_keeps_the_receptor_genes():
    a = _with_v_genes("off")
    hist = provenance.read_provenance(a)["history"]
    p = dict(next(h["params"] for h in reversed(hist) if h["step"] == "highly_variable_genes"))
    p.pop("hvg_exclude_receptor")
    notes: list[str] = []
    assert hs._receptor_mode(p, notes) == "off" and notes == []


def test_keep_records_the_receptor_rule():
    a = _with_v_genes("vdj")
    rec = hs.recorded(a)
    hs.keep(a, hs.Setting("seurat", 150), rec)
    step = provenance.read_provenance(a)["history"][-1]
    assert step["step"] == "keep_hvg_setting" and step["params"]["hvg_exclude_receptor"] == "vdj"
    assert hs.fingerprint(a, rec) != hs.fingerprint(a, dataclasses.replace(rec, receptor_mode="off"))
