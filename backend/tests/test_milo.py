"""Milo neighbourhood differential abundance (core/milo.py, api/v1/milo.py).

The reference numbers in ``fixtures/milo/pertpy_milo.tsv`` come from pertpy
1.0.3's ``Milo`` (``make_nhoods(prop=0.1, seed=0)``, ``count_nhoods``,
``da_nhoods(design="~donor+cond", solver="pydeseq2")``) run on ``synthetic()``
below; ``fixtures/milo/pertpy_milo.py`` regenerates them. Since v0.81.0 the test
is miloR's (edgeR QL, core/edger_ql.py), so only the neighbourhoods and labels
still match pertpy exactly; its DESeq2 numbers are a close check.
"""

from __future__ import annotations

import json
import random
import threading
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy import stats

from scview.core import milo, provenance
from scview.core.milo import MiloError

MAIN = threading.main_thread()
FIXTURE = Path(__file__).parent / "fixtures" / "milo" / "pertpy_milo.tsv"


def synthetic(shift: float = 3.0, separate: bool = False, seed: int = 0,
              k: int = 50) -> ad.AnnData:
    """Three cell types in a 10-D PCA, 4 donors each in conditions A and B
    (paired). Type t0 is ``shift`` times as abundant in B. ``separate`` moves
    every B cell away from its A counterpart (a change of state). The graph is
    an exact k-NN graph (symmetric binary connectivities + distances)."""
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    centers = np.zeros((3, 10))
    centers[1, 0], centers[2, 1] = 8.0, 8.0
    rows, X = [], []
    for donor in ("d1", "d2", "d3", "d4"):
        for cond in ("A", "B"):
            for t, n in enumerate((40, 60, 50)):
                n = int(round(n * (shift if (cond == "B" and t == 0) else 1.0)))
                pts = centers[t] + rng.normal(size=(n, 10))
                if separate and cond == "B":
                    pts[:, 2] += 10.0
                X.append(pts)
                rows += [(donor, cond, f"t{t}")] * n
    X = np.vstack(X).astype(np.float32)
    obs = pd.DataFrame(rows, columns=["donor", "cond", "type"])
    obs.index = [f"c{i}" for i in range(len(obs))]
    for c in obs.columns:
        obs[c] = obs[c].astype("category")
    a = ad.AnnData(np.zeros((len(obs), 3), dtype=np.float32), obs=obs)
    a.var_names = ["G0", "G1", "G2"]
    a.obsm["X_pca"] = X
    a.obsm["X_umap"] = X[:, :2].copy()
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    dist, idx = nn.kneighbors(X)
    n = len(obs)
    r = np.repeat(np.arange(n), k - 1)
    D = sp.csr_matrix((dist[:, 1:].ravel(), (r, idx[:, 1:].ravel())), shape=(n, n))
    C = sp.csr_matrix((np.ones(r.size), (r, idx[:, 1:].ravel())), shape=(n, n))
    C = ((C + C.T) > 0).astype(np.float32)
    a.obsp["connectivities"] = sp.csr_matrix(C)
    a.obsp["distances"] = D
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                          "params": {"use_rep": "X_pca", "n_neighbors": k, "method": "umap"}}
    return a


def _run(a, **kw) -> milo.MiloResult:
    p = milo.plan(a, "cond", "donor", conditions=["A", "B"], **kw)
    return milo.run(a, p, label_key="type")


# --- neighbourhoods and spatial FDR -------------------------------------------


def _pertpy_make_nhoods(conn, X, dist, prop, seed):
    """pertpy 1.0.3 ``Milo.make_nhoods``, its loop as written."""
    from sklearn.metrics.pairwise import euclidean_distances

    knn = conn.copy().tocsr()
    knn[knn != 0] = 1
    n = knn.shape[0]
    random.seed(seed)
    verts = sorted(random.sample(range(n), k=int(np.round(n * prop))))
    sub = knn[verts, :]
    rws, cls = sub.nonzero()
    refined = np.empty(len(verts))
    for i in range(len(verts)):
        nn = cls[rws == i]
        pos = np.median(X[nn, :], 0).reshape(-1, 1)
        refined[i] = nn[euclidean_distances(X[nn, :], pos.T).argmin()]
    refined = np.unique(refined.astype(int))
    kth = dist[refined, :].max(1).toarray().ravel()
    return refined, knn[:, refined], kth


def test_neighbourhoods_are_pertpys():
    a = synthetic()
    conn, dist = milo.graph(a)
    nh = milo.make_nhoods(conn, a.obsm["X_pca"], dist, prop=0.1, seed=0)
    ref, members, kth = _pertpy_make_nhoods(conn, a.obsm["X_pca"], dist, 0.1, 0)
    assert np.array_equal(nh.index, ref)
    assert (nh.membership != sp.csc_matrix(members)).nnz == 0
    assert np.allclose(nh.kth_distance, kth)
    assert len(nh.index) < int(round(a.n_obs * 0.1))  # refinement collapsed some


def test_spatial_fdr_is_weighted_bh():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=50) ** 3
    # Equal weights: plain Benjamini-Hochberg.
    assert np.allclose(milo.spatial_fdr(p, np.ones(50)), stats.false_discovery_control(p))
    # Weighted, by hand: q_(i) = sum(w) p_(i) / cumsum(w)_(i), running min from the top.
    w = rng.uniform(0.5, 2, size=50)
    o = np.argsort(p)
    q = w.sum() * p[o] / np.cumsum(w[o])
    q = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
    expect = np.empty(50)
    expect[o] = q
    assert np.allclose(milo.spatial_fdr(p, 1 / w), expect)
    # NaN p-values are left out and stay NaN; a zero distance has weight 0.
    p2 = p.copy()
    p2[[3, 7]] = np.nan
    out = milo.spatial_fdr(p2, np.r_[0.0, np.ones(49)])
    assert np.isnan(out[[3, 7]]).all() and np.isfinite(np.delete(out, [3, 7])).all()


# --- the test -------------------------------------------------------------------


def test_neighbourhoods_match_pertpy_and_the_test_its_deseq2():
    """Clean counts (8 samples, every neighbourhood in both conditions): edgeR QL and pertpy's
    pydeseq2 solver agree (logFC r 0.9999, at most 0.065 apart; its 65 calls among our 79)."""
    ref = pd.read_csv(FIXTURE, sep="\t")
    r = _run(synthetic())
    assert r.index_cells == ref["index_cell"].tolist()
    assert r.labels == ref["label"].where(ref["label_fraction"] >= 0.7, "Mixed").tolist()
    assert r.formula == "~ donor + cond" and r.design == "paired"
    assert np.corrcoef(r.log_fc, ref["logFC"])[0, 1] > 0.999
    assert np.abs(r.log_fc - ref["logFC"]).max() < 0.1
    ours, theirs = r.spatial_fdr < 0.1, ref["SpatialFDR"].to_numpy() < 0.1
    assert (ours & theirs).sum() == theirs.sum() and ours.sum() <= theirs.sum() * 1.3


def test_a_neighbourhood_of_the_tested_condition_only_goes_up():
    """QA-7 (B3): with DESeq2, neighbourhoods with no reference cell got a negative logFC (0 -> 2
    cells: -1.66) when the samples' sizes differed a lot. 6 v 6 samples of 30-1,200 cells: every
    one-sided row has the sign of its counts (pydeseq2 left 104 of 1,248 such rows wrong)."""
    bad = total = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        cond = np.array(["A"] * 6 + ["B"] * 6)
        lib = rng.choice([30, 60, 120, 300, 600, 1200], size=12).astype(float)
        shared = rng.negative_binomial(2, 2 / (2 + np.outer(rng.gamma(2, 0.03, 150), lib)))
        only_b = rng.negative_binomial(1, 1 / (1 + np.outer(rng.gamma(1, 0.004, 80), lib * (cond == "B"))))
        only_a = rng.negative_binomial(1, 1 / (1 + np.outer(rng.gamma(1, 0.004, 40), lib * (cond == "A"))))
        C = np.vstack([shared, only_b, only_a])
        C = C[C.sum(axis=1) > 0]
        lfc, p = milo._glm_ql(C, cond, ["A", "B"], None, [])
        ref0, test0 = C[:, :6].sum(axis=1) == 0, C[:, 6:].sum(axis=1) == 0
        bad += int((ref0 & (lfc <= 0)).sum() + (test0 & (lfc >= 0)).sum())
        total += int(ref0.sum() + test0.sum())
        assert np.isfinite(lfc).all() and np.isfinite(p).all()
    assert total > 300 and bad == 0
    # The QA rows themselves: 0 -> 2 and 0 -> 1 cells among shared neighbourhoods
    rng = np.random.default_rng(7)
    lib = np.array([167, 417, 424, 278, 649, 343, 112, 505, 1032, 534, 986, 587], float)
    C = np.vstack([rng.poisson(np.outer(rng.gamma(2, 0.03, 200), lib)),
                   [0] * 6 + [0, 0, 1, 0, 0, 1], [0] * 6 + [0, 1, 0, 0, 0, 0]])
    lfc, _p = milo._glm_ql(C, np.array(["HC"] * 6 + ["UC"] * 6), ["HC", "UC"], None, [])
    assert (lfc[-2:] > 0).all()


def test_test_is_edger_robust(monkeypatch):
    """miloR's glmQLFit(robust = TRUE): Milo asks edgeR for the robust prior, and a neighbourhood
    whose counts are wildly overdispersed gets a smaller prior df than the rest."""
    from scview.core import edger_ql

    seen = []
    real = edger_ql.glm_ql

    def spy(*a, **kw):
        seen.append(kw.get("robust"))
        res = real(*a, **kw)
        seen.append(res.df_prior)
        return res

    monkeypatch.setattr(edger_ql, "glm_ql", spy)
    rng = np.random.default_rng(1)
    lib = rng.choice([200, 400, 800], size=8).astype(float)
    C = rng.poisson(np.outer(rng.gamma(4, 0.01, 200), lib))
    C[0] = [0, 0, 0, 90, 0, 1, 0, 120]  # one wild neighbourhood
    milo._glm_ql(C, np.array(["A"] * 4 + ["B"] * 4), ["A", "B"], None, [])
    assert seen[0] is True
    df_prior = seen[1]
    assert np.shape(df_prior) == (200,) and df_prior[0] < np.median(df_prior)


def test_old_milo_keys_read_as_one_result_per_comparison():
    """Before v0.81.0 a Milo run was keyed by its condition column only: CD vs HC superseded UC vs
    HC, and a v0.81 run of UC vs HC (keyed by the comparison) left the old one primary beside it.
    Read now, the old keys name the comparison."""
    import json

    from scview.core import results_store

    old = [("UC", "HC"), ("CD", "HC")]
    for test, ref in old:
        results_store.keep("dsm", "milo", {"x": test}, key="Group|donor|k=20, X_pca",
                           label=f"Milo neighbourhoods: {test} vs {ref} (k=20, X_pca)").result()
    rows = results_store.entries("dsm", "milo")
    assert sorted(e["status"] for e in rows) == ["primary", "primary"]
    assert {e["key"] for e in rows} == {"Group:UC vs HC|donor|k=20, X_pca", "Group:CD vs HC|donor|k=20, X_pca"}
    on_disk = json.loads((results_store.root() / "dsm" / results_store.INDEX).read_text())["results"]
    assert {e["key"] for e in on_disk} == {e["key"] for e in rows}  # written back once
    results_store.keep("dsm", "milo", {"x": "new"}, key="Group:UC vs HC|donor|k=20, X_pca",
                       label="Milo neighbourhoods: UC vs HC (k=20, X_pca)").result()
    rows = results_store.entries("dsm", "milo")
    status = {(e["label"], e["status"]) for e in rows}
    assert ("Milo neighbourhoods: CD vs HC (k=20, X_pca)", "primary") in status
    assert sorted(st for lab, st in status if "UC vs HC" in lab) == ["primary", "superseded"]


def test_label_medians_follow_one_sided_neighbourhoods():
    """A type found only in B (none of A's samples has a cell): its label summary goes up."""
    a = synthetic(shift=1.0)
    t0_in_a = ((a.obs["type"] == "t0") & (a.obs["cond"] == "A")).to_numpy()
    a.obs["cond"] = a.obs["cond"].astype(str)
    a.obs.loc[t0_in_a, "cond"] = "other"  # t0 cells of A are left out of the counts
    a.obs["cond"] = a.obs["cond"].astype("category")
    r = _run(a)
    by = {x["label"]: x for x in r.label_summary()}
    assert by["t0"]["median_logfc"] > 1 and by["t0"]["n_down"] == 0


def test_a_planted_shift_is_found_and_nothing_else():
    r = _run(synthetic(shift=3.0))
    sig = r.significant
    labels = np.array(r.labels)
    t0 = labels == "t0"
    assert sig[t0].mean() > 0.8 and (r.log_fc[t0 & sig] > 0).all()
    # The other types lose share only through t0's growth: small, negative.
    assert np.median(r.log_fc[labels == "t1"]) < 0
    d = r.to_dict()
    assert d["n_up"] >= int((t0 & sig).sum()) and d["n_significant"] == int(sig.sum())
    by = {x["label"]: x for x in d["labels"]}
    assert by["t0"]["n_up"] == int((t0 & sig).sum()) and by["t0"]["median_logfc"] > 0.5
    # No planted shift: nothing passes.
    null = _run(synthetic(shift=1.0))
    assert null.significant.sum() == 0


def test_unpaired_and_a_covariate():
    a = synthetic()
    a.obs["site"] = a.obs["donor"].map({"d1": "x", "d2": "x", "d3": "y", "d4": "y"})
    p = milo.plan(a, "cond", "donor", conditions=["A", "B"], paired=False, covariates=["site"])
    assert p.formula == "~ site + cond" and p.design == "unpaired"
    r = milo.run(a, p, label_key="type")
    assert r.significant.sum() > 0
    # A per-donor covariate is absorbed by pairing.
    with pytest.raises(MiloError, match="absorbed by pairing"):
        milo.plan(a, "cond", "donor", conditions=["A", "B"], covariates=["site"])
    # A per-cell column is not a covariate.
    with pytest.raises(MiloError, match="varies within a sample"):
        milo.plan(a, "cond", "donor", conditions=["A", "B"], covariates=["type"])


def test_labels_and_mixed():
    a = synthetic()
    conn, dist = milo.graph(a)
    nh = milo.make_nhoods(conn, a.obsm["X_pca"], dist)
    labels, frac = milo.annotate(a.obs["type"], nh.membership)
    assert set(labels) <= {"t0", "t1", "t2", "Mixed"} and (frac > 0.5).all()
    # Random labels: every neighbourhood is mixed.
    noise = pd.Series(np.random.default_rng(0).choice(list("abcd"), a.n_obs), index=a.obs_names)
    labels, frac = milo.annotate(noise, nh.membership)
    assert set(labels) == {"Mixed"} and (frac < 0.7).all()


def test_bad_requests():
    a = synthetic()
    with pytest.raises(MiloError, match="sample or donor column"):
        milo.plan(a, "cond", None)
    with pytest.raises(MiloError, match="must be different"):
        milo.plan(a, "cond", "cond")
    with pytest.raises(MiloError, match="not a value"):
        milo.plan(a, "cond", "donor", conditions=["A", "Z"])
    with pytest.raises(MiloError, match="compares two values"):
        milo.plan(a, "cond", "donor", conditions=["A"])
    with pytest.raises(MiloError, match="between"):
        milo.plan(a, "cond", "donor", prop=0.9)
    one = a[a.obs["donor"].isin(["d1"]) | (a.obs["cond"] == "A")].copy()
    with pytest.raises(MiloError, match="at least 2 per condition"):
        milo.plan(one, "cond", "donor")
    no_graph = a.copy()
    del no_graph.obsp["connectivities"]
    with pytest.raises(MiloError, match="no neighbour graph"):
        milo.plan(no_graph, "cond", "donor")


def test_design_warnings():
    a = synthetic()
    # The graph was corrected for the condition itself.
    p = milo.plan(a, "cond", "donor", batch_key="cond")
    assert any("batch-corrected for 'cond'" in w for w in p.warnings)
    # Conditions that separate on the embedding: a change of state everywhere.
    r = _run(synthetic(separate=True))
    assert any("almost only one condition" in w for w in r.warnings)
    assert not any("Milo suggests" in n for n in r.notes)
    # Small neighbourhoods (a 10-NN graph) for 8 samples.
    r = _run(synthetic(k=10))
    assert any("Milo suggests at least 5 per sample (40)" in n for n in r.notes)


def test_cells_of_neighbourhoods():
    a = synthetic()
    r = _run(a)
    cells = milo.nhood_cells(r, [0, 1])
    expect = np.union1d(r.membership[:, 0].indices, r.membership[:, 1].indices)
    assert np.array_equal(cells, expect)
    assert milo.nhood_cells(r, [10_000]).size == 0


def test_result_payload():
    a = synthetic()
    r = _run(a)
    d = r.to_dict(milo.layouts(a, r.index))
    n = d["n_nhoods"]
    assert set(d["layouts"]) == {"X_pca", "X_umap"} and len(d["layouts"]["X_umap"]) == n
    for key in ("index_cell", "size", "label", "log_fc", "pval", "spatial_fdr"):
        assert len(d["nhoods"][key]) == n
    assert set(d["nhoods"]["counts"]) == {"A", "B"}
    assert all(0 <= i < n and 0 <= j < n and w > 0 for i, j, w in d["edges"])
    json.dumps(d)  # JSON-safe (no NaN)


def test_payload_gives_small_p_values_in_full():
    """Rounded to 6 decimals, 463 of 786 neighbourhoods read p = 0 (v1.07 live check)."""
    r = _run(synthetic())
    r.pval[:3], r.spatial_fdr[:3] = [1.234e-12, 3.21e-200, np.nan], [4.567e-11, 6.54e-198, np.nan]
    n = json.loads(json.dumps(r.to_dict()))["nhoods"]
    assert n["pval"][:3] == [1.234e-12, 3.21e-200, None]
    assert n["spatial_fdr"][:3] == [4.567e-11, 6.54e-198, None]


# --- endpoints and co-pilot -------------------------------------------------------


def _dataset(root: Path, a: ad.AnnData, did: str = "ds") -> None:
    d = root / "uploads" / did
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.split("\n\n"):
        lines = [x for x in block.splitlines() if x and not x.startswith(":")]
        if len(lines) == 2 and lines[0].startswith("event: "):
            out.append((lines[0][7:], json.loads(lines[1][6:])))
    return out


async def test_plan_endpoint_detects_the_donor_column(client, dataset_manager):
    a = synthetic()
    a.obs = a.obs.rename(columns={"donor": "Donor", "cond": "stim"})
    a.obs["orig_ident"] = a.obs["stim"]  # sample-like by name, but one per condition
    _dataset(Path(dataset_manager.data_dir), a)
    r = await client.post("/api/v1/datasets/ds/milo/plan", json={"condition_key": "stim"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sample_key"] == "Donor" and body["sample_key_detected"] is True
    assert body["design"] == "paired" and body["reference"] == "A"
    assert body["n_samples"] == {"A": 4, "B": 4} and body["estimate_seconds"] > 0
    r = await client.post("/api/v1/datasets/ds/milo/plan",
                          json={"condition_key": "stim", "sample_key": "orig_ident"})
    assert r.status_code == 400 and "at least 2 per condition" in r.json()["detail"]
    r = await client.post("/api/v1/datasets/ds/milo/plan", json={"condition_key": "nope"})
    assert r.status_code == 400 and "not found" in r.json()["detail"]


async def test_run_streams_off_the_loop_and_reaches_the_copilot(
        client, dataset_manager, monkeypatch):
    from scview.core.assistant import build_grounding_context

    _dataset(Path(dataset_manager.data_dir), synthetic())
    threads: list[threading.Thread] = []
    real = milo._glm_ql

    def spy(*args, **kwargs):
        threads.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(milo, "_glm_ql", spy)
    r = await client.post("/api/v1/datasets/ds/milo/cells", json={"nhoods": [0]})
    assert r.status_code == 404
    r = await client.post("/api/v1/datasets/ds/milo/run",
                          json={"condition_key": "cond", "sample_key": "donor",
                                "label_key": "type"})
    assert r.status_code == 200
    events = _events(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and kinds[-1] == "complete" and "result" in kinds
    assert [d["step"] for e, d in events if e == "progress"] == [
        "nhoods", "counts", "test", "annotate"]
    result = next(d for e, d in events if e == "result")
    assert result["n_significant"] > 0 and result["label_key"] == "type"
    assert "X_umap" in result["layouts"]
    assert len(result["result_id"]) == 32 and result["own_graph"] is False
    assert result["robust"] is True
    assert len(threads) == 1 and threads[0] is not MAIN

    r = await client.post("/api/v1/datasets/ds/milo/cells", json={"nhoods": [0, 1]})
    assert r.status_code == 200 and r.json()["n_cells"] > 0

    adaptor = await dataset_manager.get_or_load_dataset("ds")
    context, sources = build_grounding_context(adaptor, {"groups"})
    assert "Milo neighbourhood differential abundance (samples as replicates)" in context
    assert "B vs A (k=" in context and "samples from 'donor' (A 4, B 4; paired)" in context
    assert "- t0: " in context
    assert any(s.ref.startswith("result:milo:") for s in sources)


async def test_run_rejects_a_bad_request_before_streaming(client, dataset_manager):
    _dataset(Path(dataset_manager.data_dir), synthetic())
    r = await client.post("/api/v1/datasets/ds/milo/run",
                          json={"condition_key": "cond", "sample_key": "cond"})
    assert r.status_code == 400
    r = await client.post("/api/v1/datasets/missing/milo/run", json={"condition_key": "cond"})
    assert r.status_code == 404


async def test_run_warns_when_the_graph_was_corrected_for_the_condition(
        client, dataset_manager):
    a = synthetic()
    provenance.record_step(a, step="batch_correction", tool="harmony",
                           params={"batch_key": "cond", "batch_method": "harmony"})
    a.obsm["X_pca_harmony"] = a.obsm["X_pca"].copy()
    a.uns["neighbors"]["params"]["use_rep"] = "X_pca_harmony"  # the graph is on the corrected PCs
    _dataset(Path(dataset_manager.data_dir), a)
    r = await client.post("/api/v1/datasets/ds/milo/plan", json={"condition_key": "cond"})
    assert r.status_code == 200
    assert any("batch-corrected for 'cond'" in w for w in r.json()["warnings"])
    assert r.json()["n_neighbors"] == 50 and r.json()["representation"] == "X_pca_harmony"


async def test_no_batch_warning_once_the_graph_is_rebuilt_on_uncorrected_pcs(client, dataset_manager):
    """Jäkel 2019: after the graph was rebuilt on X_pca, Milo still warned it was built on an
    embedding batch-corrected for 'Sample' (read from the recipe, not the graph)."""
    a = synthetic()
    provenance.record_step(a, step="batch_correction", tool="harmony",
                           params={"batch_key": "cond", "batch_method": "harmony"})
    a.obsm["X_pca_harmony"] = a.obsm["X_pca"].copy()  # still held, but the graph is on X_pca
    _dataset(Path(dataset_manager.data_dir), a)
    r = await client.post("/api/v1/datasets/ds/milo/plan", json={"condition_key": "cond"})
    assert r.status_code == 200
    assert not any("batch-corrected" in w for w in r.json()["warnings"])


def test_graph_batch_key():
    a = synthetic()
    assert milo.graph_batch_key(a, None) is None
    assert milo.graph_batch_key(a, "Sample") is None  # graph on X_pca
    a.uns["neighbors"]["params"]["use_rep"] = "X_scanorama"
    assert milo.graph_batch_key(a, "Sample") == "Sample"
    del a.uns["neighbors"]["params"]["use_rep"]  # a graph that does not say: as before
    assert milo.graph_batch_key(a, "Sample") == "Sample"
    a.uns["neighbors"]["params"].update(use_rep="X_pca", bbknn={"batch_key": "Sample"})
    assert milo.graph_batch_key(a, "Sample") == "Sample"


def test_samples_filling_the_significant_neighbourhoods():
    """Yang 2021: the significant neighbourhoods were one patient's cells; the result now
    names each neighbourhood's top sample and warns when most are one sample's."""
    r = _run(synthetic(shift=3.0))
    d = r.to_dict()
    assert d["n_neighbors"] == 50 and d["representation"] == "X_pca"
    n = d["n_nhoods"]
    assert len(d["nhoods"]["top_sample"]) == len(d["nhoods"]["top_sample_share"]) == n
    assert all(s.endswith(("(A)", "(B)")) for s in d["nhoods"]["top_sample"] if s)  # paired: donor (cond)
    s = d["samples_in_significant"]
    assert s["n_significant"] == d["n_significant"] and s["n_mostly_one_sample"] == 0  # 8 samples share
    assert not any("one sample" in w for w in r.warnings)
    # The share is the top sample's of the neighbourhood's counted cells.
    i = int(np.argmax(r.sizes))
    assert 0 < d["nhoods"]["top_sample_share"][i] < 0.5
    # When one sample fills the significant ones, the summary names it.
    r.top_sample = ["d1 (B)"] * n
    r.top_sample_share = np.full(n, 0.9)
    s = r.sample_summary()
    assert s["n_mostly_one_sample"] == s["n_significant"] and s["by_sample"][0]["sample"] == "d1 (B)"
    old = milo.MiloResult(**{**{f: getattr(r, f) for f in r.__dataclass_fields__},
                             "top_sample": None, "top_sample_share": None, "n_neighbors": None})
    assert old.sample_summary() is None and json.dumps(old.to_dict())  # a result stored before


def test_cells_outside_the_two_conditions_are_named():
    """Jäkel 2019: a condition column set only on oligodendrocytes ('Unassigned' elsewhere)
    gave neighbourhoods built on every cell, with no word of it."""
    a = synthetic()
    cond = a.obs["cond"].astype(str).to_numpy().copy()
    cond[(a.obs["type"] != "t0").to_numpy()] = "Unassigned"
    a.obs["ol_cond"] = pd.Categorical(cond)
    p = milo.plan(a, "ol_cond", "donor", conditions=["A", "B"])
    w = [x for x in p.warnings if "other than" in x]
    assert w and "'Unassigned'" in w[0] and "whole graph" in w[0]
    assert not any("other than" in x for x in milo.plan(a, "cond", "donor").warnings)


def test_grounding_drops_a_result_whose_columns_went():
    a = synthetic()

    class Adaptor:
        pass

    ad_ = Adaptor()
    ad_.adata = a
    milo.remember(ad_, _run(a))
    _lines, cites = milo.grounding_lines(ad_)
    assert len(cites) == 1 and "neighbourhoods" in cites[0][1]
    del a.obs["type"]
    assert milo.grounding_lines(ad_) == ([], [])


# --- v0.81.0: k / n_pcs, a result per comparison ------------------------------------


def test_own_graph_with_k_and_n_pcs_leaves_the_dataset_alone():
    """QA-7 (F5): the paper's Milo settings (k 20, 30 PCs) needed a pca + neighbors rerun."""
    a = synthetic(k=10)
    before = a.obsp["connectivities"].copy()
    p = milo.plan(a, "cond", "donor", conditions=["A", "B"], k=30, n_pcs=6)
    assert p.own_graph and p.n_neighbors == 30 and p.representation == "X_pca, 6 PCs"
    r = milo.run(a, p, label_key="type")
    assert r.n_neighbors == 30 and r.own_graph and r.n_pcs == 6 and r.representation == "X_pca, 6 PCs"
    assert (a.obsp["connectivities"] != before).nnz == 0  # the dataset's graph is unchanged
    assert any("k-NN graph Milo built for this run (k 30" in n for n in r.notes)
    small = milo.run(a, milo.plan(a, "cond", "donor", conditions=["A", "B"]), label_key="type")
    assert r.sizes.mean() > 2 * small.sizes.mean()  # k 30 vs the dataset's k 10
    assert "own graph" in milo.run_settings(r) and "own graph" not in milo.run_settings(small)
    # k alone: the graph's own representation and dimensions
    p = milo.plan(a, "cond", "donor", k=10)
    assert p.representation == "X_pca" and p.n_pcs is None
    # The same k and all PCs give the neighbours step's graph (sc.pp.neighbors, umap): same nhoods
    conn, dist, rep, X = milo.own_graph(a, 12, None)
    assert rep == "X_pca" and X.shape[1] == 10 and conn.shape == (a.n_obs, a.n_obs)
    with pytest.raises(MiloError, match="k must be between"):
        milo.plan(a, "cond", "donor", k=2)
    with pytest.raises(MiloError, match="n_pcs must be between 2 and 10"):
        milo.plan(a, "cond", "donor", n_pcs=11)
    no_graph = a.copy()
    del no_graph.obsp["connectivities"]
    assert milo.plan(no_graph, "cond", "donor", k=15).own_graph  # PCs are enough


async def test_each_comparison_is_its_own_stored_result(client, dataset_manager):
    """QA-7 (F5): UC vs HC marked CD vs HC superseded, and the reply had no result_id."""
    from scview.core import results_store

    a = synthetic()
    a.obs["cond3"] = a.obs["cond"].astype(str)
    a.obs.loc[(a.obs["cond"] == "B").to_numpy() & (a.obs["donor"].isin(["d1", "d2"])).to_numpy(), "cond3"] = "C"
    a.obs["cond3"] = a.obs["cond3"].astype("category")
    _dataset(Path(dataset_manager.data_dir), a)
    ids = []
    for pair in (["A", "B"], ["A", "C"], ["A", "B"]):
        r = await client.post("/api/v1/datasets/ds/milo/run", json={
            "condition_key": "cond3", "sample_key": "donor", "conditions": pair, "paired": False})
        assert r.status_code == 200
        ids.append(next(d for e, d in _events(r.text) if e == "result")["result_id"])
    results_store.flush()
    by_id = {e["id"]: e for e in results_store.entries("ds", "milo")}
    assert by_id[ids[1]]["status"] == "primary"  # A vs C is not superseded by A vs B
    assert by_id[ids[2]]["status"] == "primary" and by_id[ids[0]]["status"] == "superseded"
    assert "B vs A" in by_id[ids[0]]["label"] and "C vs A" in by_id[ids[1]]["label"]
    r = await client.post("/api/v1/datasets/ds/milo/run", json={
        "condition_key": "cond3", "sample_key": "donor", "conditions": ["A", "B"], "paired": False,
        "k": 20, "n_pcs": 5})
    res = next(d for e, d in _events(r.text) if e == "result")
    assert res["n_neighbors"] == 20 and res["n_pcs"] == 5 and res["own_graph"] is True
    assert [d["step"] for e, d in _events(r.text) if e == "progress"][0] == "graph"


def test_a_person_as_a_covariate_reads_blocked_not_unpaired():
    """Samples nested in donors, the donor a covariate: the model blocks on it (QA round 14)."""
    a = synthetic()
    a.obs["donor_id"] = a.obs["donor"].astype(str)
    a.obs["library"] = a.obs["donor"].astype(str) + "_" + a.obs["cond"].astype(str)
    p = milo.plan(a, "cond", "library", conditions=["A", "B"], covariates=["donor_id"])
    assert p.design == "blocked on donor_id" and p.formula == "~ donor_id + cond"
    assert milo.plan(a, "cond", "library", conditions=["A", "B"]).design == "unpaired"
    # The same model as pairing by the donor.
    r, q = milo.run(a, p), milo.run(a, milo.plan(a, "cond", "donor", conditions=["A", "B"]))
    assert r.design == "blocked on donor_id" and q.design == "paired"
    np.testing.assert_allclose(r.log_fc, q.log_fc, rtol=1e-6)
    assert "blocked on donor_id" in milo._describe(r).detail
    # Some samples in both conditions, not all: no note that calls the blocked design unpaired.
    a.obs["library"] = [lib if d != "d1" else "L1" for lib, d in zip(a.obs["library"], a.obs["donor_id"])]
    part = milo.plan(a, "cond", "library", conditions=["A", "B"], covariates=["donor_id"])
    assert part.design == "blocked on donor_id" and not any("unpaired" in n for n in part.notes)
    assert any("unpaired" in n for n in milo.plan(a, "cond", "library", conditions=["A", "B"]).notes)
