"""Sub-clustering one group on its own graph (core/subcluster.py, C072)."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from scview.core import provenance
from scview.core.subcluster import SubclusterError, subcluster, target_column


def _planted() -> tuple[ad.AnnData, np.ndarray]:
    """Cluster "B" holds two cell types (B1, B2) that differ in their own genes;
    "A" differs from both in others. Counts in X."""
    rng = np.random.default_rng(0)
    sizes = {"A": 200, "B1": 120, "B2": 100}
    truth = np.repeat(list(sizes), list(sizes.values()))
    X = rng.poisson(1.0, (truth.size, 200)).astype("float32")
    X[truth == "A", 80:120] += rng.poisson(6, ((truth == "A").sum(), 40))
    X[truth == "B1", 0:20] += rng.poisson(5, ((truth == "B1").sum(), 20))
    X[truth == "B2", 20:40] += rng.poisson(5, ((truth == "B2").sum(), 20))
    a = ad.AnnData(X)
    a.var_names = [f"G{i}" for i in range(200)]
    a.obs_names = [f"c{i}" for i in range(truth.size)]
    a.obs["cl"] = pd.Categorical(np.where(truth == "A", "A", "B"), categories=["A", "B"])
    return a, truth


def test_a_mixed_cluster_splits_into_its_two_types():
    a, truth = _planted()
    res = subcluster(a, "cl", "B", resolution=0.3)
    assert res["column"] == "cl_sub" and res["n_cells"] == 220
    sub = a.obs["cl_sub"].astype(str)
    b = truth != "A"
    assert res["n_subclusters"] >= 2
    assert adjusted_rand_score(truth[b], sub[b]) > 0.8
    assert (sub[~b] == "A").all()  # the rest of the column is untouched
    assert list(a.obs["cl_sub"].cat.categories)[:2] == ["A", "B.0"]
    assert list(a.obs["cl"].cat.categories) == ["A", "B"]  # the source column too
    assert provenance.read_provenance(a)["history"][-1]["step"] == "subcluster"


def test_splitting_another_group_edits_the_same_sub_column():
    a, _ = _planted()
    subcluster(a, "cl", "B", resolution=0.3)
    first = a.obs["cl_sub"].astype(str).copy()
    subcluster(a, "cl", "A", resolution=0.3)
    after = a.obs["cl_sub"].astype(str)
    b = a.obs["cl"].astype(str) == "B"
    assert (after[b] == first[b]).all()  # B's split survives
    assert after[~b].str.startswith("A.").all()
    assert target_column("cl_sub") == "cl_sub"
    # Splitting a group of the sub column itself works there too.
    subcluster(a, "cl_sub", "B.0", resolution=0.3)
    assert a.obs["cl_sub"].astype(str).str.startswith("B.0.").any()


def test_requests_that_cannot_be_served_say_why():
    a, _ = _planted()
    with pytest.raises(SubclusterError, match="'Z' is not a value of 'cl'"):
        subcluster(a, "cl", "Z")
    a.obs["cl"] = a.obs["cl"].cat.add_categories(["gone"])
    with pytest.raises(SubclusterError, match="No cells"):  # a category no cell has
        subcluster(a, "cl", "gone")
    a.obs["cl"] = a.obs["cl"].cat.remove_unused_categories()
    with pytest.raises(SubclusterError, match="not found"):
        subcluster(a, "nope", "A")
    with pytest.raises(SubclusterError, match="Resolution"):
        subcluster(a, "cl", "A", resolution=9)
    a.obs["tiny"] = pd.Categorical(["x"] * 10 + ["y"] * (a.n_obs - 10))
    with pytest.raises(SubclusterError, match="at least"):
        subcluster(a, "tiny", "x")
    assert "cl_sub" not in a.obs.columns and "tiny_sub" not in a.obs.columns


def test_the_all_genes_matrix_is_let_go_before_scaling(monkeypatch):
    """It sat in the AnnData's reference cycles until some later collection, beside the PCA
    (v0.99: 330 MiB over the reservation on a 31k-cell group). No collector runs here."""
    import gc
    import weakref

    import scanpy as sc

    a, _ = _planted()
    seen: dict = {}
    real_hvg, real_scale = sc.pp.highly_variable_genes, sc.pp.scale

    def hvg(adata, *args, **kw):
        seen["all_genes"] = weakref.ref(adata.X)
        return real_hvg(adata, *args, **kw)

    def scale(adata, *args, **kw):
        seen["alive_at_scale"] = seen["all_genes"]() is not None
        return real_scale(adata, *args, **kw)

    monkeypatch.setattr(sc.pp, "highly_variable_genes", hvg)
    monkeypatch.setattr(sc.pp, "scale", scale)
    gc.collect()
    gc.disable()
    try:
        subcluster(a, "cl", "B", resolution=0.3)
    finally:
        gc.enable()
    assert seen["alive_at_scale"] is False


@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_one_matrix_of_the_group_while_it_is_normalised(kind, monkeypatch):
    """The rows are normalised where they are, or let go when a step makes a new matrix:
    never a second copy beside them. It stood there until the function returned, and on a
    first run through the variable genes too (a 47k-cell group rose 3,443 MiB with 3,288
    reserved, v0.99). The dataset's own counts are never touched."""
    import gc
    import weakref

    import scanpy as sc
    import scipy.sparse as sp

    from scview.core import subcluster as sc_sub
    from scview.core import working_copy

    a, _ = _planted()
    if kind != "dense":
        a.X = (sp.csr_matrix if kind == "csr" else sp.csc_matrix)(a.X)
    before = a.X.copy()
    seen: dict = {}
    real_read, real_log1p = working_copy.read_rows_in_blocks, sc.pp.log1p

    def values(m):
        return m.data if sp.issparse(m) else m

    def read(M, keep):
        rows = real_read(M, keep)
        seen["rows"] = weakref.ref(rows)
        return rows

    def log1p(adata, *args, **kw):  # after the normalisation, still inside the function
        rows = seen["rows"]()
        seen["one"] = rows is None or np.shares_memory(values(rows), values(adata.X))
        return real_log1p(adata, *args, **kw)

    monkeypatch.setattr(working_copy, "read_rows_in_blocks", read)
    monkeypatch.setattr(sc.pp, "log1p", log1p)
    gc.collect()
    gc.disable()
    try:
        sub = sc_sub._log_expression(a, (a.obs["cl"] == "B").to_numpy())
    finally:
        gc.enable()
    assert seen["one"] is True
    assert (a.X != before).sum() == 0
    assert float(sub.X.max()) < 10 < float(a.X.max())  # log-normalised; the counts are not


def test_memory_is_given_back_before_the_variable_genes(monkeypatch):
    """What a first run's compile left behind and a by-columns read's pieces go back before
    the step that takes the most beside the values."""
    import scanpy as sc

    from scview.core import memory_budget

    a, _ = _planted()
    order: list[str] = []
    real = sc.pp.highly_variable_genes
    monkeypatch.setattr(memory_budget, "release_memory", lambda: order.append("release"))
    monkeypatch.setattr(sc.pp, "highly_variable_genes",
                        lambda *args, **kw: order.append("hvg") or real(*args, **kw))
    subcluster(a, "cl", "B", resolution=0.3)
    assert order[:2] == ["release", "hvg"]


async def test_endpoint_saves_the_sub_column(client, dataset_manager):
    a, _ = _planted()
    d = Path(dataset_manager.data_dir) / "uploads" / "ds"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": "ds", "name": "ds", "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")

    r = await client.post("/api/v1/datasets/ds/clustering/subcluster",
                          json={"column": "cl", "group": "B", "resolution": 0.3})
    assert r.status_code == 200, r.text
    assert r.json()["column"] == "cl_sub"
    saved = ad.read_h5ad(dataset_manager.derived_h5ad_path("ds", "data.h5ad"))
    assert saved.obs["cl_sub"].astype(str).str.startswith("B.").sum() == 220
    info = (await client.get("/api/v1/datasets/ds")).json()
    assert "cl_sub" in [c["name"] for c in info["obs_columns"]]

    bad = await client.post("/api/v1/datasets/ds/clustering/subcluster",
                            json={"column": "cl", "group": "Z"})
    assert bad.status_code == 400


def _clones() -> tuple[ad.AnnData, np.ndarray]:
    """Group "B": two clones of one cell type, told apart only by their receptor V genes
    (10 heavy and light chain V genes each), as QA round 13's naive B cells were."""
    rng = np.random.default_rng(1)
    sizes = {"A": 200, "c1": 120, "c2": 100}
    truth = np.repeat(list(sizes), list(sizes.values()))
    X = rng.poisson(1.0, (truth.size, 200)).astype("float32")
    X[truth == "A", 80:120] += rng.poisson(6, ((truth == "A").sum(), 40))
    X[truth == "c1", 0:10] += rng.poisson(8, ((truth == "c1").sum(), 10))
    X[truth == "c2", 10:20] += rng.poisson(8, ((truth == "c2").sum(), 10))
    a = ad.AnnData(X)
    v = [f"IGHV{i}-{j}" for i, j in zip(range(1, 6), range(10, 15))] + [f"IGKV{i}-5" for i in range(1, 6)]
    v += [f"IGLV{i}-1" for i in range(1, 6)] + [f"TRBV{i}-1" for i in range(1, 6)]
    a.var_names = v + [f"G{i}" for i in range(20, 200)]
    a.obs_names = [f"c{i}" for i in range(truth.size)]
    a.obs["cl"] = pd.Categorical(np.where(truth == "A", "A", "B"), categories=["A", "B"])
    return a, truth


def test_receptor_v_genes_no_longer_split_a_group_by_clone():
    a, truth = _clones()
    b = truth != "A"
    off = subcluster(a.copy(), "cl", "B", resolution=0.3, exclude_receptor="off")
    a_off = a.copy()
    subcluster(a_off, "cl", "B", resolution=0.3, exclude_receptor="off")
    assert off["n_receptor_genes_left_out"] == 0
    assert adjusted_rand_score(truth[b], a_off.obs["cl_sub"].astype(str)[b]) > 0.8  # split by clone
    res = subcluster(a, "cl", "B", resolution=0.3)  # the default leaves them out
    assert res["hvg_exclude_receptor"] == "vdj" and res["n_receptor_genes_left_out"] == 20
    assert adjusted_rand_score(truth[b], a.obs["cl_sub"].astype(str)[b]) < 0.1
    p = provenance.read_provenance(a)["history"][-1]["params"]
    assert p["hvg_exclude_receptor"] == "vdj" and p["n_receptor_genes_left_out"] == 20
    assert p["n_top_genes"] == 200 and p["n_variable_genes"] == 180


def test_an_unknown_receptor_rule_is_refused():
    a, _ = _clones()
    with pytest.raises(ValueError, match="hvg_exclude_receptor"):
        subcluster(a, "cl", "B", exclude_receptor="maybe")
