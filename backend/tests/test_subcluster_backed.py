"""Sub-clustering a dataset opened from disk reads only the group's rows (v0.99).

Before, the route read the WHOLE dataset in first: a backed 709k-cell atlas (QA round 12)
answered 507 for 27.6 GB, though the group was 30k cells. Now the rows come from the file in
blocks (``working_copy.read_rows_in_blocks``) and the labels are saved beside the matrices.
The sub-clusters must be the ones the dataset in memory gives.
"""

from __future__ import annotations

import asyncio
import json
import tracemalloc
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import anndata_adaptor, memory_budget, obs_writes, preflight, provenance, working_copy
from scview.core import subcluster as sc_sub
from tests.backed_saves import forbid_read_in, open_backed, saved_backed

API = "/api/v1"
GB = 1024**3


def _planted(source: str, fmt: str = "csr", seed: int = 0) -> ad.AnnData:
    """Cluster "B" holds two cell types that differ in their own genes; its cells lie
    scattered among the others (runs of 1-3 rows) and are richer than the rest. ``source``:
    where sub-clustering finds its values: "raw" (counts in .raw, log-normalised X), "x"
    (log-normalised X alone) or "layer" (a counts layer)."""
    rng = np.random.default_rng(seed)
    n, g = 900, 300
    truth = rng.permutation(np.repeat(["A", "B1", "B2", "C"], [400, 180, 150, 170]))
    X = rng.poisson(0.4, (n, g)).astype(np.float32)
    X[truth == "A", 80:120] += rng.poisson(6, ((truth == "A").sum(), 40))
    X[truth == "B1", 0:30] += rng.poisson(5, ((truth == "B1").sum(), 30))
    X[truth == "B2", 30:60] += rng.poisson(5, ((truth == "B2").sum(), 30))
    X[truth == "C", 200:230] += rng.poisson(4, ((truth == "C").sum(), 30))
    in_b = np.isin(truth, ["B1", "B2"])
    X[in_b, 120:200] += rng.poisson(0.7, (in_b.sum(), 80))  # more genes detected per cell
    X[5] = 0  # a cell with nothing stored
    make = sp.csr_matrix if fmt == "csr" else sp.csc_matrix
    counts = make(X)
    log = make(np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1) * 1e4).astype(np.float32))
    a = ad.AnnData(log if source != "layer" else log.copy())
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["cl"] = pd.Categorical(np.where(np.isin(truth, ["B1", "B2"]), "B", truth), categories=["C", "B", "A"])
    a.obs["sample"] = pd.Categorical(np.where(np.arange(n) % 2 == 0, "s1", "s2"))
    if source == "raw":
        a.raw = ad.AnnData(counts, var=a.var.copy(), obs=a.obs[[]].copy())
    elif source == "layer":
        a.layers["counts"] = counts
    return a


def _register(data_dir: Path, did: str, a: ad.AnnData) -> Path:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")
    return d / "data.h5ad"


# -- the rows read from the file are the slice of the matrix in memory ---------------------


def _on_disk(tmp_path, m, name="m"):
    a = ad.AnnData(m)
    a.write_h5ad(tmp_path / f"{name}.h5ad")
    return ad.read_h5ad(tmp_path / f"{name}.h5ad", backed="r")


def _masks(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    runs = np.zeros(n, dtype=bool)
    runs[10:60] = runs[61:64] = runs[n - 40:] = True
    one = np.zeros(n, dtype=bool)
    one[n // 2] = True
    return {"scattered": rng.random(n) < 0.3, "runs": runs, "one": one, "first": np.arange(n) < 7,
            "none": np.zeros(n, dtype=bool), "all": np.ones(n, dtype=bool)}


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("block", [50, 700, 10**9])
def test_rows_in_blocks_are_the_slice_of_the_matrix_in_memory(tmp_path, monkeypatch, fmt, block):
    rng = np.random.default_rng(1)
    dense = rng.poisson(0.3, (400, 90)).astype(np.float32)
    dense[[0, 17, 18, 399]] = 0  # rows with nothing stored, first and last among them
    dense[:, [0, 40, 89]] = 0
    m = (sp.csr_matrix if fmt == "csr" else sp.csc_matrix)(dense)
    backed = _on_disk(tmp_path, m)
    monkeypatch.setattr(working_copy, "BLOCK_VALUES", block)
    whole = working_copy.read_matrix(backed.X)
    for name, keep in _masks(400).items():
        got = working_copy.read_rows_in_blocks(backed.X, keep)
        want = whole[keep]
        assert got.format == want.format == fmt and got.shape == want.shape and got.dtype == want.dtype, name
        # the same arrays, stored order and all: what follows sums them in that order
        np.testing.assert_array_equal(got.data, want.data, err_msg=name)
        np.testing.assert_array_equal(got.indices, want.indices, err_msg=name)
        np.testing.assert_array_equal(got.indptr, want.indptr, err_msg=name)
        assert working_copy.rows_stored_values(backed.X, keep) == want.nnz == working_copy.rows_stored_values(m, keep)
    backed.file.close()


def test_rows_in_blocks_of_a_dense_matrix_and_of_one_in_memory(tmp_path):
    rng = np.random.default_rng(2)
    dense = rng.normal(size=(300, 20)).astype(np.float32)
    keep = _masks(300)["scattered"]
    backed = _on_disk(tmp_path, dense)
    np.testing.assert_array_equal(working_copy.read_rows_in_blocks(backed.X, keep), dense[keep])
    assert working_copy.rows_stored_values(backed.X, keep) == int(keep.sum()) * 20
    assert working_copy.rows_in_blocks_bytes(backed.X, keep) > 0
    backed.file.close()
    m = sp.csr_matrix(dense)
    assert (working_copy.read_rows_in_blocks(m, keep) != m[keep]).nnz == 0
    assert working_copy.rows_in_blocks_bytes(m, keep) == 0  # nothing to read


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_reading_a_group_holds_its_rows_and_a_block_not_the_matrix(tmp_path, monkeypatch, fmt):
    """tracemalloc (numpy and h5py's arrays report to it): the peak of the read stays within
    the rows plus what ``rows_in_blocks_bytes`` says beyond them, far under the matrix (a CSC)
    and under 1.85 x the rows that joining row runs takes (a CSR, ``preflight.read_peak``)."""
    m = sp.random(40_000, 300, density=0.25, format=fmt, dtype=np.float32, random_state=5)
    backed = _on_disk(tmp_path, m)
    keep = np.random.default_rng(6).random(40_000) < 0.3  # scattered: runs of 1-2 rows
    monkeypatch.setattr(working_copy, "BLOCK_VALUES", 100_000)
    rows = m[keep]
    rows_bytes = rows.data.nbytes + rows.indices.nbytes + rows.indptr.nbytes
    said = working_copy.rows_in_blocks_bytes(backed.X, keep) - preflight.READ_FIXED
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    got = working_copy.read_rows_in_blocks(backed.X, keep)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    assert (got != rows).nnz == 0
    backed.file.close()
    whole = m.data.nbytes + m.indices.nbytes
    assert peak <= rows_bytes + said
    assert peak < 0.6 * whole  # the rows are 30% of it
    if fmt == "csr":
        assert peak < 1.5 * rows_bytes


# -- the sub-clusters are those of the dataset in memory -----------------------------------


async def _subcluster(client, did, **body):
    r = await client.post(f"{API}/datasets/{did}/clustering/subcluster",
                          json={"column": "cl", "group": "B", "resolution": 0.3, **body})
    assert r.status_code == 200, r.text
    return r.json()


def _step(path) -> dict:
    saved = ad.read_h5ad(path)
    last = provenance.read_provenance(saved)["history"][-1]
    return {"step": last["step"], "params": last["params"]}


@pytest.mark.parametrize("source, fmt", [("raw", "csr"), ("raw", "csc"), ("x", "csr"), ("x", "csc"),
                                         ("layer", "csr")])
async def test_backed_gives_the_sub_clusters_of_the_dataset_in_memory(
        client, dataset_manager, monkeypatch, source, fmt):
    """Same file, opened in memory and opened backed: equal ``<column>_sub`` (labels and
    category order), equal recorded step; backed, nothing is read in and the matrices in the
    saved file are the original's."""
    data = Path(dataset_manager.data_dir)
    a = _planted(source, fmt)
    _register(data, "mem", a)
    _register(data, "disk", a)
    in_memory = await _subcluster(client, "mem")
    assert not (await dataset_manager.get_or_load_dataset("mem")).adata.isbacked
    mem_saved = ad.read_h5ad(dataset_manager.derived_h5ad_path("mem", "data.h5ad"))
    step_mem = _step(dataset_manager.derived_h5ad_path("mem", "data.h5ad"))
    dataset_manager.evict("mem")

    open_backed(monkeypatch)
    forbid_read_in(monkeypatch)  # the guard: no whole read-in on a backed dataset
    adaptor = await dataset_manager.get_or_load_dataset("disk")
    assert adaptor.adata.isbacked
    backed = await _subcluster(client, "disk")
    assert backed == in_memory
    assert in_memory["n_cells"] == 330 and in_memory["n_subclusters"] >= 2
    saved = await saved_backed(dataset_manager, "disk", a, obs=["cl_sub"])
    assert list(saved.obs["cl_sub"].cat.categories) == list(mem_saved.obs["cl_sub"].cat.categories)
    assert list(saved.obs["cl_sub"].cat.categories)[:2] == ["C", "B.0"]  # in the group's place
    assert (saved.obs["cl_sub"].astype(str) == mem_saved.obs["cl_sub"].astype(str)).all()
    assert list(saved.obs["cl"].cat.categories) == ["C", "B", "A"]  # the source column as it was
    path = (await dataset_manager.get_or_load_dataset("disk")).h5ad_path
    assert _step(path) == step_mem and step_mem["step"] == "subcluster"
    if source == "layer":
        assert (saved.layers["counts"] != a.layers["counts"]).nnz == 0

    # again on the saved file (a split of the sub column itself), still without a read-in
    again = await _subcluster(client, "disk", column="cl_sub", group="B.0")
    assert again["column"] == "cl_sub" and again["n_cells"] == in_memory["sizes"][0]


async def test_backed_sub_clustering_with_the_dataset_s_batch_key(client, dataset_manager, monkeypatch):
    """Harmony within the group (the dataset's recorded batch key) from rows read off the file."""
    data = Path(dataset_manager.data_dir)
    a = _planted("raw")
    provenance.record_step(a, step="batch_correction", tool="harmony", params={"batch_key": "sample"})
    from scview.core.confounding import recorded_batch_key

    if recorded_batch_key(a) != "sample":
        pytest.skip("the fixture's provenance does not name a batch key")
    _register(data, "mem", a)
    _register(data, "disk", a)
    in_memory = await _subcluster(client, "mem")
    assert in_memory["batch_key"] == "sample" and in_memory["representation"] == "X_pca_harmony"
    mem = ad.read_h5ad(dataset_manager.derived_h5ad_path("mem", "data.h5ad")).obs["cl_sub"].astype(str)
    open_backed(monkeypatch)
    forbid_read_in(monkeypatch)
    assert await _subcluster(client, "disk") == in_memory
    saved = await saved_backed(dataset_manager, "disk", a, obs=["cl_sub"])
    assert (saved.obs["cl_sub"].astype(str) == mem).all()


async def test_the_saved_labels_drop_the_sub_column_s_old_results(client, dataset_manager, monkeypatch):
    """What the route removes from uns (the target column's markers) is removed from the FILE
    by the labels-only save too, and the step is recorded there."""
    from scview.core.uns_keys import markers_key

    a = _planted("raw")
    a.obs["cl_sub"] = a.obs["cl"].astype(str).astype("category")
    a.uns[markers_key("cl_sub")] = {"names": np.array(["G1", "G2"])}
    a.uns["kept"] = {"x": 1}
    _register(Path(dataset_manager.data_dir), "disk", a)
    open_backed(monkeypatch)
    forbid_read_in(monkeypatch)
    await _subcluster(client, "disk")
    saved = await saved_backed(dataset_manager, "disk", a, obs=["cl_sub"], uns=["kept"])
    assert markers_key("cl_sub") not in saved.uns
    assert provenance.read_provenance(saved)["history"][-1]["step"] == "subcluster"
    assert saved.obs["cl_sub"].astype(str).str.startswith("B.").sum() == 330


# -- memory: the rows' read and the work, reserved and held --------------------------------


def _limited(monkeypatch, limit_gb: float = 8, used_gb: float = 1) -> None:
    """A container limit (CI runners have none: nothing is reserved there otherwise)."""
    monkeypatch.setattr(memory_budget, "read_budget", lambda *a, **k: memory_budget.MemoryBudget(
        int(limit_gb * GB), int(used_gb * GB), True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr("scview.core.dataset_manager.REFUSAL_WAIT_SECONDS", 0)


async def test_a_backed_dataset_too_large_to_read_in_is_sub_clustered(client, dataset_manager, monkeypatch):
    """QA round 12: the read-in (here 100 GB at an 8 GB limit) is no longer asked for."""
    _register(Path(dataset_manager.data_dir), "disk", _planted("raw"))
    open_backed(monkeypatch)
    forbid_read_in(monkeypatch)
    _limited(monkeypatch)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: 100 * GB)
    assert (await _subcluster(client, "disk"))["n_cells"] == 330


@pytest.mark.parametrize("fmt", ["csr", "csc"])
async def test_backed_holds_the_read_and_the_work_while_it_runs(client, dataset_manager, monkeypatch, fmt):
    _register(Path(dataset_manager.data_dir), "disk", _planted("raw", fmt))
    open_backed(monkeypatch)
    _limited(monkeypatch, 64)
    adaptor = await dataset_manager.get_or_load_dataset("disk")
    mask = sc_sub.check_request(adaptor.adata, "cl", "B")
    need, read = sc_sub.memory_need(adaptor.adata, mask)
    raw_rows = ad.read_h5ad(adaptor.h5ad_path).raw.X[mask]
    # the group's own stored values (its cells are richer than the rest), not its share
    assert need == sc_sub.need_bytes(adaptor.adata, 330, raw_rows.nnz)
    stored = working_copy.rows_stored_values(adaptor.adata.raw.X, mask)
    assert stored == raw_rows.nnz > 1.05 * adaptor.adata.raw.X.group["data"].shape[0] * 330 / 900
    monkeypatch.setattr(sc_sub, "NEED_BYTES_PER_VALUE", 10**4)  # the values' term decides
    assert sc_sub.memory_need(adaptor.adata, mask)[0] > sc_sub.need_bytes(adaptor.adata, 330) + 10**7
    monkeypatch.undo()
    open_backed(monkeypatch)
    _limited(monkeypatch, 64)
    assert read > preflight.READ_FIXED
    assert sc_sub.memory_need(adaptor.adata, mask, from_disk=False) == (need, 0)
    seen, pinned = [], []
    real = sc_sub.subcluster

    def spy(*a, **k):
        seen.extend((r.need, r.label) for r in dataset_manager._reads.values())
        pinned.append(adaptor._pins > 0)
        return real(*a, **k)

    monkeypatch.setattr(sc_sub, "subcluster", spy)
    await _subcluster(client, "disk")
    assert (need + read, "Sub-clustering on disk") in seen
    assert pinned == [True]  # the file stays open under the read
    await asyncio.gather(*list(working_copy._releasing))
    assert not dataset_manager._reads  # given back when the work ended


async def test_in_memory_reserves_no_read(client, dataset_manager, monkeypatch):
    _register(Path(dataset_manager.data_dir), "mem", _planted("raw"))
    _limited(monkeypatch, 64)
    adaptor = await dataset_manager.get_or_load_dataset("mem")
    mask = sc_sub.check_request(adaptor.adata, "cl", "B")
    need, read = sc_sub.memory_need(adaptor.adata, mask, obs_writes.skips_read_in(adaptor, True))
    assert read == 0 and need == sc_sub.need_bytes(adaptor.adata, 330, adaptor.adata.raw.X[mask].nnz)


async def test_a_backed_group_that_cannot_fit_is_refused_naming_the_subset_route(
        client, dataset_manager, monkeypatch):
    _register(Path(dataset_manager.data_dir), "disk", _planted("raw"))
    open_backed(monkeypatch)
    forbid_read_in(monkeypatch)
    _limited(monkeypatch)
    monkeypatch.setattr(sc_sub, "need_bytes", lambda adata, n, values=None: 100 * GB)
    r = await client.post(f"{API}/datasets/disk/clustering/subcluster", json={"column": "cl", "group": "B"})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert detail.startswith("Sub-clustering on disk needs about 100.")
    assert "Reading this dataset into memory" not in detail  # it is not read in
    assert detail.endswith("or make a dataset of that group first (Unified View > New dataset…, or the MCP "
                           "tool subset_dataset) and cluster it there.")
    assert not dataset_manager._reads
    assert "cl_sub" not in (await dataset_manager.get_or_load_dataset("disk")).adata.obs.columns


async def test_an_older_file_is_still_read_in_whole(client, dataset_manager, monkeypatch):
    """A backed file written before anndata 0.8 cannot take a labels-only save
    (``skips_read_in``): read in and written whole, as before."""
    a = _planted("raw")
    _register(Path(dataset_manager.data_dir), "disk", a)
    _register(Path(dataset_manager.data_dir), "mem", a)
    in_memory = await _subcluster(client, "mem")
    open_backed(monkeypatch)
    monkeypatch.setattr(obs_writes, "_current_h5ad", lambda path: False)
    reads = []
    real = anndata_adaptor.AnnDataAdaptor.to_memory
    monkeypatch.setattr(anndata_adaptor.AnnDataAdaptor, "to_memory",
                        lambda self: (reads.append(1), real(self))[1])
    assert await _subcluster(client, "disk") == in_memory
    assert reads
