"""core/score_genes.py: scanpy's score_genes, bit for bit, without its whole-matrix copies."""

import tracemalloc

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

from scview.core import score_genes as sg


def _adata(fmt: str, dtype=np.float32, n_cells=600, n_genes=400, seed=1, with_raw=False):
    rng = np.random.default_rng(seed)
    counts = rng.negative_binomial(2, 0.6, size=(n_cells, n_genes)).astype(np.float64)
    counts *= rng.gamma(2.0, 1.0, size=(1, n_genes))  # genes at different depths
    x = np.log1p(counts).astype(dtype)
    if fmt == "csr":
        X = sp.csr_matrix(x)
    elif fmt == "csc":
        X = sp.csc_matrix(x)
    elif fmt == "dense_f":
        X = np.asfortranarray(x)
    else:
        X = x
    a = ad.AnnData(X=X, obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)]),
                   var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]))
    if with_raw:
        a.raw = a.copy()
        a.X = (a.X * 2) if sp.issparse(a.X) else a.X * 2  # X differs: scores must come from .raw
    return a


GENES = [f"G{i}" for i in (3, 17, 40, 41, 99, 150, 151, 260, 333, 399)] + ["NOT_A_GENE"]


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense", "dense_f"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scores_equal_scanpy_bitwise(fmt, dtype):
    a, b = _adata(fmt, dtype), _adata(fmt, dtype)
    sc.tl.score_genes(a, GENES, score_name="s", random_state=0)
    sg.score_genes(b, GENES, score_name="s", random_state=0)
    assert a.obs["s"].dtype == b.obs["s"].dtype == np.float64
    np.testing.assert_array_equal(a.obs["s"].to_numpy(), b.obs["s"].to_numpy())


@pytest.mark.parametrize("ctrl_size,seed", [(5, 0), (50, 3), (300, 7)])
def test_control_draws_follow_scanpy(ctrl_size, seed):
    a, b = _adata("csr"), _adata("csr")
    sc.tl.score_genes(a, GENES, ctrl_size=ctrl_size, random_state=seed, score_name="s")
    sg.score_genes(b, GENES, ctrl_size=ctrl_size, random_state=seed, score_name="s")
    np.testing.assert_array_equal(a.obs["s"].to_numpy(), b.obs["s"].to_numpy())


def test_uses_raw_like_scanpy():
    a, b = _adata("csr", with_raw=True), _adata("csr", with_raw=True)
    sc.tl.score_genes(a, GENES, score_name="s")  # use_raw None -> .raw
    sg.score_genes(b, GENES, score_name="s")
    np.testing.assert_array_equal(a.obs["s"].to_numpy(), b.obs["s"].to_numpy())
    c = _adata("csr", with_raw=True)
    sg.score_genes(c, GENES, score_name="s", use_raw=False)
    assert not np.array_equal(c.obs["s"].to_numpy(), b.obs["s"].to_numpy())


def test_nan_goes_to_scanpy(monkeypatch):
    a, b = _adata("csr"), _adata("csr")
    for m in (a, b):
        m.X.data[5] = np.nan
    assert sg.gene_means(b.X) is None
    calls = []
    real = sc.tl.score_genes
    monkeypatch.setattr(sc.tl, "score_genes", lambda *x, **k: (calls.append(1), real(*x, **k))[1])
    sg.score_genes(b, GENES, score_name="s")
    assert calls == [1]
    real(a, GENES, score_name="s")
    np.testing.assert_array_equal(a.obs["s"].to_numpy(), b.obs["s"].to_numpy())


def test_errors_as_scanpy():
    with pytest.raises(ValueError, match="No valid genes"):
        sg.score_genes(_adata("csr"), ["NOPE"])


def test_no_whole_matrix_copy():
    """scanpy holds about two copies of the stored values; here the peak is the two subsets
    (the set and at most 50 control genes per bin), a small share of a real gene count."""
    a = _adata("csr", n_cells=3_000, n_genes=6_000, seed=2)
    nbytes = a.X.data.nbytes + a.X.indices.nbytes

    def peak(fn) -> int:
        tracemalloc.start()
        fn()
        _, p = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return p

    theirs = peak(lambda: sc.tl.score_genes(a, GENES, score_name="s1"))
    ours = peak(lambda: sg.score_genes(a, GENES, score_name="s2"))
    assert theirs > nbytes  # what this guards against
    assert ours < 0.2 * nbytes
    np.testing.assert_array_equal(a.obs["s1"].to_numpy(), a.obs["s2"].to_numpy())


@pytest.mark.parametrize("fmt", ["csr", "dense"])
def test_cell_cycle_equals_scanpy(fmt):
    s = [f"G{i}" for i in range(10, 60, 5)]
    g2m = [f"G{i}" for i in range(200, 290, 7)]
    a, b = _adata(fmt, with_raw=True), _adata(fmt, with_raw=True)
    sc.tl.score_genes_cell_cycle(a, s_genes=s, g2m_genes=g2m)
    sg.score_genes_cell_cycle(b, s_genes=s, g2m_genes=g2m)
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert set(b.obs["phase"]) <= {"S", "G2M", "G1"}


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense", "dense_f"])
def test_row_blocks_give_the_same_bits(fmt, monkeypatch):
    a, b = _adata(fmt), _adata(fmt)
    sc.tl.score_genes(a, GENES, score_name="s")
    monkeypatch.setattr(sg, "ROW_BLOCK_VALUES", 2_000)  # many uneven blocks
    sg.score_genes(b, GENES, score_name="s")
    np.testing.assert_array_equal(a.obs["s"].to_numpy(), b.obs["s"].to_numpy())


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_int64_indices_same_bits_no_copy(fmt):
    """anndata keeps int64 indices from some files; scipy's transpose narrows them (a copy)."""
    a, b = _adata(fmt, n_cells=3_000, n_genes=6_000, seed=4), _adata(fmt, n_cells=3_000, n_genes=6_000, seed=4)
    for m in (a, b):
        m.X.indices = m.X.indices.astype(np.int64)
        m.X.indptr = m.X.indptr.astype(np.int64)
    sc.tl.score_genes(a, GENES, score_name="s")
    tracemalloc.start()
    means = sg.gene_means(b.X)
    _, p = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert p < 0.05 * (b.X.data.nbytes + b.X.indices.nbytes)
    sc.tl.score_genes(b, GENES, score_name="ref")
    sg.score_genes(b, GENES, score_name="s")
    np.testing.assert_array_equal(a.obs["s"].to_numpy(), b.obs["s"].to_numpy())
    assert means.dtype == np.float64


@pytest.mark.parametrize("fmt", ["csc", "dense"])
def test_the_cells_means_hold_no_subset(fmt, monkeypatch):
    """Stored by genes, the set's and its control genes' columns went to scanpy whole (the
    subset and two copies of it: 17 B per stored value of those columns, 190 MiB for 500 genes
    of 89,637 cells). A dense X was cut into blocks sized by genes / cells, so one block held
    every cell. Now a gene, or a block of rows of the genes taken, at a time."""
    monkeypatch.setattr(sg, "ROW_BLOCK_VALUES", 100_000)
    a = _adata(fmt, n_cells=3_000, n_genes=6_000, seed=2)
    genes = [f"G{i}" for i in range(0, 6_000, 10)]  # 600 genes: up to 1,250 control genes
    nbytes = a.X.data.nbytes + a.X.indices.nbytes if sp.issparse(a.X) else a.X.nbytes
    tracemalloc.start()
    sg.score_genes(a, genes, score_name="ours")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 0.1 * nbytes  # main: 0.4 and more
    sc.tl.score_genes(a, genes, score_name="theirs")
    np.testing.assert_array_equal(a.obs["ours"].to_numpy(), a.obs["theirs"].to_numpy())
