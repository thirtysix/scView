"""sparse_sums.left_product: W @ M without a float64 copy of the whole matrix."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from scview.core import sparse_sums


def _counts(seed=0, n=300, g=40, dtype=np.float32):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.6, size=(n, g)).astype(dtype)
    X[rng.random((n, g)) < 0.5] = 0
    return X


def _weights(n, k=5, seed=1, whole=True):
    rng = np.random.default_rng(seed)
    codes = rng.integers(-1, k, size=n)
    ok = codes >= 0
    w = np.ones(int(ok.sum())) if whole else rng.random(int(ok.sum()))
    return sp.csr_matrix((w, (codes[ok], np.flatnonzero(ok))), shape=(k, n))


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense", "coo"])
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.float64])
@pytest.mark.parametrize("values", [1, 37, 10**9])
def test_left_product_equals_one_step(fmt, dtype, values):
    X = _counts(dtype=dtype)
    W = _weights(X.shape[0])
    M = X if fmt == "dense" else getattr(sp, f"{fmt}_matrix")(X)
    got = sparse_sums.left_product(W, M, values)
    want = W @ X.astype(np.float64)
    assert sp.issparse(got) == (fmt != "dense")
    got = got.toarray() if sp.issparse(got) else got
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, want)  # whole numbers: exact


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_left_product_weights_close(fmt):
    X = _counts() * np.float32(0.37)
    W = _weights(X.shape[0], whole=False)
    M = X if fmt == "dense" else getattr(sp, f"{fmt}_matrix")(X)
    got = sparse_sums.left_product(W, M, 50)
    got = got.toarray() if sp.issparse(got) else got
    np.testing.assert_allclose(got, W @ X.astype(np.float64), rtol=1e-12)


def test_left_product_never_casts_whole(monkeypatch):
    """Each cast to float64 covers one block only."""
    X = sp.csr_matrix(_counts(n=400))
    W = _weights(400)
    seen = []
    real = sp.csr_matrix.astype

    def spy(self, dtype, *a, **kw):
        if np.dtype(dtype) == np.float64:
            seen.append(self.nnz)
        return real(self, dtype, *a, **kw)

    monkeypatch.setattr(sp.csr_matrix, "astype", spy)
    sparse_sums.left_product(W, X, 500)
    assert seen and max(seen) <= 500 + X.shape[1]
    assert sum(seen) == X.nnz


def test_left_product_empty_rows_of_w():
    X = sp.csr_matrix(_counts())
    W = sp.csr_matrix((3, X.shape[0]))
    got = sparse_sums.left_product(W, X, 50)
    assert got.shape == (3, X.shape[1]) and got.nnz == 0


def test_group_sums_csc_float32():
    X = _counts()
    codes = np.random.default_rng(2).integers(-1, 4, size=X.shape[0])
    got = sparse_sums.group_sums(sp.csc_matrix(X), codes, 4)
    want = np.stack([X[codes == c].sum(axis=0, dtype=np.float64) for c in range(4)])
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_stored_share_reads_the_index_arrays_of_a_file(tmp_path, fmt):
    """The cytokine estimate's s: the share of stored values in some columns, from the file's
    index arrays. Exact on a CSC; on a CSR from the first rows (here all of them)."""
    import anndata as ad

    rng = np.random.default_rng(0)
    X = sp.random(300, 50, density=0.2, format=fmt, random_state=rng, dtype=np.float32)
    path = tmp_path / "m.h5ad"
    ad.AnnData(X).write_h5ad(path)
    cols = np.array([1, 4, 9, 30])
    want = (X.tocsc()[:, cols].nnz) / X.nnz
    backed = ad.read_h5ad(path, backed="r")
    assert sparse_sums.stored_share(backed.X, cols) == pytest.approx(want)
    if fmt == "csr":  # a sample of the first rows
        head = X.tocsr()[:20]
        assert sparse_sums.stored_share(backed.X, cols, sample_rows=20) == pytest.approx(head[:, cols].nnz / head.nnz)
    assert sparse_sums.stored_share(X, cols) is None  # in memory: nothing to read from
