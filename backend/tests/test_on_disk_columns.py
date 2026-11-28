"""Genes of a backed dataset are read in blocks, never by reading the whole matrix
(``anndata_adaptor.on_disk_csr_columns``), and requests reading together share a pass."""

from __future__ import annotations

import threading

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from scview.core import anndata_adaptor as aa
from scview.core.anndata_adaptor import AnnDataAdaptor


def _file(tmp_path, n=300, g=40, fmt="csr", seed=0):
    rng = np.random.default_rng(seed)
    X = sp.random(n, g, density=0.2, format="csr", random_state=rng, dtype=np.float32)
    X = X.tolil()
    X[5:20] = 0  # rows with nothing stored
    X[:, 7] = 0  # a gene nobody expresses
    X = X.asformat(fmt)
    a = ad.AnnData(X)
    a.var_names = [f"g{i}" for i in range(g)]
    path = tmp_path / f"{fmt}.h5ad"
    a.write_h5ad(path)
    return path, np.asarray(X.todense(), dtype=np.float32)


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(aa, "COLUMN_BLOCK_VALUES", 97)  # many blocks, cut inside rows


def test_backed_csr_genes_equal_the_matrix_in_any_order(tmp_path, small_blocks):
    path, dense = _file(tmp_path)
    backed = AnnDataAdaptor(str(path), backed=True)
    assert backed.isbacked and aa.is_on_disk_csr(backed.adata.X)
    genes = ["g30", "g2", "g7", "g2", "g39", "g0"]
    got = backed.get_expression(genes, layer="X")
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, dense[:, [30, 2, 7, 2, 39, 0]])
    np.testing.assert_array_equal(got, AnnDataAdaptor(str(path)).get_expression(genes, layer="X"))


def test_the_whole_matrix_is_never_read(tmp_path, small_blocks, monkeypatch):
    path, dense = _file(tmp_path)
    backed = AnnDataAdaptor(str(path), backed=True)
    M = backed.adata.X

    def refuse(*_a, **_k):
        raise AssertionError("read the whole on-disk matrix for a few genes")

    monkeypatch.setattr(type(M), "to_memory", refuse)
    monkeypatch.setattr(type(M), "__getitem__", refuse)
    np.testing.assert_array_equal(backed.get_expression(["g3"], layer="X")[:, 0], dense[:, 3])


def test_a_column_stored_twice_in_a_row_is_added_as_scipy_does(tmp_path, small_blocks):
    import h5py

    path, dense = _file(tmp_path)
    with h5py.File(path, "r+") as f:  # make row 0 hold column 4 twice
        ptr, idx, data = f["X/indptr"][:], f["X/indices"][:], f["X/data"][:]
        assert ptr[1] - ptr[0] >= 2
        idx[0] = idx[1] = 4
        f["X/indices"][...] = idx
        want = float(data[0] + data[1])
    backed = AnnDataAdaptor(str(path), backed=True)
    assert backed.get_expression(["g4"], layer="X")[0, 0] == pytest.approx(want)


def test_a_backed_csc_file_still_reads_its_columns(tmp_path):
    path, dense = _file(tmp_path, fmt="csc")
    backed = AnnDataAdaptor(str(path), backed=True)
    assert not aa.is_on_disk_csr(backed.adata.X)
    np.testing.assert_array_equal(backed.get_expression(["g9", "g1"], layer="X"), dense[:, [9, 1]])


def test_requests_that_arrive_during_a_pass_share_the_next_one(tmp_path, small_blocks, monkeypatch):
    path, dense = _file(tmp_path)
    backed = AnnDataAdaptor(str(path), backed=True)
    M = backed.adata.X
    real = aa._csr_columns_pass
    passes: list[list[int]] = []
    first_running, let_go = threading.Event(), threading.Event()

    def slow(matrix, cols):
        passes.append([int(c) for c in cols])
        if len(passes) == 1:
            first_running.set()
            assert let_go.wait(10)
        return real(matrix, cols)

    monkeypatch.setattr(aa, "_csr_columns_pass", slow)
    out: dict[int, np.ndarray] = {}

    def ask(i: int, cols: list[int]):
        out[i] = aa.on_disk_csr_columns(M, np.array(cols))

    first = threading.Thread(target=ask, args=(0, [3]))
    first.start()
    assert first_running.wait(10)
    late = [threading.Thread(target=ask, args=(i, [i, 3])) for i in (10, 11, 12, 13)]
    for t in late:
        t.start()
    for _ in range(1000):  # all four queued behind the running pass
        if len(aa._column_waiting.get(M.group.id, [])) == 4:
            break
        threading.Event().wait(0.005)
    let_go.set()
    for t in [first, *late]:
        t.join(10)
        assert not t.is_alive()
    assert passes == [[3], [3, 10, 11, 12, 13]], "one pass for the first, one for the four"
    np.testing.assert_array_equal(out[0], dense[:, [3]])
    for i in (10, 11, 12, 13):
        np.testing.assert_array_equal(out[i], dense[:, [i, 3]])
    assert not aa._column_waiting and not aa._column_busy, "nothing left waiting"


def test_a_failed_pass_fails_every_caller_in_it_and_the_next_read_works(tmp_path, small_blocks, monkeypatch):
    path, dense = _file(tmp_path)
    M = AnnDataAdaptor(str(path), backed=True).adata.X
    real = aa._csr_columns_pass

    def broken(_m, _c):
        raise OSError("disk")

    monkeypatch.setattr(aa, "_csr_columns_pass", broken)
    with pytest.raises(OSError):
        aa.on_disk_csr_columns(M, np.array([1]))
    assert not aa._column_waiting and not aa._column_busy
    monkeypatch.setattr(aa, "_csr_columns_pass", real)
    np.testing.assert_array_equal(aa.on_disk_csr_columns(M, np.array([1]))[:, 0], dense[:, 1])
