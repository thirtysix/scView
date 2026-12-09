"""DE-family memory estimates on a backed dataset (research/v097/est-refit/notes.md sections
1-4): reading rows of a CSC on disk reads the whole matrix first, a CSR subset holds its runs
of rows and their concatenation (1.85 x the rows), a test's read and its test are a max, not a
sum, pseudobulk costs a counts layer and a CSC's whole read, and the audit's two parts overlap
in part. Points from PSC liver (89,637 x 32,596) opened backed, each layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

from scview.api.v1 import de as de_api
from scview.core import anndata_adaptor, preflight
from scview.core.preflight import Matrix

MiB = 2**20
N, G = 89_637, 32_596


def _psc(where: str, csc: bool) -> Matrix:
    """PSC liver's log X (177.8M values) or its counts (185.3M), float32, int32 indices."""
    nnz = 177_833_228 if where == "X" else 185_315_872
    return Matrix(where, N, G, True, nnz, "float32", "int32", csc=csc)


def test_a_read_of_rows_costs_the_whole_csc_and_1_85_x_a_csr_subset():
    for csc in (True, False):
        mm = _psc("X", csc)
        # Every row: the whole matrix (and read buffers), either layout.
        assert preflight.read_peak(mm, N) == mm.nbytes + preflight.READ_FIXED
        assert preflight.rows_bytes(mm, N) == mm.nbytes
    k = 10_046
    csc, csr = _psc("X", True), _psc("X", False)
    rows = preflight.rows_bytes(csc, k)
    assert preflight.read_peak(csc, k) == csc.nbytes + rows + preflight.READ_FIXED
    assert preflight.read_peak(csr, k) == int(1.85 * rows) + preflight.READ_FIXED
    assert preflight.read_peak(None, k) == 0
    # Measured (notes section 1): CSC X 10,046 rows 1,467-1,481 MiB, 71,397 rows 2,317-2,323;
    # CSR 71,397 rows 1,923-1,941 MiB.
    assert 1481 < preflight.read_peak(csc, k) / MiB < 1.1 * 1481
    assert 2323 < preflight.read_peak(csc, 71_397) / MiB < 1.1 * 2323
    assert 1941 < preflight.read_peak(csr, 71_397) / MiB < 1.1 * 1941


def test_a_cell_level_test_is_the_larger_of_its_read_and_its_test_not_their_sum():
    csc = _psc("X", True)
    read = preflight.read_peak(csc, 10_046) + preflight.DE_FIXED
    test = preflight.de_test_need(csc, 10_046)
    assert read > test and preflight.de_read_need(csc, 10_046) == read
    every = preflight.de_read_need(csc, N, logreg=True)
    test_csc = preflight.de_test_need(csc, N, logreg=True) + preflight.READ_FIXED  # the whole read's buffers
    assert every == test_csc > preflight.read_peak(csc, N) + preflight.DE_FIXED
    assert every < preflight.read_peak(csc, N) + test_csc
    assert preflight.de_read_need(None, 10) == 0


@pytest.mark.parametrize("csc,k,logreg,want,measured", [
    (True, N, False, 1787, 1738),  # /de selection vs rest: 4,718-4,886 with the prefilter's copy, 1,738 without
    (False, N, False, 1739, 1701),
    (True, N, True, 5857, 5323),  # /de/methods (logistic regression)
    (False, N, True, 5809, 5310),
    (True, 10_046, False, 1607, 1527),  # /de/compare within P-Hepato: the whole CSC read
    (False, 10_046, False, 410, 175),
    (False, 71_397, False, 2098, 1617),  # /de/compare over all cells: 1.85 x a CSR subset (0.96 said 1,462)
    (True, 71_397, True, 4752, 3222),  # /de/compare/methods
])
def test_the_psc_points(csc, k, logreg, want, measured):
    need = preflight.de_read_need(_psc("X", csc), k, logreg) / MiB
    assert round(need) == want and need > (measured or 0)


def test_the_in_memory_estimate_is_the_test_as_before():
    rng = np.random.default_rng(0)
    M = sp.random(1000, 200, density=0.1, format="csr", random_state=rng, dtype=np.float32)
    keep = np.arange(1000) < 400
    mm = preflight._kept_rows(M, keep)
    # 0.96's formula: the rows copied out, the Wilcoxon blocks, per gene and cell, the imports.
    from scview.core import matrix_genes

    old = (preflight.rows_bytes(mm, 400) + matrix_genes.block_entries(mm.nnz) * preflight.MARKERS_MEMORY_PER_VALUE
           + 2 * 200 * 8 * 12 + 400 * 16 + preflight.DE_FIXED)
    assert preflight.de_memory_need(M, keep) == int(old)


def test_pseudobulk_reads_a_whole_csc_and_costs_a_counts_layer():
    keep = np.arange(N) < 10_046
    counts = _psc("raw/X", True)
    need = preflight.pseudobulk_read_need([counts], keep)
    assert need == preflight.read_peak(counts, 10_046) + preflight.DE_FIXED
    assert round(need / MiB) == 1671  # measured 1,495-1,503 MiB (0.96 said 158)
    assert preflight.pseudobulk_read_need([counts], np.arange(N) < 71_397) / MiB > 2385
    # A layer in memory: its rows copied out and summed, as pseudobulk_memory_need.
    layer = sp.random(500, 60, density=0.2, format="csc", random_state=0, dtype=np.float32)
    k = np.arange(500) < 200
    assert preflight.pseudobulk_read_need([], k, layer) == preflight.pseudobulk_memory_need(layer, k)
    # A layer and a file read (.raw with more genes): the read beside the layer's rows.
    raw = Matrix("raw/X", 500, 90, True, 9000, csc=True)
    held = preflight.rows_bytes(preflight._kept_rows(layer, k), 200)
    assert preflight.pseudobulk_read_need([raw], k, layer) == held + preflight.read_peak(raw, 200) + preflight.DE_FIXED
    assert preflight.pseudobulk_read_need([], k) == 0


def test_the_audit_is_the_larger_part_and_a_share_of_the_other():
    assert de_api._audit_need(10 * MiB, 4 * MiB) == int(10 * MiB + 0.3 * 4 * MiB)
    assert de_api._audit_need(4 * MiB, 10 * MiB) == de_api._audit_need(10 * MiB, 4 * MiB)
    assert de_api._audit_need(10 * MiB, 0) == 10 * MiB
    assert de_api._audit_need(10 * MiB, 4 * MiB, backed=False) == 14 * MiB  # in memory: the sum, as before
    # PSC liver (notes section 4.4): by columns 71,397 cells rose up to 3,394 MiB.
    t = preflight.de_read_need(_psc("X", True), 71_397)
    p = preflight.pseudobulk_read_need([_psc("raw/X", True)], np.arange(N) < 71_397)
    assert 3394 < de_api._audit_need(t, p) / MiB < (t + p) / MiB


# -- the routes' estimates on a backed file -------------------------------------------------


def _dataset(n: int = 400, g: int = 80, csc_counts_x: bool = False) -> ad.AnnData:
    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(1.0, 1.0, g), (n, g)).astype(np.float32)
    a = ad.AnnData(sp.csr_matrix(counts))
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["grp"] = pd.Categorical(np.where(np.arange(n) % 3 == 0, "a", "b"))
    a.obs["donor"] = pd.Categorical([f"d{i % 6}" for i in range(n)])
    if csc_counts_x:  # counts in X stored by columns, nothing else
        a.X = sp.csc_matrix(a.X)
        return a
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.raw = a.copy()
    a.X = sp.csc_matrix(a.X)
    return a


def _register(data_dir: Path, did: str, adata: ad.AnnData) -> None:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": f"{did} name", "status": "ready"}))
    adata.write_h5ad(d / "data.h5ad")


async def _open(dataset_manager, tmp_data_dir, monkeypatch, adata):
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    _register(Path(tmp_data_dir), "x", adata)
    adaptor = await dataset_manager.get_or_load_dataset("x")
    assert adaptor.adata.isbacked
    return adaptor


async def test_a_backed_csc_subset_test_counts_the_whole_matrix(dataset_manager, tmp_data_dir, monkeypatch):
    a = _dataset(csc_counts_x=True)
    a.raw = None
    adaptor = await _open(dataset_manager, tmp_data_dir, monkeypatch, a)
    mm = preflight.read_header(adaptor.h5ad_path, "h5ad").matrix("X")
    assert mm.csc
    keep = (adaptor.adata.obs["grp"] == "a").to_numpy()
    need = de_api._test_bytes(adaptor, keep)
    # The whole matrix, then the rows, and the read's buffers (0.96: the rows alone).
    assert need >= mm.nbytes + preflight.rows_bytes(mm, int(keep.sum())) + 48 * MiB + preflight.DE_FIXED


async def test_backed_pseudobulk_costs_a_counts_layer(dataset_manager, tmp_data_dir, monkeypatch):
    adaptor = await _open(dataset_manager, tmp_data_dir, monkeypatch, _dataset())
    adata = adaptor.adata
    keep = (adata.obs["grp"] == "a").to_numpy()
    assert de_api._streamed_counts(adata) is None
    # Counts in layers['counts'], in memory with the open: 0.96 reserved nothing.
    assert de_api._counts_bytes(adaptor, keep, "donor") == preflight.pseudobulk_memory_need(
        adata.layers["counts"], keep) > 0


async def test_backed_pseudobulk_reads_a_csc_whole(dataset_manager, tmp_data_dir, monkeypatch):
    adaptor = await _open(dataset_manager, tmp_data_dir, monkeypatch, _dataset(csc_counts_x=True))
    adata = adaptor.adata
    keep = (adata.obs["grp"] == "a").to_numpy()
    assert de_api._streamed_counts(adata) is None
    mm = preflight.read_header(adaptor.h5ad_path, "h5ad").matrix("X")
    need = de_api._counts_bytes(adaptor, keep, "donor")
    assert need == preflight.read_peak(mm, int(keep.sum())) + preflight.DE_FIXED
    assert need >= mm.nbytes + preflight.rows_bytes(mm, int(keep.sum())) + 48 * MiB  # 0.96: the rows alone
