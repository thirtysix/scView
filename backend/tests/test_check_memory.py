"""The count-split check, the merge check and the variable-gene check hold their memory.

Each re-clusters the dataset from its counts in a stream and reserved nothing: on a
39,934-cell dataset (102M stored values) the count-split check took 6.2 GB beside the
dataset and an 8 GB backend was killed by that one request (POST sweep, 2026-11-29).
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from scview.core import hvg_sensitivity as hs
from scview.core import merge_check as mc
from scview.core import score_genes, split_markers as sm
from tests.test_first_open_memory import GB, _budget, _spy
from tests.test_hvg_sensitivity import _events, _processed, _register

API = "/api/v1"
ROUTES = [
    ("markers/count-split", "The count-split check"),
    ("clustering/merge-check", "The merge check"),
    ("clustering/hvg-sensitivity", "The variable-gene check"),
]


def test_the_estimate_follows_values_cells_and_variable_genes():
    a = _processed()
    counts, _ = hs.normalization.find_counts(a, read_only=True)
    nnz = counts.nnz if sp.issparse(counts) else int(np.prod(counts.shape))
    top = min(2000, a.n_vars)
    assert hs.recluster_need(a, 2000) == (nnz * hs.RECLUSTER_BYTES_PER_VALUE
                                          + a.n_obs * top * hs.RECLUSTER_BYTES_PER_CELL_GENE)
    assert hs.recluster_need(a, 10) < hs.recluster_need(a, 20)
    p = sm.plan(a, None)
    assert sm.memory_need(a, p) - mc.memory_need(a, mc.plan(a, None, None, None, True)) == nnz * 2


def test_the_estimate_covers_the_measured_datasets_within_a_quarter():
    """emont 2022 fat and wilson 2022 kidney in memory, GiB over the dataset (notes section 6)."""
    emont, wilson = (102_234_829, 39_934), (77_308_175, 39_176)
    for per_value, rows in ((hs.RECLUSTER_BYTES_PER_VALUE, ((emont, 2.93), (wilson, 2.53),  # merge check
                                                            (emont, 3.12), (wilson, 2.72))),  # variable genes
                            (sm.SPLIT_MARKERS_BYTES_PER_VALUE, ((emont, 3.02), (wilson, 2.81)))):
        for (nnz, cells), measured in rows:
            said = (nnz * per_value + cells * 2000 * hs.RECLUSTER_BYTES_PER_CELL_GENE) / 1024**3
            assert measured <= said <= measured * 1.25, (said, measured)


@pytest.mark.parametrize("route,what", ROUTES)
async def test_a_check_holds_its_estimate_while_it_runs(client, dataset_manager, monkeypatch, route, what):
    did = _register(dataset_manager, _processed(), "cm")
    _budget(monkeypatch, free_gb=6.0)
    held = _spy(monkeypatch, dataset_manager)
    r = await client.post(f"{API}/datasets/{did}/{route}", json={})
    assert r.status_code == 200, r.text
    assert [e for e, _ in _events(r.text)][-1] == "complete"
    mine = [(n, label) for n, label in held if label.startswith(what)]
    assert len(mine) == 1 and mine[0][0] > 0, held
    assert dataset_manager._reads == {}


@pytest.mark.parametrize("route,what", ROUTES)
async def test_a_check_that_cannot_fit_is_refused_before_it_starts(client, dataset_manager, monkeypatch,
                                                                    route, what):
    did = _register(dataset_manager, _processed(), "cm")
    _budget(monkeypatch, free_gb=6.0)  # the dataset stays in memory; the check asks for more
    mc._stages.clear()  # a kept result needs no memory: nothing kept from the tests above
    sm._stages.clear()
    monkeypatch.setattr(hs, "recluster_need", lambda *_a, **_k: 30 * GB)

    def never(*_a, **_k):
        raise AssertionError("the check ran")

    monkeypatch.setattr(sm, "iter_split_markers", never)
    monkeypatch.setattr(mc, "iter_merge_check", never)
    monkeypatch.setattr(hs, "iter_sensitivity", never)
    r = await client.post(f"{API}/datasets/{did}/{route}", json={})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert detail.startswith(what) and "30.0 GB" in detail
    assert dataset_manager._reads == {}


# --- gene-set scoring ---------------------------------------------------------------------

SCORES = [
    ("genesets/score", {}, "score_genes", "Scoring this gene set"),
    ("genesets/score", {"method": "aucell"}, "aucell", "AUCell scoring"),
    ("genesets/score", {"method": "ssgsea"}, "ssgsea", "ssGSEA scoring"),
    ("genesets/score/compare", {}, "compare", "Comparing scoring methods"),
]


@pytest.mark.parametrize("route,extra,method,what", SCORES)
async def test_scoring_a_gene_set_holds_its_estimate(client, dataset_manager, monkeypatch, route, extra,
                                                     method, what):
    """Scoring 20 genes on a 39,934-cell dataset in memory added 1.5 GB with nothing reserved."""
    from scview.api.v1 import genesets
    from scview.core.activity import lognorm_source

    a = _processed()
    did = _register(dataset_manager, a, "gs")
    adaptor = await dataset_manager.get_or_load_dataset(did)
    _budget(monkeypatch, free_gb=6.0)
    held = _spy(monkeypatch, dataset_manager)
    M = lognorm_source(adaptor.adata).M
    nnz = M.nnz if sp.issparse(M) else int(np.prod(M.shape))
    if method == "score_genes":  # nothing per stored value of log values (core/score_genes.py)
        need = score_genes.in_memory_bytes(M, False)
    elif method == "aucell":  # ranks .raw
        need = adaptor.adata.raw.X.nnz * genesets.SCORE_BYTES_PER_VALUE[method] + genesets.AUCELL_FIXED_BYTES
    else:
        need = nnz * genesets.SCORE_BYTES_PER_VALUE[method]
    assert genesets._scoring_need(adaptor, method) == need > 0
    genes = [str(g) for g in adaptor.adata.var_names[:15]]
    r = await client.post(f"{API}/datasets/{did}/{route}", json={"gene_set": genes, **extra})
    assert r.status_code == 200, r.text
    assert [(n, label) for n, label in held if label.startswith(what)] == [(need, f"{what} on {did}")] or any(
        n == need and label.startswith(what) for n, label in held), held
    assert dataset_manager._reads == {}


@pytest.mark.parametrize("route,extra,method,what", SCORES)
async def test_scoring_that_cannot_fit_is_refused(client, dataset_manager, monkeypatch, route, extra,
                                                  method, what):
    from scview.api.v1 import genesets

    did = _register(dataset_manager, _processed(), "gs")
    adaptor = await dataset_manager.get_or_load_dataset(did)
    _budget(monkeypatch, free_gb=6.0)
    monkeypatch.setattr(genesets, "_scoring_need", lambda *_a: 30 * GB)
    genes = [str(g) for g in adaptor.adata.var_names[:15]]
    r = await client.post(f"{API}/datasets/{did}/{route}", json={"gene_set": genes, **extra})
    assert r.status_code == 507, r.text
    assert r.json()["detail"].startswith(what) and "30.0 GB" in r.json()["detail"]


def test_score_genes_estimate_adds_the_shifted_log_on_counts():
    """score_genes scores the shifted log of counts: that copy is counted (a float64 CSR; of
    counts stored by genes, the CSR conversion beside it), log values add nothing per value."""
    from types import SimpleNamespace

    from scview.api.v1 import genesets

    rng = np.random.default_rng(0)
    counts = sp.csr_matrix(rng.poisson(1.0, size=(200, 300)).astype(np.float32))
    logged = ad.AnnData(X=counts.copy())
    logged.X.data = np.log1p(logged.X.data) * 0.7
    base = genesets._scoring_need(SimpleNamespace(is_large=False, adata=logged), "score_genes")
    assert base == score_genes.in_memory_bytes(logged.X, False)
    denser = ad.AnnData(X=sp.csr_matrix(np.log1p(rng.poisson(3.0, size=(200, 300)).astype(np.float32)) * 0.7))
    assert denser.X.nnz > 1.5 * counts.nnz
    assert genesets._scoring_need(SimpleNamespace(is_large=False, adata=denser), "score_genes") == base

    def extra(M) -> float:
        adaptor = SimpleNamespace(is_large=False, adata=ad.AnnData(X=M))
        fixed = score_genes.shifted_log_bytes(sp.csr_matrix(M.shape, dtype=M.dtype))  # no stored value
        return (genesets._scoring_need(adaptor, "score_genes") - base) / score_genes.MARGIN - fixed

    nnz = counts.nnz
    assert extra(counts) == pytest.approx(nnz * 12, abs=2)  # float64 values + int32 indices
    assert extra(sp.csc_matrix(counts)) == pytest.approx(nnz * 20, abs=2)  # + the CSR conversion (4 + 4)
    assert extra(sp.csc_matrix(counts.astype(np.float64))) == pytest.approx(nnz * 12, abs=2)  # no cast copy
    wide = counts.copy()
    wide.indices, wide.indptr = wide.indices.astype(np.int64), wide.indptr.astype(np.int64)
    assert extra(wide) == pytest.approx(nnz * 16, abs=2)


def test_aucell_and_the_comparison_count_the_csr_made_of_a_matrix_stored_by_genes():
    """AUCell in memory on 185M float32 values: 2,121-2,126 MiB stored by rows (1,696-1,767 said),
    3,530-3,536 stored by genes (the same said); the comparison by genes 3,541-3,846 (3,562-3,711)."""
    from types import SimpleNamespace

    from scview.api.v1 import genesets

    rng = np.random.default_rng(0)
    counts = sp.csr_matrix(rng.poisson(1.0, size=(200, 300)).astype(np.float32))
    nnz, per = counts.nnz, genesets.SCORE_BYTES_PER_VALUE

    def need(M, method) -> int:
        return genesets._scoring_need(SimpleNamespace(is_large=False, adata=ad.AnnData(X=M)), method)

    assert per["aucell"] >= 13
    assert need(counts, "aucell") == nnz * per["aucell"] + genesets.AUCELL_FIXED_BYTES
    assert need(sp.csc_matrix(counts), "aucell") - need(counts, "aucell") == nnz * (4 + 4)
    assert need(sp.csc_matrix(counts), "compare") - need(counts, "compare") == nnz * (4 + 4)
    assert need(sp.csc_matrix(counts.astype(np.float64)), "compare") - need(counts, "compare") == nnz * (8 + 4)
    assert need(sp.csc_matrix(counts), "ssgsea") == need(counts, "ssgsea") == nnz * per["ssgsea"]
    # ranked: .raw when there is one, whatever X holds
    a = ad.AnnData(X=np.log1p(counts.toarray()) * 0.7)
    a.raw = ad.AnnData(X=counts)
    assert genesets._scoring_need(SimpleNamespace(is_large=False, adata=a), "aucell") == need(counts, "aucell")
