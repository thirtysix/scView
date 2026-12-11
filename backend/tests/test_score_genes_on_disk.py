"""score_genes on a dataset opened backed, from its file a block at a time (v0.92).

QA round 10: on a backed 100,064 x 28,523 dataset at 6 GB every gene-set score was refused
(507, "needs about 4.3 GB"): the endpoint read the whole dataset in to score 20 genes. Scored
from the file instead (``score_genes.score_on_disk``), the scores are the in-memory ones bit
for bit, for every matrix ``activity.lognorm_source`` can pick, stored by rows (CSR), by genes
(CSC: columns read, never rows) or dense.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from scview.api.v1 import genesets
from scview.core import anndata_adaptor, score_genes as sg, working_copy
from scview.core.anndata_adaptor import AnnDataAdaptor
from tests import test_backed_lognorm as tbl
from tests.test_backed_lognorm import LAYOUTS, _register

SET = ["G6", "G9", "G17", "G30", "g33", "G90", "NOT_A_GENE"]  # g33: matched ignoring case


def _layout(kind: str) -> ad.AnnData:
    """``test_backed_lognorm``'s layouts on 160 genes (its 50, cut to 35 in X, bin every gene
    alone: no control genes to draw)."""
    a = tbl._counts(g=160)
    if kind == "raw_counts_more_genes":  # .raw holds more genes than X (an HVG subset)
        out = tbl._scaled_x(a)[:, 5:140].copy()
        out.raw = a
        return out
    real = tbl._counts
    tbl._counts = lambda: a
    try:
        return tbl._layout(kind)
    finally:
        tbl._counts = real

API = "/api/v1"


def _as_csc(a: ad.AnnData) -> ad.AnnData:
    """The same dataset with its sparse matrices stored by genes (an older or converted file)."""
    if sp.issparse(a.X):
        a.X = sp.csc_matrix(a.X)
    if a.raw is not None and sp.issparse(a.raw.X):
        raw = a.raw.to_adata()
        raw.X = sp.csc_matrix(raw.X)
        a.raw = raw
    return a


CASES = [(k, False) for k in LAYOUTS] + [(k, True) for k in LAYOUTS if "dense" not in k]


def _pair(tmp_path: Path, monkeypatch, kind: str, csc: bool):
    a = _layout(kind)
    if csc:
        a = _as_csc(a)
    path = tmp_path / "d.h5ad"
    a.write_h5ad(path)
    mem = ad.read_h5ad(path)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    backed = AnnDataAdaptor(str(path)).adata
    assert backed.isbacked
    return mem, backed


@pytest.mark.parametrize("kind, csc", CASES)
def test_scores_from_disk_equal_the_in_memory_ones_bitwise(tmp_path, monkeypatch, kind, csc):
    mem, backed = _pair(tmp_path, monkeypatch, kind, csc)
    gene_set = SET
    found, _ = genesets._match(mem.var_names, gene_set)
    expected = genesets._score_genes(mem, found, gene_set, "s")
    monkeypatch.setattr(sg, "DISK_BLOCK_VALUES", 500)  # many blocks, never one
    monkeypatch.setattr(sg, "NAN_CHECK_SPAN", 333)
    got = genesets._score_genes_backed(backed, found, gene_set)
    assert got is not None
    np.testing.assert_array_equal(got[0], expected[0])
    assert got[0].dtype == expected[0].dtype == np.float64
    assert got[1:] == expected[1:]


@pytest.mark.parametrize("csc", [False, True])
def test_csc_rows_are_never_read_and_nothing_is_read_whole(tmp_path, monkeypatch, csc):
    mem, backed = _pair(tmp_path, monkeypatch, "raw_counts_more_genes", csc)
    monkeypatch.setattr(working_copy, "read_matrix", lambda M: pytest.fail("read whole"))
    monkeypatch.setattr(sg, "DISK_BLOCK_VALUES", 700)
    if csc:
        from anndata._core.sparse_dataset import _CSCDataset

        real = _CSCDataset.__getitem__

        def columns_only(self, index):
            row = index[0] if isinstance(index, tuple) else index
            if not (isinstance(row, slice) and row == slice(None)):
                pytest.fail(f"rows of a CSC read: {row!r}")
            return real(self, index)

        monkeypatch.setattr(_CSCDataset, "__getitem__", columns_only)
    found, _ = genesets._match(backed.raw.var_names, SET)
    assert genesets._score_genes_backed(backed, found, SET) is not None


@pytest.mark.parametrize("csc", [False, True])
def test_a_small_block_size_gives_many_blocks(tmp_path, monkeypatch, csc):
    """The block size was a default argument of ``_OnDisk``, fixed at import: the tests here
    that set a small one ran a single block."""
    from scview.core.activity import lognorm_source

    _, backed = _pair(tmp_path, monkeypatch, "x_log", csc)
    monkeypatch.setattr(sg, "DISK_BLOCK_VALUES", 500)
    disk = sg._OnDisk(lognorm_source(backed))
    assert sum(1 for _ in (disk._column_spans() if csc else disk.row_blocks())) > 3


def test_log_values_stored_by_genes_are_added_up_a_few_columns_at_a_time(tmp_path, monkeypatch):
    """The set's columns and its control genes' were read whole and handed to scanpy (the read
    and two copies: 16 B per stored value of them, 246 MiB for 500 genes of 89,637 cells)."""
    from anndata._core.sparse_dataset import _CSCDataset

    from scview.core.activity import lognorm_source

    mem, backed = _pair(tmp_path, monkeypatch, "raw_log", True)
    genes = [str(g) for g in backed.raw.var_names[5:65]]
    expected = genesets._score_genes(mem, genes, genes, "s")
    choice = lognorm_source(backed)
    sg.disk_means(backed, choice)  # the genes' means pass reads spans of columns: not counted
    monkeypatch.setattr(sg, "DISK_BLOCK_VALUES", 900)
    read: list[int] = []
    real = _CSCDataset.__getitem__

    def spy(self, index):
        out = real(self, index)
        if isinstance(index, tuple) and not isinstance(index[1], slice):
            read.append(int(out.nnz))
        return out

    monkeypatch.setattr(_CSCDataset, "__getitem__", spy)
    got = genesets._score_genes_backed(backed, genes, genes)
    np.testing.assert_array_equal(got[0], expected[0])
    largest = int(np.diff(sp.csc_matrix(mem.raw.X).indptr).max())
    assert len(read) > 4 and max(read) <= max(900, largest)


def test_gene_means_are_kept_for_the_next_set(tmp_path, monkeypatch):
    _, backed = _pair(tmp_path, monkeypatch, "x_log", False)
    calls = []
    real = sg._OnDisk.gene_means
    monkeypatch.setattr(sg._OnDisk, "gene_means", lambda self: (calls.append(1), real(self))[1])
    for genes in (["G1", "G2"], ["G5", "G6", "G7"]):
        assert genesets._score_genes_backed(backed, genes, genes) is not None
    assert calls == [1]


def test_a_nan_on_disk_reads_the_dataset_in(tmp_path, monkeypatch):
    a = tbl._lognorm(tbl._counts(n=1300, g=160))
    a.X.data[-3] = np.nan  # past the first 1,000 cells, which judge the matrix
    path = tmp_path / "d.h5ad"
    a.write_h5ad(path)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    backed = AnnDataAdaptor(str(path)).adata
    assert genesets._score_genes_backed(backed, ["G1", "G2"], ["G1", "G2"]) is None


@pytest.mark.parametrize("csc", [False, True])
async def test_the_endpoint_scores_a_backed_dataset_without_reading_it_in(client, dataset_manager, monkeypatch,
                                                                          csc):
    a = _layout("raw_log")
    if csc:
        a = _as_csc(a)
    did = _register(dataset_manager, a, "big")
    mem = await client.post(f"{API}/datasets/{did}/genesets/score", json={"gene_set": SET, "score_name": "s"})
    assert mem.status_code == 200, mem.text
    dataset_manager.evict(did)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    copy = working_copy.copy_bytes(adaptor)
    held: list[int] = []
    real = dataset_manager.hold_read

    def spy(ids, need, *x, **k):
        held.append(need)
        return real(ids, need, *x, **k)

    monkeypatch.setattr(dataset_manager, "hold_read", spy)
    r = await client.post(f"{API}/datasets/{did}/genesets/score", json={"gene_set": SET, "score_name": "s"})
    assert r.status_code == 200, r.text
    assert r.json()["scores"] == mem.json()["scores"]  # the same floats, to the last bit
    assert {k: v for k, v in r.json().items() if k != "scores"} == {k: v for k, v in mem.json().items()
                                                                    if k != "scores"}
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked  # never read in
    assert held and copy > 0


async def _open_backed(dataset_manager, monkeypatch, a: ad.AnnData):
    did = _register(dataset_manager, a, "big")
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    return did, adaptor.adata


def _held(monkeypatch, dataset_manager) -> list[int]:
    held: list[int] = []
    real = dataset_manager.hold_read

    def spy(ids, need, *x, **k):
        if need:
            held.append(need)
        return real(ids, need, *x, **k)

    monkeypatch.setattr(dataset_manager, "hold_read", spy)
    return held


async def test_a_backed_request_judges_its_matrices_once(client, dataset_manager, monkeypatch):
    """Telling counts from log values reads the first 2,000 cells of each matrix (53-55 MiB a call
    on a 89,637-cell file): the route did it for its estimate and again to score."""
    from scview.core import activity

    did, _ = await _open_backed(dataset_manager, monkeypatch, _layout("raw_log"))
    calls = []
    real = activity.lognorm_source
    monkeypatch.setattr(activity, "lognorm_source", lambda adata: (calls.append(1), real(adata))[1])
    r = await client.post(f"{API}/datasets/{did}/genesets/score", json={"gene_set": SET, "score_name": "s"})
    assert r.status_code == 200, r.text
    assert calls == [1]


async def test_counts_stored_by_genes_take_the_genes_means_first(client, dataset_manager, monkeypatch):
    """Their set's and control genes' columns are read whole, and which genes the controls are
    is known once the genes' means are: the means pass is held by itself, then the score at
    what those columns hold (305 MiB was said for 362-409 on 185M values, whatever the set)."""
    from scview.core.activity import lognorm_source

    a = _as_csc(_layout("x_counts"))
    mem = genesets._score_genes(a, *genesets._match(a.var_names, SET)[:1], SET, "s")
    did, backed = await _open_backed(dataset_manager, monkeypatch, a)
    choice = lognorm_source(backed)
    assert choice.counts and sg.means_first(backed, choice)
    first = sg.on_disk_bytes(backed, choice, mem[1])
    held = _held(monkeypatch, dataset_manager)
    body = {"gene_set": SET, "score_name": "s"}
    r = await client.post(f"{API}/datasets/{did}/genesets/score", json=body)
    assert r.status_code == 200, r.text
    np.testing.assert_array_equal(np.asarray(r.json()["scores"]), mem[0])
    assert not sg.means_first(backed, choice)
    assert held == [first, sg.on_disk_bytes(backed, choice, mem[1])]
    r = await client.post(f"{API}/datasets/{did}/genesets/score", json=body)
    assert r.status_code == 200 and len(held) == 3  # the means are kept: one hold
    assert dataset_manager._reads == {}

    # the columns' term: the stored values of the set's columns or of its controls', the larger
    _, genes, control = sg.score_on_disk(backed, choice, mem[1])
    per_gene = dict(zip(a.var_names, np.diff(sp.csc_matrix(a.X).indptr)))
    most = max(sum(per_gene[g] for g in genes), sum(per_gene[g] for g in control))
    assert sg._column_values(backed, choice, mem[1], 50, 25) == most > 0
    sizes = []
    for values in (10_000_000, 11_000_000):  # as read (4 + 4), their float64 log (8 + 4), the cells' scales (8)
        monkeypatch.setattr(sg, "_column_values", lambda *_a, v=values: v)
        sizes.append(sg.on_disk_bytes(backed, choice, mem[1]))
    assert sizes[1] - sizes[0] == pytest.approx(sg.MARGIN * 1_000_000 * (8 + 12 + 8), abs=2)


@pytest.mark.parametrize("csc", [False, True])
async def test_aucell_ranks_a_backed_dataset_stored_by_cells_from_its_file(client, dataset_manager, monkeypatch,
                                                                         csc):
    """By cells (CSR): ranked a block of cells at a time; by genes (CSC): the ranked matrix read
    once and kept by rows while ranking (any rows of it read all of it). Neither reads the
    dataset in (CSC did before 0.96: PSC liver +6.4 GB, killed at 6 GB); the room held = the
    rankings' estimate."""
    a = _layout("raw_log")
    if csc:
        a = _as_csc(a)
    did = _register(dataset_manager, a, "big")
    body = {"gene_set": SET, "method": "aucell"}
    mem = await client.post(f"{API}/datasets/{did}/genesets/score", json=body)
    assert mem.status_code == 200, mem.text
    dataset_manager.evict(did)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    await dataset_manager.get_or_load_dataset(did)  # opened backed
    held: list[int] = []
    real = dataset_manager.hold_read
    monkeypatch.setattr(dataset_manager, "hold_read", lambda ids, need, *x, **k: (held.append(need),
                                                                                 real(ids, need, *x, **k))[1])
    r = await client.post(f"{API}/datasets/{did}/genesets/score", json=body)
    assert r.status_code == 200, r.text
    assert r.json() == mem.json()
    assert (await dataset_manager.get_or_load_dataset(did)).adata.isbacked  # never read in
    from scview.core import aucell

    expected = aucell.ranking_bytes(a.n_obs, a.raw.n_vars, int(a.raw.X.nnz), csc=csc)
    assert max(held) >= expected > 0
