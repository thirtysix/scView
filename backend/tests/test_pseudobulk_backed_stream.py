"""Pseudobulk DE on a backed dataset whose counts are on disk by rows sums them in spans of
rows (``pseudobulk.sum_rows``), as large mode does, instead of reading every compared cell in
first. QA round 12 (Velmeshev 2023, 709,372 cells, opened backed at 16 GB): female vs male
within 537,452 neural cells read them all in and was OOM-killed twice; the read rose 22.8 GB,
summing in spans 0.8 GB, the same genes and p values.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.api.v1 import de as de_api
from scview.core import anndata_adaptor, preflight, working_copy

API = "/api/v1"


def _cellxgene_like(n: int = 600, g: int = 60, seed: int = 0) -> ad.AnnData:
    """Counts in .raw (CSR), log values in X, no counts layer: a CELLxGENE Discover file."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rng.gamma(1.0, 1.0, g), (n, g)).astype(np.float32)
    sex = np.where(np.arange(n) % 2 == 0, "female", "male")
    ctype = np.where(np.arange(n) % 5 == 0, "glia", "neuron")
    counts[sex == "female", :6] *= 3
    raw = sp.csr_matrix(counts)
    log = raw.copy()
    log.data = np.log1p(log.data)
    a = ad.AnnData(log)
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["sex"] = pd.Categorical(sex)
    a.obs["cell_type"] = pd.Categorical(ctype)
    a.obs["donor_id"] = pd.Categorical([f"d{i % 10}" for i in range(n)])
    a.obs["age_bin"] = pd.Categorical(["young" if (i % 10) < 5 else "old" for i in range(n)])
    a.raw = ad.AnnData(raw, obs=a.obs[[]], var=a.var[[]])
    return a


def _register(data_dir: Path, did: str, adata: ad.AnnData) -> None:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": f"{did} name", "status": "ready"}))
    adata.write_h5ad(d / "data.h5ad")


BODY = {"split_by": "sex", "group_a": "female", "group_b": "male", "within_column": "cell_type",
        "within_value": "neuron", "method": "pseudobulk", "replicate_key": "donor_id",
        "covariates": ["age_bin"]}


def _rows(r) -> list:
    return [(x["gene"], x["logfoldchange"], x["pval"], x["pval_adj"]) for x in r.json()["genes"]]


async def test_backed_pseudobulk_never_reads_the_compared_cells_in(client, dataset_manager, tmp_data_dir,
                                                                    monkeypatch):
    _register(Path(tmp_data_dir), "x", _cellxgene_like())
    mem = await client.post(f"{API}/datasets/x/de/compare", json=BODY)
    assert mem.status_code == 200, mem.text
    dataset_manager.evict("x")

    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)

    def no_read_in(*_a, **_k):
        raise AssertionError("pseudobulk read the compared cells in")

    monkeypatch.setattr(working_copy, "read_rows", no_read_in)
    streamed = await client.post(f"{API}/datasets/x/de/compare", json=BODY)
    assert streamed.status_code == 200, streamed.text
    assert (await dataset_manager.get_or_load_dataset("x")).adata.isbacked
    got, want = _rows(streamed), _rows(mem)
    assert [r[0] for r in got] == [r[0] for r in want]
    np.testing.assert_allclose([r[1:] for r in got], [r[1:] for r in want], rtol=1e-9, atol=1e-12)
    assert streamed.json().get("transcriptome_size") == mem.json().get("transcriptome_size")


async def test_the_streamed_estimate_is_one_span_not_the_compared_cells(dataset_manager, tmp_data_dir,
                                                                        monkeypatch):
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    monkeypatch.setattr("scview.core.pseudobulk.SUM_ROW_BLOCK", 50)
    _register(Path(tmp_data_dir), "x", _cellxgene_like(n=2000))
    adaptor = await dataset_manager.get_or_load_dataset("x")
    adata = adaptor.adata
    assert adata.isbacked and de_api._streamed_counts(adata) == "raw/X"
    keep = (adata.obs["cell_type"] == "neuron").to_numpy()
    need = de_api._counts_bytes(adaptor, keep, "donor_id")
    every_row = working_copy.rows_bytes(adaptor, ["raw/X"], int(keep.sum()))
    span = working_copy.rows_bytes(adaptor, ["raw/X"], 50)
    reads = need - preflight.DE_FIXED - de_api.PB_STREAM_EXTRA  # the fixed parts aside (> this toy file)
    assert reads < every_row and reads >= 2 * span


@pytest.mark.parametrize("kind", ["layer", "x_csc"])
async def test_counts_not_streamable_keep_the_read_in(dataset_manager, tmp_data_dir, monkeypatch, kind):
    """A counts layer is read with the dataset; a CSC on disk reads all of it for any rows."""
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    a = _cellxgene_like()
    if kind == "layer":
        a.layers["counts"] = a.raw.X.copy()
        a.raw = None
    else:
        a.X = sp.csc_matrix(a.raw.X)
        a.raw = None
    _register(Path(tmp_data_dir), "x", a)
    adata = (await dataset_manager.get_or_load_dataset("x")).adata
    assert adata.isbacked
    assert de_api._streamed_counts(adata) is None
