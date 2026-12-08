"""The preflight of a dataset opened backed because it did not fit in memory, from a file
under the 2 GB backed size. QA round 11 (PSC liver, 1.26 GB file, opened backed at 6 GB):
the header said "not backed" (``read_header`` sets it by the file's size), so the
preflight took the dataset's X as held now (4.5 GB) and a neighbours + clustering run
that rose 1-2 GB read "no more memory than this dataset holds now"."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scview.core import preflight


def _register(dm, did: str = "d") -> Path:
    rng = np.random.default_rng(0)
    n, g = 600, 400
    a = ad.AnnData(sp.random(n, g, density=0.3, format="csr", dtype=np.float32, random_state=rng))
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["sample"] = pd.Categorical([f"s{i % 2}" for i in range(n)])
    a.obsm["X_umap"] = rng.normal(size=(n, 2)).astype(np.float32)
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")
    return d / "data.h5ad"


def _backed_held(path) -> int:
    h = preflight.read_header(path, "h5ad")
    h.backed = True  # X stays on disk
    return preflight.resident_bytes(h)


async def _open_backed(dm, monkeypatch, did: str) -> None:
    async def backed(*a, **k):
        return True  # as ``_make_memory_room`` decides when the in-memory open does not fit

    monkeypatch.setattr(dm, "_make_memory_room", backed)
    adaptor = await dm.get_or_load_dataset(did)
    assert adaptor.adata.isbacked


async def test_a_small_file_opened_backed_holds_no_x_in_the_estimate(dataset_manager, monkeypatch):
    path = _register(dataset_manager)
    assert not preflight.read_header(path, "h5ad").backed  # by size: the case of the bug
    await _open_backed(dataset_manager, monkeypatch, "d")
    held = _backed_held(path)
    assert held < preflight.resident_bytes(preflight.read_header(path, "h5ad"))

    steps = ["normalization", "log_transform", "highly_variable_genes", "pca"]
    out = preflight.dataset_preflight(dataset_manager, "d", steps, {})
    assert out["header"]["backed"] is True
    v = out.get("in_memory_estimate", out)["verdict"]
    now = dict((b["label"], b["bytes"]) for b in v["breakdown"])["This dataset now"]
    assert now == held
    assert v["need_bytes"] == v["peak_bytes"] - held  # the matrices read in are needed, not held


async def test_a_light_run_on_it_needs_the_graph_and_clustering(dataset_manager, monkeypatch):
    path = _register(dataset_manager)
    await _open_backed(dataset_manager, monkeypatch, "d")
    out = preflight.dataset_preflight(dataset_manager, "d", ["neighbors", "clustering"],
                                      {"neighbors_use_rep": "X_umap"})
    assert out["mode"]["light"]
    v = out["verdict"]
    held = _backed_held(path)
    assert v["need_bytes"] == v["peak_bytes"] - held > 0
    assert "more than now" in v["sentence"]


async def test_another_dataset_open_backed_counts_without_its_x(dataset_manager, monkeypatch):
    """``cached_others`` (what closing the others would free) had the same header."""
    path = _register(dataset_manager, "other")
    await _open_backed(dataset_manager, monkeypatch, "other")
    assert preflight.cached_others(dataset_manager, "d").bytes == _backed_held(path)
