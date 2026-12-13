"""TF / pathway activity of one source per cell without a whole-matrix float64 copy (v1.01).

The atlas check (647k cells, backed): colouring by STAT1 rose 16.4 GB against the 10.2 GB the route
held: ``M @ w`` with a float64 ``w`` casts a float32 M whole to float64 before the product."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pandas as pd
import scipy.sparse as sp

from scview.core import activity


def _model(n_cells: int = 40_000, n_genes: int = 400, density: float = 0.25) -> activity.CellModel:
    rng = np.random.default_rng(3)
    M = sp.random(n_cells, n_genes, density=density, format="csr", random_state=4, dtype=np.float32)
    M.data = np.log1p(M.data * 9).astype(np.float32)
    genes = [f"G{i}" for i in range(n_genes)]
    net = pd.DataFrame({"source": np.repeat(["S1", "S2"], 60),
                        "target": rng.choice(genes, 120, replace=False),
                        "weight": rng.choice([-1.0, 1.0], 120)})
    return activity.CellModel.build(M, genes, net)


def test_one_source_is_scored_in_blocks_with_the_same_scores(monkeypatch):
    model = _model()
    j = model.net.sources.index("S1")
    whole = np.asarray(model.M @ model.net.W[:, j].toarray()).reshape(-1, 1)
    expected = model._t(whole, slice(None), [j]).ravel().astype(np.float32)
    monkeypatch.setattr(activity, "VALUE_BLOCK", 1 << 18)  # 262k values: ~26 blocks here
    nnz = model.M.nnz
    tracemalloc.start()
    try:
        got = model.source("S1")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert np.array_equal(got, expected)  # bit for bit
    # The whole product cast the 4M stored values to float64 (32 MB); a block is 262k of them.
    assert peak < nnz * 8 / 4, (peak, nnz)
