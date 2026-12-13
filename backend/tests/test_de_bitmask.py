"""A cell-level DE selection as n_cells + bitmask (v1.01): MCP differential_expression with column +
group or a filter sent every index, and a 121,261-cell group of the atlas passed the 512 KB JSON
cap ("Request body too large"). /de and /de/methods take the bitmask /labels takes since v0.96."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from tests.test_mcp import _call
from tests.test_mcp import msigdb_dir, test_settings  # noqa: F401 — fixtures

API = "/api/v1"
N = 200_000  # a 100,000-cell group: its indices are ~690 KB of JSON, past the 512 KB cap


def _big(dm, did: str = "debits") -> str:
    rng = np.random.default_rng(0)
    X = sp.random(N, 12, density=0.3, format="csr", random_state=1, dtype=np.float32)
    X.data = np.log1p(X.data * 5).astype(np.float32)
    group = np.where(np.arange(N) % 2 == 0, "A", "B")
    X = X.tolil()
    X[np.flatnonzero(group == "A"), 0] = 2.0  # G0 up in A
    a = ad.AnnData(X.tocsr(), obs=pd.DataFrame({"grp": pd.Categorical(group),
                                               "noise": rng.integers(0, 3, N).astype(str)},
                                              index=[f"c{i}" for i in range(N)]),
                   var=pd.DataFrame(index=[f"G{i}" for i in range(12)]))
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")
    return did


def _mask(idx: np.ndarray, n: int) -> str:
    bits = np.zeros(n, dtype=np.uint8)
    bits[idx] = 1
    return base64.b64encode(np.packbits(bits, bitorder="little").tobytes()).decode()


async def test_mcp_de_of_a_large_group_goes_as_a_bitmask(client, dataset_manager):
    did = _big(dataset_manager)
    r = await _call("differential_expression", {"dataset_id": did, "column": "grp", "group": "A"})
    assert r["result_id"] and r["n_up"] >= 1
    assert r["up"][0][0] == "G0"
    flt = {"op": "and", "items": [{"kind": "category", "column": "grp", "values": ["A"]}]}
    f = await _call("differential_expression", {"dataset_id": did, "filter": flt})
    assert f["up"][0] == r["up"][0]


async def test_de_route_takes_a_bitmask_with_the_same_answer_as_indices(client, dataset_manager):
    did = _big(dataset_manager, "debits2")
    idx = np.arange(0, N, 2)[:30_000]
    by_list = await client.post(f"{API}/datasets/{did}/de", json={"indices": idx.tolist()})
    by_mask = await client.post(f"{API}/datasets/{did}/de", json={"n_cells": N, "bitmask": _mask(idx, N)})
    assert by_list.status_code == by_mask.status_code == 200
    a, b = by_list.json(), by_mask.json()
    assert a["n_selected"] == b["n_selected"] == 30_000
    assert [(g["gene"], g["pval"]) for g in a["genes"]] == [(g["gene"], g["pval"]) for g in b["genes"]]
    methods = await client.post(f"{API}/datasets/{did}/de/methods", json={"n_cells": N, "bitmask": _mask(idx, N)})
    assert methods.status_code == 200
    # made on another number of cells, both or neither form: refused
    other = await client.post(f"{API}/datasets/{did}/de", json={"n_cells": N - 1, "bitmask": _mask(idx, N - 1)})
    assert other.status_code == 400 and "made on" in other.json()["detail"]
    both = await client.post(f"{API}/datasets/{did}/de", json={"indices": [1, 2], "n_cells": N,
                                                                "bitmask": _mask(idx, N)})
    assert both.status_code == 422
    assert (await client.post(f"{API}/datasets/{did}/de", json={"label": "x"})).status_code == 422
