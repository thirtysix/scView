"""``POST /labels`` takes the cells as a bitmask too, and MCP ``set_labels`` sends one. QA round 12
(Velmeshev 2023, 709,372 cells): every set_labels of 88k-180k cells failed "Request body too large",
because the tool sent a list of indices (~8 bytes each) under the 512 KB JSON cap."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from mcp import Client

from scview.config import get_settings
from scview.mcp.server import SERVER

API = "/api/v1"
N = 120_000  # a list of these indices is ~800 KB: over the JSON cap


def _register(dm) -> str:
    rng = np.random.default_rng(0)
    a = ad.AnnData(sp.random(N, 4, density=0.3, format="csr", dtype=np.float32, random_state=rng))
    a.var_names = [f"G{i}" for i in range(4)]
    a.obs["stage"] = pd.Categorical(np.where(np.arange(N) < 100_000, "early", "late"))
    d = Path(dm.data_dir) / "uploads" / "big"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"id": "big", "name": "big", "status": "ready"}))
    a.write_h5ad(d / "data.h5ad")
    return "big"


def _mask(idx, n: int) -> str:
    bits = np.zeros(n, dtype=bool)
    bits[idx] = True
    return base64.b64encode(np.packbits(bits, bitorder="little").tobytes()).decode()


async def test_a_selection_over_the_json_cap_labels_as_a_bitmask(client, dataset_manager):
    did = _register(dataset_manager)
    idx = list(range(100_000))
    as_list = json.dumps({"column": "age_bin", "label": "early", "indices": idx, "new_column": True})
    assert len(as_list) > get_settings().MAX_JSON_BODY_KB * 1024  # the old body was refused
    r = await client.post(f"{API}/datasets/{did}/labels", json={
        "column": "age_bin", "label": "early", "n_cells": N, "bitmask": _mask(idx, N), "new_column": True})
    assert r.status_code == 200, r.text
    assert r.json()["n_cells"] == 100_000
    obs = (await dataset_manager.get_or_load_dataset(did)).adata.obs
    assert (obs["age_bin"] == "early").sum() == 100_000 and obs["age_bin"].iloc[100_000] != "early"


async def test_a_bitmask_for_another_cell_count_or_both_forms_is_refused(client, dataset_manager):
    did = _register(dataset_manager)
    url = f"{API}/datasets/{did}/labels"
    r = await client.post(url, json={"column": "x", "label": "a", "n_cells": N - 1, "bitmask": _mask([0], N - 1),
                                     "new_column": True})
    assert r.status_code == 400 and "made on" in r.json()["detail"]
    r = await client.post(url, json={"column": "x", "label": "a", "indices": [0], "n_cells": N,
                                     "bitmask": _mask([0], N), "new_column": True})
    assert r.status_code == 422
    r = await client.post(url, json={"column": "x", "label": "a", "new_column": True})
    assert r.status_code == 422


async def test_mcp_set_labels_labels_more_cells_than_a_list_could_carry(client, dataset_manager):
    """Through the SDK's client and the whole app (the JSON cap included), as an agent calls it."""
    did = _register(dataset_manager)
    async with Client(SERVER) as c:
        r = await c.call_tool("set_labels", {
            "dataset_id": did, "column": "age_bin", "label": "early", "new_column": True,
            "filter": {"op": "and", "items": [{"kind": "category", "column": "stage", "values": ["early"]}]}})
    text = "".join(getattr(b, "text", "") for b in r.content)
    assert not r.is_error, text
    assert json.loads(text)["n_labelled"] == 100_000
    obs = (await dataset_manager.get_or_load_dataset(did)).adata.obs
    assert (obs["age_bin"] == "early").sum() == 100_000
