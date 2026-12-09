"""A backed dataset's read-in refused: said at once, with what it costs and what works instead (v0.92).

QA round 10 (100,064 x 28,523, backed at 6 GB): markers of the author labels and every gene-set
score were 507 after 13-15 s, "needs about 4.3 GB at its peak; scView has 4.3 GB free", with
nothing saying that reading the dataset in was the cost or that large mode does the work.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from scview.api.v1 import markers as markers_api
from scview.core import memory_budget, preflight
from tests.test_working_copy import _register

API = "/api/v1"
GB = 1024**3


@pytest.fixture()
def tight(monkeypatch, backed):  # noqa: ARG001 - every file opens backed
    monkeypatch.setattr(memory_budget, "read_budget",
                        lambda *a, **k: memory_budget.MemoryBudget(6 * GB, int(1.5 * GB), True, "container limit"))
    monkeypatch.setattr(memory_budget, "release_memory", lambda: None)
    monkeypatch.setattr(preflight, "backed_bytes", lambda h: int(4.8 * GB))


from tests.test_working_copy import _copy_is_the_matrices, backed  # noqa: E402,F401 - the fixtures


async def test_markers_of_a_backed_dataset_say_the_read_in_is_the_cost(client, dataset_manager, tight):
    did = _register(Path(dataset_manager.data_dir))
    t0 = time.monotonic()
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 507, r.text
    assert time.monotonic() - t0 < 5  # nothing could free memory: no 10 s wait first
    text = r.json()["detail"]
    assert text.startswith("Marker genes for 'grp' on big needs about ")
    assert "Most of that is reading the dataset into memory (4.8 GB)" in text
    assert markers_api.MARKERS_INSTEAD in text
    assert "GB free of its 6.0 GB limit" in text


async def test_scoring_a_backed_dataset_is_no_longer_refused_for_its_read_in(client, dataset_manager, tight):
    did = _register(Path(dataset_manager.data_dir))
    for method in ("score_genes", "aucell"):
        r = await client.post(f"{API}/datasets/{did}/genesets/score",
                              json={"gene_set": ["G5", "G6", "G7"], "method": method})
        assert r.status_code == 200, (method, r.text)
