"""Memory estimates made while a dataset's file is saved in place (v1.01 review).

``large_mode.write_file`` holds an exclusive lock on the derived file while it writes
(``_Journaled``). HDF5's own open of that file failed at once (errno 11), ``preflight.read_header``
reported the file as unknown, and every estimate made from that header came out near 0:
``working_copy.copy_bytes`` said 32 MiB for the read-in of the whole matrix, and the DE /
pseudobulk estimates said 0. A request that estimated a backed read-in beside a label save
(an agent firing set_labels and a score in parallel) then ran with almost nothing reserved.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import anndata_adaptor, large_mode, preflight, working_copy

API = "/api/v1"


def _counts(n: int = 400, g: int = 80) -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(rng.gamma(1.0, 1.0, g), (n, g)).astype(np.float32))
    a = ad.AnnData(X)
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["grp"] = pd.Categorical(np.array(["a", "b", "c"])[np.arange(n) % 3])
    a.raw = a.copy()
    return a


# Another process's lock is seen only through HDF5's own file locking (on in the image; the
# Roihu suite turns it off for Lustre).
hdf5_locking = pytest.mark.skipif(os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE",
                                  reason="HDF5 file locking is off")


def _backed_stub(path: Path) -> SimpleNamespace:
    """An adaptor as ``copy_bytes`` sees one: opened backed from ``path`` (no handle kept open)."""
    return SimpleNamespace(adata=SimpleNamespace(isbacked=True), h5ad_path=str(path))


@pytest.fixture()
def h5ad(tmp_path) -> Path:
    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    return p


def test_an_estimate_during_an_in_place_save_waits_for_it(h5ad, monkeypatch):
    stub = _backed_stub(h5ad)
    outside = working_copy.copy_bytes(stub)
    assert outside > working_copy.COPY_EXTRA  # the matrices are counted

    in_write, go_on = threading.Event(), threading.Event()

    def hook(stage):
        if stage == "writing":  # the file's lock is held from here to the commit
            in_write.set()
            assert go_on.wait(10)

    monkeypatch.setattr(large_mode, "_HOOK", hook)
    adata = ad.read_h5ad(h5ad)
    adata.obs["mine"] = pd.Categorical(["x"] * adata.n_obs)
    writer = threading.Thread(target=large_mode.write_file, args=(adata, h5ad))
    writer.start()
    assert in_write.wait(10)
    got: dict = {}
    estimate = threading.Thread(target=lambda: got.setdefault("copy", working_copy.copy_bytes(stub)))
    estimate.start()
    estimate.join(0.4)
    assert estimate.is_alive()  # waits for the save, not "unknown"
    go_on.set()
    writer.join(10)
    estimate.join(10)
    assert got["copy"] == outside
    assert "mine" in ad.read_h5ad(h5ad, backed="r").obs


@hdf5_locking
def test_an_estimate_beside_another_process_lock_waits_then_reads(h5ad):
    stub = _backed_stub(h5ad)
    outside = working_copy.copy_bytes(stub)
    raw = large_mode._Journaled(h5ad)  # a lock this process's writes did not mark (``wait_written``)
    threading.Timer(0.3, raw.close).start()
    t0 = time.monotonic()
    assert working_copy.copy_bytes(stub) == outside
    assert time.monotonic() - t0 >= 0.25


@hdf5_locking
def test_a_lock_held_past_the_wait_refuses_the_estimate(h5ad, monkeypatch):
    monkeypatch.setattr(preflight, "HEADER_WAIT_SECONDS", 0.3)
    raw = large_mode._Journaled(h5ad)
    try:
        with pytest.raises(preflight.HeaderBusy):
            working_copy.copy_bytes(_backed_stub(h5ad))
        with pytest.raises(preflight.HeaderBusy):
            preflight.read_header(h5ad)  # sniffing the format waits the same way
    finally:
        raw.close()
    assert preflight.read_header(h5ad, "h5ad").format == "h5ad"


def test_a_damaged_file_still_reads_as_unknown(tmp_path):
    p = tmp_path / "bad.h5ad"
    p.write_bytes(b"\x89HDF\r\n\x1a\nnot really")
    assert preflight.read_header(p, "h5ad").format == "unknown"


def test_estimates_do_not_turn_a_busy_header_into_zero(h5ad, monkeypatch):
    from scview.api.v1 import genesets, markers

    def busy(*_a, **_k):
        raise preflight.HeaderBusy(11, "saving")

    monkeypatch.setattr(working_copy, "copy_bytes", busy)
    adaptor = SimpleNamespace(adata=ad.read_h5ad(h5ad), h5ad_path=str(h5ad), is_large=False)
    with pytest.raises(preflight.HeaderBusy):
        markers._markers_read_need(adaptor, "grp")
    with pytest.raises(preflight.HeaderBusy):
        genesets._read_in_bytes(adaptor)
    with pytest.raises(preflight.HeaderBusy):
        genesets._scoring_need(adaptor, "score_genes")


async def test_a_request_whose_estimate_meets_a_busy_file_is_refused(client, dataset_manager, monkeypatch):
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    did = "ds"
    d = Path(dataset_manager.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    _counts().write_h5ad(d / "data.h5ad")
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert adaptor.adata.isbacked

    def busy(path):
        raise BlockingIOError(11, "Unable to synchronously open file (unable to lock file)")

    monkeypatch.setattr(preflight, "HEADER_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(preflight, "_read_h5ad", busy)
    r = await client.get(f"{API}/datasets/{did}/markers", params={"groupby_column": "grp", "format": "json"})
    assert r.status_code == 503, r.text
    assert "being saved" in r.json()["detail"]


@pytest.mark.parametrize("error", [ValueError("no header"), preflight.HeaderBusy(11, "saving")],
                         ids=["no_estimate", "busy"])
async def test_work_without_a_plan_reserves_its_read_in_or_is_refused(h5ad, monkeypatch, error):
    # Work without a run plan reserves the read-in alone: an estimate that fails is 0 as
    # before, a file being saved is passed on (a 503), never a NameError from the module.
    from scview.core import processing

    async def no_room(*_a, **_k):
        return None

    def fails(_adaptor):
        raise error

    monkeypatch.setattr(working_copy, "make_room", no_room)
    monkeypatch.setattr(working_copy, "copy_bytes", fails)
    reserved = []
    dm = SimpleNamespace(reserve_run=lambda did, n: reserved.append(n))
    stub = _backed_stub(h5ad)
    if isinstance(error, preflight.HeaderBusy):
        with pytest.raises(preflight.HeaderBusy):
            await processing._make_run_room(dm, "ds", stub, None)
    else:
        assert await processing._make_run_room(dm, "ds", stub, None) is stub
        assert reserved == []
