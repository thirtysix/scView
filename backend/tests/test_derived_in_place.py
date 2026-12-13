"""Label edits saved into the derived file in place (``obs_writes._save_in_place``).

QA round 13 (647,366-cell atlas, opened from disk): every label edit, rename or category
order copied the whole derived file (7.1 GB then, 4.2 GB in 1.0.0: 15-18 s) and then dropped
and opened the dataset again. Once a dataset's derived file is the one it was opened from, a
save of obs / uns (/ obsm / obsp / var) is written into it where it is, behind large mode's
rollback journal, and a backed dataset keeps its open adaptor.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import anndata_adaptor, category_order, large_mode, obs_writes
from scview.core.anndata_adaptor import AnnDataAdaptor
from scview.core.obs_writes import save_edit, uns_snapshot

API = "/api/v1"


def _counts(n: int = 300, g: int = 60) -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(rng.gamma(1.0, 1.0, g), (n, g)).astype(np.float32))
    a = ad.AnnData(X)
    a.var_names = [f"G{i}" for i in range(g)]
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obs["grp"] = pd.Categorical(np.array(["a", "b", "c"])[np.arange(n) % 3])
    a.raw = a.copy()
    return a


def _register(data_dir: Path, did: str = "ds") -> str:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    _counts().write_h5ad(d / "data.h5ad")
    return did


@pytest.fixture()
def backed(monkeypatch):
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)


def _x_offset(path: str) -> int:
    with h5py.File(path, "r") as f:
        return f["X"]["data"].id.get_offset()


async def _label(client, did, column, label, cells, new):
    r = await client.post(f"{API}/datasets/{did}/labels",
                          json={"column": column, "label": label, "indices": cells, "new_column": new})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("on_disk", [True, False], ids=["backed", "in_memory"])
async def test_saves_after_the_first_are_written_into_the_derived_file(client, dataset_manager, monkeypatch,
                                                                        on_disk):
    if on_disk:
        monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    did = _register(Path(dataset_manager.data_dir))
    await _label(client, did, "mine", "picked", [0, 1, 2], True)  # the first save makes the derived file
    adaptor = dataset_manager.get_dataset(did)
    path = adaptor.h5ad_path
    assert "/derived/" in path and adaptor.adata.isbacked is on_disk
    inode, x_at = os.stat(path).st_ino, _x_offset(path)

    def no_copy(*_a, **_k):
        raise AssertionError("the file was copied")

    monkeypatch.setattr(obs_writes, "write_derived", no_copy)
    await _label(client, did, "mine", "other", [3, 4], False)
    await _label(client, did, "lineage", "T/NK", [5], True)  # a label holding "/"
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/rename", json={"old": "a", "new": "A"})
    assert r.status_code == 200, r.text
    r = await client.post(f"{API}/datasets/{did}/metadata/grp/order", json={"order": ["c", "b", "A"]})
    assert r.status_code == 200, r.text
    assert dataset_manager.get_dataset(did) is adaptor  # kept: nothing opened again
    assert adaptor.adata.isbacked is on_disk
    assert os.stat(path).st_ino == inode and _x_offset(path) == x_at  # the same file, X where it was
    assert not large_mode.journal_path(path).exists()
    # The library sees the new column at once, and the open dataset still reads its matrix.
    r = await client.get(f"{API}/datasets/{did}/metadata")
    cols = {c["name"]: c for c in r.json()}
    assert set(cols["mine"]["values"]) == {"Unassigned", "picked", "other"}
    assert "T/NK" in cols["lineage"]["values"] and cols["grp"]["values"] == ["c", "b", "A"]
    assert adaptor.adata.X[:2].shape == (2, 60)
    # Opened again from the file: every edit is there, the order's colours too.
    dataset_manager.evict(did)
    again = await dataset_manager.get_or_load_dataset(did)
    obs = again.adata.obs
    assert list(obs["mine"].astype(str)[:6]) == ["picked"] * 3 + ["other"] * 2 + ["Unassigned"]
    assert obs["lineage"].astype(str).iloc[5] == "T/NK"
    assert list(obs["grp"].cat.categories) == ["c", "b", "A"]
    assert list(category_order.color_slots(again.adata, "grp")) == list(cols["grp"]["color_slots"])
    want = _counts()
    saved = ad.read_h5ad(again.h5ad_path)
    assert (saved.X != want.X).nnz == 0 and (saved.raw.X != want.X).nnz == 0


async def test_a_save_while_another_request_reads_the_file_copies_it(client, dataset_manager, backed, monkeypatch):
    # A matrix taken from the backed file stops working when the file closes: with another
    # reader the save does not wait for ever, it copies the file as before.
    monkeypatch.setattr(anndata_adaptor, "IN_PLACE_WAIT_SECONDS", 0.2)
    did = _register(Path(dataset_manager.data_dir))
    await _label(client, did, "mine", "picked", [0], True)
    adaptor = dataset_manager.get_dataset(did)
    X = adaptor.adata.X  # the reader's matrix, from the open file
    unpin = adaptor.pin()  # another request reading it
    inode = os.stat(adaptor.h5ad_path).st_ino
    try:
        await _label(client, did, "mine", "other", [1], False)
        assert X[:3].shape == (3, 60)  # still readable
    finally:
        unpin()
    new = dataset_manager.get_dataset(did)
    assert new is not adaptor and os.stat(new.h5ad_path).st_ino != inode  # copied and opened again
    assert list(new.adata.obs["mine"].astype(str)[:2]) == ["picked", "other"]


async def test_a_save_while_the_file_is_open_elsewhere_copies_it(client, dataset_manager, backed):
    # HDF5 shares one cache between the handles of a file in a process: a header read left
    # open across an in-place write would read the old structures afterwards.
    did = _register(Path(dataset_manager.data_dir))
    await _label(client, did, "mine", "picked", [0], True)
    path = dataset_manager.get_dataset(did).h5ad_path
    inode = os.stat(path).st_ino
    with h5py.File(path, "r") as f:
        assert obs_writes._open_elsewhere(path)
        await _label(client, did, "mine", "other", [1], False)
        assert f["X"]["data"][:3].shape == (3,)
    adaptor = dataset_manager.get_dataset(did)
    assert os.stat(adaptor.h5ad_path).st_ino != inode
    inode = os.stat(path).st_ino
    await _label(client, did, "mine", "third", [2], False)  # nothing else open now: in place
    assert dataset_manager.get_dataset(did) is adaptor and os.stat(path).st_ino == inode
    assert list(adaptor.adata.obs["mine"].astype(str)[:3]) == ["picked", "other", "third"]


async def test_a_save_while_the_file_is_being_downloaded_copies_it(client, dataset_manager, backed):
    # A download streams the file from an open descriptor: written in place meanwhile, it
    # would send bytes from before and after the save. The copy leaves it the old file.
    did = _register(Path(dataset_manager.data_dir))
    await _label(client, did, "mine", "picked", [0], True)
    path = dataset_manager.get_dataset(did).h5ad_path
    inode = os.stat(path).st_ino
    with open(path, "rb") as stream:
        head = stream.read(1024)
        assert obs_writes._open_elsewhere(path)
        await _label(client, did, "mine", "other", [1], False)
        assert os.fstat(stream.fileno()).st_ino == inode and stream.read(1024)
    assert head.startswith(b"\x89HDF") and os.stat(path).st_ino != inode


def test_requests_wait_for_the_file_while_a_save_has_it_closed(tmp_path, backed):
    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    adaptor = AnnDataAdaptor(str(p))
    adaptor.adata  # noqa: B018 - open it
    got, started = [], threading.Event()

    def reader():
        started.set()
        got.append(adaptor.adata.X[:2].shape)

    with adaptor.closed_for_write(wait=1) as closed:
        assert closed and not adaptor.adata.file.is_open
        t = threading.Thread(target=reader)
        t.start()
        started.wait(5)
        t.join(0.3)
        assert t.is_alive() and not got  # waiting for the file
    t.join(5)
    assert got == [(2, 60)] and adaptor.adata.file.is_open
    adaptor.close()


def test_other_readers_hold_the_file_open(tmp_path, backed):
    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    adaptor = AnnDataAdaptor(str(p))
    adaptor.adata  # noqa: B018
    unpin = adaptor.pin()
    with adaptor.closed_for_write(wait=0.1) as closed:
        assert closed is False and adaptor.adata.file.is_open
    unpin()
    with adaptor.closed_for_write(wait=0.1) as closed:
        assert closed is True
    assert adaptor.adata.file.is_open
    adaptor.close()


def test_pins_of_the_current_request_are_its_own(tmp_path, backed):
    from scview.core import request_pins

    p = tmp_path / "d.h5ad"
    _counts().write_h5ad(p)
    adaptor = AnnDataAdaptor(str(p))
    adaptor.adata  # noqa: B018
    with request_pins.scope():
        request_pins.hold(adaptor)
        mine = adaptor.pin()  # a route's own (working_copy.reading)
        assert adaptor.other_readers() == 0
        release = request_pins.keep()  # work that outlives the request: another reader
        assert adaptor.other_readers() == 1
        with request_pins.scope():  # another request
            assert adaptor.other_readers() == 3
        release()
        mine()
    assert adaptor.other_readers() == 0
    adaptor.close()


def _derived(tmp_path: Path) -> Path:
    p = tmp_path / "derived" / "ds" / "d.h5ad"
    p.parent.mkdir(parents=True)
    _counts().write_h5ad(p)
    return p


@pytest.mark.parametrize("why, setup", [
    ("a file from anndata < 0.8", "old"),
    ("large unread uns entries to leave out", "unread"),
    ("first save beside another file", "elsewhere"),
    ("no snapshot of uns", "nosnap"),
])
def test_what_is_still_saved_by_a_copy(tmp_path, backed, monkeypatch, why, setup):
    p = _derived(tmp_path)
    if setup == "old":
        with h5py.File(p, "a") as f:
            del f.attrs["encoding-type"]
    if setup == "unread":
        from scview.core import uns_left_out

        a = ad.read_h5ad(p)
        a.uns["huge"] = np.zeros(200_000)  # 1.6 MB, over the lowered bar below
        a.write_h5ad(p)
        monkeypatch.setattr(uns_left_out, "MIN_BYTES", 1_000_000)
    adaptor = AnnDataAdaptor(str(p))
    target = str(tmp_path / "other.h5ad") if setup == "elsewhere" else str(p)
    if setup == "elsewhere":
        _counts().write_h5ad(target)
    before = None if setup == "nosnap" else uns_snapshot(adaptor.adata)
    assert obs_writes._in_place_file(adaptor, adaptor.adata, target, before) == why
    adaptor.close()


_CHILD = textwrap.dedent("""
    import os, signal, sys
    import pandas as pd
    from scview.core import anndata_adaptor, category_order, large_mode, obs_writes
    from scview.core.anndata_adaptor import AnnDataAdaptor

    anndata_adaptor.BACKED_MIN_BYTES = 0
    path, stage = sys.argv[1], sys.argv[2]
    adaptor = AnnDataAdaptor(path)
    adata = adaptor.adata
    before = obs_writes.uns_snapshot(adata)
    adata.obs["edited"] = pd.Categorical(adata.obs["grp"].astype(str) + "_new")
    adata.obs["grp"] = adata.obs["grp"].cat.rename_categories({"a": "A"})
    adata.uns["scview_note"] = {"a": 2}

    def hook(at):
        if at == stage:
            os.kill(os.getpid(), signal.SIGKILL)  # as the OOM killer does: no cleanup

    large_mode._HOOK = hook
    obs_writes.save_edit(adaptor, adata, path, before)
    print("in place" if adaptor.saved_backed_in_place else "copied")
""")


def _save_in_child(path: Path, stage: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.run([sys.executable, "-c", _CHILD, str(path), stage], env=env,
                          capture_output=True, text=True, timeout=120, cwd=os.getcwd())


@pytest.mark.parametrize("stage", ["writing", "written", "journaled", "applying"])
def test_a_save_killed_mid_write_leaves_the_old_labels(tmp_path, stage):
    import hashlib

    p = _derived(tmp_path)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    res = _save_in_child(p, stage)
    assert res.returncode == -9, res.stdout + res.stderr[-2000:]  # killed, not finished
    adaptor = AnnDataAdaptor(str(p))  # the open rolls the write back (large_mode.recover)
    obs = adaptor.adata.obs
    assert "edited" not in obs and list(obs["grp"].cat.categories) == ["a", "b", "c"]
    assert "scview_note" not in adaptor.adata.uns and adaptor.adata.X[:2].shape == (2, 60)
    adaptor.close()
    assert not large_mode.journal_path(p).exists()
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest


def test_a_finished_save_in_a_process_reads_back(tmp_path):
    p = _derived(tmp_path)
    inode = os.stat(p).st_ino
    res = _save_in_child(p, "never")
    assert res.returncode == 0 and "in place" in res.stdout, res.stderr[-2000:]
    assert os.stat(p).st_ino == inode and not large_mode.journal_path(p).exists()
    back = ad.read_h5ad(p)
    assert list(back.obs["grp"].cat.categories) == ["A", "b", "c"]
    assert back.obs["edited"].astype(str).iloc[0] == "a_new" and back.uns["scview_note"]["a"] == 2
    assert (back.X != _counts().X).nnz == 0


def test_many_saves_keep_the_file_size_bounded(tmp_path, backed, monkeypatch):
    # HDF5 does not give back the space of what an edit replaces: the file is compacted
    # (copied without its holes) once it has grown by large mode's threshold.
    monkeypatch.setattr(large_mode, "COMPACT_MIN_BYTES", 64 * 1024)
    p = _derived(tmp_path)
    adaptor = AnnDataAdaptor(str(p))
    adata = adaptor.adata
    first = None
    for i in range(40):
        before = uns_snapshot(adata)
        adata.obs[f"lab{i % 4}"] = pd.Categorical([f"t{i}-{j % 7}" for j in range(adata.n_obs)])
        adata.uns["note"] = {"names": np.array([f"gene{i}-{k}" for k in range(500)])}
        save_edit(adaptor, adata, str(p), before)
        assert adaptor.saved_backed_in_place
        first = first or p.stat().st_size
    with h5py.File(p, "r") as f:
        base = int(f.attrs[large_mode.COMPACT_SIZE_ATTR])
    assert p.stat().st_size - base < large_mode.compaction_threshold(base) + 64 * 1024
    assert p.stat().st_size < first + 2 * large_mode.compaction_threshold(first)
    assert adata.X[:3].shape == (3, 60)  # the open file follows a compaction
    back = ad.read_h5ad(p)
    assert back.obs["lab3"].astype(str).iloc[0] == "t39-0" and back.uns["note"]["names"][0] == "gene39-0"
    adaptor.close()
