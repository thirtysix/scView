"""core/h5_copy.py: object references stay valid in a copied group."""

from __future__ import annotations

import h5py
import numpy as np

from scview.core import h5_copy


def test_references_point_into_the_new_file(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        g = f.create_group("obs")
        cats = g.create_group("__categories")
        cats["c"] = np.asarray([b"x", b"y"])
        g["c"] = np.asarray([0, 1, 1], dtype="i1")
        g["c"].attrs["categories"] = cats["c"].ref
        f["elsewhere"] = np.arange(3)
        g.attrs["many"] = np.asarray([cats["c"].ref, f["elsewhere"].ref], dtype=h5py.ref_dtype)
        g.attrs["plain"] = "kept"
    with h5py.File(tmp_path / "a.h5", "r") as fi, h5py.File(tmp_path / "b.h5", "w") as fo:
        fo["elsewhere"] = np.arange(3)
        h5_copy.copy(fi["obs"], fo, "renamed")
    with h5py.File(tmp_path / "b.h5", "r") as f:
        g = f["renamed"]
        assert f[g["c"].attrs["categories"]].name == "/renamed/__categories/c"
        assert [f[r].name for r in g.attrs["many"]] == ["/renamed/__categories/c", "/elsewhere"]
        assert g.attrs["plain"] == "kept"


def test_a_plain_copy_breaks_them(tmp_path):
    """The flaw this module exists for: h5py's own copy keeps the old file's reference."""
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_group("g")["t"] = np.arange(2)
        f["g"].attrs["r"] = f["g/t"].ref
    with h5py.File(tmp_path / "a.h5", "r") as fi, h5py.File(tmp_path / "b.h5", "w") as fo:
        fi.copy(fi["g"], fo, name="g")
    with h5py.File(tmp_path / "b.h5", "r") as f:
        try:
            ok = f[f["g"].attrs["r"]].name == "/g/t"
        except (ValueError, KeyError, OSError):
            ok = False
    assert not ok


# --- a large copy runs in a child process (v1.00: h5py held the GIL through it) ----------


def _source(path) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.create_dataset("X", data=np.arange(1000, dtype="float32"), chunks=(100,), compression="gzip")
        obs = f.create_group("obs")
        obs.create_dataset("a", data=np.arange(10))
        obs.create_group("__categories").create_dataset("c", data=np.array([b"x", b"y"]))
        obs["a"].attrs["categories"] = obs["__categories/c"].ref  # anndata 0.7's reference
        u = f.create_group("uns")
        u.create_dataset("keep", data=np.arange(3))
        u.create_dataset("a%2fb", data=np.arange(4))  # the stored name of "a/b"
        u.create_dataset("drop", data=np.arange(5))


def _tree(path) -> dict:
    out = {}
    with h5py.File(path, "r") as f:
        out["attrs"] = dict(f.attrs)

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = (obj[()].tolist(), obj.compression, obj.chunks)

        f.visititems(visit)
        ref = f["obs/a"].attrs["categories"]
        out["ref"] = f[ref].name
    return out


def test_the_child_copy_makes_the_same_file_as_the_copy_in_process(tmp_path):
    src = tmp_path / "s.h5"
    _source(src)
    leave = [("uns", "drop"), ("uns", "a/b")]
    h5_copy.compact_copy(src, tmp_path / "here.h5", leave, child=False)
    with h5py.File(src, "r"):  # a backed dataset holds its file open meanwhile
        h5_copy.compact_copy(src, tmp_path / "child.h5", leave, child=True)
    here, child = _tree(tmp_path / "here.h5"), _tree(tmp_path / "child.h5")
    assert here == child and "uns/drop" not in child and "uns/a%2fb" not in child
    assert child["uns/keep"][0] == [0, 1, 2] and child["X"][1:] == ("gzip", (100,))
    assert child["ref"] == "/obs/__categories/c"
    h5_copy.compact_copy(src, tmp_path / "fsm.h5", create={"fs_strategy": "fsm", "fs_persist": True},
                         child=True)
    with h5py.File(tmp_path / "fsm.h5", "r") as f:
        assert f.id.get_create_plist().get_file_space_strategy()[1]


def test_the_size_picks_the_child_and_a_failed_child_says_why(tmp_path, monkeypatch):
    src = tmp_path / "s.h5"
    _source(src)
    calls = []
    real = h5_copy._copy_in_child
    monkeypatch.setattr(h5_copy, "_copy_in_child", lambda *a: calls.append(a) or real(*a))
    h5_copy.compact_copy(src, tmp_path / "small.h5")
    assert not calls  # far below CHILD_COPY_BYTES
    monkeypatch.setattr(h5_copy, "CHILD_COPY_BYTES", 1)
    h5_copy.compact_copy(src, tmp_path / "big.h5")
    assert len(calls) == 1
    try:
        h5_copy.compact_copy(tmp_path / "missing.h5", tmp_path / "x.h5", child=True)
    except h5_copy.CopyError as e:
        assert "child exit" in str(e) and "missing.h5" in str(e)
    else:
        raise AssertionError("no CopyError")
