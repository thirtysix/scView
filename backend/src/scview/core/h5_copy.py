"""Copy an HDF5 group or dataset into another file with its object references still valid.

anndata 0.7.x wrote each categorical column with an attribute ``categories`` that is an HDF5
OBJECT REFERENCE to ``obs/__categories/<column>``. ``h5py``'s ``copy`` (H5Ocopy) copies the
reference as it is, so in the new file it points into the old one and anndata fails on read with
"Invalid HDF5 object reference". scVelo's downloadable datasets (gastrulation_erythroid and
others) are in this layout. ``copy`` here copies, then points every reference attribute in the
copy at the copied object (or, for one outside the copied tree, at the object of the same path
in the new file).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import h5py
import numpy as np

# A source file this large is copied in a child process. h5py holds the GIL through a copy
# (H5Ocopy), so every other thread, the event loop's included, stopped for all of it: /health
# silent 5-20 s in each label edit of a 647k-cell atlas (3.7 GB of matrices copied; v1.00).
# Below it the child's start (0.25 s of imports) costs more than the copy stalls.
CHILD_COPY_BYTES = 256 * 1024**2


class CopyError(OSError):
    """The child process copying a file failed (or was killed)."""


def copy(src: h5py.Group | h5py.Dataset, parent: h5py.Group, name: str) -> None:
    """``src`` into ``parent[name]``, references re-pointed."""
    src.file.copy(src, parent, name=name)
    repoint(src, parent[name])


def _target(src_root: str, dst_root: str, path: str) -> str:
    if path == src_root or path.startswith(src_root.rstrip("/") + "/"):
        return dst_root + path[len(src_root):]
    return path


def _fixed(value, src_file: h5py.File, dst_file: h5py.File, src_root: str, dst_root: str):
    """The attribute value with its object references re-made in ``dst_file``; None when it
    holds none (or one cannot be resolved there)."""
    if isinstance(value, h5py.Reference):
        if not value:
            return None
        path = src_file[value].name
        dst = dst_file.get(_target(src_root, dst_root, path))
        return None if dst is None else dst.ref
    if isinstance(value, np.ndarray) and h5py.check_dtype(ref=value.dtype) is h5py.Reference:
        out = np.empty(value.shape, dtype=h5py.ref_dtype)
        for i, v in np.ndenumerate(value):
            got = _fixed(v, src_file, dst_file, src_root, dst_root) if v else None
            out[i] = got if got is not None else h5py.Reference()
        return out
    return None


def repoint(src: h5py.Group | h5py.Dataset, dst: h5py.Group | h5py.Dataset) -> int:
    """Re-make the reference attributes of ``dst`` (a copy of ``src``) and everything under it.
    Returns how many were re-made."""
    src_file, dst_file = src.file, dst.file
    n = 0

    def fix(s, d) -> None:
        nonlocal n
        for key in list(s.attrs.keys()):
            try:
                value = s.attrs[key]
            except (OSError, TypeError):  # pragma: no cover - an attribute h5py cannot read
                continue
            got = _fixed(value, src_file, dst_file, src.name, dst.name)
            if got is not None:
                d.attrs[key] = got
                n += 1

    fix(src, dst)
    if isinstance(src, h5py.Group):
        def visit(rel: str, obj) -> None:
            if isinstance(obj, (h5py.Group, h5py.Dataset)) and rel in dst:
                fix(obj, dst[rel])

        src.visititems(visit)
    return n


def compact_copy(src_path, dst_path, leave_out=(), create: dict | None = None, *,
                 child: bool | None = None) -> None:
    """A new file ``dst_path`` with everything of ``src_path`` but the paths in
    ``leave_out`` (a top-level name, "obs", or a path below it: "uns/markers", or a tuple
    ``("uns", name)``, ``("uns", "neighbors", "rp_forest")`` of names as typed, which may
    hold "/": ``h5_names``), for the caller to write anew, or to leave out for good
    (``core/uns_left_out.py``). Unlike a file copy followed by ``del``, nothing of the
    left-out elements stays in the file: HDF5 does not give a deleted element's space back,
    so a label edit saved that way grew the file by the size of obs each time (0.545 ->
    0.563 -> 0.575 GB over two edits). Stored chunks are copied as they are (no decompression). ``create``:
    ``h5py.File`` keywords for the new file (a large dataset's free-space settings).
    ``child``: copy in a child process (default: a source of ``CHILD_COPY_BYTES`` or more), so
    the copy does not hold this process's GIL; raises ``CopyError`` when the child fails."""
    from scview.core import h5_names

    skip = {h5_names.path(*p) if isinstance(p, tuple) else str(p).strip("/") for p in leave_out}
    if child is None:
        child = os.path.getsize(src_path) >= CHILD_COPY_BYTES
    if child:
        _copy_in_child(str(src_path), str(dst_path), sorted(skip), create)
    else:
        _compact(src_path, dst_path, skip, create)


def _copy_in_child(src_path: str, dst_path: str, skip: list[str], create: dict | None) -> None:
    payload = json.dumps({"src": src_path, "dst": dst_path, "skip": skip, "create": create})
    proc = subprocess.run([sys.executable, "-m", "scview.core.h5_copy"], input=payload.encode(),
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        tail = " ".join(proc.stderr.decode(errors="replace").strip().splitlines()[-3:])
        raise CopyError(f"Copying {src_path} failed (child exit {proc.returncode}): {tail}")


def _compact(src_path, dst_path, skip: set[str], create: dict | None) -> None:
    """``compact_copy`` in this process, ``skip`` as resolved paths."""

    def put(src, parent, name: str, at: str) -> None:
        """``src`` (at path ``at``) into ``parent``: whole, or, when something below it is
        left out, as a new group with the children that are not."""
        if not isinstance(src, h5py.Group) or not any(p.startswith(at + "/") for p in skip):
            copy(src, parent, name)
            return
        group = parent.create_group(name)
        for k, v in src.attrs.items():
            group.attrs[k] = v
        for child in src.keys():
            if f"{at}/{child}" not in skip:
                put(src[child], group, child, f"{at}/{child}")

    with h5py.File(src_path, "r") as fi, h5py.File(dst_path, "w", **(create or {})) as fo:
        for k, v in fi.attrs.items():
            fo.attrs[k] = v
        for key in fi.keys():
            if key not in skip:
                put(fi[key], fo, key, key)


def _child() -> None:
    d = json.loads(sys.stdin.buffer.read())
    _compact(d["src"], d["dst"], set(d["skip"]), d["create"])


if __name__ == "__main__":
    _child()
