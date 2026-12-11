"""Large ``uns`` entries scView has no use for: not read, and not kept in its working copy.

anndata reads all of ``uns`` at every open, a backed one too (only X and raw/X stay on
disk). A published file can hold gigabytes there that scView never looks at. Stephenson
2021 (647,366 cells, QA round 13) held 6.5 GiB: ``uns/neighbors/rp_forest`` (4.1 GiB, the
search forest scanpy 1.5 to 1.8 kept from its neighbour search) and two antibody matrices
(``uns/antibody_X``, ``uns/antibody_raw.X``, 1.3 GiB each). Opened "from disk" the dataset
held 7.6 GB of a 16 GB budget idle, and every label edit copied the three into a new 7.1 GB
file (55 to 110 s).

The rule, decided from the file header alone (shapes and types, no data read; ``plan``):
an array, matrix, table or group in ``uns`` that would take ``MIN_BYTES`` (100 MB) or more
of memory is not read, unless

- scView reads it (``_reads``: its own records, marker and enrichment results, tissue
  images, colours, squidpy results ...). ``tests/test_uns_left_out.py`` parses the source
  for every uns name the server reads or writes and fails on one ``_reads`` does not cover.
- it is a group that carries settings (``_has_settings``: scanpy's own names in
  ``SETTINGS``, and any group holding ``params``, ``connectivities_key`` or
  ``distances_key``, whatever it is called: ``neighbors_scvi``, a clustering's own entry).
  Its children are judged alone: ``params`` stays, a 100 MB ``rp_forest`` does not. A graph
  kept inside (``connectivities``, ``distances``: anndata < 0.7) always stays: anndata
  moves it to obsp when it makes the object, and that is the dataset's graph.
- the file is in the layout of anndata < 0.7 and the entry is ``<column>_categories``:
  anndata turns the column's codes back into labels with it.

- ``read_h5ad`` is ``anndata.read_h5ad`` without those entries. Every read of a dataset
  file in the server goes through it (a test scans for others). anndata has no way to skip
  an element of a backed read, so ``_install`` wraps its registered dict readers (as
  ``core/h5_names.py`` does): during a ``read_h5ad`` of this module, and only then, the
  planned children of a dict are not read.
- The object read carries ``uns[RECORD_KEY]``: what was not read and its size. Every note
  to the user is made from it (``summary``): the dataset's description, History, the
  download menu, the replay script.
- ``dropped``: a save that copies the file (``obs_writes.write_derived``,
  ``DatasetManager.persist_uns``) leaves them out of the new file too, and writes the
  record into it (``DROP_FROM_WORKING_COPY``). The original upload is only ever read.
"""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

RECORD_KEY = "scview_uns_left_out"

# Whether a save that copies the file leaves the unread entries out of the new file. False:
# they stay in scView's working copy (skipped in memory only), so every label edit keeps
# copying them and an export keeps them.
DROP_FROM_WORKING_COPY = True

_STR_BYTES = 64  # a text value once read (core/preflight.py's own estimate)


def _min_bytes() -> int:
    """An uns entry of this size in memory or more is not read: ``SCVIEW_UNS_LEAVE_OUT_MB``
    in .env, default 100; 0 reads everything."""
    raw = os.environ.get("SCVIEW_UNS_LEAVE_OUT_MB", "").strip()
    try:
        mb = float(raw) if raw else 100.0
    except ValueError:
        logger.warning("SCVIEW_UNS_LEAVE_OUT_MB=%r is not a number; using 100", raw)
        mb = 100.0
    return int(max(mb, 0.0) * 1024**2)


MIN_BYTES = _min_bytes()

# uns entries scView reads whole, whatever their size (from every ``uns[...]`` in the source).
# A test parses the source for the names it reads and writes: a new one must be covered here.
_READ_PREFIXES = ("scview_", "rank_genes_groups", "enrichment__", "ora_meta__", "about_", "atac", "wnn")
_READ_NAMES = frozenset({
    "spatial", "paga", "moranI", "scrublet",
    # enrichment tables a file brings (api/v1/enrichment.py, core/assessor.py)
    "enrichment_results", "enrich_results", "pathway_enrichment", "gsea_results",
    # what a file says about itself (co-pilot, disease context, genome hints, exports)
    "title", "source", "organism_ontology_term_id", "default_embedding",
    "genome", "assembly", "reference_genome", "reference", "genome_build",
    # scanpy's diffusion map and its root (core/trajectory.py)
    "diffmap_evals", "iroot",
})
# <column>_colors, label qualifiers, squidpy's <column>_nhood_enrichment / _co_occurrence
_READ_ENDINGS = ("_colors", "_qualifiers", "_nhood_enrichment", "_co_occurrence")
_READ_WITHIN = ("_llm_", "_markerscore_")
# scanpy's entries scView reads settings from: each child is judged alone.
SETTINGS = frozenset({"neighbors", "pca", "umap", "tsne", "leiden", "louvain", "hvg", "log1p",
                      "diffmap", "draw_graph"})
# What marks any other group as one that carries settings (``_has_settings``).
_SETTINGS_CHILDREN = frozenset({"params", "connectivities_key", "distances_key"})
# Children of such a group that are read whatever their size: anndata moves a graph inside
# uns/neighbors to obsp.
_READ_CHILDREN = frozenset({"params", "connectivities", "distances"})
# anndata < 0.7 keeps a column's labels in uns/<column>_categories.
_LEGACY_CATEGORIES = "_categories"


def _reads(name: str) -> bool:
    """Whether scView reads the top-level uns entry ``name`` (never left out)."""
    return (name in _READ_NAMES or name.startswith(_READ_PREFIXES) or name.endswith(_READ_ENDINGS)
            or any(part in name for part in _READ_WITHIN))


# --- the plan: what a file's uns holds that is not read ---------------------------------


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _encoding(node) -> str:
    return _text(node.attrs.get("encoding-type", ""))


def _is_dict(node) -> bool:
    """A group anndata reads as a dict: marked so, or unmarked in a file from before the
    marks (where a sparse matrix says ``h5sparse_format``)."""
    import h5py

    return (isinstance(node, h5py.Group) and _encoding(node) in ("", "dict")
            and "h5sparse_format" not in node.attrs)


def _has_settings(name: str, node) -> bool:
    """Whether the uns group ``node`` carries settings scView (or scanpy) reads, so is
    judged child by child: scanpy's own names, and any group that holds ``params`` or a
    graph's obsp keys under a name of the user's (``sc.pp.neighbors(key_added=...)``; found
    by those keys in ``embedding_reliability._graph_entry``)."""
    return _is_dict(node) and (name in SETTINGS or any(k in node for k in _SETTINGS_CHILDREN))


def _legacy_layout(f) -> bool:
    """A file of anndata < 0.7: obs (or var) is one compound dataset."""
    import h5py

    return isinstance(f.get("obs"), h5py.Dataset) or isinstance(f.get("var"), h5py.Dataset)


def _children(group):
    """The group's hard-linked children (never ``visititems``: see ``preflight._h5_bytes``)."""
    import h5py

    for key in group.keys():
        if isinstance(group.get(key, getlink=True), h5py.HardLink):
            yield key, group[key]


def _memory_bytes(node) -> int:
    """Bytes the datasets under an h5 node take once read (``preflight._h5_bytes``)."""
    import h5py

    if isinstance(node, h5py.Dataset):
        n = int(np.prod(node.shape)) if node.shape else 1
        return n * (_STR_BYTES if node.dtype.kind in "OSU" else node.dtype.itemsize)
    if not isinstance(node, h5py.Group):
        return 0
    return sum(_memory_bytes(child) for _, child in _children(node))


def _stored_bytes(node) -> int:
    import h5py

    if isinstance(node, h5py.Dataset):
        return int(node.id.get_storage_size())
    if not isinstance(node, h5py.Group):
        return 0
    return sum(_stored_bytes(child) for _, child in _children(node))


def _shape(node) -> list[int] | None:
    import h5py

    if isinstance(node, h5py.Dataset):
        return [int(n) for n in node.shape]
    for attr in ("shape", "h5sparse_shape"):
        if attr in node.attrs:
            return [int(n) for n in np.atleast_1d(node.attrs[attr])]
    return None


def _kind(node) -> str:
    import h5py

    if isinstance(node, h5py.Dataset):
        return "array"
    enc = _encoding(node)
    if enc in ("csr_matrix", "csc_matrix") or "h5sparse_format" in node.attrs:
        return "sparse matrix"
    if enc == "dataframe":
        return "table"
    if _is_dict(node):
        n = sum(1 for _ in _children(node))
        return f"group of {n} entr{'y' if n == 1 else 'ies'}"
    return enc or "group"


def _n_obs(f) -> int | None:
    try:
        obs = f["obs"]
        if not hasattr(obs, "keys"):
            return int(obs.shape[0])
        index = obs[_text(obs.attrs.get("_index", "_index"))]
        return int(index.shape[0])
    except (KeyError, AttributeError, IndexError, TypeError, ValueError):
        return None


def _entry(node, names: list[str], n_obs: int | None, size: int, stored: bool) -> dict[str, Any]:
    shape = _shape(node)
    return {
        "name": "/".join(names),  # for people; ``path`` is exact (a name may hold "/")
        "path": list(names),
        "h5": node.name,
        "kind": _kind(node),
        "shape": shape,
        "rows_are_cells": bool(n_obs and shape and len(shape) == 2 and shape[0] == n_obs),
        "memory_bytes": int(size),
        "stored_bytes": _stored_bytes(node) if stored else None,
    }


def plan(source, *, stored: bool = True, min_bytes: int | None = None) -> list[dict[str, Any]]:
    """The uns entries of an .h5ad (a path, or its open ``h5py.File``) that are not read:
    the module's rule. Each: ``name``, ``path`` (names as typed), ``h5`` (path in the file),
    ``kind``, ``shape``, ``rows_are_cells``, ``memory_bytes``, ``stored_bytes`` (None with
    ``stored=False``: a remote header read, where the size on disk costs a request per
    chunk index). Empty when the file has none, has no uns, or the rule is off."""
    import h5py

    from scview.core import h5_names

    limit = MIN_BYTES if min_bytes is None else int(min_bytes)
    if limit <= 0:
        return []
    if not isinstance(source, h5py.Group):
        with h5py.File(source, "r") as f:
            return plan(f, stored=stored, min_bytes=limit)
    uns = source.get("uns")
    if not isinstance(uns, h5py.Group):
        return []
    n_obs = _n_obs(source)
    legacy = _legacy_layout(source)
    out: list[dict[str, Any]] = []

    def judge(node, names: list[str]) -> None:
        size = _memory_bytes(node)
        if size < limit:
            return
        if not _has_settings(names[-1], node):
            out.append(_entry(node, names, n_obs, size, stored))
            return
        for sub, child in _children(node):  # settings stay; a large child is judged alone
            sub = h5_names.unescape(sub)
            if sub not in _READ_CHILDREN:
                judge(child, [*names, sub])

    for key, node in _children(uns):
        name = h5_names.unescape(key)
        if _reads(name) or (legacy and name.endswith(_LEGACY_CATEGORIES)):
            continue
        judge(node, [name])
    return out


# --- reading without them -----------------------------------------------------------------

# (file name, h5 paths not to read) during a ``read_h5ad`` of this module, in its thread.
_skip: contextvars.ContextVar[tuple[str, frozenset[str]] | None] = contextvars.ContextVar(
    "scview_uns_left_out", default=None)
_installed = False


class _Without(dict):
    """An h5 dict group's children but the planned ones, for anndata's dict readers (they
    take the children, ``attrs`` and ``name``)."""

    def __init__(self, group, skip: frozenset[str]) -> None:
        super().__init__((k, v) for k, v in group.items() if v.name not in skip)
        self.attrs = group.attrs
        self.name = group.name
        self.file = group.file


@functools.lru_cache(maxsize=64)
def _same_file(name: str) -> str:
    """One spelling per file ("./a.h5ad", a link): anndata opens the path its own way."""
    return os.path.realpath(name)


def _wrap(func):
    def read(elem, *args, **kwargs):
        active = _skip.get()
        if active is not None:
            name = getattr(elem, "name", None)
            if isinstance(name, str) and hasattr(elem, "keys") and _same_file(elem.file.filename) == active[0]:
                prefix = name.rstrip("/") + "/"
                if any(p.startswith(prefix) and "/" not in p[len(prefix):] for p in active[1]):
                    elem = _Without(elem, active[1])
        return func(elem, *args, **kwargs)

    read.__wrapped__ = func
    read._scview_uns_left_out = True
    return read


def _install() -> None:
    """Wrap anndata's registered h5 dict readers (the marked dict, and the unmarked group of
    a file from before the marks). Their registry is private: ``tests/test_uns_left_out.py``
    fails loudly if a new anndata moves it (re-check at anndata 0.13, with ``h5_names``)."""
    global _installed
    if _installed:
        return
    import h5py
    from anndata._io.specs.registry import _REGISTRY

    wrapped = 0
    for key, func in list(_REGISTRY.read.items()):
        src, spec = key[0], key[1]
        if getattr(func, "_scview_uns_left_out", False) or not isinstance(src, type):
            continue
        if issubclass(src, h5py.Group) and getattr(spec, "encoding_type", None) in ("dict", ""):
            _REGISTRY.read[key] = _wrap(func)
            wrapped += 1
    if not wrapped:
        raise RuntimeError("anndata's element registry has no h5 dict readers to wrap (uns_left_out)")
    _installed = True


def installed() -> bool:
    return _installed


def read_h5ad(path, backed=None, **kwargs):
    """``anndata.read_h5ad(path, backed=...)`` without the uns entries of ``plan(path)``;
    the object's ``uns[RECORD_KEY]`` then says what was not read. A file with none of them
    is read by anndata as ever. A plan that cannot be made never stops a read."""
    import anndata as ad

    try:
        entries = plan(path)
    except Exception as e:  # noqa: BLE001 - an unreadable header is anndata's to report
        logger.warning("uns of %s not checked for large unused entries: %s", path, e)
        entries = []
    if not entries:
        adata = ad.read_h5ad(path, backed=backed, **kwargs)
        _record(adata.uns, [])
        return adata
    _install()
    token = _skip.set((_same_file(str(path)), frozenset(e["h5"] for e in entries)))
    try:
        adata = ad.read_h5ad(path, backed=backed, **kwargs)
    finally:
        _skip.reset(token)
    _record(adata.uns, entries)
    _log(path, entries)
    return adata


def read_uns(f) -> dict[str, Any]:
    """``read_elem(f["uns"])`` of an open .h5ad without the planned entries, the record set
    as ``read_h5ad`` sets it: for the reads that take a file's tables without its matrices
    (``large_run.read_light``, the streamed ingest). {} for a file with no uns."""
    from anndata.io import read_elem

    if "uns" not in f:
        return {}
    try:
        entries = plan(f)
    except Exception as e:  # noqa: BLE001 - as read_h5ad
        logger.warning("uns of %s not checked for large unused entries: %s", f.filename, e)
        entries = []
    if not entries:
        uns = read_elem(f["uns"])
        _record(uns, [])
        return uns
    _install()
    token = _skip.set((_same_file(f.filename), frozenset(e["h5"] for e in entries)))
    try:
        uns = read_elem(f["uns"])
    finally:
        _skip.reset(token)
    _record(uns, entries)
    _log(f.filename, entries)
    return uns


def _log(path, entries: list[dict[str, Any]]) -> None:
    logger.info("Not read from uns of %s: %s", Path(str(path)).name,
                ", ".join(f"{e['name']} ({size_text(e['memory_bytes'])})" for e in entries))


# --- the record ---------------------------------------------------------------------------


def _load(raw: Any) -> list[dict[str, Any]]:
    try:
        data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        found = data.get("entries") if isinstance(data, Mapping) else None
        return [dict(e) for e in found if isinstance(e, Mapping) and e.get("path")] if found else []
    except (ValueError, TypeError, AttributeError):
        return []


def _record(uns, new: list[dict[str, Any]]) -> None:
    """Set ``uns[RECORD_KEY]``: what an earlier save recorded (the file's own record), and
    what this read left out (only what ``uns`` truly does not hold: the record is what the
    user is told and what a save drops). ``in_file`` is this read's finding, whatever a
    save wrote: True for an entry the file read still holds (a file not saved since, a
    large dataset edited in place), False for one known from the file's record alone."""
    if RECORD_KEY not in uns and not new:
        return
    before = _load(uns.get(RECORD_KEY))
    kept = {tuple(e["path"]): {**e, "in_file": False} for e in before}
    for e in new:
        if not _held(uns, e["path"]):
            kept[tuple(e["path"])] = {**{k: v for k, v in e.items() if k != "h5"}, "in_file": True}
    if kept and list(kept.values()) != before:
        uns[RECORD_KEY] = json.dumps({"version": 1, "min_bytes": MIN_BYTES, "entries": list(kept.values())})


def entries(adata) -> list[dict[str, Any]]:
    """The uns entries scView left out of this dataset (its record), [] when none."""
    uns = getattr(adata, "uns", None)
    return _load(uns.get(RECORD_KEY)) if uns is not None and RECORD_KEY in uns else []


def file_entries(path) -> list[dict[str, Any]]:
    """The entries an .h5ad's own record names that the file no longer holds (one it still
    holds, a large dataset's edited in place, is not named). [] when none."""
    import h5py
    from anndata.io import read_elem

    from scview.core import h5_names

    def holds(f, names) -> bool:
        at = f["uns"]
        for name in names:
            if not isinstance(at, h5py.Group) or not h5_names.has(at, str(name)):
                return False
            at = h5_names.child(at, str(name))
        return True

    try:
        with h5py.File(path, "r") as f:
            node = f.get(f"uns/{RECORD_KEY}")
            found = _load(read_elem(node)) if node is not None else []
            return [e for e in found if not holds(f, e["path"])]
    except (OSError, KeyError, ValueError, TypeError):
        return []


def size_text(n: int | float | None) -> str:
    if not n:
        return "0 MB"
    return f"{n / 1024**3:.1f} GB" if n >= 1024**3 else f"{max(1, round(n / 1024**2)):,} MB"


def describe(entry: Mapping[str, Any]) -> str:
    """'neighbors/rp_forest (4.0 GB, group of 4 entries)' /
    'antibody_X (1.3 GB, sparse matrix 647,366 x 192, one row per cell)'."""
    shape = entry.get("shape")
    what = str(entry.get("kind") or "entry")
    if shape:
        what += " " + " x ".join(f"{int(n):,}" for n in shape)
    if entry.get("rows_are_cells"):
        what += ", one row per cell"
    return f"{entry.get('name')} ({size_text(entry.get('memory_bytes'))}, {what})"


def note(found: list[Mapping[str, Any]], in_place: bool = False) -> str | None:
    """The sentence a user reads, or None when nothing was left out. ``in_place``: a large
    dataset, whose file scView edits in place and never copies without them, so the file
    keeps on disk what this read found in it (``in_file``)."""
    if not found:
        return None
    n = len(found)
    total = sum(int(e.get("memory_bytes") or 0) for e in found)
    them = "it" if n == 1 else "them"
    on_disk = sum(1 for e in found if e.get("in_file")) if in_place else 0
    if on_disk:
        which = them if on_disk == n else f"{on_disk} of them"
        kept = (f"this large dataset's own file, which scView edits in place, keeps {which} on disk too "
                f"(not read); an .h5ad exported from scView does not hold {them}")
    elif DROP_FROM_WORKING_COPY:
        kept = "the working copy scView saves, and an .h5ad exported from that copy, do not"
    else:
        kept = f"scView's working copy keeps {them} on disk"
    return (f"scView does not read {n} entr{'y' if n == 1 else 'ies'} of this file's uns "
            f"({size_text(total)} in memory) that it has no use for: "
            f"{'; '.join(describe(e) for e in found)}. The original upload still holds {them}; {kept}.")


def summary(adata, in_place: bool = False) -> dict[str, Any] | None:
    """What the API says about a dataset's left-out entries: ``entries`` (name, kind, shape,
    rows_are_cells, memory_bytes, stored_bytes), the totals and the ``note`` (``in_place``:
    as ``note``). None when none."""
    found = entries(adata)
    if not found:
        return None
    stored = [e.get("stored_bytes") for e in found]
    return {
        "entries": [{k: e.get(k) for k in ("name", "kind", "shape", "rows_are_cells", "memory_bytes",
                                           "stored_bytes")} for e in found],
        "memory_bytes": sum(int(e.get("memory_bytes") or 0) for e in found),
        "stored_bytes": sum(int(s) for s in stored) if all(s is not None for s in stored) else None,
        "min_bytes": MIN_BYTES,
        "note": note(found, in_place),
    }


# --- saves --------------------------------------------------------------------------------


def _held(uns: Any, path: list[str]) -> bool:
    at = uns
    for name in path:
        if not isinstance(at, Mapping) or name not in at:
            return False
        at = at[name]
    return True


def dropped(source_path, adata) -> list[tuple[str, ...]]:
    """What a new file copied from ``source_path`` leaves out, as ``h5_copy.compact_copy``
    takes it (``("uns", name, ...)``, names as typed): the planned entries of that file
    which ``adata`` does not hold, so were never read. Empty with
    ``DROP_FROM_WORKING_COPY`` off. The caller writes ``uns[RECORD_KEY]`` into the new file."""
    if not DROP_FROM_WORKING_COPY:
        return []
    try:
        planned = plan(source_path, stored=False)
    except Exception as e:  # noqa: BLE001 - a save never fails over this: the entries stay
        logger.warning("uns of %s not checked before the save: %s", source_path, e)
        return []
    return [("uns", *e["path"]) for e in planned if not _held(adata.uns, e["path"])]
