"""Per-dataset results store: results kept on disk beside the dataset.

Many results live only in process memory (the last DE results, the last
ligand-receptor run, the last composition test, ...) and are lost on a restart,
when the dataset drops out of the cache, or when newer runs push them out. Each
module's ``remember`` also hands its result here; its reads fall back to here
when the in-memory copy is gone.

Layout (design: research/results-store/DESIGN.md)::

    DATA_DIR/results/{dataset_id}/
      index.json             one entry per result
      {result_id}/result.json.gz  the result's structure and small values (gzip)
      {result_id}/t0.parquet   each DataFrame it holds (zstd, narrowed types)
      {result_id}/arrays.npz   its numpy arrays and sparse matrices

A result is any dataclass / dict / list of plain values, DataFrames, arrays and
sparse matrices (``encode``); dataclasses are rebuilt by class name, only from
scview's own modules. Floats narrow to float32 except p-value columns (DE p goes
below float32's 1.2e-38), integers to the smallest type that holds them.

Each entry records a fingerprint of the data it was computed on (the cells, in
order, and the recipe's step count, leaving out ``ADDITIVE_STEPS``): a result whose
fingerprint no longer matches is ``stale`` and is not given to the co-pilot as a
current fact.

Retention: per (kind, key) the newest is ``primary`` and older ones
``superseded``, of which the last ``KEEP_SUPERSEDED`` are kept; at most
``KEEP_PER_KIND`` primaries per kind; then unpinned results, superseded first and
oldest first, go until the folder is under ``MAX_BYTES`` (compressed, on disk).
Pinned results are never dropped.

Writes run on one background thread, so an endpoint never waits on the disk and
two writes to one index never race; a failed write is logged, never raised.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import importlib
import json
import logging
import re
import shutil
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

KEEP_SUPERSEDED = 3
KEEP_PER_KIND = 20
MAX_BYTES = 200_000_000  # "200 MB" as the UI shows sizes (decimal units)
INDEX = "index.json"
RESULT = "result.json.gz"
FORMAT = 1
# p-values and their adjusted forms stay float64 (scRNA-seq DE gives p < 1e-38).
_P_COLUMN = re.compile(r"(^|_)(p|pval|pvals|pvalue|p_value|padj|pval_adj|pvals_adj|fdr|qval|q_value|"
                       r"spatial_fdr|p_adj|adj_p|fdr_bh)(_|$)|pval|fdr|padj|qval", re.IGNORECASE)
_SUBDIRS = ("derived", "ingested", "converted", "uploads", "cache")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
# Dataclasses are rebuilt only from these modules (a result file names its classes).
TRUSTED_MODULES = ("scview.",)

_root: Path | None = None
_lock = threading.RLock()  # index reads and writes
_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="results-store")
# A run a module still holds in memory may have no entry in the index: not written yet,
# dropped by the size cap, or deleted by the user. The entries handed to ``keep`` in this
# process (dataset id, entry) and the ids deleted tell these apart.
_handed: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
_KEEP_HANDED = 2000
_deleted: set[str] = set()
# A module's in-memory copy of a result does not name its stored id, so ``keep`` and
# ``latest`` note it: adaptor -> {id(value): stored id} (``is_deleted_copy``). A module notes a
# value BEFORE it caches it (``hold``): an address is reused once its value is gone, so the note
# there may be an older, deleted one's. No cap: a note pushed out would let a deleted copy be
# served, and there is one small note per address, dropped with the adaptor.
_copies: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Kinds whose run is also a file outside this folder, which a delete leaves there: the deleted
# ids are kept in the index (``deleted``: kind -> ids) until the next run, so that the file is
# not read as a run again after a restart.
_FILE_KINDS = ("atac_chromvar",)


def configure(data_dir: str | Path) -> None:
    """Point the store at ``data_dir/results`` (the dataset manager does, so tests
    with their own data dir get their own store)."""
    global _root
    _root = Path(data_dir) / "results"


def root() -> Path:
    if _root is None:
        from scview.config import get_settings
        configure(get_settings().DATA_DIR)
    assert _root is not None
    return _root


def _safe(value: str | None) -> bool:
    return bool(value) and bool(_ID_RE.fullmatch(value))


def dataset_id_of(adaptor: Any) -> str | None:
    """The dataset an adaptor (or a dataset file's path) is for, from the path
    (``DATA_DIR/{derived|ingested|...}/{id}/...``), or None."""
    path = adaptor if isinstance(adaptor, (str, Path)) else getattr(adaptor, "h5ad_path", None)
    if not path:
        return None
    parts = Path(path).parts
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] in _SUBDIRS and _safe(parts[i + 1]):
            return parts[i + 1]
    return None


# Recorded steps that only add a result or a new column (Moran's I, programs, a
# pseudotime, a label column): earlier results were computed on data they leave alone.
# Every kind in core/step_kinds.py is here, in LABEL_STEPS, or data-changing
# (tests/test_step_kinds.py). Add a NEW kind freely; moving a kind that histories already
# hold changes their counts, so results stored before would all turn stale once.
ADDITIVE_STEPS = frozenset({
    "spatial_autocorr", "gene_programs", "pseudotime", "paga", "cnv", "cnv_call", "label_transfer",
    "annotation_crosscheck", "annotation_confidence", "annotation_confidence_unknown", "qc_state_label",
    "tf_motif_enrichment",
    "gwas_traits",
    "bulk_deconvolution",
    "learned_gate_train", "learned_gate_apply",
    "wnn",
    "atac_lsi", "atac_wnn",
    "spot_deconvolution",
    "velocity",
    "spatial_domains", "spatial_niches", "nhood_enrichment", "co_occurrence",
    "atac_fragment_qc", "atac_differential", "atac_links", "atac_motif_enrichment", "atac_chromvar",
    "save_score", "remove_score",  # one per-cell score column (core/saved_scores.py)
    "store_by_rows",  # the matrices' layout on disk only: no value changes (core/store_by_rows.py)
})


# Hand labels (core/user_labels.py) change one user annotation column and nothing else:
# a result is stale after one only when it named that column (its labels' hash is in the
# fingerprint's ``columns``), so naming cells no longer marks every DE, Milo and
# composition result stale. A cell hashing call and its sample column (core/hashing.py)
# write their own columns only (hash_*, the sample column): QA 2026-11-14 found one demux
# marking every DE and Mixscape result stale. A demux that moved antibody features into
# or out of the protein modality changes that modality's data: it counts as
# data-changing (``HASHING_PROTEIN``, see ``_history_steps``). A guide assignment and a
# Mixscape run (core/crispr.py, core/mixscape.py) write their own obs columns only too: a
# result goes stale after one only when it named a column whose labels changed (a DE by
# ``mixscape_class`` after Mixscape re-ran, a Mixscape run after the guides were re-assigned).
LABEL_STEPS = frozenset({"label_cells", "undo_label_cells", "combine_columns", "import_labels", "hashing_demux",
                         "hashing_samples", "crispr_assign", "mixscape", "rename_category"})
HASHING_PROTEIN = "hashing_demux_protein"

# Wilson 2022: a neighbours rebuild and a new annotation column marked all 20 DE,
# composition and GSEA results stale. Two more classes, used only for result kinds that
# name every obs column they read (``NAMED_COLUMN_KINDS``):
# - steps that write label columns (a clustering, an annotation, a merge): stale only a
#   result that named a column whose labels changed (as LABEL_STEPS);
# - steps that rebuild the graph, PCs or a layout: stale only a result that read them,
#   i.e. one not in GRAPH_FREE_KINDS (Milo).
# Other kinds keep counting them as before (``n_core_steps``).
COLUMN_STEPS = frozenset({"clustering", "cell_type_annotation", "subcluster", "merge_clusters",
                          "keep_resolution"})
GRAPH_STEPS = frozenset({"pca", "batch_correction", "neighbors", "embeddings", "uncorrected_embedding",
                         "keep_layout"})
# Computed from expression, counts and labels only, never the graph, PCs or a layout.
GRAPH_FREE_KINDS = frozenset({"de", "composition", "gsea", "de_audit", "ccc", "ccc_compare", "cytokine",
                              "planner"})
# Velocity reads the counts, the graph and a layout, never a label column: a clustering or
# a marker run leaves it current, a graph or layout rebuild does not.
NAMED_COLUMN_KINDS = GRAPH_FREE_KINDS | {"milo", "milode", "velocity"}


def _history_steps(adaptor: Any) -> list[str]:
    """The recipe's step kinds in order; a hashing demux that moved antibody features
    between the protein modality and the tag counts reads as ``HASHING_PROTEIN``."""
    from scview.core import provenance

    return [_step_kind(h) for h in provenance.read_provenance(adaptor.adata).get("history") or []]


def _step_kind(entry: dict[str, Any]) -> str:
    step = str(entry.get("step"))
    if step == "hashing_demux":
        p = entry.get("params") or {}
        if p.get("moved_from_protein") or p.get("moved_back_to_protein"):
            return HASHING_PROTEIN
    return step


def fingerprint(adaptor: Any) -> dict[str, Any] | None:
    """The cells (in order) and the recipe's step count the adaptor holds now:
    ``n_steps`` every step, ``n_data_steps`` without ``ADDITIVE_STEPS``, ``n_core_steps``
    without those and ``LABEL_STEPS`` either, ``n_base_steps`` without those and
    ``COLUMN_STEPS`` / ``GRAPH_STEPS`` either, ``n_graph_steps`` the graph steps."""
    try:
        adata = adaptor.adata
        steps = _history_steps(adaptor)
        core = [s for s in steps if s not in ADDITIVE_STEPS and s not in LABEL_STEPS]
        return {"n_cells": int(adata.n_obs), "cells": adaptor.cells_fingerprint(), "n_steps": len(steps),
                "n_data_steps": sum(1 for s in steps if s not in ADDITIVE_STEPS),
                "n_core_steps": len(core),
                "n_base_steps": sum(1 for s in core if s not in COLUMN_STEPS and s not in GRAPH_STEPS),
                "n_graph_steps": sum(1 for s in core if s in GRAPH_STEPS)}
    except Exception:  # a test double, or no data
        return None


def _strings(obj: Any) -> list[str]:
    """The text values at the top of a result or its parameters (a dataclass's fields, a
    dict's values, and lists of text in them): where a result names its obs columns."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        values = [getattr(obj, f.name, None) for f in dataclasses.fields(obj)]
    elif isinstance(obj, dict):
        values = list(obj.values())
    else:
        return []
    out = []
    for v in values:
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, (list, tuple)) and len(v) <= 50:
            out.extend(x for x in v if isinstance(x, str))
        elif isinstance(v, dict) and len(v) <= 50:  # a DE's comparison
            out.extend(x for x in v.values() if isinstance(x, str))
    return out


def label_step_columns(adata: Any) -> set[str]:
    """The obs columns a ``LABEL_STEPS`` step writes that a result of any kind may name:
    the user annotation columns, the guide assignment's and Mixscape's."""
    from scview.core.user_labels import user_columns

    out = set(user_columns(adata))
    try:
        from scview.core import crispr, mixscape

        cols = (crispr.read_state(adata).get("call") or {}).get("columns") or {}
        out |= {str(c) for c in cols.values() if isinstance(c, str)}
        out |= set(mixscape.OBS_COLUMNS)
    except Exception:  # an unreadable record: the user columns still count
        pass
    return {c for c in out if c in adata.obs.columns}


def used_user_columns(adaptor: Any, *objs: Any, kind: str | None = None) -> dict[str, str | None]:
    """The obs columns ``objs`` (a result, its parameters) name, each with its labels'
    hash now: the columns label steps write (``label_step_columns``), and for a
    ``NAMED_COLUMN_KINDS`` result every obs column (a clustering or annotation step then
    stales it only through them)."""
    try:
        adata = adaptor.adata
        mine = set(adata.obs.columns.astype(str)) if kind in NAMED_COLUMN_KINDS else label_step_columns(adata)
        names = sorted({s for o in objs for s in _strings(o) if s in mine})
        return {c: (column_fingerprint(adata, c, cells="-") or {}).get("labels") for c in names}
    except Exception:  # a test double, or no data
        return {}


_BASE_KEYS = ("n_cells", "cells", "n_base_steps")

# PAGA and a pseudotime (core/trajectory.py) are kept in uns, not here, but read the
# neighbour graph: stale once the cells change or a step rebuilds (or clears) the graph or
# PCs, never after markers, a clustering or a label column (``graph_read_stale``).
GRAPH_READ_STEPS = frozenset({"pca", "batch_correction", "neighbors", "reset_to_counts"})


def _is_stale(stored: dict[str, Any], now: dict[str, Any], columns_now: Any = None,
              kind: str | None = None) -> bool:
    """A stored fingerprint against the current one. Entries written before
    ``n_data_steps`` existed still compare every step; before ``n_core_steps``, every
    step but the additive ones (labels included). With ``n_base_steps`` a
    ``NAMED_COLUMN_KINDS`` result leaves out the column steps, and a ``GRAPH_FREE_KINDS``
    one the graph steps too. ``columns_now(names)``: the labels' hashes of the columns
    the result named, now."""
    if "n_base_steps" in stored and kind in NAMED_COLUMN_KINDS:
        keys = set(_BASE_KEYS) | (set() if kind in GRAPH_FREE_KINDS else {"n_graph_steps"})
    elif "n_core_steps" in stored:
        keys = set(stored) - {"n_steps", "n_data_steps", "n_base_steps", "n_graph_steps", "columns"}
    elif "n_data_steps" in stored:
        keys = set(stored) - {"n_steps"}
    else:
        keys = set(stored)
    if any(stored.get(k) != now.get(k) for k in keys):
        return True
    cols = stored.get("columns") or {}
    return bool(cols) and columns_now is not None and columns_now(list(cols)) != cols


# What a step's name says in a stale reason.
_STEP_WORDS = {
    "neighbors": "neighbours rebuilt", "pca": "PCA rerun", "batch_correction": "batch correction rerun",
    "embeddings": "embedding recomputed", "uncorrected_embedding": "embedding recomputed",
    "keep_layout": "another layout kept", "clustering": "clustering rerun",
    "cell_type_annotation": "cell types annotated", "filtering": "cells filtered",
    "normalization": "normalisation rerun", "log_transform": "log transform rerun",
    "highly_variable_genes": "variable genes rerun", "scaling": "scaling rerun",
    "reset_to_counts": "data reset to counts", "subcluster": "a group sub-clustered",
    "merge_clusters": "clusters merged",
    HASHING_PROTEIN: "hashtags moved out of the protein data",
}


def stale_reason(stored: dict[str, Any], now: dict[str, Any], steps: list[str], columns_now: Any = None,
                 kind: str | None = None) -> str:
    """Why a stale result is stale, in a few words: the cells changed, a named column's
    labels changed, or the steps run since (``steps``: the recipe's steps now)."""
    if stored.get("n_cells") != now.get("n_cells") or stored.get("cells") != now.get("cells"):
        return "the cells changed after this result (filtered or reloaded)"
    cols = stored.get("columns") or {}
    if cols and columns_now is not None:
        changed = [c for c, h in columns_now(list(cols)).items() if cols.get(c) != h]
        if changed:
            return f"labels of '{changed[0]}' changed after this result"
    start = stored.get("n_steps")
    if isinstance(start, int) and 0 <= start <= len(steps):
        later = [s for s in steps[start:] if s not in ADDITIVE_STEPS and s not in LABEL_STEPS]
        if "n_base_steps" in stored and kind in NAMED_COLUMN_KINDS:
            later = [s for s in later if s not in COLUMN_STEPS
                     and (kind not in GRAPH_FREE_KINDS or s not in GRAPH_STEPS)]
        words = list(dict.fromkeys(_STEP_WORDS.get(s, s.replace("_", " ")) for s in later))
        if words:
            return f"{', '.join(words[:3])}{' and more' if len(words) > 3 else ''} after this result"
    return "the data changed after this result"


def graph_read_stale(adaptor: Any, stored: dict[str, Any] | None) -> str | None:
    """Why a result that read the neighbour graph no longer matches the data, from the
    ``fingerprint`` it was stored with: the cells changed, or a ``GRAPH_READ_STEPS`` step ran
    since. None while it matches (or with no fingerprint to compare)."""
    if not isinstance(stored, dict):
        return None
    now = fingerprint(adaptor)
    if now is None:
        return None
    if stored.get("n_cells") != now.get("n_cells") or stored.get("cells") != now.get("cells"):
        return "the cells changed after this result (filtered or reloaded)"
    try:
        steps = _history_steps(adaptor)
    except Exception:  # a test double
        return None
    start = stored.get("n_steps")
    if not isinstance(start, int) or not 0 <= start <= len(steps):
        return None
    later = [s for s in steps[start:] if s in GRAPH_READ_STEPS]
    if not later:
        return None
    words = list(dict.fromkeys(_STEP_WORDS.get(s, s.replace("_", " ")) for s in later))
    return f"{', '.join(words)} after this result"


def entry_stale(dataset_id: str, result_id: str | None, adaptor: Any) -> str | None:
    """A result's stale reason as ``list_results`` gives it, also for one the index does not
    hold (``unlisted``); None when it is current, deleted or unknown."""
    if not result_id:
        return None
    e = (next((e for e in entries(dataset_id, adaptor=adaptor) if e["id"] == result_id), None)
         or unlisted(dataset_id, result_id, adaptor))
    return (e.get("stale_reason") or "the data changed after this result") if e and e.get("stale") else None


def safe_id(value: str | None) -> bool:
    return _safe(value)


def cells_hash(adata: Any) -> str:
    """A hash of the cell barcodes in order."""
    h = hashlib.sha256(f"{adata.n_obs}\n".encode())
    names = adata.obs_names
    for start in range(0, len(names), 100_000):
        h.update("\n".join(map(str, names[start:start + 100_000])).encode())
    return h.hexdigest()[:16]


def column_fingerprint(adaptor_or_adata: Any, column: str, cells: str | None = None) -> dict[str, Any] | None:
    """The cells and one obs column's labels: what a column's markers and
    enrichment were computed on (a re-clustering or relabelling changes it, a
    re-run of something else does not)."""
    try:
        adata = getattr(adaptor_or_adata, "adata", adaptor_or_adata)
        out = {"column": column, "n_cells": int(adata.n_obs), "cells": cells or cells_hash(adata), "labels": None}
        if column in adata.obs.columns:
            s = adata.obs[column]
            h = hashlib.sha256()
            if isinstance(s.dtype, pd.CategoricalDtype):  # the labels, not their order
                cats = sorted(map(str, s.cat.categories))
                codes = pd.Categorical(s.astype(str).where(s.notna(), None), categories=cats).codes
                h.update(np.ascontiguousarray(codes).tobytes())
                h.update("\n".join(cats).encode())
            else:
                h.update("\n".join(s.astype(str)).encode())
            out["labels"] = h.hexdigest()[:16]
        return out
    except Exception:
        return None


def _current_fingerprint(adaptor: Any, stored: dict[str, Any], cache: dict) -> dict[str, Any] | None:
    if "column" in stored:
        col = stored["column"]
        if col not in cache:
            cache[col] = column_fingerprint(adaptor, col)
        return cache[col]
    if "" not in cache:
        cache[""] = fingerprint(adaptor)
    return cache[""]


def digest(value: Any) -> str:
    """A content hash of a storable value (for telling a re-computed result from
    the same one read again)."""
    if isinstance(value, str):
        return hashlib.sha256(value.encode()).hexdigest()
    parts = _Parts()
    tree = _encode(_key_sorted(value), parts)  # arrays are named in walk order: walk sorted
    h = hashlib.sha256(json.dumps(tree, sort_keys=True, default=str).encode())
    for name in sorted(parts.arrays):
        a = np.ascontiguousarray(parts.arrays[name])
        h.update(f"{name}{a.dtype.str}{a.dtype.names}{a.shape}".encode())
        h.update(a.tobytes())
    for name in sorted(parts.tables):
        df = parts.tables[name]
        h.update(f"{name}{list(map(str, df.columns))}{list(map(str, df.dtypes))}".encode())
        h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return h.hexdigest()


def _key_sorted(value: Any) -> Any:
    """Dicts (inside dicts, lists and tuples) rebuilt in key order: a result read
    back from an h5ad has its keys in another order than when computed."""
    if isinstance(value, dict):
        try:
            items = sorted(value.items(), key=lambda kv: str(kv[0]))
        except TypeError:
            items = list(value.items())
        return {k: _key_sorted(v) for k, v in items}
    if isinstance(value, list):
        return [_key_sorted(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_key_sorted(v) for v in value)
    return value


def _version() -> str:
    from scview.core import provenance
    return provenance._scview_version()


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

class _Parts:
    def __init__(self) -> None:
        self.tables: dict[str, pd.DataFrame] = {}
        self.arrays: dict[str, np.ndarray] = {}


def _encode(obj: Any, parts: _Parts) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, pd.DataFrame):
        name = f"t{len(parts.tables)}"
        parts.tables[name] = obj
        return {"__df__": name}
    if isinstance(obj, pd.Series):
        name = f"t{len(parts.tables)}"
        parts.tables[name] = obj.to_frame(name="__value__")
        return {"__series__": name, "name": _encode(obj.name, parts)}
    if sp.issparse(obj):
        m = obj.tocsc() if obj.format == "csc" else obj.tocsr()
        return {"__sparse__": m.format, "shape": list(m.shape),
                "data": _encode(m.data, parts), "indices": _encode(m.indices, parts),
                "indptr": _encode(m.indptr, parts)}
    if isinstance(obj, np.ndarray):
        if obj.dtype.names and any(obj.dtype[n].kind == "O" for n in obj.dtype.names):
            obj = _text_fields(obj)  # scanpy's marker recarrays hold str objects
            if obj is None:
                raise TypeError("cannot store a structured array with non-text object fields")
        if obj.dtype == object:
            if all(isinstance(v, str) for v in obj.ravel()):
                obj = obj.astype(str)
            else:
                return {"__list_array__": _encode(obj.tolist(), parts)}
        name = f"a{len(parts.arrays)}"
        parts.arrays[name] = obj
        return {"__nd__": name}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls = type(obj)
        return {"__dc__": f"{cls.__module__}:{cls.__qualname__}",
                "f": {f.name: _encode(getattr(obj, f.name), parts) for f in dataclasses.fields(obj)}}
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode(v, parts) for v in obj]}
    if isinstance(obj, (list, set, frozenset)):
        return [_encode(v, parts) for v in obj]
    if isinstance(obj, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in obj):
            return {k: _encode(v, parts) for k, v in obj.items()}
        return {"__items__": [[_encode(k, parts), _encode(v, parts)] for k, v in obj.items()]}
    raise TypeError(f"cannot store a {type(obj).__name__}")


def _text_fields(arr: np.ndarray) -> np.ndarray | None:
    """A structured array with its object fields as fixed-width text, or None when
    one holds anything but strings."""
    fields = []
    for name in arr.dtype.names:
        dt = arr.dtype[name]
        if dt.kind == "O":
            col = arr[name].ravel()
            if not all(isinstance(v, str) for v in col):
                return None
            dt = np.dtype(f"<U{max((len(v) for v in col), default=1) or 1}")
        fields.append((name, dt))
    out = np.empty(arr.shape, dtype=fields)
    for name in arr.dtype.names:
        out[name] = arr[name]
    return out


def _decode(obj: Any, tables: dict[str, pd.DataFrame], arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(obj, list):
        return [_decode(v, tables, arrays) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if "__df__" in obj:
        return tables[obj["__df__"]]
    if "__series__" in obj:
        s = tables[obj["__series__"]]["__value__"]
        s.name = _decode(obj["name"], tables, arrays)
        return s
    if "__nd__" in obj:
        return arrays[obj["__nd__"]]
    if "__list_array__" in obj:
        vals = _decode(obj["__list_array__"], tables, arrays)
        out = np.empty(len(vals), dtype=object)
        out[:] = vals
        return out
    if "__sparse__" in obj:
        cls = sp.csc_matrix if obj["__sparse__"] == "csc" else sp.csr_matrix
        return cls((_decode(obj["data"], tables, arrays), _decode(obj["indices"], tables, arrays),
                    _decode(obj["indptr"], tables, arrays)), shape=tuple(obj["shape"]))
    if "__tuple__" in obj:
        return tuple(_decode(v, tables, arrays) for v in obj["__tuple__"])
    if "__items__" in obj:
        return {_hashable(_decode(k, tables, arrays)): _decode(v, tables, arrays) for k, v in obj["__items__"]}
    if "__dc__" in obj:
        module, _, name = obj["__dc__"].partition(":")
        if not module.startswith(TRUSTED_MODULES):
            raise ValueError(f"refusing to rebuild {obj['__dc__']}")
        cls: Any = importlib.import_module(module)
        for part in name.split("."):
            cls = getattr(cls, part)
        if not dataclasses.is_dataclass(cls):
            raise ValueError(f"{obj['__dc__']} is not a dataclass")
        inst = cls.__new__(cls)
        for k, v in obj["f"].items():
            object.__setattr__(inst, k, _decode(v, tables, arrays))
        return inst
    return {k: _decode(v, tables, arrays) for k, v in obj.items()}


def _hashable(v: Any) -> Any:
    return tuple(_hashable(x) for x in v) if isinstance(v, list) else v


def is_p_column(name: Any) -> bool:
    return bool(_P_COLUMN.search(str(name)))


def narrow(df: pd.DataFrame) -> pd.DataFrame:
    """Floats to float32 (not p-value columns), integers to the smallest type
    that holds their range. Repeated strings need nothing: Parquet's dictionary
    encoding stores each once (and a category dtype would change groupby)."""
    out = {}
    for col in df.columns:
        s = df[col]
        kind = s.dtype.kind
        if kind == "f" and s.dtype.itemsize > 4 and not is_p_column(col):
            s = s.astype(np.float32)
        elif kind in "iu" and len(s):
            s = pd.to_numeric(s, downcast="unsigned" if kind == "u" or s.min() >= 0 else "integer")
        out[col] = s
    narrowed = pd.DataFrame(out, index=df.index)
    narrowed.columns = df.columns
    return narrowed


def _write_table(df: pd.DataFrame, path: Path) -> None:
    df = narrow(df)
    renamed = [str(c) for c in df.columns]
    if renamed != list(df.columns):
        if len(set(renamed)) != len(renamed):
            raise TypeError("column names collide as text")
        df = df.copy()
        df.columns = renamed
    df.to_parquet(path, engine="pyarrow", compression="zstd", compression_level=3, index=True)


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def _dir(dataset_id: str) -> Path:
    if not _safe(dataset_id):
        raise ValueError("bad dataset id")
    return root() / dataset_id


def _read_index(dataset_id: str) -> list[dict[str, Any]]:
    path = _dir(dataset_id) / INDEX
    try:
        data = json.loads(path.read_text())
        out = list(data.get("results") or [])
    except FileNotFoundError:
        return []
    except (ValueError, OSError) as exc:
        logger.warning("results index for %s unreadable (%s); starting a new one", dataset_id, exc)
        return []
    if _upgrade_keys(out):  # callers hold _lock
        _restatus(out)
        try:
            _write_index(dataset_id, out)
        except OSError as exc:  # read as upgraded anyway; written with the next change
            logger.warning("results index for %s: upgraded keys not saved (%s)", dataset_id, exc)
    return out


_MILO_LABEL = re.compile(r"^Milo neighbourhoods: (.+ vs .+) \(.*\)$")


def _upgrade_keys(entries: list[dict[str, Any]]) -> bool:
    """Give results stored under an older key the key they would get now. Milo before v0.81.0
    keyed a run by its condition column only (``cond|sample|settings``), so two comparisons of
    one column superseded each other and a new run of the same comparison (keyed
    ``cond:B vs A|sample|settings``) did not supersede the old one. The comparison is in the
    label of both. True when any key changed."""
    changed = False
    for e in entries:
        if e.get("kind") != "milo":
            continue
        head, sep, rest = str(e.get("key", "")).partition("|")
        m = _MILO_LABEL.match(str(e.get("label", "")))
        if not sep or " vs " in head or m is None:
            continue
        e["key"] = f"{head}:{m.group(1)}|{rest}"
        changed = True
    return changed


def _restatus(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Primary / superseded again after keys changed, as ``_retain`` marks them; nothing dropped."""
    seen: dict[tuple[str, str], int] = {}
    for e in sorted(entries, key=lambda e: e["created_at"], reverse=True):
        k = (e["kind"], e["key"])
        n = seen.get(k, 1 if e.get("archived") else 0)
        seen[k] = n + 1
        if e["status"] != "pinned":
            e["status"] = "primary" if n == 0 else "superseded"
    return entries


def _read_deleted(dataset_id: str) -> dict[str, list[str]]:
    """The deleted ids the index keeps (``_FILE_KINDS``), by kind; callers hold ``_lock``."""
    try:
        return dict(json.loads((_dir(dataset_id) / INDEX).read_text()).get("deleted") or {})
    except (ValueError, OSError):
        return {}


def _write_index(dataset_id: str, entries: list[dict[str, Any]], deleted: dict[str, list[str]] | None = None) -> None:
    """``deleted``: the deleted ids to keep (default: those the index holds)."""
    deleted = _read_deleted(dataset_id) if deleted is None else deleted
    d = _dir(dataset_id)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{INDEX}.{uuid.uuid4().hex}"
    tmp.write_text(json.dumps({"format": FORMAT, "results": entries, **({"deleted": deleted} if deleted else {})},
                              indent=1, default=str))
    tmp.replace(d / INDEX)


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def _retain(dataset_id: str, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark superseded results and drop what retention lets go (oldest first)."""
    entries = sorted(entries, key=lambda e: e["created_at"], reverse=True)
    seen: dict[tuple[str, str], int] = {}
    primaries: dict[str, int] = {}
    keep: list[dict[str, Any]] = []
    for e in entries:
        k = (e["kind"], e["key"])
        # An archived result's primary is in the h5ad (markers, enrichment), not here.
        n = seen.get(k, 1 if e.get("archived") else 0)
        seen[k] = n + 1
        if e["status"] != "pinned":
            e["status"] = "primary" if n == 0 else "superseded"
        if e["status"] == "superseded" and n > KEEP_SUPERSEDED:
            continue
        if e["status"] == "primary":
            primaries[e["kind"]] = primaries.get(e["kind"], 0) + 1
            if primaries[e["kind"]] > KEEP_PER_KIND:
                continue
        keep.append(e)
    total = sum(e.get("bytes", 0) for e in keep)
    if total > MAX_BYTES:
        order = sorted((e for e in keep if e["status"] != "pinned"),
                       key=lambda e: (e["status"] == "primary", e["created_at"]))
        drop = set()
        for e in order:
            if total <= MAX_BYTES:
                break
            drop.add(e["id"])
            total -= e.get("bytes", 0)
        keep = [e for e in keep if e["id"] not in drop]
    kept_ids = {e["id"] for e in keep}
    for e in entries:
        if e["id"] not in kept_ids:
            shutil.rmtree(_dir(dataset_id) / e["id"], ignore_errors=True)
    return keep


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _save(dataset_id: str, entry: dict[str, Any], value: Any) -> None:
    rdir = _dir(dataset_id) / entry["id"]
    tmp = rdir.with_name(f".{entry['id']}.{uuid.uuid4().hex}")
    try:
        parts = _Parts()
        tree = _encode(value, parts)
        tmp.mkdir(parents=True)
        for name, df in parts.tables.items():
            _write_table(df, tmp / f"{name}.parquet")
        if parts.arrays:
            np.savez_compressed(tmp / "arrays.npz", **parts.arrays)
        # gzip: enrichment payloads are JSON text of a few MB each
        (tmp / RESULT).write_bytes(gzip.compress(json.dumps({"entry": entry, "value": tree}).encode(), 6))
        entry["bytes"] = _dir_bytes(tmp)
        with _lock:
            shutil.rmtree(rdir, ignore_errors=True)
            tmp.replace(rdir)
            entries = [e for e in _read_index(dataset_id) if e["id"] != entry["id"]]
            deleted = _read_deleted(dataset_id)
            deleted.pop(entry["kind"], None)  # the new run took the old file's place
            _write_index(dataset_id, _retain(dataset_id, entries + [entry]), deleted)
            _deleted.discard(entry["id"])
    except Exception:
        logger.exception("could not store %s result %s for %s", entry.get("kind"), entry.get("id"), dataset_id)
        shutil.rmtree(tmp, ignore_errors=True)


def keep(
    target: Any,
    kind: str,
    value: Any,
    *,
    key: str = "",
    label: str = "",
    params: dict[str, Any] | None = None,
    result_id: str | None = None,
    adaptor: Any = None,
    computed_on: dict[str, Any] | None = None,
    archived: bool = False,
    warnings: list[str] | None = None,
) -> Future | None:
    """Store ``value`` for a dataset (``target`` is its adaptor or its id) in the
    background; returns the write's future (tests wait on it), or None when the
    dataset is unknown. ``key`` names what the result is about: a newer result of
    the same kind and key supersedes it. ``archived``: an older copy of a result
    whose current one lives in the h5ad (always superseded here); ``computed_on``
    is the fingerprint of the data it was computed on (default: the adaptor's now).
    ``warnings``: what to read the result with, kept on the entry (``GET .../results/{id}``)."""
    if isinstance(target, str):
        dataset_id = target
    else:
        adaptor = target
        dataset_id = dataset_id_of(target)
    if not _safe(dataset_id) or (result_id is not None and not _safe(result_id)):
        return None
    result_id = result_id or uuid.uuid4().hex
    note_copy(adaptor, value, result_id)
    fp = computed_on if computed_on is not None else (fingerprint(adaptor) if adaptor is not None else None)
    if computed_on is None and fp is not None:
        used = used_user_columns(adaptor, params, value, kind=kind)
        if used:
            fp = {**fp, "columns": used}
    entry = {
        "id": result_id, "kind": kind, "key": str(key), "label": label,
        "params": params or {}, "created_at": time.time(), "version": _version(),
        "status": "superseded" if archived else "primary",
        "fingerprint": fp,
    }
    if archived:
        entry["archived"] = True
    if warnings:
        entry["warnings"] = [str(w) for w in warnings]
    with _lock:
        _deleted.discard(entry["id"])  # stored again under the same id (GSEA: the run's settings)
        _handed[entry["id"]] = (dataset_id, dict(entry))
        while len(_handed) > _KEEP_HANDED:
            _handed.popitem(last=False)
    return _writer.submit(_save, dataset_id, entry, value)


def flush() -> None:
    """Wait for the writes queued so far."""
    _writer.submit(lambda: None).result()


def _method_stale_reason(entry: dict[str, Any]) -> str | None:
    """Why a result whose method was since corrected is stale whatever the data, or None."""
    if entry.get("kind") not in ("atac_motif_enrichment", "atac_chromvar"):
        return None
    from scview.core import atac_motifs

    return atac_motifs.scan_stale_reason(entry.get("params"))


def entries(dataset_id: str, kind: str | None = None, adaptor: Any = None) -> list[dict[str, Any]]:
    """The dataset's stored results, newest first, each with ``stale`` when the
    adaptor is given (None when it is not, or the entry has no fingerprint). A motif result
    from a scan before its correction is stale either way."""
    if not _safe(dataset_id):
        return []
    with _lock:
        out = [dict(e) for e in _read_index(dataset_id) if kind is None or e["kind"] == kind]
    _mark_stale(out, adaptor)
    return sorted(out, key=lambda e: e["created_at"], reverse=True)


def unlisted(dataset_id: str, result_id: str, adaptor: Any = None) -> dict[str, Any] | None:
    """The entry of a result handed to ``keep`` in this process, marked as ``entries`` does,
    for a run whose entry the index does not hold: not written yet, or dropped by the size
    cap. None once deleted, or when it was never handed over."""
    with _lock:
        owner, entry = _handed.get(result_id, (None, None))
        if entry is None or owner != dataset_id or result_id in _deleted:
            return None
        out = [dict(entry)]
    _mark_stale(out, adaptor)
    return out[0]


def was_deleted(result_id: str | None, dataset_id: str | None = None) -> bool:
    """Whether the user deleted this result (in this process): a copy still in memory is not
    to be offered. With ``dataset_id``, also before a restart, for the ``_FILE_KINDS``."""
    if result_id in _deleted:
        return True
    if not _safe(dataset_id):
        return False
    with _lock:
        return any(result_id in ids for ids in _read_deleted(dataset_id).values())


def note_copy(adaptor: Any, value: Any, result_id: str) -> None:
    """Note which stored result ``value`` is, for ``copy_id``: before a module caches it."""
    if adaptor is None:
        return
    try:
        with _lock:
            _copies.setdefault(adaptor, {})[id(value)] = result_id
    except TypeError:  # not weak-referenceable (a test double)
        pass


def hold(cache: Any, lock: Any, adaptor: Any, value: Any, result_id: str) -> bool:
    """``cache[adaptor] = value``, noted under its stored id first; False for a test double."""
    note_copy(adaptor, value, result_id)
    try:
        with lock:
            cache[adaptor] = value
        return True
    except TypeError:  # not weak-referenceable
        return False


def copy_id(adaptor: Any, value: Any) -> str | None:
    """The stored id of a result a module holds in memory (the object it gave ``keep`` or
    got from ``latest`` for this adaptor), or None."""
    try:
        with _lock:
            return _copies.get(adaptor, {}).get(id(value))
    except TypeError:  # not weak-referenceable (a test double)
        return None


def is_deleted_copy(adaptor: Any, value: Any) -> bool:
    """Whether a result a module still holds in memory was deleted by the user: it is not to
    be served. False for one never stored."""
    return was_deleted(copy_id(adaptor, value))


def _mark_stale(out: list[dict[str, Any]], adaptor: Any) -> None:
    """Set ``stale`` and ``stale_reason`` on entries (see ``entries``)."""
    cache: dict = {}
    hashes: dict[str, str | None] = {}

    def columns_now(names: list[str]) -> dict[str, str | None]:
        for c in names:
            if c not in hashes:
                hashes[c] = (column_fingerprint(adaptor, c, cells="-") or {}).get("labels")
        return {c: hashes[c] for c in names}

    steps: list[str] | None = None
    for e in out:
        fp = e.get("fingerprint")
        now = _current_fingerprint(adaptor, fp, cache) if adaptor is not None and fp else None
        e["stale"] = None if now is None else _is_stale(fp, now, columns_now, e.get("kind"))
        if e["stale"] and "column" not in fp:
            try:
                steps = _history_steps(adaptor) if steps is None else steps
            except Exception:  # a test double
                steps = []
            e["stale_reason"] = stale_reason(fp, now, steps, columns_now, e.get("kind"))
        elif e["stale"]:
            e["stale_reason"] = f"labels of '{fp['column']}' or the cells changed after this result"
        else:
            reason = _method_stale_reason(e)
            if reason:
                e["stale"], e["stale_reason"] = True, reason


def load(dataset_id: str, result_id: str) -> tuple[dict[str, Any], Any] | None:
    """A stored result's entry and value, or None when it is gone or unreadable."""
    if not _safe(dataset_id) or not _safe(result_id):
        return None
    rdir = _dir(dataset_id) / result_id
    try:
        doc = json.loads(gzip.decompress((rdir / RESULT).read_bytes()))
        tables = {p.stem: pd.read_parquet(p) for p in rdir.glob("t*.parquet")}
        arrays: dict[str, np.ndarray] = {}
        if (rdir / "arrays.npz").exists():
            with np.load(rdir / "arrays.npz", allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        return doc["entry"], _decode(doc["value"], tables, arrays)
    except FileNotFoundError:
        return None
    except Exception:
        logger.exception("could not read stored result %s for %s", result_id, dataset_id)
        return None


def latest(adaptor: Any, kind: str, key: str | None = None, *, current_only: bool = True) -> Any | None:
    """The newest stored value of a kind (and key) for the adaptor's dataset;
    with ``current_only``, only one computed on the data the adaptor holds now."""
    dataset_id = dataset_id_of(adaptor)
    if dataset_id is None:
        return None
    for e in entries(dataset_id, kind, adaptor=adaptor if current_only else None):
        if key is not None and e["key"] != key:
            continue
        if current_only and e["stale"]:
            continue
        got = load(dataset_id, e["id"])
        if got is not None:
            note_copy(adaptor, got[1], e["id"])
            return got[1]
    return None


def set_pinned(dataset_id: str, result_id: str, pinned: bool) -> bool:
    """Pin a result (never dropped by retention) or let it go back to the usual
    rules; whether it exists."""
    def _run() -> bool:
        with _lock:
            current = _read_index(dataset_id)
            e = next((e for e in current if e["id"] == result_id), None)
            if e is None:
                return False
            e["status"] = "pinned" if pinned else ("superseded" if e.get("archived") else "primary")
            _write_index(dataset_id, _retain(dataset_id, current))
            return True
    if not _safe(dataset_id) or not _safe(result_id):
        return False
    return _writer.submit(_run).result()


def delete(dataset_id: str, result_id: str) -> bool:
    def _run() -> bool:
        with _lock:
            current = _read_index(dataset_id)
            left = [e for e in current if e["id"] != result_id]
            if len(left) == len(current):
                return False
            deleted = _read_deleted(dataset_id)
            for e in current:
                if e["id"] == result_id and e["kind"] in _FILE_KINDS:
                    deleted[e["kind"]] = [*deleted.get(e["kind"], []), result_id]
            shutil.rmtree(_dir(dataset_id) / result_id, ignore_errors=True)
            _write_index(dataset_id, _retain(dataset_id, left), deleted)
            _deleted.add(result_id)
            _handed.pop(result_id, None)
            return True
    if not _safe(dataset_id) or not _safe(result_id):
        return False
    return _writer.submit(_run).result()


def delete_dataset(dataset_id: str) -> None:
    """Remove a dataset's results (after the writes queued for it)."""
    if _safe(dataset_id):
        _writer.submit(shutil.rmtree, _dir(dataset_id), True).result()


def remembered(cache: Any, lock: Any, adaptor: Any, kind: str, key: str | None = None) -> Any | None:
    """``cache[adaptor]`` (a module's in-memory last result), else (also once that one was
    deleted) the newest current stored one, put back into the cache. None for a test double."""
    try:
        with lock:
            value = cache.get(adaptor)
    except TypeError:  # not weak-referenceable
        return None
    if value is not None:
        if not is_deleted_copy(adaptor, value):
            return value
        with lock:
            if cache.get(adaptor) is value:
                del cache[adaptor]
    value = latest(adaptor, kind, key)
    if value is not None:
        with lock:
            cache.setdefault(adaptor, value)
    return value


def recall(dataset_id: str, result_id: str, kind: str) -> Any | None:
    """A stored result's value by id, when it is of that kind."""
    got = load(dataset_id, result_id)
    return got[1] if got is not None and got[0].get("kind") == kind else None
