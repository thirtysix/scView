"""The MCP tools: thin wrappers over scView's ``/api/v1`` routes (``mcp/api.py``).

Each tool calls the route the UI calls, so validation, edit locks, memory checks,
large-dataset refusals and provenance are the UI's. What a tool adds is the
shape: the columns that matter, the first ``limit`` rows with the total, numbers
to 4 significant digits (``mcp/compact.py``), the route's warnings named, and the
route's one-sentence error as the tool's error. No tool deletes anything.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import gzip
import io
import json
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import TextContent, ToolAnnotations
from pydantic import Field

from scview.core import request_pins
from scview.core.cell_filter import CellFilter
from scview.core.marker_names import HOW_TEXT
from scview.mcp import api, compact, jobs, params, plots
from scview.mcp.compact import DEFAULT_LIMIT, clamp, dumps, num, pick, rows, table

READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                        open_world_hint=False)
WEB_READ = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)
WEB_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True)

TOOLS: list[tuple[Callable, ToolAnnotations]] = []


def tool(annotations: ToolAnnotations):
    def register(fn: Callable) -> Callable:
        TOOLS.append((fn, annotations))
        return fn
    return register


# --- shared argument types -------------------------------------------------------------

DatasetId = Annotated[str, Field(description="The dataset's id (from list_datasets).")]
Limit = Annotated[int, Field(ge=1, le=compact.MAX_LIMIT, description="Rows to return (default 20, max 200).")]
Filter = Annotated[CellFilter, Field(description=(
    "Cells by conditions joined by AND/OR, as the UI's cell filter: e.g. "
    '{"op":"and","items":[{"kind":"category","column":"donor_id","values":["C1"]},'
    '{"kind":"range","column":"DPS","min":11,"max":11}]}. Items: category (column, values), '
    "range (column, min and/or max), gene (gene, op >,>=,<,<=, value) or a group "
    '{"kind":"group","op":"or","conditions":[...]}. No other keys (an unknown one is refused) and '
    "no negation: list the values to keep instead."))]


P0_NOTE = ("A p value of 0 is what the test returned: below double precision (under about 1e-300), "
           "not rounded here.")


def _max_chars(limit: int) -> int:
    return compact.MAX_CHARS if limit <= DEFAULT_LIMIT else int(compact.MAX_CHARS * limit / DEFAULT_LIMIT)


def _fail(e: api.RouteError) -> ToolError:
    if e.large_dataset:
        return ToolError(f"Refused on a large dataset: {e.detail}")
    return ToolError(e.detail)


_MISSING_COLUMN = re.compile(r"^Column '([^']+)' not found")
_DATASET_PATH = re.compile(r"^/datasets/([^/]+)/")


async def _route_error(e: api.RouteError, path: str) -> ToolError:
    """The route's error; a missing obs column also names the closest columns (any route)."""
    col, ds = _MISSING_COLUMN.match(e.detail or ""), _DATASET_PATH.match(path)
    if col and ds and "Closest:" not in e.detail:
        try:
            return await _column_error(ds.group(1), col.group(1))
        except Exception:  # noqa: BLE001 — the hint is extra; the route's own error stands
            pass
    return _fail(e)


async def _get(path: str, **query: Any) -> Any:
    try:
        return await api.get(path, **query)
    except api.RouteError as e:
        raise await _route_error(e, path) from None


async def _post(path: str, body: Any = None, **query: Any) -> Any:
    try:
        return await api.post(path, body, **query)
    except api.RouteError as e:
        raise await _route_error(e, path) from None


async def _raw(path: str, **query: Any) -> tuple[dict[str, str], bytes]:
    try:
        return await api.request("GET", path, query)
    except api.RouteError as e:
        raise _fail(e) from None


def _ds(dataset_id: str) -> str:
    return f"/datasets/{dataset_id}"


async def _indices(dataset_id: str, flt: CellFilter) -> np.ndarray:
    """The rows matching a filter, from the cell-filter route's bitmask."""
    r = await _post(f"{_ds(dataset_id)}/cells/filter", {"filter": flt.model_dump(), "mask": True})
    bits = np.unpackbits(np.frombuffer(base64.b64decode(r["mask"]), dtype=np.uint8), bitorder="little")
    return np.flatnonzero(bits[: r["n_cells"]])


async def _selection(dataset_id: str, flt: CellFilter) -> dict[str, Any]:
    """The cells matching a filter as a route takes a selection (``/de``, ``/labels``): their
    indices, or ``n_cells`` + the packed bitmask when that is shorter (a list of 100k+ indices
    passes the 512 KB JSON body cap). ``n_matching`` alongside, for the caller's checks."""
    r = await _post(f"{_ds(dataset_id)}/cells/filter", {"filter": flt.model_dump(), "mask": True})
    bits = np.unpackbits(np.frombuffer(base64.b64decode(r["mask"]), dtype=np.uint8), bitorder="little")
    idx = np.flatnonzero(bits[: r["n_cells"]])
    list_chars = int((np.floor(np.log10(np.maximum(idx, 1))) + 2).sum())  # each index's digits and a comma
    if list_chars <= len(r["mask"]):
        return {"indices": idx.tolist(), "n_matching": len(idx)}
    return {"n_cells": int(r["n_cells"]), "bitmask": r["mask"], "n_matching": len(idx)}


# --- data ----------------------------------------------------------------------------------

_LIST_KEYS = ("id", "name", "status", "n_cells", "n_genes", "source", "format", "file_format",
              "created_at", "processed", "error_message")


@tool(READ)
async def list_datasets() -> str:
    """The datasets in this scView library: id, name, status, cells and genes. Start here."""
    data = await _get("/datasets")
    out = [pick(d, *_LIST_KEYS) for d in data]
    return dumps({"datasets": out, "n_total": len(out)})


@tool(READ)
async def get_dataset(dataset_id: DatasetId) -> str:
    """One dataset: cells, genes, processing steps done, embeddings, every obs column (name,
    type and number of values, always all of them), the values of the small categorical
    columns (30 or fewer values, as many as fit; describe_column gives the rest), expression
    layers, active clustering, large-dataset mode, other modalities present, and whether RNA
    velocity counts (spliced and unspliced) are attached. storage says how the matrices are
    held (in memory, backed: read from the file, or large-dataset mode) and what that allows:
    the memory a whole-matrix tool needs to read a backed dataset in, and what large-dataset
    mode turns off (for good, once a run converts the dataset). not_read names the large uns
    entries of the file that scView has no use for and does not read, with their sizes.
    The first call opens the dataset: past 20 s (a large compressed file) it answers with a
    job_id, and job_status gives the same reply."""
    return await jobs.quick_or_job("get_dataset", dataset_id, lambda: _dataset_reply(dataset_id), 10**9,
                                   join=dataset_id not in api.dataset_manager().cached_ids())


async def _dataset_reply(dataset_id: str) -> str:
    """get_dataset's reply (its JSON text)."""
    d = await _get(_ds(dataset_id))
    cols, values = [], {}
    for c in d.get("obs_columns") or []:
        cols.append([c["name"], c.get("dtype"), c.get("n_unique")])
        if c.get("values") is not None and (c.get("n_unique") or 99) <= 30:
            values[c["name"]] = c["values"]
        if c.get("dtype") == "bool" and (c.get("n_unique") or 0) < 2:
            # The route lists both for a bool column (its colour slots): name the one present, from
            # its counts (the column itself as JSON took 0.7 s of the event loop on 355k cells).
            counts = (await _get(f"{_ds(dataset_id)}/metadata/summary", groupby=c["name"]))["counts"]
            values[c["name"]] = sorted(counts)
    out = pick(d, "id", "name", "status", "source", "n_cells", "n_genes", "error_message", "active_clustering",
               "user_annotation_columns", "app_annotation_columns", "available_embeddings",
               "default_expression_layer")
    if isinstance(d.get("subset_of"), dict):  # made of some cells of another dataset (subset_dataset)
        out["subset_of"] = pick(d["subset_of"], "id", "name", "described", "n_cells", "n_parent_cells")
    out["expression_layers"] = [
        (layer.get("key") or layer.get("name")) if isinstance(layer, dict) else layer
        for layer in d.get("expression_layers") or []]
    large = d.get("large")
    out["large_mode"] = bool(large) if not isinstance(large, dict) else bool(large.get("large", True))
    if d.get("status") == "ready":
        out["storage"] = await _storage(dataset_id, out["large_mode"])
    out["modalities"] = [k for k in ("protein", "atac", "perturbation", "hashing", "spatial") if d.get(k)]
    if await asyncio.to_thread(_velocity_attached, dataset_id):
        out["modalities"].append("velocity")
        out["velocity"] = "spliced and unspliced counts attached: get_velocity, then velocity runs it"
    else:
        out["velocity"] = "no spliced/unspliced counts: upload_instructions shows how to attach them"
    out.update(_spatial_summary(d))
    if isinstance(d.get("uns_left_out"), dict):  # core/uns_left_out.py
        out["not_read"] = d["uns_left_out"].get("note")
    if d.get("status") == "ready":
        try:
            recipe = await api.get(f"{_ds(dataset_id)}/recipe")
            out["steps_done"] = _runs([s.get("step") for s in recipe.get("recipe") or []])
        except api.RouteError:
            pass
    # Every column's name and type, never cut (Yang 2021: 22 of 45 shown, the author labels
    # among the hidden); the small columns' values while they fit, fewest values first.
    out["obs_columns"] = {"columns": ["name", "dtype", "n_unique"], "rows": cols, "n_total": len(cols)}
    budget = compact.MAX_CHARS - len(dumps(out, 10**9))
    kept, left = {}, []
    for name, vals in sorted(values.items(), key=lambda kv: len(json.dumps(kv[1], default=str))):
        size = len(json.dumps({name: vals}, default=str))
        if size <= budget:
            kept[name] = vals
            budget -= size
        else:
            left.append(name)
    out["column_values"] = {name: kept[name] for name in values if name in kept}
    if left:
        out["column_values_left_out"] = f"{', '.join(left)}: describe_column lists them"
    return dumps(out, 10**9)


def _velocity_attached(dataset_id: str) -> bool:
    """Spliced and unspliced counts in the dataset's store (a file check: nothing is loaded)."""
    from scview.core import velocity_input

    return bool(velocity_input.has_store(api.dataset_manager().data_dir, dataset_id))


MAX_SECTIONS_LISTED = 40


def _spatial_summary(d: dict[str, Any]) -> dict[str, Any]:
    """A spatial dataset's positions as plot and the spatial tools take them: ``spatial`` among
    the embeddings, its sections (library_id) with their spots, the off-tissue spots left out
    at import (as get_recipe records it), and a spatial assay imported without positions."""
    out: dict[str, Any] = {}
    sp = d.get("spatial")
    if isinstance(sp, dict):
        embs = list(d.get("available_embeddings") or [])
        if "spatial" not in embs:
            out["available_embeddings"] = [*embs, "spatial"]
        libs = sp.get("libraries") or []
        out["spatial"] = {**pick(sp, "technology", "unit", "library_column"), "n_sections": len(libs),
                          "sections": [[lib.get("id"), lib.get("n_obs")] for lib in libs[:MAX_SECTIONS_LISTED]]}
        if len(libs) > MAX_SECTIONS_LISTED:
            out["spatial"]["sections_shown"] = f"{MAX_SECTIONS_LISTED} of {len(libs)}"
    if isinstance(d.get("off_tissue"), dict):
        out["off_tissue"] = pick(d["off_tissue"], "removed", "kept", "column", "off_tissue", "kept_reason")
    note = (d.get("public_source") or {}).get("about_spatial_note")
    if note:
        out["spatial_note"] = note
    return out


def _runs(steps: list[Any]) -> list[str]:
    """Steps in order, a step repeated back to back written once with its count
    ('label_cells x13')."""
    out: list[str] = []
    for s in steps:
        name = str(s)
        if out and out[-1].split(" x")[0] == name:
            n = out[-1].partition(" x")[2]
            out[-1] = f"{name} x{int(n or 1) + 1}"
        else:
            out.append(name)
    return out


async def _column_error(dataset_id: str, name: str) -> ToolError:
    """A column that is not there: the closest names, and every column when there are few."""
    names = [c["name"] for c in (await _get(_ds(dataset_id))).get("obs_columns") or []]
    return ToolError(column_message(name, names))


def column_message(name: str, names: list[str]) -> str:
    """'Column ... not found.' with the closest of ``names`` (spelling, or containing it),
    and all of them when there are at most 60."""
    import difflib

    names = [str(n) for n in names]
    lower = {n.lower(): n for n in names}
    close = difflib.get_close_matches(name.lower(), list(lower), n=5, cutoff=0.5)
    close += [lower[n] for n in lower if name.lower() in n and lower[n] not in close][: 5 - len(close)]
    close = [lower.get(c, c) for c in close]
    msg = f"Column '{name}' not found."
    if close:
        msg += f" Closest: {', '.join(close)}."
    if len(names) <= 60:
        msg += f" The {len(names)} obs columns: {', '.join(names)}."
    else:
        msg += f" The dataset has {len(names)} obs columns: get_dataset lists them all."
    return msg


async def _obs_values(dataset_id: str, column: str) -> pd.Series:
    """One obs column's values (missing as None), or the closest names when it is not there.
    ``attrs["dtype"]``: the column's dtype in obs (a Leiden column of "0".."16" is a category)."""
    try:
        d = await api.get(f"{_ds(dataset_id)}/metadata/{column}", format="json")
    except api.RouteError as e:
        if e.status == 404 and e.detail.startswith("Column"):
            raise await _column_error(dataset_id, column) from None
        raise _fail(e) from None
    s = pd.Series(d["values"], dtype=object)
    s.attrs["dtype"] = d.get("dtype") or ""
    return s


_CATEGORY_DTYPES = ("category", "object", "string", "str", "bool")


def _stored_as_categories(s: pd.Series) -> bool:
    """A category, text or bool column in obs: its values are labels, whatever they look like."""
    return str(s.attrs.get("dtype") or "").lower().startswith(_CATEGORY_DTYPES)


def _is_numeric(s: pd.Series) -> bool:
    if _stored_as_categories(s):
        return False
    present = s.dropna()
    if present.empty or present.map(type).eq(bool).any():
        return False
    return bool(pd.to_numeric(present, errors="coerce").notna().all())


def _by_group(values: pd.Series, groups: list[pd.Series], names: list[str]) -> list[dict[str, Any]]:
    """n, missing, mean, median and quartiles of a numeric column per group (cells whose
    group is missing are left out)."""
    frame = pd.DataFrame({f"g{i}": g.astype(str).where(g.notna()) for i, g in enumerate(groups)})
    frame["v"] = pd.to_numeric(values, errors="coerce")
    keys = [f"g{i}" for i in range(len(groups))]
    out = []
    for key, sub in frame.dropna(subset=keys).groupby(keys, sort=True, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        v = sub["v"].dropna()
        rec: dict[str, Any] = dict(zip(names, key))
        rec.update(n=int(len(sub)), n_missing=int(len(sub) - len(v)))
        if len(v):
            q = v.quantile([0.25, 0.5, 0.75]).tolist()
            rec.update(mean=float(v.mean()), median=q[1], q25=q[0], q75=q[2], iqr=q[2] - q[0],
                       min=float(v.min()), max=float(v.max()))
        out.append(rec)
    return out


@tool(READ)
async def describe_column(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="An obs (cell metadata) column.")],
    groupby: Annotated[list[str] | None, Field(max_length=2, description=(
        "One or two obs columns (e.g. ['sample'] or ['donor_id', 'condition']): summarise a numeric "
        "column per group (n, mean, median, quartiles, IQR) instead of over every cell."))] = None,
    limit: Limit = DEFAULT_LIMIT,
    offset: Annotated[int, Field(ge=0, description=(
        "The row to start from: a category's values (largest first), or with groupby the group rows."))] = 0,
) -> str:
    """One obs column: each value's cell count (largest first) for a category (a category or
    text column in obs, even of numbers such as cluster ids), or a numeric summary (min,
    quartiles, max, mean, missing). With groupby, a numeric column
    (depth, genes per cell, % mito, doublet score) per group: per sample, or per donor x
    condition. A missing column's error names the closest columns."""
    s = await _obs_values(dataset_id, column)
    if groupby:
        if column in groupby:
            raise ToolError("groupby must name other columns than the one described.")
        if not _is_numeric(s):
            raise ToolError(f"'{column}' is not numeric: count its values per group with crosstab "
                            f"(row '{column}', col '{groupby[0]}').")
        groups = [await _obs_values(dataset_id, g) for g in groupby]
        recs = _by_group(s, groups, list(groupby))
        n = clamp(limit)
        cols = [*groupby, "n", "n_missing", "mean", "median", "q25", "q75", "iqr", "min", "max"]
        out = {"dataset_id": dataset_id, "column": column, "groupby": list(groupby),
               "n_cells": int(len(s)), "n_missing": int(s.isna().sum()),
               "n_without_group": int(sum(pd.concat(groups, axis=1).isna().any(axis=1))),
               "offset": offset, **table(recs[offset:], cols, n)}
        out["n_total"] = len(recs)
        if offset + n < len(recs):
            out["next_offset"] = offset + n
        return dumps(out, _max_chars(limit))
    out: dict[str, Any] = {"dataset_id": dataset_id, "column": column, "n_cells": int(len(s)),
                           "n_missing": int(s.isna().sum())}
    numeric = pd.to_numeric(s, errors="coerce")
    if s.notna().any() and numeric.notna().sum() == s.notna().sum() and s.map(type).ne(bool).all() \
            and s.nunique() > 12 and not _stored_as_categories(s):
        q = numeric.quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
        out.update(kind="numeric", min=q[0], q25=q[1], median=q[2], q75=q[3], max=q[4],
                   mean=float(numeric.mean()))
    else:
        counts = s.astype(str).where(s.notna()).value_counts()
        page = counts.iloc[offset:offset + clamp(limit)]
        out.update(kind="categories", n_values=int(len(counts)),
                   counts=[[str(k), int(v)] for k, v in page.items()])
        if offset:
            out["offset"] = offset
        if len(counts) > offset + clamp(limit):
            out["n_shown"] = len(page)
            out["next_offset"] = offset + clamp(limit)
    return dumps(out, _max_chars(limit))


@tool(READ)
async def crosstab(dataset_id: DatasetId,
                   row: Annotated[str, Field(description="Obs column for the rows.")],
                   col: Annotated[str, Field(description="Obs column for the columns.")],
                   limit: Limit = DEFAULT_LIMIT) -> str:
    """Cell counts for every pair of values of two obs columns (e.g. donor x condition,
    cell type x condition): which donors are in which condition, and how many cells."""
    try:
        d = await api.get(f"{_ds(dataset_id)}/metadata/crosstab", row=row, col=col)
    except api.RouteError as e:
        if e.status == 404 and "not found" in e.detail.lower() and "dataset" not in e.detail.lower():
            names = [c["name"] for c in (await _get(_ds(dataset_id))).get("obs_columns") or []]
            missing = next((c for c in (row, col) if c not in names), None)
            if missing is not None:
                raise ToolError(column_message(missing, names)) from None
        raise _fail(e) from None
    return dumps({"dataset_id": dataset_id, **d}, _max_chars(limit))


@tool(READ)
async def memory_status() -> str:
    """The memory scView may use, uses now and has left (bytes, and GB), and whether the
    previous backend was killed (most often for memory)."""
    d = await _get("/system/memory")
    out = dict(d)
    for k in ("limit_bytes", "used_bytes", "available_bytes"):
        if isinstance(d.get(k), (int, float)):
            out[k.replace("_bytes", "_gb")] = round(d[k] / 2**30, 2)
    return dumps(out)


@tool(WRITE)
async def close_dataset(dataset_id: DatasetId) -> str:
    """Close a dataset: drop it from memory, a copy read in from its file included (after cell-
    level markers on a backed dataset, get_dataset's storage says in_memory). It stays in the
    library and opens again on the next call. Use it when memory_status shows little left for
    the next tool. Refused while a run, an edit or another request is working on it."""
    r = await _post(f"{_ds(dataset_id)}/close")
    return dumps({"dataset_id": dataset_id, **{k: v for k, v in r.items() if k != "id"}})


# --- public datasets (CELLxGENE Discover) -----------------------------------------------------

@tool(WEB_READ)
async def search_public_datasets(
    query: Annotated[str | None, Field(description=(
        "Words (not a phrase), each anywhere in the title, collection name, the collection's "
        "description (its abstract) or Discover's publication label, or at a word start in the paper's "
        "author names (any author, from Crossref; 'Stephenson', 'Stephenson E') or title; a DOI or a "
        "Discover id or link is matched whole. With no dataset holding them all, those with the most."))] = None,
    organism: Annotated[str | None, Field(description="e.g. Homo sapiens")] = None,
    tissue: Annotated[str | None, Field(description="e.g. blood")] = None,
    disease: Annotated[str | None, Field(description="e.g. COVID-19")] = None,
    assay: Annotated[str | None, Field(description=(
        "e.g. 10x 3' v3. Tissue, disease and assay match the exact name first; when no dataset "
        "has it, names holding its words (Visium -> Visium Spatial Gene Expression V1), "
        "listed under matched."))] = None,
    max_mb: Annotated[float | None, Field(gt=0, description="Largest download, MB.")] = None,
    sort: Annotated[Literal["cells", "size", "title", "newest"], Field(
        description="Order: most cells first (default), largest download, title, or newest.")] = "cells",
    limit: Limit = DEFAULT_LIMIT,
    offset: Annotated[int, Field(ge=0, description=(
        "The match to start from: page through the matches with the reply's next_offset."))] = 0,
) -> str:
    """Search CELLxGENE Discover's public datasets (listing cached a day). Check one's memory
    need with check_public_dataset; import it with import_public_dataset and its
    dataset_version_id. A page holds up to limit matches, fewer when they do not fit the
    reply: n_shown and next_offset say where the next page starts.
    A cold listing (fetched once a day) can take 20-30 s: a job past 20 s (job_status)."""
    async def reply() -> str:
        d = await _get("/public-import/discover/datasets", q=query, organism=organism, tissue=tissue,
                       disease=disease, assay=assay, max_mb=max_mb, sort=sort, limit=clamp(limit),
                       offset=offset)
        found = d.get("datasets") or d.get("results") or []
        keep = ("dataset_version_id", "dataset_id", "title", "collection_name", "cell_count", "size_bytes",
                "organism", "tissue", "disease", "assay", "citation")
        out = []
        for r in found:
            e = pick(r, *keep)
            if "size_bytes" in e:
                e["size_mb"] = round(e.pop("size_bytes") / 2**20, 1)
            for k in ("organism", "tissue", "disease", "assay"):
                if isinstance(e.get(k), list):
                    e[k] = e[k][:5]
            paper = r.get("paper") if isinstance(r.get("paper"), dict) else None
            if paper and paper.get("line"):
                e["paper"] = paper["line"]  # "Stephenson E et al. (last: Haniffa M), Nat Med 2021"
            if r.get("matched_by"):
                e["matched_by"] = r["matched_by"]
            out.append(e)
        total = int(d.get("total", d.get("n_total", len(out))) or 0)
        res: dict[str, Any] = {"n_total": total, "offset": offset, "fetched_at": d.get("fetched_at")}
        if d.get("authors_note"):  # author names not (all) searched: one sentence, not an error
            res["authors_note"] = d["authors_note"]
        if d.get("partial"):
            res["partial"] = {**d["partial"], "note": "No dataset has every word: these have the most."}
        if d.get("matched"):
            res["matched"] = d["matched"]
        # Whole records, as many as fit the reply (a cut list said "100 of 200 shown" with no
        # way to the rest): the count shown and the next page's start are then exact.
        budget = _max_chars(limit) - len(dumps(res, 10**9)) - 120
        shown: list[dict[str, Any]] = []
        for e in out:
            size = len(dumps(e, 10**9)) + 1
            if shown and size > budget:
                break
            shown.append(e)
            budget -= size
        res.update(datasets=shown, n_shown=len(shown))
        if offset + len(shown) < total:
            res["next_offset"] = offset + len(shown)
        return dumps(res, 10**9)

    return await jobs.quick_or_job("search_public_datasets", None, reply, 10**9, body={
        "query": query, "organism": organism, "tissue": tissue, "disease": disease, "assay": assay,
        "max_mb": max_mb, "sort": sort, "limit": limit, "offset": offset}, exclusive=False)


def _memory(m: dict[str, Any] | None) -> dict[str, Any]:
    gb = 2**30
    out = pick(m or {}, "verdict", "message", "source", "n_cells", "n_genes")
    for k in ("in_memory_bytes", "backed_bytes", "limit_bytes"):
        if isinstance((m or {}).get(k), (int, float)):
            out[k.replace("_bytes", "_gb")] = round(m[k] / gb, 2)
    return out


@tool(WEB_READ)
async def check_public_dataset(
    dataset_version_id: Annotated[str, Field(description="From search_public_datasets.")],
    dataset_id: Annotated[str | None, Field(
        description="Its dataset_id: needed only for a version no longer current.")] = None,
) -> str:
    """Before an import: one Discover dataset version's size, the disk the import needs, and
    the memory opening it needs (verdict fits in memory / backed: its matrices stay on disk /
    wont_fit; read from the file's header on Discover, nothing is downloaded). A job past 20 s (job_status)."""
    async def reply() -> str:
        d = await _get(f"/public-import/discover/datasets/{dataset_version_id}", dataset_id=dataset_id)
        out = pick(d, "dataset_version_id", "dataset_id", "title", "cell_count", "disk")
        out["size_mb"] = round((d.get("size_bytes") or 0) / 2**20, 1)
        out["memory"] = _memory(d.get("memory"))
        return dumps(out)

    return await jobs.quick_or_job("check_public_dataset", None, reply, body={
        "dataset_version_id": dataset_version_id, "dataset_id": dataset_id}, exclusive=False)


def _line(event: str, data: Any) -> str | None:
    """A job's progress line from one stream event."""
    if not isinstance(data, dict):
        return f"{event}: {str(data)[:200]}"
    if event == "step_start":
        return f"step {data.get('index', 0) + 1}/{data.get('total')}: {data.get('step')} running"
    if event == "step_done":
        how = "skipped" if data.get("skipped") else f"done in {num(data.get('elapsed') or 0)} s"
        return f"step {data.get('index', 0) + 1}: {data.get('step')} {how}"
    if event == "step_error":
        return f"step {data.get('step')} failed: {data.get('error')}"
    if event == "substep":
        return f"{data.get('step')}: {data.get('message') or data.get('label') or data.get('name') or ''}"[:200]
    if event in ("complete", "result"):
        return "finished; reading the result back"
    msg = data.get("message") or data.get("stage") or data.get("step") or data.get("error")
    if event == "progress" and data.get("fraction") is not None:
        msg = f"{msg or ''} {round(100 * float(data['fraction']))}%".strip()
    return f"{event}: {msg}"[:200] if msg else None


@tool(WEB_WRITE)
async def import_public_dataset(
    dataset_version_id: Annotated[str, Field(description="From search_public_datasets.")],
    dataset_id: Annotated[str | None, Field(
        description="Its dataset_id: needed only for a version no longer current.")] = None,
    name: Annotated[str | None, Field(description="Name in the library (default: the title).")] = None,
) -> str:
    """Download a CELLxGENE Discover dataset into the library (a job: returns job_id at once;
    follow it with job_status; the new dataset's id is in the result). Refused before any
    download when the file could not open even with its matrices on disk."""
    body = {"dataset_version_id": dataset_version_id, "dataset_id": dataset_id, "name": name}
    detail = await _get(f"/public-import/discover/datasets/{dataset_version_id}", dataset_id=dataset_id)
    memory = _memory(detail.get("memory"))
    if memory.get("verdict") == "wont_fit":
        raise ToolError(f"Not downloaded: {memory.get('message')}")

    async def cancel(job: jobs.Job) -> None:
        jid = (job.events.get("job") or {}).get("job_id")
        if not jid:
            raise api.RouteError(404, "not started")
        await api.post(f"/public-import/jobs/{jid}/cancel")

    def finish(job: jobs.Job) -> dict[str, Any]:
        return pick(job.events.get("complete"), "dataset_id")

    job = jobs.new("import", None, "/public-import/discover/import-stream", body,
                   progress_line=_line, finish=finish, cancel_route=cancel)
    return dumps({"job_id": job.id, "status": job.status, "memory": memory,
                  "next": "job_status(job_id, wait_seconds=50) until complete"})


# --- QC and processing ---------------------------------------------------------------------------

@tool(READ)
async def assess_dataset(dataset_id: DatasetId) -> str:
    """Which processing steps the data already has (raw counts? normalised? PCA, clusters,
    UMAP?), the species, and the steps scView recommends running next."""
    d = await _get(f"{_ds(dataset_id)}/assessment")
    done, not_done, cautions = {}, {}, []
    for k, v in d.items():
        if isinstance(v, dict) and "done" in v:
            (done if v["done"] else not_done)[k] = v.get("details")
            if v.get("caution"):
                cautions.append(f"{k}: {v['caution']}")
    rest = {k: v for k, v in d.items() if not (isinstance(v, dict) and "done" in v) and v is not None}
    return dumps({"dataset_id": dataset_id, "done": done, "not_done": not_done, "cautions": cautions, **rest})


@tool(READ)
async def qc_filter_preview(
    dataset_id: DatasetId,
    mode: Annotated[Literal["mad", "fixed"] | None, Field(
        description="mad (default): each sample's outliers; fixed: the cut-offs below.")] = None,
    min_genes: Annotated[float | None, Field(description="Fixed mode: fewest genes per cell (default 200).")] = None,
    max_genes: Annotated[float | None, Field(description="Fixed mode: most genes per cell (0 = no cap).")] = None,
    min_counts: Annotated[float | None, Field(description="Fixed mode: fewest counts per cell (0 = none).")] = None,
    max_pct_mt: Annotated[float | None, Field(description="% mito ceiling (default 20).")] = None,
    mad_k: Annotated[float | None, Field(description=(
        "MAD mode: cut counts and genes per cell below each sample's median minus k MADs (log1p; default 5)."))] = None,
    mad_k_mt: Annotated[float | None, Field(description="MAD mode: % mito above median + k MADs (default 3).")] = None,
    genes_floor: Annotated[float | None, Field(ge=0, description=(
        "MAD mode: a sample's genes cut is never below this many genes per cell (default: the data's "
        "own, 200 for cells; 0 = none). It is not applied where it would remove more than half a "
        "sample's cells (floor_skipped)."))] = None,
    pct_mt_floor: Annotated[float | None, Field(ge=0, description=(
        "MAD mode: a sample's % mito bound is never below this (default 2; 0 = none). Nuclei keep little "
        "mito RNA, so median + k MADs can fall to a fraction of a percent: raise it (or max_pct_mt) when the "
        "nuclei warning says % mito removes many cells. The run takes it as qc_pct_mt_floor."))] = None,
    mad_upper: Annotated[bool | None, Field(description=(
        "MAD mode: also cut counts and genes above median + k MADs (default no)."))] = None,
    counts_floor: Annotated[float | None, Field(ge=0, description=(
        "Fewest counts per cell in both modes (default 0 = none; a targeted panel's is 10)."))] = None,
    max_counts: Annotated[float | None, Field(ge=0, description=(
        "Most counts per cell in both modes (default 0 = no cap)."))] = None,
    mito_mode: Annotated[Literal["global", "per_type"] | None, Field(description=(
        "global (default): one % mito rule for every cell; per_type: each cell type's own bound (median + "
        "mad_k_mt MADs), for types that hold more mitochondria (mito_types in the reply)."))] = None,
    mito_type_column: Annotated[str, Field(max_length=256, description=(
        "per_type: the cell-type column (default: the one the step picks)."))] = "",
    mito_type_floor: Annotated[bool | None, Field(description=(
        "per_type: a type's bound is never stricter than the global rule (default no)."))] = None,
    doublet_source: Annotated[Literal["auto", "hashing", "scrublet", "classifier", "consensus", "either"] | None,
                              Field(description=(
        "Whose doublet calls drop_doublets drops (default auto: cell hashing when run, else the detectors' "
        "consensus, else the one that ran)."))] = None,
    drop_hash_negatives: Annotated[bool | None, Field(description=(
        "Also drop cell hashing's negatives (default no)."))] = None,
    min_atac_counts: Annotated[float | None, Field(ge=0, description=(
        "Multiome: fewest ATAC counts in peaks per cell (0 = off; Signac's vignette uses 1,800)."))] = None,
    max_atac_counts: Annotated[float | None, Field(ge=0, description=(
        "Multiome: most ATAC counts in peaks per cell (0 = off; Signac's vignette 100,000)."))] = None,
    max_nucleosome_signal: Annotated[float | None, Field(ge=0, description=(
        "Multiome: highest nucleosome signal (0 = off; Signac's vignette 2). Needs the fragment QC."))] = None,
    min_tss_enrichment: Annotated[float | None, Field(ge=0, description=(
        "Multiome: lowest TSS enrichment (0 = off; Signac's vignette 1). Needs the fragment QC."))] = None,
    grid_mito: Annotated[bool, Field(description=(
        "Spots and bins: apply the % mito rules too (off by default: they cut tissue out)."))] = False,
    drop_doublets: Annotated[bool | None, Field(description="Also drop the cells called doublets (default no).")] = None,
    sample_column: Annotated[str, Field(description="The samples (default: detected).")] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The cells the filtering step would remove with these thresholds (nothing is changed):
    overall, per rule, per sample and per cluster, with warnings for a sample or cluster
    mostly lost; removal_flags names a cell type that loses over 30% or whose loss depends on
    the condition, and last_filtering_flags the same for the cells the last filtering removed. Thresholds left out take the pipeline's defaults; every filtering parameter
    run_pipeline takes can be previewed here, named without its qc_ prefix (qc_pct_mt_floor ->
    pct_mt_floor). In MAD mode each sample's cuts are in mad_thresholds, with the genes cut's
    and the % mito bound's source (the MAD bound or the floor)."""
    d = await _get(f"{_ds(dataset_id)}/qc/filter-preview", mode=mode, min_genes=min_genes,
                   max_genes=max_genes, min_counts=min_counts, max_pct_mt=max_pct_mt, mad_k=mad_k,
                   mad_k_mt=mad_k_mt, genes_floor=genes_floor, pct_mt_floor=pct_mt_floor,
                   mad_upper=mad_upper, counts_floor=counts_floor, max_counts=max_counts,
                   mito_mode=mito_mode, mito_type_column=mito_type_column, mito_type_floor=mito_type_floor,
                   doublet_source=doublet_source, drop_hash_negatives=drop_hash_negatives,
                   min_atac_counts=min_atac_counts, max_atac_counts=max_atac_counts,
                   max_nucleosome_signal=max_nucleosome_signal, min_tss_enrichment=min_tss_enrichment,
                   grid_mito=grid_mito or None, drop_doublets=drop_doublets, sample_column=sample_column)
    n = clamp(limit)
    out = {"dataset_id": dataset_id, **pick(d, "n_cells", "n_removed", "n_kept", "fraction_removed",
                                            "thresholds", "has_mt", "by_criterion", "warnings", "doublets",
                                            "grid_note", "tissue_cells_note", "not_counts_note",
                                            "atac_qc")}
    if d.get("mito_types"):
        out["mito_types"] = d["mito_types"]
    samples = d.get("samples") or {}
    if samples.get("groups"):
        out["samples"] = {"column": samples.get("column"), **table(
            samples["groups"], ["name", "n_cells", "n_removed", "fraction", "median_genes", "median_counts",
                                "median_pct_mt", "flags"], n)}
    mad = d.get("mad") or {}
    if mad.get("samples"):
        # min_genes is the cut that applies; min_genes_by says whether the sample's MAD bound or
        # the genes floor set it (n_floor: cells only the floor removes).
        out["mad_thresholds"] = {**pick(mad, "column", "genes_floor", "counts_floor"), **table(
            mad["samples"], ["name", "min_counts", "max_counts", "min_genes", "min_genes_by", "min_genes_mad",
                             "n_floor", "floor_skipped", "max_genes", "max_pct_mt"], n)}
    clusters = d.get("clusters") or {}
    if clusters.get("groups"):
        out["clusters"] = {"column": clusters.get("column"), **table(
            clusters["groups"], ["name", "n_cells", "n_removed", "fraction"], n)}
    audit = d.get("audit") or {}
    flagged = [dict(t, **(t.get("test") or {})) for t in audit.get("by_type") or []
               if (t.get("test") or {}).get("p") is not None and t["test"]["p"] < 0.05]
    if audit:
        out["removal_by_type_and_condition"] = {
            "label": (audit.get("label") or {}).get("column"),
            "condition": (audit.get("condition") or {}).get("column"),
            "flagged": table(flagged, ["name", "n_cells", "n_removed", "high", "high_rate", "low",
                                       "low_rate", "max_diff_pp", "p"], n)}
    # The audit's flags in words: a cell type losing over 30%, a loss that depends on the condition
    # (QA-13: platelets 34-58% removed by the % mito rule, with nothing in the reply's headline).
    if audit.get("flags"):
        out["removal_flags"] = [f["message"] for f in audit["flags"][:n]]
    rec = d.get("recorded") or {}
    if rec and not rec.get("stale") and rec.get("flags"):
        out["last_filtering_flags"] = [f["message"] for f in rec["flags"][:n]]
    return dumps(out, _max_chars(limit))


Steps = Annotated[list[str], Field(min_length=1, description=(
    "Pipeline steps, run in the pipeline's order. A full run from counts: qc_metrics, "
    "doublet_detection, filtering, normalization, log_transform, highly_variable_genes, scaling, pca, "
    "batch_correction (with params.batch_key), neighbors, clustering, embeddings, marker_genes. "
    "Others: reset_to_counts, ambient_correction, uncorrected_embedding, enrichment, cell_cycle, "
    "dissociation_stress, cell_type_annotation."))]
Params = Annotated[dict[str, Any] | None, Field(description=(
    "Pipeline parameters (only the ones to change; unknown names are refused)."))]


def _check_params(p: dict[str, Any] | None) -> dict[str, Any]:
    p = dict(p or {})
    msg = params.unknown_message(list(p))
    if msg:
        raise ToolError(msg)
    try:
        params.PipelineParamsInput(**p)
    except Exception as e:  # pydantic ValidationError: a value of the wrong type
        raise ToolError(f"Invalid pipeline parameter value: {e}") from None
    return p


def _check_steps(steps: list[str]) -> None:
    from scview.core.step_names import unknown_steps, unknown_steps_message

    bad = unknown_steps(steps)
    if bad:
        raise ToolError(unknown_steps_message(bad))


@tool(READ)
async def sex_check(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="The samples / donors (default: detected).")] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Each sample's sex from its expression (XIST vs Y-chromosome genes): female / male /
    mixed / ambiguous / undetermined with the evidence, against any sex metadata column, and the
    warnings: mismatches (possible swaps), mixed samples, and sex confounded with a condition
    (then XIST and Y genes top any comparison between them). A job past 20 s (job_status)."""

    async def reply() -> str:
        d = await _get(f"{_ds(dataset_id)}/qc/sex", column=column)
        out = {"dataset_id": dataset_id,
               **pick(d, "column", "reason", "species", "metadata_column", "female_genes", "male_genes",
                      "female_genes_missing", "male_genes_missing",
                      "source", "summary", "warnings", "notes"),
               "samples": table(d.get("groups") or [], ["name", "n_cells", "call", "confidence", "metadata",
                                                        "mismatch", "frac_female", "frac_male", "evidence"],
                                clamp(limit)),
               "confounding": [pick(c, "condition", "kind", "levels") for c in d.get("confounding") or []]}
        return dumps(out, _max_chars(limit))

    return await jobs.quick_or_job("sex_check", dataset_id, reply, _max_chars(limit), body={"column": column})


@tool(READ)
async def library_concordance(
    dataset_id: DatasetId,
    sample_column: Annotated[str, Field(description=(
        "The samples / donors whose libraries are compared (default: the donor column the QC "
        "table uses)."))] = "",
    library_column: Annotated[str, Field(description=(
        "The libraries: one value per sequencing library (default: detected: a library / lane / "
        "channel column, a non-person sample column such as biosample_id, or the barcodes' prefix or "
        "-N suffix). A library may pool several samples (SNP- or hashtag-demultiplexed pools): each "
        "sample's cells in each library are then compared (pooled true)."))] = "",
    celltype_column: Annotated[str, Field(description=(
        "The cell types the libraries' mixes are compared over (default: an author cell-type "
        "column, else the clustering)."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Samples sequenced as two or more libraries: each library's cells, median UMIs and
    genes, and a flag when two libraries of one sample differ in cell-type mix (or depth)
    more than different samples alike in condition, tissue and sex do (90% quantile of those
    distances, floor 0.15, chi-square p < 1e-3). A flagged library may hold another sample's
    cells or a failed capture. Pooled libraries (several donors each, demultiplexed) are read
    per donor x library. A sample's libraries from different tissues or conditions are
    compared only within one (``split_by``). ``reason`` says why nothing was checked."""
    d = await _get(f"{_ds(dataset_id)}/qc/libraries", sample_column=sample_column,
                   library_column=library_column, celltype_column=celltype_column)
    samples = []
    for s in d.get("samples") or []:
        pair = s.get("pair") or {}
        samples.append({"name": s.get("name"), "status": s.get("status"), "flags": s.get("flags"),
                        "libraries": [pick(lib, "name", "n_cells", "median_counts", "median_genes", "too_small")
                                      for lib in s.get("libraries") or []],
                        **({"pair": pick(pair, "a", "b", "distance", "p", "above_share", "depth_log2_ratio",
                                         "differing")} if pair else {}),
                        **({"message": s["message"]} if s.get("message") else {})})
    n = clamp(limit)
    out = {"dataset_id": dataset_id,
           **pick(d, "status", "reason", "sample_column", "library_column", "library_source", "pooled",
                  "celltype_column", "split_by", "n_checked", "n_flagged", "flagged", "reference", "note"),
           "samples": samples[:n]}
    if len(samples) > n:
        out["samples_total"] = len(samples)
    return dumps(out, _max_chars(limit))


CLUSTER_QC_COLUMNS = ["group", "n_cells", "fraction", "median_genes", "median_counts", "median_pct_mt",
                      "doublet_fraction", "cycling_fraction", "top_donor", "top_donor_share", "flags"]


@tool(READ)
async def cluster_qc(
    dataset_id: DatasetId,
    groupby: Annotated[str, Field(max_length=256, description=(
        "The clusters or cell types (default: the active clustering)."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Per-cluster QC, as the UI's Cluster QC table: size, median genes / counts / % mito, doublet and
    cycling shares, the donor holding most cells, and plain-language flags for clusters that stand
    out (low_quality, high_mito, doublet_like, one_donor, ...; reasons give the numbers), with the
    typical cluster's values, the technical scores that track the leading PCs, and clusters that are
    one sample. Flagged clusters first. Reads the counts once on a large dataset: a job past 20 s."""
    n = clamp(limit)

    async def reply() -> dict[str, Any]:
        d = await _get(f"{_ds(dataset_id)}/cluster-qc", groupby=groupby or None)
        clusters = d.get("clusters") or []
        flagged = [c for c in clusters if c.get("flags")]
        ordered = flagged + [c for c in clusters if not c.get("flags")]
        out = {"dataset_id": dataset_id,
               **pick(d, "column", "n_cells", "n_groups", "donor_column", "doublet_source", "after_filtering",
                      "typical", "cell_median", "note", "ambient_hb", "nuclei_like_mito"),
               "n_flagged": len(flagged),
               "clusters": table(ordered, CLUSTER_QC_COLUMNS, n),
               "reasons": {c["group"]: c.get("reasons") for c in flagged[:n] if c.get("reasons")}}
        notes = {c["group"]: c.get("notes") for c in clusters if c.get("notes")}
        if notes:
            out["notes"] = dict(list(notes.items())[:n])
        if d.get("drivers"):
            out["drivers"] = d["drivers"][:n]
        if d.get("one_sample"):
            out["one_sample"] = pick(d["one_sample"], "sample_column", "n_samples", "text")
        used = {"clusters", "flag_help", "drivers", "one_sample", "metrics", "drivers_checked", "ambient_markers_help",
                "dataset_median_pct_malat1", "intronic_column", "ambient_markers_approximate", "drivers_space",
                "drivers_n_pcs", "computed_on_demand", "doublet_like_checked"}
        flags = sorted({f for c in flagged for f in c.get("flags") or []})
        if flags:
            out["flag_help"] = {f: (d.get("flag_help") or {}).get(f) for f in flags}
        out.update({k: v for k, v in d.items() if k not in used and k not in out and v not in (None, [], {}, "")})
        return out

    return await jobs.quick_or_job("cluster_qc", dataset_id, reply, _max_chars(limit),
                                   body={"groupby": groupby})


@tool(READ)
async def sample_pseudobulk_qc(
    dataset_id: DatasetId,
    sample_column: Annotated[str, Field(max_length=256, description=(
        "The samples (default: detected, the donor/sample column the QC tables use)."))] = "",
    split_by: Annotated[str | None, Field(max_length=256, description=(
        "A condition the samples cross, giving one profile per sample x condition (default: detected; "
        "'' for none)."))] = None,
    celltype_column: Annotated[str, Field(max_length=256, description=(
        "With celltype: the column of cell types (default: an author cell-type column, else the clustering)."))] = "",
    celltype: Annotated[str, Field(max_length=256, description=(
        "Profiles of this one cell type only (a value of celltype_column)."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Sample-level QC on pseudobulk profiles, as the UI's Pseudobulk sample QC: each sample's summed
    counts (top variable genes, log CPM), a PCA, how strongly each sample-level covariate (site, sex,
    condition, cells per sample, depth, inferred sex) goes with each PC (R2 and p; id-like columns
    flagged), the covariate that drives PC1 and PC2, the genes loading them, and outlier profiles with
    the reason. Sums every cell's counts once: a job past 20 s on a large dataset."""
    n = clamp(limit)
    query = {"sample_column": sample_column or None, "split_by": split_by,
             "celltype_column": celltype_column or None, "celltype": celltype or None}

    async def reply() -> dict[str, Any]:
        d = await _get(f"{_ds(dataset_id)}/qc/pseudobulk", **query)
        assoc = []
        for a in d.get("association") or []:
            pcs = a.get("pcs") or []
            best = min(pcs, key=lambda t: t.get("p") if t.get("p") is not None else 1.0) if pcs else {}
            assoc.append({"covariate": a.get("covariate"), "kind": a.get("kind"), "id_like": a.get("id_like"),
                          **{f"PC{i + 1}_r2": (t.get("r2") if isinstance(t, dict) else None)
                             for i, t in enumerate(pcs[:3])},
                          "best_pc": best.get("pc"), "best_p": best.get("p")})
        assoc.sort(key=lambda r: r.get("best_p") if r.get("best_p") is not None else 1.0)
        profiles = []
        for p in d.get("profiles") or []:
            pcs = p.get("pcs") or []
            profiles.append({"id": p.get("id"), "n_cells": p.get("n_cells"), "total_counts": p.get("total_counts"),
                             "PC1": pcs[0] if pcs else None, "PC2": pcs[1] if len(pcs) > 1 else None,
                             "distance": p.get("distance"), "outlier": p.get("outlier")})
        profiles.sort(key=lambda p: -(p.get("distance") or 0.0))
        out = {"dataset_id": dataset_id,
               **pick(d, "sample_column", "reason", "split_by", "celltype_column", "celltype", "counts_source",
                      "n_cells", "n_cells_used", "min_cells", "n_genes", "n_top", "explained_variance", "drivers",
                      "loadings", "outliers", "outlier_rule", "notes", "message"),
               "n_profiles": len(profiles),
               "association": table(assoc, ["covariate", "kind", "id_like", "PC1_r2", "PC2_r2", "PC3_r2", "best_pc",
                                            "best_p"], n),
               "profiles": table(profiles, ["id", "n_cells", "total_counts", "PC1", "PC2", "distance", "outlier"],
                                 n)}
        if d.get("dropped"):
            out["dropped"] = {"n": len(d["dropped"]), "first": d["dropped"][:5]}
        used = {"association", "profiles", "covariates", "dropped", "celltype_levels"}
        out.update({k: v for k, v in d.items() if k not in used and k not in out and v not in (None, [], {}, "")})
        out["note"] = ("association: per covariate its R2 with PC1-PC3 and its strongest PC (best_p); profiles: most "
                       "distant first (distance in SDs on the leading PCs). drivers name each PC's covariate.")
        return out

    return await jobs.quick_or_job("sample_pseudobulk_qc", dataset_id, reply, _max_chars(limit),
                                   body={k: v for k, v in query.items() if v is not None})


@tool(READ)
async def preflight(dataset_id: DatasetId, steps: Steps, params: Annotated[dict[str, Any] | None, Field(
        description="The run's parameters, as run_pipeline takes them (its schema lists them).")] = None) -> str:
    """Before a run: its peak memory and rough time per step and in all, against the memory
    scView has free (verdict fits / tight / wont_fit, with suggestions), and whether it would
    run in large-dataset mode (mode.converts: the dataset would be converted for good, with
    what that turns off) or without the matrices (mode.light: steps that need none). Nothing
    is run."""
    _check_steps(steps)
    p = _check_params(params)
    d = await _get(f"{_ds(dataset_id)}/preflight", **_preflight_query(steps, p))
    gb = 2**30
    steps_ = [{"step": s.get("step"), "peak_gb": round((s.get("peak_bytes") or 0) / gb, 2),
               "seconds": s.get("seconds")} for s in d.get("steps") or []]
    head = d.get("header") or {}
    out = {"dataset_id": dataset_id, "verdict": d.get("verdict"),
           **pick(d, "mode", "leiden", "umap_3d", "in_memory", "in_memory_estimate", "regress_out"),
           "data": pick(head, "n_cells", "n_genes", "format", "backed", "large", "unit"),
           "steps": table(steps_, ["step", "peak_gb", "seconds"], 40)}
    return dumps(out)


def _preflight_query(steps: list[str], p: dict[str, Any]) -> dict[str, Any]:
    query: dict[str, Any] = {"steps": ",".join(steps)}
    for k in ("n_top_genes", "n_comps", "n_neighbors", "normalization_method", "annotation_method",
              "annotation_fallback", "annotation_groupby", "celltypist_model", "doublet_channel_key", "doublet_method", "chunked", "clustering_method",
              "leiden_iterations", "umap_3d", "ambient_rho"):
        if p.get(k) is not None:
            query[k] = p[k]
    if p.get("regress_out"):
        query["regress_out"] = ",".join(p["regress_out"])
    return query


def _pipeline_result(job: jobs.Job) -> dict[str, Any]:
    r = job.events.get("complete") or {}
    out = pick(r, "status", "stop_reason", "steps_run", "steps_skipped", "skipped", "errors",
               "notes", "cautions", "cleared", "elapsed_seconds", "unknown_steps", "chunked", "mode")
    out["dataset_id"] = job.dataset_id
    out["note"] = "Saved: the open browser UI shows the new state after a reload of the dataset."
    return out


def _single_sample_note(adaptor) -> str | None:
    """The clusters of the active clustering that are almost all one sample (confounding.py)."""
    from scview.core import confounding

    found = confounding.single_sample_for(adaptor.adata, adaptor.active_clustering_column())
    return found["text"] if found else None


async def _run_result(job: jobs.Job) -> dict[str, Any]:
    """The run's summary; after a clustering, a note on clusters that are one sample."""
    out = _pipeline_result(job)
    if "clustering" in (out.get("steps_run") or []) and out.get("status") not in ("cancelled", "stopped"):
        try:
            note = await asyncio.to_thread(_single_sample_note, await _adaptor(job.dataset_id))
        except Exception:  # noqa: BLE001 - a note only: the run's own summary stands
            note = None
        if note:
            out["clusters_one_sample"] = note
    return out


# Every tool that starts a run says whether it may convert the dataset to large-dataset layout
# (``_start_run``'s ``allow_large_mode`` has no default): such a tool takes this argument,
# default False, and checks it first (``_refuse_conversion``). QA round 7: CellTypist on a
# 46,700-cell dataset converted it for good, unasked, when only run_pipeline checked.
AllowLargeMode = Annotated[bool, Field(description=(
    "Let a run that does not fit in memory convert the dataset to large-dataset layout for good "
    "(cell-level DE and other whole-matrix tools are then refused on it; pseudobulk DE stays; "
    ".raw leaves its layers). Default false: such a run is refused, naming what it would turn off."))]


async def _refuse_conversion(dataset_id: str, steps: list[str], p: dict[str, Any]) -> None:
    """A ToolError when the run would convert the dataset (preflight, by the run's own rule:
    ``large_run.mode_rule``), naming what that turns off and how to allow it."""
    mode = (await _get(f"{_ds(dataset_id)}/preflight", **_preflight_query(steps, p))).get("mode") or {}
    by_columns = mode.get("by_columns")
    if by_columns:  # large-dataset mode cannot read it: the run would be refused either way
        raise ToolError(
            f"Not run: {mode.get('reason')} That mode reads cells in blocks, and this dataset's matrix is "
            f"stored by columns ({', '.join(by_columns.get('blocks_large_mode') or [])}). Call "
            f"store_by_rows(dataset_id) first ({by_columns.get('cost')}; no value changes), then run this again.")
    if mode.get("converts"):
        skip = (mode.get("without_doublets") or {}).get("text")
        raise ToolError(
            f"Not run: {mode.get('reason')} That converts the dataset for good: "
            f"{mode.get('layout_after')}; no longer available on it: "
            f"{'; '.join(mode.get('turns_off') or [])}. "
            + (f"{skip} Leave doublet_detection out, or " if skip else "")
            + ("run" if skip else "Run") + " cell-level DE and the other tools first, free "
            "memory, or pass allow_large_mode=true to convert it.")


async def _start_run(dataset_id: str, steps: list[str], p: dict[str, Any], kind: str,
                     finish: Callable = _run_result, *, allow_large_mode: bool) -> jobs.Job:
    if any(j.dataset_id == dataset_id for j in jobs.running()):
        busy = next(j for j in jobs.running() if j.dataset_id == dataset_id)
        raise ToolError(f"Job {busy.id} ({busy.kind}) is still running on this dataset; "
                        "wait for it with job_status or stop it with cancel_job.")

    async def cancel(job: jobs.Job) -> None:
        await api.post(f"{_ds(dataset_id)}/assessment/cancel")

    return jobs.new(kind, dataset_id, f"{_ds(dataset_id)}/assessment/run-stream",
                    {"steps": steps, "params": p, "allow_large_mode": allow_large_mode},
                    progress_line=_line, finish=finish, cancel_route=cancel)


@tool(WRITE)
async def run_pipeline(dataset_id: DatasetId, steps: Steps, params: Params = None,
                       allow_large_mode: AllowLargeMode = False) -> str:
    """Run pipeline steps on a dataset and save the result (a job: returns job_id at once;
    follow it with job_status, stop it with cancel_job). Check preflight first on a big dataset.
    Steps that need no expression matrix (neighbors, clustering, embeddings on the stored PCA)
    never convert it. The original upload is never changed. Unknown step or parameter names are
    refused."""
    _check_steps(steps)
    p = _check_params(params)
    if "cell_type_annotation" in steps:
        await _check_annotation(p)
    if not allow_large_mode:
        await _refuse_conversion(dataset_id, steps, p)
    job = await _start_run(dataset_id, steps, p, "pipeline", allow_large_mode=allow_large_mode)
    return dumps({"job_id": job.id, "status": job.status, "dataset_id": dataset_id, "steps": steps,
                  "params": p, "next": "job_status(job_id, wait_seconds=50) until complete"})


@tool(READ)
async def get_recipe(
    dataset_id: DatasetId,
    offset: Annotated[int, Field(ge=0, description=(
        "Step to start from, counted among the steps shown (after the steps filter): page with next_offset."))] = 0,
    limit: Annotated[int, Field(ge=1, le=compact.MAX_LIMIT, description=(
        "Steps per page (default 30, max 200); a page also stops when its text gets long."))] = 30,
    steps: Annotated[list[str] | None, Field(description=(
        "Only these step kinds (e.g. ['qc_metrics', 'filtering', 'clustering']); step_counts in the "
        "reply lists every kind with its count."))] = None,
) -> str:
    """The dataset's recorded processing, in order, a page at a time: each step with its index in
    the whole recipe, its parameters, how the replay script reproduces it, its measured time and
    peak memory (measured: seconds, peak_gb, for runs scView watched; peak_gb is the server's
    whole use), and the source the data came from. n_total counts every step and step_counts
    each kind (many hand labellings can bury a pipeline run: filter with steps)."""
    d = await _get(f"{_ds(dataset_id)}/recipe", step=steps or None)
    try:  # the measured time and memory per step sit in the full record only
        history = ((await api.get(f"{_ds(dataset_id)}/provenance")).get("recorded") or {}).get("history") or []
    except api.RouteError:
        history = []
    used = {h.get("commit_id"): h.get("resources") for h in history if isinstance(h.get("resources"), dict)}
    picked = d.get("recipe") or []
    out: dict[str, Any] = {"dataset_id": dataset_id, "n_total": d.get("n_total", len(picked)),
                           "step_counts": d.get("step_counts")}
    if steps:
        out["n_matched"] = len(picked)
    out.update(offset=offset, steps=[])
    budget = _max_chars(limit) - len(json.dumps({**out, "source": d.get("source")}, default=str)) - 200
    for s in picked[offset:offset + limit]:
        e = {"index": s.get("index"), **pick(s, "step", "tool", "params", "timestamp")}
        res = used.get(s.get("commit_id"))
        if res:
            seconds = res.get("elapsed_s", res.get("seconds"))
            e["measured"] = {k: v for k, v in (("seconds", seconds), ("peak_gb", res.get("peak_gb")),
                                               ("limit_gb", res.get("limit_gb"))) if v is not None}
        e["params"] = {k: v if len(json.dumps(v, default=str)) <= 200
                       else f"({len(json.dumps(v, default=str))} chars: see the UI's History)"
                       for k, v in (e.get("params") or {}).items()}
        rep = s.get("replay")
        if isinstance(rep, dict):
            e["replay"] = rep.get("status")
        budget -= len(json.dumps(compact.rounded(e), separators=(",", ":"), default=str)) + 1
        if budget < 0 and out["steps"]:
            break
        out["steps"].append(e)
    end = offset + len(out["steps"])
    if end < len(picked):
        out["next_offset"] = end
    out["source"] = d.get("source")
    return dumps(out, _max_chars(limit) + 1000)


@tool(READ)
async def get_replay_script(
    dataset_id: DatasetId,
    offset: Annotated[int, Field(ge=0, description="Character to start from (page through a long script).")] = 0,
    max_chars: Annotated[int, Field(ge=500, le=compact.MAX_CHARS * 10, description=(
        "Page length in characters (default 40,000; at most 80,000)."))] = 40_000,
) -> str:
    """The standalone Python (scanpy) script that replays the recorded steps from the input
    file, a page at a time (a multiome or spatial script can run to 150,000 characters), and
    the REST route that downloads it whole."""
    _, data = await _raw(f"{_ds(dataset_id)}/recipe/script")
    text = data.decode("utf-8", "replace")
    end = min(len(text), offset + max_chars)
    head = (f"# scView replay script, characters {offset}-{end} of {len(text)}"
            + (f"; next page: offset={end}" if end < len(text) else "")
            + (f"\n# whole file: GET /api/v1/datasets/{dataset_id}/recipe/script on the backend "
               "(e.g. http://127.0.0.1:8080)" if offset == 0 and end < len(text) else "") + "\n")
    return head + text[offset:end]


# --- groups and labels ---------------------------------------------------------------------------

@tool(WRITE)
async def get_markers(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="Obs column of the groups (e.g. the clustering).")],
    group: Annotated[str | None, Field(description="One group only (default: every group).")] = None,
    n_genes: Annotated[int, Field(ge=1, le=100, description="Top genes per group.")] = 10,
    include_unnamed: Annotated[bool, Field(description=(
        "Keep genes with an id but no name (Ensembl ids such as ENSG00000236283, clone names such as "
        "AC012345.1). Default false: left out, as scView's own marker choice does (annotator, "
        "enrichment), and listed per group in unnamed_skipped."))] = False,
) -> str:
    """Marker genes of each group of a column vs the rest (Wilcoxon), top n per group with
    log fold change, adjusted p and the share of cells expressing in and out. Computed and
    saved with the dataset the first time a column is asked for. Genes with an id but no name
    are left out unless most genes are ids (unnamed_skipped says which ranked in the top n).
    The current markers live in the dataset itself, one set per column, so they have
    no result_id and list_results does not show them (it lists earlier markers a re-run
    replaced): call this again to read them. A job past 20 s (job_status) on a large dataset."""
    from scview.core.gene_filters import is_unnamed

    async def reply() -> str:
        # More than asked: the nameless ones are left out after.
        fetch = n_genes if include_unnamed else min(5000, 3 * n_genes + 20)
        d = await _get(f"{_ds(dataset_id)}/markers", groupby_column=column, groupby=group or "",
                       format="json", n_genes=fetch)
        if not d.get("groups"):
            return dumps({"dataset_id": dataset_id, "column": column, "groups": [],
                          "reason": d.get("reason")})
        sample = next(iter(d["markers"].values()))[0]
        cols = [c for c in ("gene", "logfoldchange", "pval_adj", "pct_in", "pct_out", "pct_nz_group",
                            "pct_nz_reference", "pts", "pts_rest", "specificity") if c in sample]
        ranked = [str(r.get("gene")) for recs in d["markers"].values() for r in recs]
        # A dataset named by ids keeps them (marker_selection's rule: most genes are ids).
        skip = not include_unnamed and sum(map(is_unnamed, ranked)) <= len(ranked) / 2
        out, skipped = {}, {}
        for g, recs in d["markers"].items():
            kept, gone = [], []
            for r in recs:
                if len(kept) == n_genes:
                    break
                (gone if skip and is_unnamed(str(r.get("gene"))) else kept).append(r)
            out[g] = [[num(r.get(c)) for c in cols] for r in kept]
            if gone:
                skipped[g] = [str(r.get("gene")) for r in gone]
        extra = {"note": P0_NOTE} if "pval_adj" in cols and any(
            r[cols.index("pval_adj")] == 0 for rs in out.values() for r in rs) else {}
        if skipped:
            extra["unnamed_skipped"] = skipped
            k = sum(map(len, skipped.values()))
            extra["unnamed_note"] = (
                f"{k} gene{'s' if k != 1 else ''} with an id but no name ranked in the top {n_genes} of "
                f"{len(skipped)} group{'s' if len(skipped) != 1 else ''} and {'were' if k != 1 else 'was'} left out "
                "(unnamed_skipped), as scView's marker choice for the annotator and enrichment does; "
                "include_unnamed=true keeps them.")
        if d.get("skipped_groups"):
            extra["skipped_groups"] = d["skipped_groups"]
            extra["skipped_reason"] = d.get("skipped_reason")
        if d.get("matrix"):  # what the test ranked: log-normalised values (core/marker_matrix.py)
            extra["ranked_on"] = d["matrix"]
        return dumps({"dataset_id": dataset_id, "column": column, "columns": cols, "markers": out, **extra},
                     _max_chars(DEFAULT_LIMIT * max(1, n_genes // 10)))

    return await jobs.quick_or_job("get_markers", dataset_id, reply, 10**9, body={
        "column": column, "group": group, "n_genes": n_genes, "include_unnamed": include_unnamed},
        exclusive=False, saves=True)


@tool(WRITE)
async def annotate_celltypist(
    dataset_id: DatasetId,
    model: Annotated[str, Field(description="CellTypist model (celltypist_models lists them), e.g. Immune_All_Low.pkl (default), "
                                            "Immune_All_High.pkl, Healthy_COVID19_PBMC.pkl.")] = "Immune_All_Low.pkl",
    groupby: Annotated[str, Field(description="Clusters for the majority vote (default: the active clustering).")] = "",
    target_column: Annotated[str, Field(description="Obs column to write.")] = "celltypist",
    overwrite: Annotated[bool, Field(description=(
        "Replace target_column when it is a column that came with the data (an author or curated "
        "annotation); without it such a column is refused."))] = False,
    allow_large_mode: AllowLargeMode = False,
) -> str:
    """Label cells with a CellTypist reference model (the pipeline's cell_type_annotation step;
    a job). The result names the labels' confidence and the model's gene overlap. The model is
    downloaded on first use. Like run_pipeline, a run that would convert the dataset to
    large-dataset layout is refused unless allow_large_mode is true."""
    model = await _known_celltypist_model(model)
    p = {"annotation_method": "celltypist", "celltypist_model": model, "annotation_groupby": groupby,
         "annotation_target": target_column, "annotation_overwrite": overwrite}
    steps = ["cell_type_annotation"]
    if not allow_large_mode:
        await _refuse_conversion(dataset_id, steps, p)

    async def finish(job: jobs.Job) -> dict[str, Any]:
        out = _pipeline_result(job)
        try:
            s = await api.get(f"{_ds(dataset_id)}/annotation/celltypist", column=target_column)
            out["celltypist"] = s.get("result")
        except api.RouteError as e:
            out["celltypist_summary_error"] = e.detail
        return out

    job = await _start_run(dataset_id, steps, p, "celltypist", finish, allow_large_mode=allow_large_mode)
    return dumps({"job_id": job.id, "status": job.status, "dataset_id": dataset_id,
                  "target_column": target_column, "next": "job_status(job_id, wait_seconds=50)"})


async def _check_annotation(p: dict[str, Any]) -> None:
    """Before the job: the AI method without a language model key (the routes' 422, which a job would
    only report later), and a CellTypist model the catalog does not have."""
    from scview.core.pipeline import AnnotationMethodError, PipelineParams, annotation_method_plan

    try:
        method, _ = annotation_method_plan(PipelineParams(**{k: v for k, v in p.items() if k.startswith("annotation_")}))
    except AnnotationMethodError as e:
        raise ToolError(str(e)) from None
    if method == "celltypist":
        p["celltypist_model"] = await _known_celltypist_model(str(p.get("celltypist_model") or ""))


async def _known_celltypist_model(model: str) -> str:
    """``model`` with ".pkl", or a ToolError naming the close catalog names before any job starts:
    a misspelt model ran 68 s (the dataset loaded) before failing with no list (QA round 6). An
    unreadable catalog (offline) checks nothing: CellTypist's own load says why."""
    import difflib

    name = (model or "").strip() or "Immune_All_Low.pkl"
    name = name if name.endswith(".pkl") else f"{name}.pkl"
    cat = await _get("/annotation/celltypist-models")
    names = [m["model"] for m in cat.get("models") or []]
    if not cat.get("complete", True) or name in names:
        return name
    by_lower = {n.lower(): n for n in names}
    if name.lower() in by_lower:
        return by_lower[name.lower()]
    close = difflib.get_close_matches(name, names, n=3, cutoff=0.4)
    raise ToolError(f"No CellTypist model '{model}'" + (f"; close names: {', '.join(close)}" if close else "")
                    + f". celltypist_models lists all {len(names)} with their tissue, species and cell types.")


@tool(READ)
async def celltypist_models(
    species: Annotated[Literal["human", "mouse", "other"] | None, Field(description=(
        "Only models of this species (default: all)."))] = None,
    tissue: Annotated[str, Field(max_length=200, description=(
        "Only models whose name or description names this tissue, e.g. 'lung' or 'blood' "
        "(blood and immune count as one; default: all)."))] = "",
) -> str:
    """The CellTypist reference models annotate_celltypist can use: name, species, the tissues its
    name and description name (organs), the number of cell types it knows, and its description.
    A model knows only its tissue's cell types: on another tissue every cell gets the nearest
    one (an immune model called kidney podocytes alveolar macrophages)."""
    from scview.core.marker_tissues import organs

    cat = await _get("/annotation/celltypist-models")
    same = {"blood": "immune"}
    want = {same.get(o, o) for o in organs(tissue)} if tissue.strip() else None
    if want == set():
        raise ToolError(f"'{tissue}' names no tissue known here (e.g. kidney, lung, brain, blood, liver, gut).")
    models = [m for m in cat.get("models") or []
              if (species is None or m.get("species") == species)
              and (want is None or {same.get(o, o) for o in m.get("organs") or []} & want)]
    rows_ = [{**m, "organs": ", ".join(m.get("organs") or []), "description": (m.get("description") or "")[:120]}
             for m in models]
    out = {"default": cat.get("default"), "n_models": len(models),
           "models": table(rows_, ["model", "species", "organs", "n_types", "description"], 200)}
    if not cat.get("complete", True):
        out["note"] = "The CellTypist catalog could not be read (offline?): only the default model is listed."
    elif not models and want is not None:
        out["note"] = (f"No CellTypist model covers {tissue}{' in ' + species if species else ''}. An immune "
                       "model labels only its immune cells; annotate the rest with annotation_method "
                       "marker_score or the AI, and check them with marker_db_check.")
    return dumps(out, _max_chars(200))


@tool(READ)
async def annotation_crosscheck(
    dataset_id: DatasetId,
    columns: Annotated[list[str], Field(min_length=2, max_length=6, description=(
        "2 to 6 label columns to compare: an author annotation, scView's annotations (AI, CellTypist, "
        "marker scores), a clustering."))],
    reference: Annotated[str, Field(description=(
        "The column the others are mapped onto, e.g. the author labels (default: the first of columns)."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Do annotation methods agree? ARI and AMI between every pair of columns (they compare the
    groupings, not the names), and against the reference: each other column's labels mapped to the
    reference label most of their cells carry, the share of cells that then agree, and the exact-name
    agreement. Per reference label: its cells, mean agreement, the columns that disagree and what
    each calls it. Changes nothing (the UI's Annotation cross-check can save a consensus)."""
    d = await _post(f"{_ds(dataset_id)}/annotation/crosscheck", {"columns": columns, "reference": reference or None})
    ref = d.get("reference")
    vs = {o: {"ari": c.get("ari"), "ami": c.get("ami"), "mapped_agreement": c.get("mapped_agreement"),
              "exact_name_agreement": (c.get("exact_name") or {}).get("agreement"), "n_cells": c.get("n_cells")}
          for o, c in (d.get("comparisons") or {}).items()}
    labels = []
    for name in d.get("reference_labels") or []:
        lab = (d.get("labels") or {}).get(name)
        if not lab:
            continue
        calls = {o: ", ".join(f"{c['label']} ({num(c['share'])}"
                              + (f"; another lineage: {c['other_lineage']}" if c.get("other_lineage") else "")
                              + ")" for c in a.get("calls") or [])
                 for o, a in (lab.get("annotators") or {}).items()}
        labels.append({"label": name, "n_cells": lab.get("n_cells"), "mean_agreement": lab.get("mean_agreement"),
                       "disagreeing": ", ".join(lab.get("disagreeing") or []),
                       "calls": "; ".join(f"{o}: {c}" for o, c in calls.items())})
    n = clamp(limit)
    return dumps({"dataset_id": dataset_id, "reference": ref,
                  **pick(d, "columns", "n_compared", "mean_agreement", "exact_name_agreement", "n_unresolved", "note"),
                  **({"lineage_note": d["lineage_note"]} if any(
                      (lab or {}).get("other_lineage") for lab in (d.get("labels") or {}).values()) else {}),
                  "ari": (d.get("pairwise") or {}).get("ari"), "vs_reference": vs,
                  "labels": table(labels, ["label", "n_cells", "mean_agreement", "disagreeing", "calls"], n)},
                 _max_chars(2 * n))


@tool(READ)
async def cell_ontology_ids(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="Obs column of cell-type labels (an annotator's or the author's).")],
    limit: Limit = 60,
    offset: Annotated[int, Field(ge=0, description="The label row to start from.")] = 0,
) -> str:
    """Each label of a column with its Cell Ontology (CL) id by strict name matching only: the
    same name or exact synonym, or the same once case, plurals, '+'/'positive', hyphens and a
    trailing 'cells' are set aside, or the noun for the term's cells (how 'collective': 'Microglia'
    = microglial cell, 'Retinal pigment epithelium'). Abbreviations ('CD14 Mono', 'Mk') get no id. For a column the
    LLM annotator wrote, the id the model gave is kept when it agrees with the label (source
    'model'). The ontology (a pinned CL release) is downloaded on first use. A job past 20 s (job_status)."""
    async def reply() -> str:
        d = await _get(f"{_ds(dataset_id)}/annotation/ontology", column=column)
        cols = ["label", "cl_id", "cl_name", "how", "source", "n_cells"]
        n = clamp(limit)
        page = d["labels"][offset:offset + n]
        out = {"dataset_id": dataset_id, "column": column, "version": d.get("version"),
               "n_labels": d["n_labels"], "n_matched": d["n_matched"], "columns": cols,
               "labels": [[r.get(c) for c in cols] for r in page]}
        if offset + n < len(d["labels"]):
            out.update(n_shown=len(page), next_offset=offset + n)
        return dumps(out, _max_chars(n))

    return await jobs.quick_or_job("cell_ontology_ids", dataset_id, reply, _max_chars(clamp(limit)),
                                   body={"column": column, "limit": limit, "offset": offset}, exclusive=False)


@tool(WEB_READ)
async def marker_db_check(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description=(
        "Label column to check, e.g. an author cell_type or an annotation scView wrote."))],
    species: Annotated[Literal["human", "mouse"] | None, Field(description=(
        "Database rows to use (default: the dataset's species, told from the gene names)."))] = None,
    retry: Annotated[bool, Field(description=(
        "Try a database whose download failed a moment ago again now."))] = False,
    tissue: Annotated[str, Field(max_length=200, description=(
        "The dataset's tissue, e.g. 'kidney': suggestions keep to its types and those found in every "
        "tissue (immune, blood, vessels, stroma). Default: the data's own tissue column, else its title; "
        "none known: types of any tissue."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The UI's marker database check (PanglaoDB, CellMarker, ACT): for each label of a column, its
    database type matched by name, the verdict (supported / weak support, also for one shared gene
    whatever its p / no database support / too few database markers / not in database) with p and
    the overlapping genes, and the 3
    database types the group's top 25 markers fit best, of the dataset's tissue and of every tissue
    when the tissue is known ('tissue' in the reply says which). Changes nothing in the dataset. The
    databases are downloaded on first use (about a minute); after that cluster_evidence also
    compares markers with them. unused_note names any database that could not be used, and why.
    absent_text: genes the label's type lacks (a curated table with sources, e.g. MS4A1 for plasma
    cells) read in the label's cells; one detected in at least half of them contradicts the label, or, when
    the label pools several clusters, names the clusters where it is.
    A job past 20 s (job_status)."""
    async def reply() -> str:
        d = await _post(f"{_ds(dataset_id)}/annotation/marker-db/check",
                        {"column": column, "species": species, "retry": retry, "tissue": tissue})
        n = clamp(limit)

        def suggestion(s: dict) -> str:
            return (f"{s['cell_type']} (p {num(s['p'])}" + (f", {s['cl_id']}" if s.get("cl_id") else "")
                    + f"; shares {', '.join(s.get('overlap') or [])})")

        # How each label was matched, its type's CL id, the group's markers and the genes behind every
        # p: QA round 6 needed the REST reply to see why "PC Injured" was judged as plasma cells.
        labels = [{**r, "match": (r.get("match") or {}).get("how"), "overlap": ", ".join(r.get("overlap") or []),
                   "markers": ", ".join((r.get("markers") or [])[:MARKER_DB_MARKERS_SHOWN]),
                   "suggestions": "; ".join(suggestion(s) for s in r.get("suggestions") or [])}
                  for r in d.get("labels") or []]
        return dumps({"dataset_id": dataset_id,
                      **pick(d, "column", "species", "species_note", "verdict_counts", "cellmarker",
                             "verdict_sources", "suggestion_sources", "unused_note", "tissue", "note",
                             "absent_markers"),
                      "match_kinds": HOW_TEXT,
                      "labels": table(labels, ["label", "verdict_text", "match", "db_type", "cl_id", "p", "overlap",
                                               "n_db_genes", "absent_text", "markers", "suggestions"], n)},
                     _max_chars(2 * n))

    return await jobs.quick_or_job("marker_db_check", dataset_id, reply, _max_chars(2 * clamp(limit)), body={
        "column": column, "species": species, "retry": retry, "tissue": tissue, "limit": limit}, exclusive=False)


MARKER_DB_MARKERS_SHOWN = 10  # of the group's 25 markers the check used


@tool(READ)
async def cluster_evidence(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description=(
        "Grouping column: a clustering or a cell-type column (default: the active clustering)."))] = "",
    clusters: Annotated[list[str] | None, Field(max_length=200, description=(
        "Only these groups (e.g. ['3', '12']); default: every group, a page at a time (offset, limit)."))] = None,
    limit: Limit = DEFAULT_LIMIT,
    offset: Annotated[int, Field(ge=0, description=(
        "The group to start the page from (0 = the first); the reply's next_offset gives the next page."))] = 0,
) -> str:
    """Why each group of a column was labelled or flagged, in plain words from scView's own rules
    (never a probability): its markers against random genes (best marker-database p vs what 1 in
    10 random lists reach), median genes and % mito against the typical cluster with the cluster
    QC flags that fired, a doublet-like cluster's two parents, a cluster mostly from one donor
    (80%+ of its cells; the donor and their share of all cells), database types as shares of the
    evidence (named groupings only), and the label scView gave ('Low-quality cells') or would give
    itself in an AI annotation, or the note the AI got. Markers must be computed first; the
    marker lines need the marker databases (marker_db_check downloads them). all_groups lists
    every group's label; the evidence comes a page at a time (next_offset), or for clusters=[...].
    A job past 20 s (job_status) on a large dataset."""
    async def reply() -> str:
        d = await _get(f"{_ds(dataset_id)}/clusters/evidence", column=column or None)
        every = d.get("clusters") or []
        if clusters:
            known = {str(c["group"]) for c in every}
            missing = [g for g in clusters if str(g) not in known]
            if missing:
                raise ToolError(f"No group {', '.join(map(repr, missing))} in '{d.get('column')}'; its groups: "
                                f"{', '.join(str(c['group']) for c in every[:60])}.")
            wanted = {str(g) for g in clusters}
            picked = [c for c in every if str(c["group"]) in wanted]
        else:
            picked = every[offset:]
        out = {"dataset_id": dataset_id, **pick(d, "column", "n_groups", "markers", "typing", "annotation", "notes"),
               # Every group's label in one line each, so a group past this page is seen and can be asked for.
               "all_groups": {"columns": ["group", "n_cells", "label", "decided"],
                              "rows": [[c["group"], c["n_cells"], c["label"], c["decided"]] for c in every]}}
        rows_ = [{"group": c["group"], "n_cells": c["n_cells"], "label": c["label"], "decided": c["decided"],
                  "evidence": [ln["text"] for ln in c["lines"]]} for c in picked]
        shown = _fit(out, rows_, clamp(limit), EVIDENCE_CHARS)
        out["clusters"] = rows_[:shown]
        if shown < len(rows_):
            if clusters:
                out["n_shown"] = f"{shown} of the {len(rows_)} groups asked for (the reply's size)"
                out["not_shown"] = [r["group"] for r in rows_[shown:]]
                out["more"] = "ask for the groups in not_shown with clusters=[...]"
            else:
                nxt = offset + shown
                out["n_shown"] = f"{shown} of {len(every)} groups, from offset {offset}"
                out["next_offset"] = nxt
                out["more"] = (f"cluster_evidence(dataset_id, column, offset={nxt}) shows the next groups; "
                               "clusters=[...] picks groups by name")
        return dumps(out, 10**9)

    return await jobs.quick_or_job("cluster_evidence", dataset_id, reply, 10**9, body={
        "column": column, "clusters": clusters, "limit": limit, "offset": offset}, exclusive=False)


EVIDENCE_CHARS = 14000  # one cluster_evidence page (about 10-15 groups' evidence)


def _fit(head: dict[str, Any], rows_: list[Any], limit: int, budget: int) -> int:
    """How many of ``rows_`` (at most ``limit``, at least one) fit beside ``head`` in about
    ``budget`` characters: a page never cut mid-way, so its next offset is exact."""
    used = len(dumps(head, 10**9))
    n = 0
    for r in rows_[:limit]:
        used += len(json.dumps(compact.rounded(r), separators=(",", ":"), default=str)) + 1
        if n and used > budget:
            break
        n += 1
    return n


@tool(WRITE)
async def set_labels(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="Annotation column to write (a user column).")],
    label: Annotated[str, Field(min_length=1, description="The value to give the matching cells.")],
    filter: Filter,
    new_column: Annotated[bool, Field(description=(
        "Create the column (every other cell 'Unassigned'). False: write into an existing user column."))] = False,
) -> str:
    """Give every cell matching a filter one label in a user annotation column (as a lasso and
    "Label" in the UI): name a cluster (filter {"op":"and","items":[{"kind":"category",
    "column":"leiden","values":["3"]}]}), or build a column such as a sample id from donor AND
    day. An unknown key in the filter is refused. Saved with the dataset. On a large dataset a save
    can take a minute: a job past 20 s (job_status); edits of one dataset are saved in the order asked."""
    async def reply() -> str:
        found = await _post(f"{_ds(dataset_id)}/cells/filter", {"filter": filter.model_dump(), "mask": True})
        n_matching = int(found.get("n_matching") or 0)
        if n_matching == 0:
            raise ToolError("No cell matches the filter; nothing was labelled.")
        # The bitmask, not a list of indices: a list over ~65,000 cells passed the JSON body cap.
        r = await _post(f"{_ds(dataset_id)}/labels", {"column": column, "label": label, "n_cells": found["n_cells"],
                                                        "bitmask": found["mask"], "new_column": new_column,
                                                        "filter": filter.model_dump(mode="json")})
        out = pick(r, "column", "label", "created", "n_labels", "note")
        out.update(dataset_id=dataset_id, n_labelled=n_matching,
                   n_changed=sum(len(g.get("indices") or []) for g in r.get("previous") or []
                                 if g.get("value") != r.get("label")))
        return dumps(out)

    return await jobs.quick_or_job("set_labels", dataset_id, reply, body={
        "column": column, "label": label, "filter": filter.model_dump(mode="json"), "new_column": new_column},
        edit=True)


@tool(WRITE)
async def combine_columns(
    dataset_id: DatasetId,
    columns: Annotated[list[str], Field(min_length=2, max_length=4, description=(
        "Two to four obs columns, in the order their values are joined (e.g. ['donor_id', 'depot']).")
    )],
    name: Annotated[str, Field(min_length=1, description="Name of the new user annotation column.")],
    separator: Annotated[str, Field(min_length=1, max_length=5, description=(
        "Text between the values."))] = " | ",
) -> str:
    """Make a new annotation column whose value is each cell's values of 2-4 columns joined
    ("HFD01 | ING"): a sample id from donor AND depot (or day, library) in one call, instead
    of one set_labels call per pair. A cell missing a value in any column gets none. Saved with
    the dataset; set_labels can edit it afterwards. A job past 20 s (job_status), as set_labels."""
    body = {"columns": columns, "name": name, "separator": separator}

    async def reply() -> str:
        return dumps({"dataset_id": dataset_id, **await _post(f"{_ds(dataset_id)}/labels/combine", body)})

    return await jobs.quick_or_job("combine_columns", dataset_id, reply, body=body, edit=True)


@tool(WRITE)
async def subcluster(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="Obs column of the groups.")],
    group: Annotated[str, Field(description="The group to split.")],
    resolution: Annotated[float, Field(gt=0, le=5, description="Leiden resolution on the group's own graph.")] = 0.5,
    hvg_exclude_receptor: Annotated[Literal["vdj", "vdj_constant", "off"], Field(description=(
        "Immune receptor genes left out of the group's variable genes: 'vdj' (default) the IG/TR V, D and J "
        "genes, which split B or T cells by clone; 'vdj_constant' also the constant genes (IGHM, IGKC, "
        "TRAC...); 'off' keeps them."))] = "vdj",
) -> str:
    """Split one group into sub-clusters on its own variable genes, PCA and graph, saved as
    the column '<column>_sub' (other cells keep their group). A job past 20 s (job_status), as set_labels."""
    async def reply() -> str:
        r = await _post(f"{_ds(dataset_id)}/clustering/subcluster",
                        {"column": column, "group": group, "resolution": resolution,
                         "hvg_exclude_receptor": hvg_exclude_receptor})
        return dumps({"dataset_id": dataset_id, **r})

    return await jobs.quick_or_job("subcluster", dataset_id, reply, body={
        "column": column, "group": group, "resolution": resolution,
        "hvg_exclude_receptor": hvg_exclude_receptor}, edit=True)


@tool(WRITE)
async def rename_category(
    dataset_id: DatasetId,
    column: Annotated[str, Field(description="A category obs column, e.g. a cell-type or cluster column.")],
    old: Annotated[str, Field(description="The value to rename (e.g. '7' or 'LumA_SC').")],
    new: Annotated[str, Field(min_length=1, max_length=256, description=(
        "Its new name. When it is already a value of the column, the two are merged (old's cells join it)."))],
) -> str:
    """Rename one value of a category column (correct a cell-type label, name a cluster), or merge
    it into another value when the new name exists already, as the UI's legend rename does. Saved
    with the dataset (the original upload untouched); label qualifiers, ontology ids, colours and order follow.
    A merge works the column's markers out again (it reads the matrix: on a backed dataset that
    needs get_dataset's storage read_in_gb plus the markers' own memory, together). A job past 20 s
    (job_status), as set_labels."""
    async def reply() -> str:
        before = (await _obs_values(dataset_id, column)).value_counts()
        if old not in before.index:
            shown = ", ".join(map(str, list(before.index)[:40]))
            raise ToolError(f"'{old}' is not a value of '{column}'; its values: {shown}.")
        merged = new.strip() in before.index and new.strip() != old
        r = await _post(f"{_ds(dataset_id)}/metadata/{column}/rename", {"old": old, "new": new})
        out = {"dataset_id": dataset_id, **r, "merged": merged, "n_cells_renamed": int(before[old])}
        if merged:
            out["n_cells_now"] = int(before[old] + before[new.strip()])
        return dumps(out)

    return await jobs.quick_or_job("rename_category", dataset_id, reply,
                                   body={"column": column, "old": old, "new": new}, edit=True)


_FULL_RUN = ["qc_metrics", "doublet_detection", "filtering", "normalization", "log_transform",
             "highly_variable_genes", "scaling", "pca", "neighbors", "clustering", "embeddings", "marker_genes"]


@tool(WRITE)
async def subset_dataset(
    dataset_id: DatasetId,
    column: Annotated[str | None, Field(description=(
        "Obs column of the groups to keep (with values), e.g. the cell type column. Give either "
        "column + values or filter."))] = None,
    values: Annotated[list[str] | None, Field(description="The groups of column to keep, as listed.")] = None,
    filter: Annotated[CellFilter | None, Field(description=(
        "Cells by conditions instead of groups (the cell filter grammar, see set_labels), e.g. a gene "
        "above a value."))] = None,
    mask: Annotated[str | None, Field(max_length=700_000, description=(
        "Or the cells as a packed base64 bitmask over the dataset's cells in their current order (cell i "
        "is bit i % 8, least significant first, of byte i // 8), as the UI's /cells/filter returns: a "
        "lasso or any hand-made selection."))] = None,
    name: Annotated[str | None, Field(description=(
        "The new dataset's name (default '<parent> - <groups>')."))] = None,
    dry_run: Annotated[bool, Field(description=(
        "True: say how many cells and what would be carried, make nothing."))] = False,
) -> str:
    """Make a NEW dataset of some cells (a cell type, a lineage for a trajectory, cells to re-cluster),
    leaving this one unchanged. It holds their counts, obs (scView's own clusters/annotations renamed
    parent_*, to compare after re-clustering), the parent's UMAP as X_umap_parent and per-cell
    modalities; not PCA, the graph or stored results. Then process it with run_pipeline on the new id.
    A job past 20 s (job_status)."""
    given = sum([filter is not None, mask is not None, bool(column or values)])
    if given == 0 or (filter is None and mask is None and not (column and values)):
        raise ToolError("Give column + values (the groups to keep), or filter, or mask.")
    if given > 1:
        raise ToolError("Give one of column + values, filter or mask, not several.")
    body: dict[str, Any] = {"dry_run": dry_run}
    if filter is not None:
        body["filter"] = filter.model_dump(mode="json")
    elif mask is not None:
        body["mask"] = mask
    else:
        body["groups"] = {"column": column, "values": list(values or [])}
    if name:
        body["name"] = name

    async def reply() -> str:
        r = await _post(f"{_ds(dataset_id)}/subset", body)
        out = {k: r.get(k) for k in ("dataset_id", "name", "n_cells", "n_parent_cells", "n_genes", "described",
                                     "counts_source", "carried", "not_carried", "renamed", "steps_note")
               if r.get(k) is not None}
        steps = r.get("steps") or _FULL_RUN
        if dry_run:
            out["steps"] = steps
            out["next"] = "subset_dataset again without dry_run to make it."
        else:
            out["parent_id"] = dataset_id
            out["next"] = (f"run_pipeline(dataset_id='{r['dataset_id']}', steps={steps}) processes it from its "
                           "counts (add batch_correction with params.batch_key when the cells span batches); the "
                           "parent's clusters and QC values are the parent_* columns.")
        return dumps(out)

    return await jobs.quick_or_job("subset_dataset", dataset_id, reply, body=body, exclusive=False,
                                   saves=not dry_run)


# --- statistics -----------------------------------------------------------------------------------

def _de_warnings(r: dict[str, Any]) -> list[str]:
    w = []
    conf = r.get("confounding")
    if conf:
        w.append("confounding: " + str(conf.get("message") or conf))
    if (r.get("sex") or {}).get("message"):
        w.append("sex: " + r["sex"]["message"])
    comp = r.get("composition") or {}
    if comp.get("warn"):
        w.append("composition: " + str(comp.get("message")))
    if r.get("underreplicated"):
        w.append(f"under-replicated: '{r.get('n_donors_column') or r.get('replicate_key')}' values "
                 f"A={r.get('n_donors_a')}, B={r.get('n_donors_b')}; a cell-level p value overstates "
                 "the evidence, check with method='pseudobulk' or per_donor_expression")
    ts = r.get("transcriptome_size") or {}
    if ts.get("caution"):
        w.append(f"transcriptome size differs {num(ts.get('ratio'))}x between the sides "
                 f"(median counts {num(ts.get('median_a'))} vs {num(ts.get('median_b'))})")
    if r.get("dropped_samples"):
        w.append(f"samples left out: {', '.join(map(str, r['dropped_samples'][:10]))}")
    w += [f"technology: {x}" for x in r.get("technology_warnings") or []]
    w += [f"replicates: {x}" for x in r.get("replicate_warnings") or []]
    w += [f"covariate: {x}" for x in r.get("covariate_notes") or []]
    return w


@tool(READ)
async def differential_expression(
    dataset_id: DatasetId,
    column: Annotated[str | None, Field(description=(
        "Between two groups: the obs column holding them (e.g. condition); with group_a and "
        "group_b. One group vs the rest: the column of `group`."))] = None,
    group_a: Annotated[str | None, Field(description="Between groups: side A (e.g. STIM).")] = None,
    group_b: Annotated[str | None, Field(description="Between groups: side B, the reference (e.g. CTRL).")] = None,
    within_column: Annotated[str | None, Field(description="Restrict to one subgroup: its column (e.g. cell_type).")] = None,
    within_value: Annotated[str | list[str] | None, Field(description=(
        "Restrict to one subgroup: its value (e.g. CD14 Mono), or a list of values whose cells are "
        "pooled."))] = None,
    group: Annotated[str | None, Field(description="One group vs every other cell (with `column`).")] = None,
    filter: Annotated[CellFilter | None, Field(description="Selected cells vs every other cell.")] = None,
    method: Annotated[Literal["wilcoxon", "t-test", "logreg", "pseudobulk"], Field(description=(
        "wilcoxon / t-test (Welch) / logreg are cell-level. pseudobulk sums each donor's counts "
        "and tests with limma-voom (or DESeq2), the donor-aware test for conditions; between groups only."))] = "wilcoxon",
    replicate_key: Annotated[str | None, Field(description="Donor/sample column (default: detected).")] = None,
    pb_method: Annotated[Literal["deseq2", "voom", "voombygroup", "edger_ql"], Field(
        description="Pseudobulk model: limma-voom (default), voomByGroup (a variance per group), edgeR QL (quasi-likelihood F-test; FDR held like voom), or DESeq2 (its FDR runs high below 6 donors per side).")] = "voom",
    covariates: Annotated[list[str] | None, Field(max_length=4, description=(
        "Pseudobulk: per-sample obs columns in the design before the condition (sex, batch, age); "
        "refused when one varies within a sample or is confounded with the condition."))] = None,
    numeric_covariates: Annotated[list[str] | None, Field(max_length=4, description=(
        "Pseudobulk: covariates read as numbers, one slope each (an age; text such as "
        "'54-year-old stage' is read as 54, and text mixing units, weeks post-fertilization with "
        "years, is refused). Added to covariates; numeric_readings lists the number each text "
        "value was read as."))] = None,
    donor_key: Annotated[str | None, Field(description=(
        "Pseudobulk: the person column the replicate column's samples nest in, for the "
        "repeated-donor warning (default: detected)."))] = None,
    min_pct: Annotated[float | None, Field(ge=0, le=1, description="Cell-level: test genes detected in at least this share of either side (default 0.01).")] = None,
    padj_max: Annotated[float, Field(gt=0, le=1, description="Count and list genes at adjusted p at most this.")] = 0.05,
    lfc_min: Annotated[float, Field(ge=0, description="And |log2 fold change| at least this.")] = 0.25,
    layer: Annotated[Literal["protein", "protein_counts"] | None, Field(description=(
        "Test the CITE-seq proteins instead of the genes (cell-level tests only): protein = their CLR "
        "values (Seurat's ADT normalisation), protein_counts = their counts log-normalised. Default: genes."))] = None,
    genes: Annotated[list[str] | None, Field(max_length=50, description=(
        "Genes to report whatever their result (up to 50): each one's row, or why it was not tested "
        "(pseudobulk: which filter dropped it, with its counts per donor sample)."))] = None,
    levels: Annotated[list[str] | None, Field(min_length=3, max_length=12, description=(
        "Instead of group_a / group_b: a linear TREND over ordered values of `column` (e.g. healthy, "
        "mild, moderate, severe), IN ORDER, the first the start; pseudobulk only (pb_method voom or "
        "edger_ql). logfoldchange is then the log2 change per level step, `up` / `down` the genes that "
        "rise / fall along the order, and lfc_min applies per step."))] = None,
    scores: Annotated[list[float] | None, Field(max_length=12, description=(
        "With levels: one increasing number per level placing it (default 1, 2, 3 ...: equal steps); "
        "log2 change per unit of score."))] = None,
    trend: Annotated[Literal["linear", "linear+quadratic"], Field(description=(
        "With levels: linear+quadratic also tests a BEND (a rise then a fall, or the reverse: the "
        "quadratic term, same fit; the linear results do not change). `bend` then lists the genes that "
        "peak / dip at bend FDR <= padj_max: bend = log2 height of the middle of the range over the "
        "straight line joining the first and last levels (+ = peak; a rise that levels off also bends +, "
        "so check per_donor_expression). Use it when a response peaks mid-way (an interferon response "
        "at moderate severity)."))] = "linear",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Differential expression: A vs B of one column (optionally within one cell type), a
    trend over ordered levels of one column (`levels`, pseudobulk), one
    group vs the rest, or filtered cells vs the rest; of the genes, or of the CITE-seq proteins
    (layer='protein'). Returns the result_id (for enrichment and
    get_result), counts significant at padj_max and |log2FC| >= lfc_min, the top up and down
    genes, and the route's warnings (confounding with batch, cell-type composition shift,
    too few donors, transcriptome size); pseudobulk adds gene_filter (genes each filter dropped;
    notable = dropped genes detected in one side far more than the other, each with its reason)
    and numeric_readings (each text value of a numeric covariate and the number used).
    genes=[...] reports named genes whatever their result, or why untested. Across conditions
    prefer method='pseudobulk'. A job past 20 s (job_status) with the same answer as its result."""

    async def reply() -> str:
        nonlocal filter, genes
        asked = list(genes or [])  # `genes` is the route's rows below
        trend_note = None
        if levels is not None:
            if group_a is not None or group_b is not None or group is not None or filter is not None:
                raise ToolError("levels is a trend over one column's ordered values: leave out group_a, group_b, "
                                "group and filter.")
            if not column:
                raise ToolError("A trend needs `column`, the obs column the levels are values of.")
            if layer:
                raise ToolError("A trend is tested on donor pseudobulk of the genes; proteins are not taken.")
            if method in ("t-test", "logreg"):
                raise ToolError("A trend is tested on donor pseudobulk sums: use method='pseudobulk'.")
            if method == "wilcoxon":  # the default: a trend has no cell-level form
                trend_note = "method: pseudobulk (a trend over levels is tested on donor pseudobulk sums)"
            body = {"split_by": column, "levels": levels, "scores": scores, "within_column": within_column,
                    "within_value": within_value, "replicate_key": replicate_key, "pb_method": pb_method,
                    "covariates": covariates, "numeric_covariates": numeric_covariates, "donor_key": donor_key,
                    "trend": trend}
            if asked:
                body["genes"] = asked
            r = await _post(f"{_ds(dataset_id)}/de/trend", body)
        elif scores is not None:
            raise ToolError("scores place the levels of a trend: give `levels` too.")
        elif trend != "linear":
            raise ToolError("trend='linear+quadratic' is a bend over ordered levels: give `levels` too.")
        elif group_a is not None or group_b is not None:
            if not (column and group_a and group_b):
                raise ToolError("Between groups needs column, group_a and group_b.")
            body: dict[str, Any] = {"split_by": column, "group_a": group_a, "group_b": group_b,
                                    "within_column": within_column, "within_value": within_value,
                                    "replicate_key": replicate_key, "method": method, "pb_method": pb_method}
            if min_pct is not None:
                body["min_pct"] = min_pct
            if layer:
                if method == "pseudobulk":
                    raise ToolError("Proteins are tested cell-level (wilcoxon, t-test, logreg); per donor: "
                                    "per_donor_expression(layer='protein').")
                body["layer"] = layer
            if asked and method == "pseudobulk":
                body["genes"] = asked
            if covariates or donor_key or numeric_covariates:
                if method != "pseudobulk":
                    raise ToolError("covariates, numeric_covariates and donor_key are for method='pseudobulk'.")
                body.update({"covariates": covariates, "donor_key": donor_key,
                             "numeric_covariates": numeric_covariates})
            r = await _post(f"{_ds(dataset_id)}/de/compare", body)
        else:
            if method == "pseudobulk":
                raise ToolError("Pseudobulk compares two groups: give column, group_a and group_b.")
            if filter is None:
                if not (column and group):
                    raise ToolError("Give column + group_a + group_b, column + group, or a filter.")
                filter = CellFilter(op="and", items=[{"kind": "category", "column": column, "values": [group]}])
            cells = await _selection(dataset_id, filter)
            cells.pop("n_matching")
            body = {**cells, "label": group or "selection", "method": method}
            if min_pct is not None:
                body["min_pct"] = min_pct
            if layer:
                body["layer"] = layer
            r = await _post(f"{_ds(dataset_id)}/de", body)
        genes = r.get("genes") or []
        has_p = any(g.get("pval_adj") is not None for g in genes)

        def sig(g: dict[str, Any]) -> bool:
            lfc = g.get("logfoldchange") or 0.0
            p = g.get("pval_adj")
            return abs(lfc) >= lfc_min and (p is not None and p <= padj_max if has_p else True)

        def key(g: dict[str, Any]) -> tuple:
            p = g.get("pval_adj")
            return (p if p is not None else 1.0, -abs(g.get("logfoldchange") or 0.0))

        up = sorted((g for g in genes if (g.get("logfoldchange") or 0) > 0 and sig(g)), key=key)
        down = sorted((g for g in genes if (g.get("logfoldchange") or 0) < 0 and sig(g)), key=key)
        if not has_p:  # logistic regression: no p values; rank by coefficient
            up = sorted(up, key=lambda g: -(g.get("stat") or 0))
            down = sorted(down, key=lambda g: g.get("stat") or 0)
        n = clamp(limit)
        cols = ["gene", "logfoldchange", "pval_adj", "pval"] if has_p else ["gene", "logfoldchange", "stat"]
        out: dict[str, Any] = {
            "dataset_id": dataset_id, "result_id": r.get("result_id"), "label": r.get("label"),
            "method": r.get("method"), "n_a": r.get("n_selected"), "n_b": r.get("n_rest"),
            **pick(r, "replicate_key", "n_donors_a", "n_donors_b", "n_donors_column", "n_samples_a", "n_samples_b",
                   "design", "pb_method", "counts_source", "min_pct", "n_genes_skipped", "covariates", "layer"),
            "n_genes_tested": r.get("n_genes_tested") or len(genes),
            "rule": f"padj <= {padj_max} and |log2FC| >= {lfc_min}" if has_p else f"|coef| ranked, |log2FC| >= {lfc_min}",
            "n_up": len(up), "n_down": len(down), "columns": cols,
            "up": [[num(g.get(c)) for c in cols] for g in up[:n]],
            "down": [[num(g.get(c)) for c in cols] for g in down[:n]],
            "warnings": _de_warnings(r),
        }
        if not out.get("covariates"):
            out.pop("covariates", None)
        if r.get("trend"):
            out["trend"] = r["trend"]
            out.pop("n_b", None)
            out["rule"] = (f"padj <= {padj_max} and |log2 change per step| >= {lfc_min}; up = rises along "
                           f"{' < '.join(r['trend']['levels'])}, down = falls")
            if trend_note:
                out["note_method"] = trend_note
            if r.get("bend") is not None:
                out["bend"] = _bend_table(r["bend"], padj_max, n)
        if r.get("numeric_readings"):  # how each numeric covariate's text was read
            out["numeric_readings"] = {
                name: {"unit": nr.get("unit"), "n_values": nr.get("n_values"),
                       "columns": ["value", "number", "n_samples"],
                       "rows": [[x["value"], num(x["number"]), x["n_samples"]] for x in nr.get("rows") or []]}
                for name, nr in r["numeric_readings"].items()}
        if r.get("fold_change_note"):
            out["fold_change_note"] = r["fold_change_note"]
        sig_note = (r.get("significance") or {}).get("note")
        if sig_note and not up and not down:
            out["none_significant"] = sig_note
        if (out["method"] != "pseudobulk" and not r.get("underreplicated")
                and (r.get("n_donors_a") or 0) >= 2 and (r.get("n_donors_b") or 0) >= 2):
            # The UI's caption says the same: a cell-level test treats cells as independent.
            out["warnings"].append(
                f"cell-level test across donors ({r.get('n_donors_a')} vs {r.get('n_donors_b')}): cells are "
                "treated as independent, so p values are optimistic when the sides also differ by donor; "
                "confirm with method='pseudobulk' or per_donor_expression")
        if any(g.get("pval") == 0 for g in up[:n] + down[:n]):
            out["note"] = P0_NOTE
        comp = r.get("composition") or {}
        if comp.get("groups") and comp.get("warn"):
            out["composition_shift"] = [pick(g, "group", "share_a", "share_b", "diff_points", "p")
                                        for g in comp["groups"][:5] if g.get("flagged")]
        if r.get("gene_filter"):  # pseudobulk: what each filter left out, and the on/off genes among them by name
            f = dict(r["gene_filter"])
            if f.get("notable"):
                f["notable"] = [pick(g, "gene", "reason") for g in f["notable"]]
            out["gene_filter"] = f
        if not asked:
            return dumps(out, _max_chars(limit))
        # The asked genes come back whole, never cut with the tables (QA-10: 5 of 10 shown, each
        # carrying 42 samples' counts): their per-sample counts are summarised when they do not fit.
        rows_ = r.get("asked_genes") or _asked_rows(asked, r)
        if len(json.dumps(compact.rounded(rows_), default=str)) > ASKED_CHARS:
            rows_ = [_counts_summary(g) for g in rows_]
            out["asked_genes_note"] = (
                "Each asked gene's per-sample counts are summarised per side (samples, nonzero, median, "
                "min, max) to fit; per_donor_expression(genes=[...]) gives each sample's values.")
        head = json.loads(dumps(out, _max_chars(limit)))
        head["asked_genes"] = compact.rounded(rows_)
        return json.dumps(head, separators=(",", ":"), default=str)

    # Pseudobulk on an atlas, or a cell-level test of a large group, can pass 20 s (QA round 13:
    # 27-34 s): a job then, which goes on if the call is cut off.
    call = {"column": column, "group_a": group_a, "group_b": group_b, "within_column": within_column,
            "within_value": within_value, "group": group, "method": method, "pb_method": pb_method,
            "replicate_key": replicate_key, "covariates": covariates, "donor_key": donor_key,
            "numeric_covariates": numeric_covariates, "layer": layer, "min_pct": min_pct, "genes": genes,
            "filter": filter.model_dump() if filter is not None else None,
            "levels": levels, "scores": scores, "trend": trend}
    return await jobs.quick_or_job("differential_expression", dataset_id, reply,
                                   10**9 if genes else _max_chars(limit), body=call, exclusive=False)


def _bend_table(rows: list[dict[str, Any]], padj_max: float, n: int) -> dict[str, Any]:
    """A trend's bend genes at bend FDR <= padj_max: those that peak, then those that dip, the
    largest bend first."""
    sig = [b for b in rows if b.get("pval_adj") is not None and b["pval_adj"] <= padj_max]
    peak = sorted((b for b in sig if b["bend"] > 0), key=lambda b: -b["bend"])
    dip = sorted((b for b in sig if b["bend"] < 0), key=lambda b: b["bend"])
    cols = ["gene", "bend", "pval_adj", "pval"]
    return {"rule": f"bend FDR <= {padj_max}; bend = log2 height of the middle levels over the line joining "
                    "the end levels (+ = peak, - = dip; a rise or fall that levels off bends too); no |bend| floor",
            "n_peak": len(peak), "n_dip": len(dip), "columns": cols,
            "peak": [[num(b.get(c)) for c in cols] for b in peak[:n]],
            "dip": [[num(b.get(c)) for c in cols] for b in dip[:n]]}


ASKED_CHARS = 6000  # asked genes' rows with every sample's counts up to this size; summarised above it


def _counts_summary(g: dict[str, Any]) -> dict[str, Any]:
    """An asked gene's row with its per-sample counts ({side: {sample: count}}) as a summary per side."""
    counts = g.get("counts")
    if not isinstance(counts, dict):
        return g
    out = {k: v for k, v in g.items() if k != "counts"}
    summary = {}
    for side, per in counts.items():
        vals = np.asarray([v for v in (per or {}).values() if v is not None], dtype=float)
        summary[side] = ({"n_samples": int(vals.size), "nonzero": int((vals > 0).sum()),
                          "median": float(np.median(vals)), "min": float(vals.min()), "max": float(vals.max())}
                         if vals.size else {"n_samples": 0})
    out["counts_per_side"] = summary
    return out


def _asked_rows(asked: list[str], r: dict[str, Any]) -> list[dict[str, Any]]:
    """Cell-level: each asked gene's row, or why it has none."""
    all_genes = {str(g.get("gene")).lower(): g for g in r.get("genes") or []}
    out = []
    for gene in dict.fromkeys(asked):
        g = all_genes.get(str(gene).lower())
        if g:
            out.append({"gene": g.get("gene"), "status": "tested",
                        **{k: num(g.get(k)) for k in ("logfoldchange", "pval_adj", "pval", "stat") if k in g}})
        else:
            out.append({"gene": gene, "status": "not_tested", "reason": (
                f"detected in under {r.get('min_pct')} of the cells on both sides (min_pct), or not a gene "
                "of this dataset" if r.get("n_genes_skipped") else "not a gene of this dataset")})
    return out


@tool(READ)
async def compare_de_results(
    dataset_id: DatasetId,
    result_a: Annotated[str, Field(description="A differential_expression result_id (e.g. the cell-level one).")],
    result_b: Annotated[str, Field(description="Another result_id (e.g. pseudobulk on the same comparison).")],
    padj_max: Annotated[float, Field(gt=0, le=1, description="Significant at adjusted p at most this.")] = 0.05,
    lfc_min: Annotated[float, Field(ge=0, le=20, description="And |log2FC| at least this.")] = 0.25,
    common_tested_only: Annotated[bool, Field(description=(
        "Count only the genes both results tested (the cell-level detection cut-off and the "
        "pseudobulk count filter keep different genes)."))] = False,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Compare two DE results' significant genes (the DE overlap the UI draws): how many each
    calls, how many both call with the same sign and with opposite signs, their sign agreement,
    and the top genes only one of them calls (largest |log2FC| first). Use case: cell-level
    Wilcoxon vs donor-level pseudobulk, or two perturbations' programmes."""
    d = await _post(f"{_ds(dataset_id)}/de/overlap", {
        "result_ids": [result_a, result_b], "direction": "both", "padj_max": padj_max, "lfc_min": lfc_min,
        "restrict_to_common_tested": common_tested_only})
    n = clamp(limit)
    sets = d.get("sets") or []
    pair = (d.get("pairs") or [{}])[0]
    by_sets = {tuple(i["sets"]): i for i in d.get("intersections") or []}

    def genes(key: tuple[int, ...]) -> dict[str, Any]:
        i = by_sets.get(key) or {"n": 0, "n_up": 0, "n_down": 0, "genes": []}
        recs = [{"gene": g["gene"], "lfc_a": (g.get("lfc") or [None, None])[0],
                 "lfc_b": (g.get("lfc") or [None, None])[1]} for g in i.get("genes") or []]
        return {**pick(i, "n", "n_up", "n_down"), **table(recs, ["gene", "lfc_a", "lfc_b"], n)}

    shared, disc = pair.get("shared", 0), pair.get("discordant", 0)
    out = {
        "dataset_id": dataset_id, "rule": f"padj <= {padj_max} and |log2FC| >= {lfc_min}",
        "a": pick(sets[0], "name", "method", "n", "n_up", "n_down", "n_tested") if sets else None,
        "b": pick(sets[1], "name", "method", "n", "n_up", "n_down", "n_tested") if len(sets) > 1 else None,
        "n_common_tested": d.get("n_common_tested"),
        "both_same_sign": shared, "both_opposite_sign": disc, "both_any_sign": shared + disc,
        "both_note": ("both_same_sign: significant in both with the same direction; both_opposite_sign: "
                      "significant in both, up in one and down in the other (listed in discordant_genes)"),
        "sign_agreement": round(shared / (shared + disc), 4) if shared + disc else None,
        "jaccard": pair.get("jaccard"),
        "only_a": genes((0,)), "only_b": genes((1,)),
        "note": "lfc_* is null where that result did not test the gene (under its detection "
                "cut-off or the pseudobulk count filter).",
        "notes": [_api_words(x) for x in d.get("notes") or []],
    }
    if disc:
        out["discordant_genes"] = [g["gene"] for g in (d.get("discordant") or {}).get("genes", [])[:n]]
    return dumps(out, _max_chars(limit))


@tool(READ)
async def per_donor_expression(
    dataset_id: DatasetId,
    gene: Annotated[str, Field(description="One gene (or a protein, with layer).")],
    groupby: Annotated[str, Field(description=(
        "Obs column of the groups (default: the active clustering; all_cells for none)."))] = "",
    sample: Annotated[str, Field(description="Donor / sample column (default: detected).")] = "",
    condition: Annotated[str, Field(description="Condition column to split each group by.")] = "",
    method: Annotated[Literal["mean", "cpm"], Field(description=(
        "mean of the log-normalised values per donor, or cpm: log2 CPM of the donor's summed counts."))] = "mean",
    groups: Annotated[list[str] | None, Field(description="Only these groups (default: all).")] = None,
    conditions: Annotated[list[str] | None, Field(description=(
        "The two condition values to test (default: the column's two, or its two besides "
        "'Unassigned'); other values are still listed, not tested."))] = None,
    reference: Annotated[str | None, Field(description=(
        "Baseline of the two: mean_diff is the other minus this (default: the first in the column's order)."))] = None,
    all_cells: Annotated[bool, Field(description=(
        "The whole dataset as one group ('All cells'): no group column needed."))] = False,
    layer: Annotated[Literal["protein", "protein_counts"] | None, Field(description=(
        "A CITE-seq protein instead of a gene: its mean CLR (protein) or mean log1p count (protein_counts) "
        "per donor; method mean."))] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """One gene's (or protein's) pseudobulk value per donor in each group (and condition), with the design
    (paired when donors are in both tested conditions) and the per-group donor-level test
    (paired Wilcoxon signed-rank + paired t, or unpaired) of two conditions; `difference`
    names the sign of mean_diff: the donor-aware check of a DE gene. A job past 20 s (job_status)."""
    async def reply() -> str:
        d = await _get(f"{_ds(dataset_id)}/expression/per-donor", gene=gene, groupby=groupby,
                       sample=sample, condition=condition, method=method, groups=groups or None,
                       conditions=conditions or None, reference=reference or None,
                       all_cells=all_cells or None, layer=layer or None)
        points = d.pop("points", None) or []
        if not d.get("groups_not_found"):
            d.pop("groups_not_found", None)
        # Per group x condition: the donors' values (compact: donor -> value).
        table: dict[str, dict[str, dict[str, Any]]] = {}
        for p in points:
            g, c = str(p.get("group")), str(p.get("condition", ""))
            donor = str(p.get("sample") or p.get("donor") or p.get("sample_id"))
            table.setdefault(g, {}).setdefault(c or "all", {})[donor] = num(p.get("value"))
        out = {"dataset_id": dataset_id, **d, "values_by_group": dict(list(table.items())[: clamp(limit)])}
        if len(table) > clamp(limit):
            out["n_groups"] = len(table)
        return dumps(out, _max_chars(limit))

    return await jobs.quick_or_job("per_donor_expression", dataset_id, reply, _max_chars(limit), body={
        "gene": gene, "groupby": groupby, "sample": sample, "condition": condition, "method": method,
        "groups": groups, "conditions": conditions, "reference": reference, "all_cells": all_cells,
        "layer": layer, "limit": limit}, exclusive=False)


@tool(READ)
async def composition_test(
    dataset_id: DatasetId,
    condition_key: Annotated[str, Field(description="Obs column of the conditions.")],
    group_key: Annotated[str, Field(description="Obs column of the cell types / clusters.")],
    sample_key: Annotated[str | None, Field(description="Donor / sample column (default: detected).")] = None,
    conditions: Annotated[list[str] | None, Field(description="Values to compare (default: all).")] = None,
    reference: Annotated[str | None, Field(description="Baseline condition (default: the first).")] = None,
    transform: Annotated[Literal["logit", "asin"], Field(description=(
        "Scale the per-sample shares are tested on: logit (propeller's default) or arcsine square root."))] = "logit",
    paired: Annotated[bool | None, Field(description=(
        "Default: paired when every donor is in every condition. True: pair the sample values found "
        "in every condition and leave the others out (the result says how many). Samples of donor x "
        "visit are never in every condition: put the donor column in covariates to block on it (design "
        "'blocked on <column>')."))] = None,
    exclude_samples: Annotated[list[str] | None, Field(description=(
        "Values of the sample column to leave out (e.g. one donor's samples, for a leave-one-out)."))] = None,
    within_column: Annotated[str | None, Field(description=(
        "Test shares among a subset only: its column (e.g. a broad cell class)."))] = None,
    within_value: Annotated[str | list[str] | None, Field(description=(
        "The subset's value, or a list of values, of within_column (e.g. 'Immune': T cells among "
        "immune cells)."))] = None,
    donor_key: Annotated[str | None, Field(description=(
        "Person column the samples nest in, for the repeated-donor warning (default: detected)."))] = None,
    covariates: Annotated[list[str] | None, Field(max_length=4, description=(
        "Per-sample obs columns in the design before the condition (sex, batch; the animal column "
        "blocks on the animal when the condition varies within it, e.g. depot)."))] = None,
    trend: Annotated[Literal["linear", "linear+quadratic"] | None, Field(description=(
        "Ordered conditions (healthy < mild < severe): test each cell type's linear trend over "
        "`conditions` IN THE ORDER GIVEN (R contr.poly coding; the first is the start), instead of "
        "an F across them; linear+quadratic also tests a rise-then-fall. Each row then has "
        "ratio_per_step (odds ratio per level step, logit) and points_per_step (change in mean "
        "share, percentage points per step); with linear+quadratic also quad_stat (the bend's "
        "moderated t: + = a peak mid-way, - = a dip), quad_pval, quad_fdr."))] = None,
    scores: Annotated[list[float] | None, Field(description=(
        "With trend: one increasing number per level placing the levels (default 1, 2, 3 ...: "
        "equal steps); effects are then per unit of score."))] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Do cell types make up different shares of the cells between conditions, with donors as
    replicates (propeller-style: per-sample proportions, limma moderated t/F, BH FDR), or a
    trend over ordered conditions (`trend`). Returns the stored result_id; `comparison` names
    the conditions, subset and samples left out."""
    body = {"condition_key": condition_key, "group_key": group_key, "sample_key": sample_key,
            "conditions": conditions, "reference": reference, "transform": transform, "paired": paired,
            "exclude_samples": exclude_samples, "within_column": within_column,
            "within_value": within_value, "donor_key": donor_key, "covariates": covariates,
            "trend": trend, "scores": scores}
    d = await _post(f"{_ds(dataset_id)}/composition/test", body)
    unused = set() if d.get("trend") == "linear+quadratic" else {"quad_stat", "quad_pval", "quad_fdr"}
    if not d.get("trend"):
        unused |= {"ratio_per_step", "points_per_step"}
        for k in ("trend", "scores", "n_significant_quadratic"):
            d.pop(k, None)
    groups = [{k: v for k, v in _flat(g).items() if k not in unused} for g in d.pop("groups", []) or []]
    d.pop("samples", None)  # per-sample shares: in get_result's table
    cols = list(dict.fromkeys(k for g in groups for k in g))
    out = {"dataset_id": dataset_id, **d, "groups": table(groups, cols, clamp(limit))}
    return dumps(out, _max_chars(limit))


def _api_words(note: str) -> str:
    """A DE overlap note in this tool's terms: the UI's checkbox is an argument here."""
    return note.replace('tick "only genes tested in all" to count only those',
                        "pass common_tested_only=true to count only those")


def _flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested dicts as one level: {"props": {"CTRL": 0.1}} -> {"props_CTRL": 0.1}."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}_"))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _milo_result(job: jobs.Job) -> dict[str, Any]:
    r = dict(job.events.get("result") or {})
    nh = r.pop("nhoods", None) or {}
    for k in ("layouts", "edges", "index_cell", "seed", "timings"):
        r.pop(k, None)
    out = {"dataset_id": job.dataset_id, **r}
    if isinstance(nh, dict) and nh.get("spatial_fdr"):
        cols = ["label", "label_fraction", "size", "n_counted", "log_fc", "pval", "spatial_fdr", "top_sample",
                "top_sample_share"]
        by_cond = list((nh.get("counts") or {}).values())
        nh["n_counted"] = [int(sum(c[i] for c in by_cond)) for i in range(len(nh["spatial_fdr"]))] \
            if by_cond else None
        recs = [{c: (nh.get(c) or [None] * (i + 1))[i] for c in cols} for i in range(len(nh["spatial_fdr"]))]
        recs.sort(key=lambda x: 1.0 if x["spatial_fdr"] is None else x["spatial_fdr"])
        out["top_neighbourhoods"] = table(recs, cols, 15)
    return out


@tool(READ)
async def milo(
    dataset_id: DatasetId,
    condition_key: Annotated[str, Field(description="Obs column of the conditions.")],
    sample_key: Annotated[str | None, Field(description="Donor / sample column (default: detected).")] = None,
    conditions: Annotated[list[str] | None, Field(description="[reference, tested] (default: the first two).")] = None,
    covariates: Annotated[list[str] | None, Field(description="Per-sample columns in the design (batch, sex).")] = None,
    paired: Annotated[bool | None, Field(description=(
        "Donors in both conditions as pairs (default: paired when every donor is in both)."))] = None,
    label_key: Annotated[str | None, Field(description="Cell types to label neighbourhoods by.")] = None,
    prop: Annotated[float | None, Field(gt=0, le=1, description="Share of cells sampled as index cells.")] = None,
    k: Annotated[int | None, Field(ge=3, le=100, description=(
        "Neighbours per cell of a k-NN graph Milo builds for this run (default: the dataset's own graph "
        "and its k). The dataset's graph is not changed."))] = None,
    n_pcs: Annotated[int | None, Field(ge=2, description=(
        "PCs of the graph's representation for that graph (default: all of them); with k, the paper's "
        "Milo settings (e.g. k 20, 30 PCs) without a pca + neighbors rerun."))] = None,
) -> str:
    """Milo neighbourhood differential abundance between two conditions, donors as replicates,
    no clusters needed (a job: returns job_id; job_status gives the result: neighbourhoods
    significant at spatial FDR, the labels they fall in, the graph's k and representation,
    and which sample fills each one: samples_in_significant; result_id for get_result). The
    test is miloR's: edgeR quasi-likelihood with TMM. Cells in neither condition are not counted
    but the neighbourhoods span the whole graph (the plan warns). Rebuild the graph on another
    representation with run_pipeline(["neighbors"], {"neighbors_use_rep": "X_pca"}). Each pair of
    conditions is stored as its own result. The dataset is not changed."""
    body = {"condition_key": condition_key, "sample_key": sample_key, "conditions": conditions,
            "covariates": covariates, "paired": paired, "label_key": label_key, "prop": prop,
            "k": k, "n_pcs": n_pcs}
    plan = await _post(f"{_ds(dataset_id)}/milo/plan", body)
    job = jobs.new("milo", dataset_id, f"{_ds(dataset_id)}/milo/run", body,
                   progress_line=_line, finish=_milo_result)
    return dumps({"job_id": job.id, "status": job.status, "plan": plan,
                  "next": "job_status(job_id, wait_seconds=50)"})


@tool(READ)
async def expression_by_group(
    dataset_id: DatasetId,
    genes: Annotated[list[str], Field(min_length=1, max_length=300, description="Gene symbols, up to 300.")],
    groupby: Annotated[str, Field(description="Obs column (default: the active clustering).")] = "",
    layer: Annotated[str, Field(description=(
        "Expression layer (default: the dataset's own default, which can be raw COUNTS, e.g. 'raw'; "
        "the result names the layer used); get_dataset lists the layers."))] = "",
    limit: Limit = DEFAULT_LIMIT,
    offset: Annotated[int, Field(ge=0, description=(
        "The group to start from: page through many groups with the result's next_offset."))] = 0,
) -> str:
    """Each gene's mean expression and share of expressing cells in each group (the dot plot's
    numbers). mean is over all of a group's cells; fraction is the share with a value above 0.
    The default layer may be raw counts (then mean is mean counts): the result names it.
    Groups come a page at a time (at most limit, fewer when many genes): next_offset gives the
    next page. A job past 20 s (job_status) on a large dataset."""
    async def reply() -> str:
        d = await _get(f"{_ds(dataset_id)}/expression/by-group", genes=genes, groupby=groupby, layer=layer)
        out = {"dataset_id": dataset_id, "groupby": d["groupby"], "layer": d["layer"],
               **pick(d, "layer_label"), "genes": d["genes"], "n_groups": len(d["groups"]), "offset": offset,
               "note": "mean[i][j] and fraction[i][j] are group i, gene j"}
        missing = [x for x in genes if x not in d["genes"]]
        if missing:
            out["genes_missing"] = missing
        # As many groups as fit the page (Liu 2021: 197 genes x 100 groups came back as 25 groups
        # with no way to the rest), each whole.
        budget = _max_chars(limit) - len(dumps(out, 10**9)) - 200
        end = offset
        while end < min(len(d["groups"]), offset + clamp(limit)):
            size = len(dumps([d["groups"][end], d["mean"][end], d["fraction"][end]], 10**9))
            if end > offset and size > budget:
                break
            budget -= size
            end += 1
        out.update(groups=d["groups"][offset:end], mean=d["mean"][offset:end], fraction=d["fraction"][offset:end])
        if end < len(d["groups"]):
            out["next_offset"] = end
        return dumps(out, 10**9)

    return await jobs.quick_or_job("expression_by_group", dataset_id, reply, 10**9, body={
        "genes": genes, "groupby": groupby, "layer": layer, "limit": limit, "offset": offset}, exclusive=False)


@tool(READ)
async def coexpression(
    dataset_id: DatasetId,
    gene: Annotated[str, Field(min_length=1, max_length=200, description="The query gene.")],
    method: Annotated[Literal["pearson", "spearman"], Field(description="The correlation.")] = "pearson",
    column: Annotated[str | None, Field(description=(
        "Only one group's cells: its obs column (with value), e.g. cell_type."))] = None,
    value: Annotated[str | None, Field(description="Only one group's cells: its value (e.g. T cells).")] = None,
    filter: Annotated[CellFilter | None, Field(description="Or the cells matching a filter.")] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The genes most positively and most negatively correlated with one gene across all cells, one
    group's cells or filtered cells, on the log-normalised expression the plots use: each gene's r
    and how many cells express it, with the cells used (over 20,000 are sampled, said in capped)
    and the genes skipped as too rare or constant. Within one cell type it finds programs;
    across types it mostly finds the type's markers."""
    body: dict[str, Any] = {"gene": gene, "method": method, "top_n": clamp(limit)}
    if filter is not None:
        if column:
            raise ToolError("Give a filter or column + value, not both.")
        body["indices"] = (await _indices(dataset_id, filter)).tolist()
    elif column:
        if value is None:
            raise ToolError("Name the group's value too.")
        body.update(column=column, value=value)
    r = await _post(f"{_ds(dataset_id)}/expression/coexpression", body)
    cols = ["gene", "r", "n_expressing", "pct_expressing"]
    out = {"dataset_id": dataset_id, **{k: v for k, v in r.items() if k not in ("positive", "negative")},
           "positive": table(r.get("positive") or [], cols, clamp(limit)),
           "negative": table(r.get("negative") or [], cols, clamp(limit))}
    return dumps(out, _max_chars(2 * clamp(limit)))


async def _de_table(dataset_id: str, result_id: str) -> pd.DataFrame:
    _, data = await _raw(f"{_ds(dataset_id)}/results/{result_id}/table.tsv.gz")
    try:
        data = gzip.decompress(data)
    except OSError:
        pass  # already plain
    return pd.read_csv(io.BytesIO(data), sep="\t")


def _col(df: pd.DataFrame, *names: str) -> str | None:
    return next((n for n in names if n in df.columns), None)


@tool(READ)
async def enrichment(
    dataset_id: DatasetId,
    de_result_id: Annotated[str | None, Field(description="A differential_expression result_id.")] = None,
    genes: Annotated[list[str] | None, Field(description="A gene list (ORA against the dataset's genes).")] = None,
    column: Annotated[str | None, Field(description="Marker group: its obs column (with group).")] = None,
    group: Annotated[str | None, Field(description="Marker group: the group (its top markers).")] = None,
    method: Annotated[Literal["ora", "gsea"], Field(description=(
        "ora: hypergeometric over-representation (of a DE result's significant up and down genes, "
        "each tested on its own against the genes the DE tested). gsea: preranked GSEA of a DE "
        "result or a marker group."))] = "ora",
    collections: Annotated[list[str] | None, Field(description=(
        "MSigDB collections, e.g. h.all, c2.cp.reactome, c2.cp.kegg_medicus, c2.cp.wikipathways, "
        "c5.go.bp, c5.go.mf, c5.go.cc, c8.all, c7.immunesigdb (default: the species' set)."))] = None,
    padj_max: Annotated[float, Field(gt=0, le=1, description="ORA of a DE result: genes significant at this.")] = 0.05,
    lfc_min: Annotated[float, Field(ge=0, description="ORA of a DE result: and |log2FC| at least this.")] = 0.25,
    n_genes: Annotated[int, Field(ge=5, le=1000, description="ORA of a marker group: its top n genes.")] = 100,
    min_size: Annotated[int | None, Field(ge=5, le=500, description="GSEA: smallest set size tested (default 15).")] = None,
    ranking: Annotated[Literal["linear", "bend"], Field(description=(
        "GSEA of a de_result_id: linear ranks by the DE's own result (for a trend: rise vs fall "
        "over the levels); bend ranks by the bend test of a trend run with trend=\"linear+quadratic\" "
        "(up = sets whose genes peak at the middle levels, down = dip)."))] = "linear",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Pathway / gene-set enrichment (MSigDB): ORA of a DE result's up and down genes, of a
    gene list or of a group's markers, or preranked GSEA of a DE result or a marker group.
    Returns the top terms with overlap, p and adjusted p (NES for GSEA)."""
    n = clamp(limit)
    sources = sum(bool(x) for x in (de_result_id, genes, group))
    if sources != 1:
        raise ToolError("Give exactly one of: de_result_id, genes, or column + group.")
    if group and not column:
        raise ToolError("A marker group needs its column.")
    ora_cols = ["term", "collection", "overlap_count", "gene_count", "pvalue", "adjusted_pvalue", "genes"]
    gsea_cols = ["term", "collection", "nes", "pvalue", "fdr", "set_size", "leading_edge"]

    def terms(records: list[dict[str, Any]], cols: list[str]) -> dict[str, Any]:
        cut = [{**r, **{k: r[k][:10] for k in ("genes", "leading_edge") if isinstance(r.get(k), list)}}
               for r in records[:n]]
        return table(cut, cols, n)

    if ranking == "bend" and (method != "gsea" or not de_result_id):
        raise ToolError("ranking=\"bend\" is for method=\"gsea\" of a de_result_id from a trend with "
                        "trend=\"linear+quadratic\".")
    if method == "gsea":
        if genes:
            raise ToolError("GSEA needs a ranking: a de_result_id or a marker group, not a gene list.")
        body: dict[str, Any] = {"de_result_id": de_result_id or "", "column": column or "",
                                "group": group or "", "collections": collections, "max_terms": n,
                                "ranking": ranking}
        if min_size is not None:
            body["min_size"] = min_size
        d = await _post(f"{_ds(dataset_id)}/enrichment/gsea", body)
        out = {"dataset_id": dataset_id, "method": "gsea",
               **pick(d, "ranking", "rank_metric_label", "n_genes_ranked", "n_excluded_ribo_mito", "n_sets_tested",
                      "permutations", "collections", "warning", "panel_caution", "de_method", "result_id"),
               "note": "leading_edge: first 10 genes; a pvalue of 0 is below 1/permutations"
                       + ("; up = the set's genes peak at the middle levels, down = they dip there"
                          if ranking == "bend" else "")}
        for side in ("up", "down"):
            s = d.get(side) or {}
            out[side] = {**pick(s, "n_terms", "n_significant"), **terms(s.get("results") or [], gsea_cols)}
        return dumps(out, _max_chars(limit))

    if group:
        try:
            d = await api.post(f"{_ds(dataset_id)}/enrichment/compute-local",
                               {"column": column, "group": group, "n_genes": n_genes, "collections": collections})
        except api.RouteError as e:
            hint = " Call get_markers for that column first." if "No marker genes" in e.detail else ""
            raise ToolError(e.detail + hint) from None
        res = d.get("results") or []
        return dumps({"dataset_id": dataset_id, "method": "ora", "source": f"top {n_genes} markers of "
                      f"{column}={group}", **pick(d, "n_genes_used", "warning", "panel_caution"),
                      "n_terms": len(res), "terms": terms(res, ora_cols)}, _max_chars(limit))

    if de_result_id:
        df = await _de_table(dataset_id, de_result_id)
        gcol = _col(df, "gene", "names")
        lcol = _col(df, "logfoldchange", "logfoldchanges", "log2FoldChange")
        pcol = _col(df, "pval_adj", "pvals_adj", "padj")
        if gcol is None or lcol is None:
            raise ToolError("This result holds no gene table with fold changes.")
        lfc = pd.to_numeric(df[lcol], errors="coerce")
        ok = lfc.abs() >= lfc_min
        if pcol is not None and pd.to_numeric(df[pcol], errors="coerce").notna().any():
            ok &= pd.to_numeric(df[pcol], errors="coerce") <= padj_max
        up = df.loc[ok & (lfc > 0), gcol].astype(str).tolist()
        down = df.loc[ok & (lfc < 0), gcol].astype(str).tolist()
        background = df[gcol].astype(str).tolist()
        source = f"DE {de_result_id}: {len(up)} up, {len(down)} down of {len(background)} tested"
    else:
        all_genes = (await _get(f"{_ds(dataset_id)}/genes"))["genes"]
        up, down, background = list(genes or []), [], all_genes
        source = f"gene list of {len(up)} against the dataset's {len(all_genes)} genes"
    if not up and not down:
        raise ToolError("No significant genes to test at these thresholds.")
    d = await _post(f"{_ds(dataset_id)}/enrichment/gene-lists",
                    {"up": up[:5000], "down": down[:5000], "background": background[:60000],
                     "collections": collections, "max_terms": n})
    out = {"dataset_id": dataset_id, "method": "ora", "source": source,
           **pick(d, "background_n", "collections", "warning", "panel_caution", "species")}
    for side in ("up", "down"):
        s = d.get(side) or {}
        if s.get("n_genes_requested"):
            out[side] = {**pick(s, "n_genes_used", "n_terms", "n_significant"),
                         "terms": terms(s.get("results") or [], ora_cols)}
    out["note"] = "genes: the first 10 of overlap_count"
    return dumps(out, _max_chars(limit))


@tool(WRITE)
async def score_gene_set(
    dataset_id: DatasetId,
    genes: Annotated[list[str], Field(min_length=1, max_length=2000, description="The set's gene symbols.")],
    name: Annotated[str, Field(max_length=200, description=(
        "The set's name, e.g. HALLMARK_TNFA_SIGNALING_VIA_NFKB. With a name the score is also saved "
        "as an obs column score_<name> (saved_column), offered in Compare colourings and Colour by; "
        "scoring the same name again replaces it. Empty: not saved."))] = "",
    groupby: Annotated[str, Field(description="Summarise the per-cell scores by this obs column "
                                              "(default: the active clustering).")] = "",
    method: Annotated[Literal["score_genes", "aucell", "ssgsea", "gsva"], Field(description=(
        "score_genes: scanpy's mean minus a matched control set (default); aucell: the set's share of "
        "each cell's top-ranked genes; ssgsea / gsva: rank walks (refused on very large data)."))] = "score_genes",
    sample: Annotated[str, Field(description=(
        "Donor / sample column: the mean score per sample within each group (samples with at "
        "least 10 cells there), the donor-level view of a signature."))] = "",
    condition: Annotated[str, Field(description=(
        "With sample: the condition column; each group's donor-level test between two of its "
        "values (paired signed-rank + paired t when donors are in both, else rank-sum + Welch t), "
        "as per_donor_expression tests a gene."))] = "",
    conditions: Annotated[list[str] | None, Field(min_length=2, max_length=2, description=(
        "With condition: [reference, tested], the two values to compare (needed when the column "
        "has more than two; cells with any other value are left out). mean_diff = tested minus "
        "reference."))] = None,
    limit: Limit = DEFAULT_LIMIT,
    offset: Annotated[int, Field(ge=0, description="With sample: the per-sample row to start from.")] = 0,
) -> str:
    """Score every cell for a gene set (scanpy score_genes by default, or AUCell / ssGSEA /
    GSVA, on log-normalised values) and summarise the scores per group (mean, median, share
    above 0). With sample (and condition): each sample's mean score within each group, and
    per group the donor-level test between two conditions, in one call. With name the score
    is also saved as an obs column (saved_column; remove_saved_score drops it)."""
    if (condition or conditions) and not sample:
        raise ToolError("A donor-level test needs the sample (donor) column: give sample.")
    if conditions and not condition:
        raise ToolError("conditions needs the condition column it is values of.")
    body: dict[str, Any] = {"gene_set": genes, "method": method}
    if name.strip():
        body.update(score_name=name.strip(), save=True)

    async def reply() -> str:
        d = await _post(f"{_ds(dataset_id)}/genesets/score", body)
        scores = np.asarray(d.pop("scores"), dtype=np.float64)
        group = groupby or (await _get(_ds(dataset_id))).get("active_clustering") or ""
        out: dict[str, Any] = {"dataset_id": dataset_id,
                               **{k: v for k, v in d.items() if k != "score_name"
                                  and not (k in ("saved_column", "save_note") and v is None)}}
        out["genes_found"] = out.get("genes_found", [])[:50]
        if sample:
            if not group:
                raise ToolError("No grouping column: give groupby (e.g. the cell types).")
            cols = {"group": await _obs_values(dataset_id, group), "sample": await _obs_values(dataset_id, sample)}
            if condition:
                cols["condition"] = await _obs_values(dataset_id, condition)
            out.update(groupby=group, sample=sample,
                       **_per_sample_scores(scores, cols, conditions, clamp(limit), offset))
            if condition:
                out["condition"] = condition
            return dumps(out, 10**9)  # a page of limit rows: its size is bounded already
        if group:
            labels = await _obs_values(dataset_id, group)
            frame = pd.DataFrame({"g": labels.astype(str).where(labels.notna()), "s": scores})
            agg = frame.groupby("g", observed=True)["s"].agg(
                n="size", mean="mean", median="median", share_above_0=lambda s: float((s > 0).mean()))
            agg = agg.sort_values("mean", ascending=False).reset_index().rename(columns={"g": "group"})
            out["groupby"] = group
            out.update(rows(agg.to_dict("records"), limit=clamp(limit)))
        else:
            out["summary"] = {"mean": float(scores.mean()), "median": float(np.median(scores))}
        return dumps(out, _max_chars(limit))

    return await jobs.quick_or_job("score_gene_set", dataset_id, reply, 10**9 if sample else _max_chars(limit),
                                   body={**body, "groupby": groupby, "sample": sample, "condition": condition,
                                         "conditions": conditions, "offset": offset},
                                   exclusive=False, saves=bool(name.strip()))


@tool(WRITE)
async def remove_saved_score(
    dataset_id: DatasetId,
    column: Annotated[str, Field(min_length=1, max_length=200, description=(
        "The saved score's obs column (score_<set> or activity_<source>, the saved_column a scoring "
        "returned). Only a column scView saved as a score can be removed."))],
) -> str:
    """Remove a saved per-cell score: its obs column and its record. The dataset's own columns
    and hand labels are never removed; scoring the set again brings the column back. A job past
    20 s (job_status), as set_labels."""
    async def reply() -> str:
        try:
            _, data = await api.request("DELETE", f"{_ds(dataset_id)}/scores/{column}")
        except api.RouteError as e:
            raise _fail(e) from None
        return dumps({"dataset_id": dataset_id, **json.loads(data)}, compact.MAX_CHARS)

    return await jobs.quick_or_job("remove_saved_score", dataset_id, reply, body={"column": column}, edit=True)


SAMPLE_MIN_CELLS = 10  # per sample x group, as per_donor_expression (core/donor_expression.py)


def _per_sample_scores(scores: np.ndarray, cols: dict[str, pd.Series], conditions: list[str] | None,
                       limit: int, offset: int) -> dict[str, Any]:
    """Each (group, condition, sample)'s mean score over its cells (at least
    SAMPLE_MIN_CELLS of them), and with a condition, per group the donor-level test of
    core/paired_design.py between the two conditions (Liu 2021 built 67 label columns and
    ~200 calls for this)."""
    from scview.core import paired_design

    def text(s: pd.Series) -> pd.Series:
        return s.astype(str).where(s.notna())

    frame = pd.DataFrame({k: text(v) for k, v in cols.items()})
    frame["s"] = scores
    has_cond = "condition" in frame
    out: dict[str, Any] = {"min_cells": SAMPLE_MIN_CELLS}
    if has_cond:
        present = list(dict.fromkeys(frame["condition"].dropna()))
        order = [str(c) for c in cols["condition"].dtype.categories] if isinstance(
            cols["condition"].dtype, pd.CategoricalDtype) else sorted(present)
        levels = [c for c in order if c in present]
        if conditions:
            missing = [c for c in conditions if c not in present]
            if missing:
                raise ToolError(f"No cell has condition {', '.join(map(repr, missing))}; its values are: "
                                f"{', '.join(levels[:30])}.")
            pair = [str(c) for c in conditions]
        elif len(levels) == 2:
            pair = levels
        else:
            raise ToolError(f"The condition column has {len(levels)} values ({', '.join(levels[:30])}): "
                            "pick two with conditions=[reference, tested].")
        n_left = int(frame["condition"].notna().sum() - frame["condition"].isin(pair).sum())
        frame = frame[frame["condition"].isin(pair)]
        out.update(conditions=pair, direction=f"mean_diff = {pair[1]} minus {pair[0]}")
        if n_left:
            out["cells_left_out"] = f"{n_left:,} cells with another condition value"
    keys = ["group", "condition", "sample"] if has_cond else ["group", "sample"]
    agg = frame.dropna(subset=keys).groupby(keys, observed=True, sort=True)["s"].agg(
        n_cells="size", mean_score="mean").reset_index()
    small = agg[agg["n_cells"] < SAMPLE_MIN_CELLS]
    agg = agg[agg["n_cells"] >= SAMPLE_MIN_CELLS]
    if len(small):
        out["n_dropped"] = int(len(small))
        out["dropped"] = [" / ".join(str(r[k]) for k in keys) + f" ({int(r['n_cells'])} cells)"
                          for _, r in small.head(20).iterrows()]
    recs = agg.to_dict("records")
    out["values"] = table(recs[offset:], [*keys, "n_cells", "mean_score"], limit)
    out["values"]["n_total"] = len(recs)
    out["offset"] = offset
    if offset + limit < len(recs):
        out["next_offset"] = offset + limit
    if has_cond:
        groups = list(dict.fromkeys(agg["group"]))
        points = [{"group": r["group"], "condition": r["condition"], "sample": r["sample"],
                   "value": r["mean_score"]} for r in recs]
        both = frame.dropna(subset=["sample", "condition"])
        design = paired_design.detect_design(set(zip(both["sample"], both["condition"])), out["conditions"])
        out["design"] = design
        if design["paired"]:
            tests = paired_design.group_paired_tests(points, out["conditions"], groups)
            tcols = ["group", "n_pairs", "mean_diff", "wilcoxon_p", "ttest_p", "caution"]
        else:
            tests = paired_design.group_unpaired_tests(points, out["conditions"], groups)
            tcols = ["group", "n_a", "n_b", "mean_diff", "mannwhitney_p", "welch_p", "caution"]
        out["test"] = ("paired: Wilcoxon signed-rank + paired t over the donors in both" if design["paired"]
                       else "unpaired: Wilcoxon rank-sum + Welch t on the donors' mean scores")
        out["tests"] = table([{"group": g, **t} for g, t in tests.items()], tcols, 200)
    return out


# --- results, figures, jobs --------------------------------------------------------------------------

@tool(READ)
async def list_results(
    dataset_id: DatasetId,
    kind: Annotated[str | None, Field(description="Only this kind (e.g. de, markers, enrichment, gsea, composition, milo).")] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The dataset's stored results (DE, markers, enrichment, composition, ...), newest first:
    id, kind, label, and whether computed on an earlier version of the data (stale). Markers and
    enrichment listed here are earlier ones a re-run replaced; the current ones live in the
    dataset and come from get_markers / enrichment."""
    d = await _get(f"{_ds(dataset_id)}/results", kind=kind)
    res = d.get("results") or []
    return dumps({"dataset_id": dataset_id, **rows(res, ["id", "kind", "label", "created_at", "stale", "stale_reason", "status"],
                                                   clamp(limit))}, _max_chars(limit))


@tool(READ)
async def get_result(
    dataset_id: DatasetId,
    result_id: Annotated[str, Field(description="From list_results or a tool's result_id.")],
    limit: Limit = DEFAULT_LIMIT,
    offset: Annotated[int, Field(ge=0, description="Row to start from (page through a long table).")] = 0,
    sort_by: Annotated[str | None, Field(description="Column to sort by (ascending; prefix '-' for descending).")] = None,
) -> str:
    """A stored result's parameters and its table's rows (from offset, limit of them)."""
    meta = await _get(f"{_ds(dataset_id)}/results/{result_id}")
    out: dict[str, Any] = {"dataset_id": dataset_id, **pick(meta, "id", "kind", "label", "created_at",
                                                            "stale", "stale_reason", "params")}
    try:
        df = await _de_table(dataset_id, result_id)
    except ToolError as e:
        out["table"] = str(e)
        return dumps(out)
    if sort_by:
        col = sort_by.lstrip("-")
        if col not in df.columns:
            raise ToolError(f"No column '{col}'; the columns are: {', '.join(df.columns)}.")
        df = df.sort_values(col, ascending=not sort_by.startswith("-"))
    n = clamp(limit)
    out["columns"] = list(df.columns)
    out["n_rows"] = len(df)
    out["offset"] = offset
    out["rows"] = [[num(v) for v in r] for r in df.iloc[offset: offset + n].itertuples(index=False)]
    return dumps(out, _max_chars(limit))


def _own_reads(fn: Callable) -> Callable:
    """For a tool that reads the dataset itself (``_adaptor``) rather than through a route:
    no HTTP request holds its files, so the tool call is given a request's scope
    (``core/request_pins.py``): the dataset stays readable until the tool returns."""
    @functools.wraps(fn)
    async def scoped(*args: Any, **kwargs: Any) -> Any:
        with request_pins.scope():
            return await fn(*args, **kwargs)

    return scoped


async def _adaptor(dataset_id: str):
    dm = api.dataset_manager()
    await _get(_ds(dataset_id))  # a 404 / not-ready error as the route words it
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise ToolError("Dataset not found.")
    return adaptor


STORAGE_TEXT = {
    "in_memory": "Matrices in memory: every tool works on it.",
    "backed": ("Backed: the matrices stay in the file and are read when needed. Tools that need the whole "
               "matrix in memory (cell-level marker genes and DE, gene-set scoring, an in-memory pipeline "
               "run) read it in first: read_in_gb beside the tool's own need, against available_gb; when "
               "that does not fit the tool is refused with the memory it needs, and a run goes to "
               "large-dataset mode only with allow_large_mode=true. Do the cell-level work first."),
    "large_mode": ("Large-dataset mode: the matrices stay on disk and are read in blocks; the tools in "
                   "off_in_large_mode are refused on it for good (pseudobulk DE, marker genes, score_genes "
                   "scoring and the plots still work)."),
}


@_own_reads
async def _storage(dataset_id: str, large: bool) -> dict[str, Any]:
    """How the dataset's matrices are held and what that allows (``STORAGE_TEXT``); the
    large-mode list is the one preflight names (``large_mode.OFF_IN_LARGE_MODE``)."""
    from scview.core import large_mode, working_copy

    mem = await _get("/system/memory")
    avail = mem.get("available_bytes")
    out: dict[str, Any] = {}
    adaptor = api.dataset_manager().get_dataset(dataset_id)
    if large:
        out["state"] = "large_mode"
        out["off_in_large_mode"] = list(large_mode.OFF_IN_LARGE_MODE)
    elif adaptor is not None and working_copy._backed(adaptor):
        out["state"] = "backed"
        need = await asyncio.to_thread(working_copy.copy_bytes, adaptor)
        out["read_in_gb"] = round(need / 2**30, 3)
        if isinstance(avail, (int, float)):
            out["read_in_fits_now"] = bool(need <= avail)
    else:
        out["state"] = "in_memory"
    if isinstance(avail, (int, float)):
        out["available_gb"] = round(avail / 2**30, 2)
    out["text"] = STORAGE_TEXT[out["state"]]
    if not large:
        out["if_converted"] = ("A run that does not fit in memory converts it to large-dataset mode for good "
                               "(preflight says so first): then off: " + "; ".join(large_mode.OFF_IN_LARGE_MODE)
                               + ".")
    return out


@tool(READ)
@_own_reads
async def plot(
    dataset_id: DatasetId,
    kind: Annotated[Literal["embedding", "violin", "dotplot", "coverage", "phase"], Field(description=(
        "embedding: cells on a UMAP/tSNE/PCA, or spots on the tissue (embedding 'spatial'), coloured "
        "by color_by or gene; violin: one gene, or a numeric obs column (value_column, e.g. a pseudotime), by "
        "groupby; dotplot: genes x groupby (size = share "
        "expressing, colour = mean); coverage: ATAC fragment depth per group of groupby over a gene "
        "(its body +- 5 kb) or a region, with the peaks and genes there (needs the fragments file); phase: "
        "one gene's RNA velocity phase portrait (unspliced vs spliced, the fitted line), coloured by "
        "color_by."))] = "embedding",
    embedding: Annotated[str, Field(description=(
        "obsm key, e.g. X_umap (default), X_tsne, X_pca, or spatial: the tissue positions (each "
        "section drawn on its own, side by side; see section)."))] = "X_umap",
    color_by: Annotated[str | None, Field(description="Obs column to colour by (embedding, phase).")] = None,
    gene: Annotated[str | None, Field(description=(
        "Gene to colour by (embedding) or to plot (violin, phase: one of the velocity run's fitted genes)."))] = None,
    groupby: Annotated[str, Field(description="Groups (violin, dotplot; default: the active clustering).")] = "",
    genes: Annotated[list[str] | None, Field(max_length=60, description="Genes (dotplot).")] = None,
    layer: Annotated[str, Field(description="Expression layer (default: the dataset's).")] = "",
    within_column: Annotated[str | None, Field(description=(
        "Only one subgroup: its obs column (e.g. cell_type). Violin and dotplot use only its cells; "
        "an embedding colours them and draws the other cells grey."))] = None,
    within_value: Annotated[str | list[str] | None, Field(description=(
        "Only one subgroup: its value (e.g. CD14 Monocyte), or a list of values whose cells are "
        "pooled."))] = None,
    section: Annotated[str | list[str] | None, Field(description=(
        "Spatial: the section to draw alone (a library_id, get_dataset lists them), or a list drawn "
        "side by side. Default: every section side by side (at most 12, the caption says how many)."))] = None,
    section_column: Annotated[str | None, Field(description=(
        "Spatial: the obs column whose values are the sections (default library_id; e.g. the joint "
        "dataset's 'dataset')."))] = None,
    region: Annotated[str | None, Field(max_length=128, description=(
        "Coverage: a region like chr1:1000000-1050000 (up to 2 Mb) instead of a gene."))] = None,
    groups: Annotated[list[str] | None, Field(max_length=16, description=(
        "Coverage: only these groups of groupby (at most 16 tracks)."))] = None,
    value_column: Annotated[str | None, Field(max_length=256, description=(
        "Violin: a numeric obs column to plot by groupby instead of a gene (a pseudotime, a score, depth); "
        "cells without a finite value are left out and counted in the caption."))] = None,
    overlay: Annotated[list[Literal["velocity", "paga"]] | None, Field(max_length=2, description=(
        "Embedding: velocity = the saved velocity run's arrows on this embedding (on a grid); paga = the saved "
        "PAGA graph (groups at their median position, tree edges solid, others with connectivity >= 0.1 "
        "dashed)."))] = None,
) -> list:
    """A PNG figure of the dataset (at most 1600 px, under 300 KB): an embedding (UMAP, tSNE,
    PCA, or the tissue: embedding='spatial', sections side by side or one with section), with
    velocity arrows or the PAGA graph over it (overlay), a violin of a gene or a numeric column
    (a pseudotime by group), a dot plot, ATAC coverage tracks at a gene or region, or a velocity
    phase portrait. A dataset over 50,000 cells is drawn from a random 50,000 (said in the
    caption). The same views are in the browser UI."""
    if kind == "coverage":
        return await _coverage_plot(dataset_id, gene, region, groupby, groups)
    if kind == "phase":
        return await _phase_plot(dataset_id, gene, color_by)
    if overlay and kind != "embedding":
        raise ToolError("overlay is drawn on an embedding (kind='embedding').")
    if value_column and kind != "violin":
        raise ToolError("value_column is for kind='violin'; colour an embedding by a column with color_by.")
    arrows, graph = await _overlays(dataset_id, embedding, overlay or [])
    if isinstance(within_value, list) and not within_value:
        within_value = None
    if (within_column is None) != (within_value is None):
        raise ToolError("Give both within_column and within_value, or neither.")
    within_values = [] if within_value is None else (
        [within_value] if isinstance(within_value, str) else [str(v) for v in within_value])
    within_value = ", ".join(within_values) if within_values else None  # for the captions
    scope = f" in {within_column} = {within_value}" if within_column else ""
    if kind == "dotplot":
        if not genes:
            raise ToolError("A dot plot needs genes.")
        if within_column:
            d = await _dotplot_within(dataset_id, genes, groupby, layer, within_column, within_values)
        else:
            d = await _get(f"{_ds(dataset_id)}/expression/by-group", genes=genes, groupby=groupby, layer=layer)
        caption = f"{len(d['groups'])} groups of {d['groupby']}{scope}, layer {d.get('layer_label') or d['layer']}"
        png = await asyncio.to_thread(plots.dotplot, d, f"Dot plot by {d['groupby']}{scope}", caption)
        return [Image(data=png, format="png"), TextContent(type="text", text=caption)]

    adaptor = await _adaptor(dataset_id)
    lay = layer or None

    def _within() -> np.ndarray | None:
        if not within_column:
            return None
        try:
            col = adaptor.get_obs_column(within_column)
        except KeyError:
            raise ToolError(column_message(within_column, list(adaptor.adata.obs.columns)))
        mask = col.astype(str).where(col.notna()).isin(within_values).to_numpy()
        if not mask.any():
            raise ToolError(f"No cell has {within_column} = '{within_value}'.")
        return mask

    def _values_of_gene(g: str) -> np.ndarray:
        if g not in set(adaptor._var_names_for_layer(lay or adaptor.default_expression_layer())):
            raise ToolError(f"Gene '{g}' is not in the expression layer.")
        return adaptor.get_expression([g], layer=lay)[:, 0]

    def _values_of_column(name: str) -> np.ndarray:
        try:
            col = adaptor.get_obs_column(name)
        except KeyError:
            raise ToolError(column_message(name, list(adaptor.adata.obs.columns)))
        if isinstance(col.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(col) \
                or pd.api.types.is_bool_dtype(col):
            raise ToolError(f"'{name}' is not numeric: a violin plots numbers (a pseudotime, a score).")
        return pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64)

    def _layer_words() -> str:
        # What the values are ("Log-normalized (raw)", "Counts (raw)"), not the bare key.
        return adaptor.layer_label(lay or adaptor.default_expression_layer())

    def _draw() -> tuple[bytes, str]:
        n = adaptor.n_cells()
        rows_ = plots.sample(n)
        note = f"{n:,} cells" if rows_ is None else f"random {len(rows_):,} of {n:,} cells"
        focus = _within()
        if focus is not None:
            note += f"; {int(focus.sum()):,} with {within_column} = {within_value}"
        if kind == "embedding":
            try:
                xy = adaptor.get_embedding(embedding)[:, :2]
            except KeyError:
                names = [e["name"] for e in adaptor.available_embeddings()]
                names += ["spatial"] if "spatial" in adaptor.adata.obsm else []
                raise ToolError(f"No embedding '{embedding}'; this dataset has: {', '.join(names) or 'none'}.")
            tissue = embedding in TISSUE_KEYS
            panel, order, section_note = (_sections(adaptor, section, section_column) if tissue
                                          else (None, [], ""))
            if color_by and gene:
                raise ToolError("Colour by an obs column or a gene, not both.")
            values: Any = None
            label = ""
            if color_by:
                try:
                    values = adaptor.get_obs_column(color_by)
                except KeyError:
                    raise ToolError(column_message(color_by, list(adaptor.adata.obs.columns)))
                label = color_by
            elif gene:
                values, label = _values_of_gene(gene), f"{gene}, {_layer_words()}"
            # A published embedding can leave cells out (NaN coordinates: CELLxGENE sets often
            # do): draw the placed cells only, sampled among themselves, and say how many.
            placed = np.flatnonzero(np.isfinite(np.asarray(xy, dtype=float)).all(axis=1))
            if panel is not None:  # only the sections drawn: the others' spots are left out, not greyed
                rows_, note = _section_rows(placed, panel, order, f"{_unit(adaptor)}s", embedding)
                if focus is not None and not focus[rows_].any():
                    raise ToolError(f"No cell with {within_column} = '{within_value}' is in the sections drawn.")
                if focus is not None:
                    note += f"; {int(focus[rows_].sum()):,} drawn with {within_column} = {within_value}"
            elif len(placed) == 0:
                raise ToolError(f"No cell has a position on '{embedding}' (every coordinate is missing).")
            elif len(placed) < n:
                pick_ = plots.sample(len(placed))
                rows_ = placed if pick_ is None else placed[pick_]
                note = (f"{len(placed):,} of {n:,} cells placed on {embedding} ({n - len(placed):,} have "
                        "no coordinates, not drawn)" if pick_ is None else
                        f"random {len(rows_):,} of the {len(placed):,} cells placed on {embedding} "
                        f"({n - len(placed):,} of {n:,} have no coordinates)")
                if focus is not None:
                    note += (f"; {int(focus[placed].sum()):,} of {int(focus.sum()):,} with "
                             f"{within_column} = {within_value} placed")
                    if not focus[placed].any():
                        raise ToolError(f"No cell with {within_column} = '{within_value}' has a "
                                        f"position on '{embedding}'.")
            if rows_ is not None:
                xy = xy[rows_]
                focus = focus[rows_] if focus is not None else None
                panel = panel[rows_] if panel is not None else None
                if values is not None:
                    values = values.iloc[rows_] if isinstance(values, pd.Series) else values[rows_]
            title = (f"{embedding} coloured by {label}" if label else embedding) + scope
            note += section_note
            xy = np.asarray(xy, dtype=float)
            if panel is not None and len(order) > 1:
                if isinstance(values, pd.Series):
                    values = values.reset_index(drop=True)
                return plots.sections(xy, values, panel, order, title, label, note, focus), note
            if panel is not None:
                title += f", section {order[0]}"
            if arrows is None and graph is None:
                return plots.embedding(xy, values, title, label, note, focus, tissue=tissue), note
            note += _overlay_note(arrows, graph)
            # Coloured by the PAGA column: its nodes carry the names (the groups' own labels
            # were dropped where they collided, leaving 3 of 8 nodes unnamed in QA round 7).
            same = graph is not None and color_by == (graph.get("paga") or {}).get("groupby")
            return plots.embedding(xy, values, title, label, note, focus, tissue=tissue, arrows=arrows,
                                   graph=graph, label_groups=not same), note
        if not gene and not value_column:
            raise ToolError("A violin plot needs a gene or a value_column.")
        if gene and value_column:
            raise ToolError("Plot a gene or a value_column, not both.")
        by = groupby or adaptor.active_clustering_column() or ""
        if not by:
            raise ToolError("No grouping column: give groupby.")
        try:
            groups = adaptor.get_obs_column(by)
        except KeyError:
            raise ToolError(column_message(by, list(adaptor.adata.obs.columns)))
        if value_column:
            values, ylabel = _values_of_column(value_column), value_column
        else:
            values, ylabel = _values_of_gene(gene), f"{gene}, {_layer_words()}"
        if focus is not None:  # the subgroup's cells only, sampled among themselves
            values, groups = values[focus], groups[focus]
            rows_ = plots.sample(len(values))
            note = f"{len(values):,} cells with {within_column} = {within_value}" + (
                f" (random {len(rows_):,} drawn)" if rows_ is not None else "")
        if rows_ is not None:
            values, groups = values[rows_], groups.iloc[rows_]
        finite = np.isfinite(values)
        if not finite.all():
            if not finite.any():
                raise ToolError(f"No cell has a finite value of '{value_column}'.")
            note += f"; {int((~finite).sum()):,} without a finite value left out"
            values, groups = values[finite], groups.iloc[np.flatnonzero(finite)]
        return plots.violin(values, groups, f"{gene or value_column} by {by}{scope}", ylabel, note), note

    try:
        png, note = await asyncio.to_thread(_draw)
    except ToolError:
        raise
    except Exception as e:  # a refusal on a large dataset, a bad column type
        raise ToolError(f"Could not draw the plot: {e}") from None
    return [Image(data=png, format="png"), TextContent(type="text", text=f"{kind}: {note}, {len(png):,} bytes")]


TISSUE_KEYS = ("spatial", "X_spatial")


async def _overlays(dataset_id: str, embedding: str, overlay: list[str]) -> tuple[dict | None, dict | None]:
    """The velocity grid and the placed PAGA graph for an embedding, as the routes give them."""
    if overlay and embedding in TISSUE_KEYS:
        raise ToolError("Overlays are drawn on a UMAP, tSNE or PCA, not on the tissue.")
    arrows = graph = None
    if "velocity" in overlay:
        arrows = await _get(f"{_ds(dataset_id)}/velocity/grid", embedding=embedding)
    if "paga" in overlay:
        graph = await _get(f"{_ds(dataset_id)}/trajectory/paga", embedding=embedding)
        if not graph.get("paga"):
            raise ToolError("No PAGA graph saved: paga(dataset_id, groupby) computes one.")
    return arrows, graph


def _overlay_note(arrows: dict | None, graph: dict | None) -> str:
    out = ""
    if arrows is not None:
        out += (f"; velocity arrows on a {arrows.get('n'):,}-point grid"
                + (" (projected now onto this embedding)" if arrows.get("reprojected") else ""))
    if graph is not None:
        rec = graph.get("paga") or {}
        out += f"; PAGA of {rec.get('groupby')} (solid: tree)"
        if graph.get("stale"):
            out += f"; PAGA is stale: {graph['stale']}"
    return out


async def _phase_plot(dataset_id: str, gene: str | None, color_by: str | None) -> list:
    if not gene:
        raise ToolError("A phase portrait needs a gene (one of the velocity run's fitted genes).")
    d = await _get(f"{_ds(dataset_id)}/velocity/phase", gene=gene, color_by=color_by or None)
    if color_by and d.get("color") is None:
        raise await _column_error(dataset_id, color_by)
    caption = (f"{d.get('n_points'):,} cells" + (f" (a random {d.get('max_points'):,} of {d.get('n_cells'):,})"
                                                  if d.get("capped") else "")
               + f"; gamma {num(d.get('gamma'))}, r2 {num(d.get('r2'))}, "
               + ("a velocity gene" if d.get("velocity_gene") else "not a velocity gene (too weak a fit)")
               + f"; {d.get('method')} model; cells above the line are inducing, below repressing")
    title = f"{gene} phase portrait" + (f", by {color_by}" if color_by else "")
    png = await asyncio.to_thread(plots.phase, d, title, caption)
    return [Image(data=png, format="png"), TextContent(type="text", text=f"phase: {caption}, {len(png):,} bytes")]


async def _coverage_plot(dataset_id: str, gene: str | None, region: str | None, groupby: str,
                         groups: list[str] | None) -> list:
    if not gene and not region:
        raise ToolError("A coverage plot needs a gene or a region (chr1:1000000-1050000).")
    if gene and region:
        raise ToolError("Give a gene or a region, not both.")
    by = groupby or (await _get(_ds(dataset_id))).get("active_clustering") or None
    d = await _get(f"{_ds(dataset_id)}/atac/coverage", gene=gene or None, region=region or None, group_by=by,
                   groups=groups or None)
    reg = d.get("region") or {}
    where = f"{gene} " if gene else ""
    title = f"ATAC coverage {where}{reg.get('chrom')}:{reg.get('start'):,}-{reg.get('end'):,}"
    tracks = d.get("tracks") or []
    caption = (f"{len(tracks)} groups of {by}" if by else "all cells") + (
        f" ({plots.MAX_TRACKS} drawn)" if len(tracks) > plots.MAX_TRACKS else "")
    norm = str(d.get("normalisation") or "normalised depth").rstrip(". ")
    caption += f"; {norm}, one y-axis for all, top {num(d.get('ymax'))}; {len(d.get('peaks') or [])} peaks"
    notes = [n for n in (d.get("notes") or []) if isinstance(n, str)]
    if d.get("genes_note"):
        notes.append(d["genes_note"])
    if notes:
        caption += "; " + " ".join(notes[:3])
    png = await asyncio.to_thread(plots.coverage, d, title, caption)
    return [Image(data=png, format="png"), TextContent(type="text", text=f"coverage: {caption}, {len(png):,} bytes")]


def _unit(adaptor) -> str:
    from scview.core import spatial

    try:
        return spatial.technology(adaptor.adata)["unit"]
    except Exception:  # noqa: BLE001 - only the caption's word
        return "cell"


def _section_rows(placed: np.ndarray, panel: np.ndarray, order: list[str],
                  unit: str, embedding: str) -> tuple[np.ndarray, str]:
    """The rows drawn for these sections (their placed rows, a random MAX_POINTS of them
    when more) and the caption's count."""
    inside = np.flatnonzero(np.isin(panel, order))
    rows = placed[np.isin(panel[placed], order)]
    if len(rows) == 0:
        raise ToolError(f"No {unit[:-1]} of these sections has a position on '{embedding}'.")
    pick_ = plots.sample(len(rows))
    note = (f"{len(rows):,} {unit}" if pick_ is None else f"random {len(pick_):,} of the {len(rows):,} {unit}")
    if len(rows) < len(inside):
        note += f" ({len(inside) - len(rows):,} without a position, not drawn)"
    return (rows if pick_ is None else rows[pick_]), note


def _sections(adaptor, section: str | list[str] | None,
              column: str | None) -> tuple[np.ndarray | None, list[str], str]:
    """Each row's section (``column``, default library_id), the sections to draw and the
    caption's words; no sections (None) on a dataset with one. Sections share pixel
    coordinates, so drawn in one frame they lie on top of each other: never pooled."""
    from scview.core import spatial

    col = column or spatial.LIBRARY_COLUMN
    obs = adaptor.adata.obs
    if col not in obs.columns:
        if column:
            raise ToolError(column_message(column, list(obs.columns)))
        if section:
            raise ToolError(f"This dataset has one section (no {col} column): leave section out.")
        return None, [], ""
    values = obs[col]
    labels = values.astype(str).where(values.notna(), "").to_numpy(dtype=object)
    present = {x for x in labels if x}
    if isinstance(values.dtype, pd.CategoricalDtype):
        names = [str(c) for c in values.cat.categories if str(c) in present]
    else:
        names = sorted(present)
    if section is None:
        if len(names) <= 1:
            return None, [], ""
        wanted = names
    else:
        wanted = [section] if isinstance(section, str) else list(dict.fromkeys(str(x) for x in section))
        missing = [w for w in wanted if w not in present]
        if missing:
            shown = ", ".join(names[:40]) + (f" and {len(names) - 40} more" if len(names) > 40 else "")
            raise ToolError(f"No section {', '.join(map(repr, missing))} in {col}; its sections: {shown}.")
    drawn = wanted[:plots.MAX_PANELS]
    if len(drawn) == 1:
        return labels, drawn, f"; section {drawn[0]}, one of {len(names)} ({col})"
    note = f"; {len(drawn)} of {len(names)} sections ({col})"
    if section is not None and len(wanted) > len(drawn):
        note += f", the first {len(drawn)} of the {len(wanted)} asked for"
    if len(drawn) < len(names):
        note += "; pass section for the others"
    return labels, drawn, note


async def _dotplot_within(dataset_id: str, genes: list[str], groupby: str, layer: str,
                          column: str, values: str | list[str]) -> dict[str, Any]:
    """The dot plot's numbers over one subgroup's cells (``values`` of ``column``, one or
    several): the by-group route's selection row, once per group of ``groupby`` among those
    cells (in the column's order)."""
    values = [values] if isinstance(values, str) else list(values)
    flt = CellFilter(op="and", items=[{"kind": "category", "column": column, "values": values}])
    within = await _indices(dataset_id, flt)
    if len(within) == 0:
        raise ToolError(f"No cell has {column} = '{', '.join(values)}'.")
    if not groupby:
        groupby = (await _get(_ds(dataset_id))).get("active_clustering") or ""
    values = (await _get(f"{_ds(dataset_id)}/metadata/{groupby}", format="json"))["values"]
    labels = pd.Series(values, dtype="object").astype(str).where(pd.Series(values).notna())
    order = list(dict.fromkeys(v for v in labels if isinstance(v, str)))
    sub = labels.iloc[within]
    present = set(sub.dropna())
    out: dict[str, Any] = {"groupby": groupby, "groups": [], "mean": [], "fraction": [],
                           "genes": [], "layer": layer}
    for g in sorted(present, key=lambda x: (order.index(x), x)):
        cells = within[(sub == g).to_numpy()]
        r = await _post(f"{_ds(dataset_id)}/expression/by-group",
                        {"genes": genes, "groupby": groupby, "layer": layer, "cells": cells.tolist(),
                         "include_groups": False})
        sel = r["selection"]
        out.update(genes=r["genes"], layer=r["layer"], layer_label=r.get("layer_label"))
        out["groups"].append(g)
        out["mean"].append(sel["mean"])
        out["fraction"].append(sel["fraction"])
    return out


@tool(READ)
async def job_status(
    job_id: Annotated[str, Field(description="From the tool that started the job. Empty: list the jobs (latest "
                                             "first), e.g. when a call was cut off before its job id came back.")] = "",
    wait_seconds: Annotated[float, Field(ge=0, le=50, description="Wait up to this long for it to finish.")] = 20,
    dataset_id: Annotated[str, Field(description="With no job_id: only this dataset's jobs.")] = "",
) -> str:
    """A job's state: running (with its latest progress line), or complete with its result,
    error, or cancelled. Waits up to wait_seconds (max 50) for it to finish first. Without a
    job_id: the jobs this server holds (kind, dataset, status, seconds), latest first."""
    if not job_id.strip():
        listed = [j for j in reversed(list(jobs._jobs.values())) if not dataset_id or j.dataset_id == dataset_id]
        return dumps({"n_jobs": len(listed), "jobs": [
            {k: v for k, v in j.summary().items() if k not in ("result", "error")} | {"failed": bool(j.error)}
            for j in listed[:20]], "note": "job_status(job_id) gives one job's result."})
    job = jobs.get(job_id)
    if job is None:
        raise ToolError(f"No job '{job_id}' (jobs are kept in memory and lost when scView restarts).")
    await jobs.wait(job, wait_seconds)
    return dumps(job.summary(), job.max_chars)


@tool(WRITE)
async def cancel_job(job_id: Annotated[str, Field(description="A running job's id.")]) -> str:
    """Stop a running job. A pipeline run stops before its next step and saves nothing (the
    dataset stays as it was); an import keeps nothing."""
    job = jobs.get(job_id)
    if job is None:
        raise ToolError(f"No job '{job_id}'.")
    await jobs.cancel(job)
    await jobs.wait(job, 10)
    return dumps(job.summary(), job.max_chars)
