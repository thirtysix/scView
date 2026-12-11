"""Spot composition endpoints (``core/spot_deconvolution.py``): Visium spots split into
the cell types of a reference dataset.

``GET /datasets/{id}/spot-deconvolution`` gives the methods, whether the dataset can be
fitted (``reason`` when not: no spots), the saved run and whether one is
working; ``GET .../reference/{ref}`` reads a candidate reference's label columns, cells
per type (fewer than 25 flagged), species and shared genes from its file (obs and var
only) with a memory and time estimate; ``POST .../reference/{ref}/labels`` the same after
left-out and merged labels (a POST: a column's choices can outgrow a URL); ``POST
.../run-stream`` fits the spots and saves obsm ``spot_deconv`` / ``spot_deconv_cells`` and
obs ``spot_deconv_top(_share)`` (SSE); ``GET .../share?type=`` one type's share per spot
(the tissue overlay); ``POST .../check-stream`` scores both methods on synthetic spots from
held-out reference cells (SSE, saves nothing); ``GET .../check`` the last check.

Both streamed runs copy what they need out of the two datasets first (in a worker
thread), then fit in blocks of spots, each in a worker thread; only the final save
holds the dataset's edit lock. A client that goes away stops the run after its block.
A large dataset on either side (core/large_mode.py) is read by row blocks from its
counts sidecar, never whole, and a large spot dataset's result is written into its h5ad
in place.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from typing import Annotated, Any, Literal

import anndata as ad
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from scview.core import activity_registry, large_mode, preflight, working_copy
from scview.core import spot_deconvolution as sd
from scview.core.anndata_adaptor import _read_in_keeping_open
from scview.core.dataset_manager import DatasetManager
from scview.core.obs_writes import dataset_edit, edit_room, editable, save_edit, uns_snapshot
from scview.core.run_watchdog import RunWatchdog
from scview.core.sse import keepalive
from scview.dependencies import get_dataset_manager

logger = logging.getLogger(__name__)

router = APIRouter()

_DONE = object()
_running: set[str] = set()  # spot datasets with a run or check streaming: one at a time each

_WHAT = "Spot composition"


_Label = Annotated[str, Field(max_length=512)]
_MAX_EDITS = 500  # a label column has at most 200 labels (label_transfer.MAX_LABELS)


class LabelEdits(BaseModel):
    """A reference's labels as a run takes them; none by default (the run as before)."""

    exclude_labels: list[_Label] = Field(default_factory=list, max_length=_MAX_EDITS)
    merge_labels: dict[_Label, _Label] = Field(default_factory=dict, max_length=_MAX_EDITS)


class RunRequest(LabelEdits):
    reference_id: str = Field(max_length=128)
    celltype_column: str = Field(max_length=256)
    method: Literal["rctd", "nnls"] = "rctd"
    # Spots with fewer counts are not fitted; None = the unit's default (sd.default_min_umi)
    min_umi: int | None = Field(default=None, ge=sd.MIN_UMI_RANGE[0], le=sd.MIN_UMI_RANGE[1])


class CheckRequest(LabelEdits):
    reference_id: str = Field(max_length=128)
    celltype_column: str = Field(max_length=256)
    seed: int = Field(default=sd.SEED, ge=0, le=2**31 - 1)


class LabelsRequest(LabelEdits):
    celltype_column: str = Field(max_length=256)
    method: Literal["rctd", "nnls"] = "rctd"


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _adaptor(dm: DatasetManager, dataset_id: str):
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return adaptor


def _reason(adata) -> str | None:
    from scview.core import spatial

    if not spatial.is_spot_data(adata):
        return sd.NOT_SPOTS
    return None


@router.get("/datasets/{dataset_id}/spot-deconvolution")
async def get_spot_deconvolution(dataset_id: str, dm: DatasetManager = Depends(get_dataset_manager)):
    """The methods and limits, whether the dataset can be fitted, the saved run, whether
    a run is working on it now, and for the count floor its default on this dataset
    (``min_umi_default``) with the spots' counts (``counts``: ``below[i]`` spots under i
    counts, the median), so the panel can say how many a floor leaves out."""
    adata = (await _adaptor(dm, dataset_id)).adata
    reason = _reason(adata)

    def details() -> dict[str, Any]:
        try:
            counts = sd.counts_below(adata, dm.h5ad_candidates(dataset_id)[1:])
        except sd.SpotDeconvolutionError as e:  # no counts: the run will say so
            counts = {"below": None, "limit": None, "n": int(adata.n_obs), "median": None, "reason": str(e)}
        return {"saved": sd.saved(adata), "min_umi_default": sd.default_min_umi(adata), "counts": counts}

    extra = await asyncio.to_thread(details) if reason is None else {"saved": None, "min_umi_default": None,
                                                                      "counts": None}
    return {"methods": list(sd.METHODS), "method": "rctd", "method_names": sd.METHOD_NAMES,
            "min_type_cells": sd.MIN_TYPE_CELLS, "max_types": sd.MAX_TYPES, "min_spot_umi": sd.MIN_SPOT_UMI,
            "min_umi_range": list(sd.MIN_UMI_RANGE), "min_shared_genes": sd.MIN_SHARED_GENES,
            "available": reason is None, "reason": reason, **extra,
            "n_spots": int(adata.n_obs), "running": dataset_id in _running, "note": sd.NOTE}


def _read_frames(path: str):
    from scview.api.v1.label_transfer import _read_frames as read

    return read(path)


def _is_bins(adata) -> bool:
    from scview.core import spatial

    return spatial.has_spatial(adata) and spatial.technology(adata)["unit"] == "bin"


def _estimate(ref_path: str, ref_open: bool, spot_adaptor, n_types: int, method: str,
              check: bool = False) -> dict[str, Any]:
    ref_h = preflight.read_header(ref_path, "h5ad")
    ref_h.backed = False  # read whole unless open, whatever its size (or large: its own estimate)
    # A large dataset's header comes from its file: its X is on disk, never in the adaptor.
    spot_h = (preflight.read_header(spot_adaptor.h5ad_path, "h5ad") if spot_adaptor.is_large
              else preflight.header_from_adata(spot_adaptor.adata))
    # Spots opened backed are read in whole for the run (``_preparer``).
    spots_read = 0 if spot_adaptor.is_large else working_copy.copy_bytes(spot_adaptor)
    secs = sd.estimate_seconds(ref_h.n_cells or 0, spot_adaptor.adata.n_obs, n_types, method,
                               ref_values=sd.stored_values(ref_h) if ref_h.large else 0,
                               spot_values=sd.stored_values(spot_h) if spot_h.large else 0, check=check,
                               bins=_is_bins(spot_adaptor.adata))
    return {"peak_bytes": sd.need_bytes(ref_h, spot_h, ref_open, check=check) + spots_read, "seconds": secs,
            "seconds_range": [round(secs * 0.5, 1), round(secs * 2, 1)], "note": sd.estimate_note(secs),
            "large_reference": bool(ref_h.large)}


def _spot_genes(adata) -> set[str]:
    names = adata.raw.var_names if adata.raw is not None and adata.raw.n_vars > adata.n_vars else adata.var_names
    return set(map(str, names))


_TYPE_WORDS = ("cell_type", "celltype", "subset", "annot", "label")


def _guess_column(obs, columns: list[dict[str, Any]]) -> str | None:
    """The reference's cell-type column: the first named like one whose types with
    MIN_TYPE_CELLS+ cells number 2 to MAX_TYPES (a lymphoid atlas's 'PrelimCellType' has
    54, its 'Subset' 34), else the first named like one, else the first label column."""
    named = [c["column"] for c in columns if any(k in c["column"].lower() for k in _TYPE_WORDS)]
    for col in named:
        types, _small, _vc = sd.type_counts(obs[col].astype(object).where(obs[col].notna(), None))
        if 2 <= len(types) <= sd.MAX_TYPES:
            return col
    if named:
        return named[0]
    return columns[0]["column"] if columns else None


async def _reference_report(dm: DatasetManager, dataset_id: str, reference_id: str, celltype_column: str | None,
                            method: str, edits: LabelEdits | None = None) -> dict[str, Any]:
    from scview.core import label_transfer as lt
    from scview.core.species import detect_species

    if reference_id == dataset_id:
        raise HTTPException(status_code=400, detail="Pick another dataset as the reference.")
    paths = dm.h5ad_candidates(reference_id)
    if not paths:
        raise HTTPException(status_code=404, detail="Reference dataset not found.")
    spot_adaptor = await _adaptor(dm, dataset_id)
    spots = spot_adaptor.adata
    cached = dm.get_dataset(reference_id)

    def work() -> dict[str, Any]:
        obs, var, _umap = _read_frames(paths[0])  # obs and var only: a large reference's too
        skel = ad.AnnData(obs=obs, var=var)
        columns = lt.label_columns(skel)
        col = celltype_column or _guess_column(obs, columns)
        types, small, vc = ([], [], None)
        suggested, excluded, merged, n_out = [], [], {}, 0
        if col is not None:
            if col not in obs.columns:
                return {"ok": False, "reason": f"The reference has no column '{col}'.", "label_columns": columns}
            labels = obs[col].astype(object).where(obs[col].notna(), None)
            suggested = sd.suggested_exclude(labels.dropna().astype(str).unique())
            if edits is not None:
                excluded, merged = sd.label_edits(labels, edits.exclude_labels, edits.merge_labels, col)
                edited = sd.sd_edit_labels(labels, excluded, merged)
                n_out = int(labels.notna().sum() - edited.notna().sum())
                labels = edited
            types, small, vc = sd.type_counts(labels)
        ref_species = detect_species(skel).species
        spot_species = detect_species(spots).species
        spot_genes = _spot_genes(spots)
        shared = sum(1 for g in var.index.astype(str) if g in spot_genes)
        matched, matched_via = shared, None  # few by name: the fit's own match, through a var column of ids
        if shared < sd.MIN_SHARED_GENES:
            spot_var = spots.raw.var if spots.raw is not None and spots.raw.n_vars > spots.n_vars else spots.var
            rkey, skey = sd._strip_versions(var), sd._strip_versions(spot_var)
            match = lt.match_genes(rkey[~rkey.index.duplicated()], skey[~skey.index.duplicated()])
            matched, matched_via = len(match.shared), match.renamed
        refusal = lt.check_species(ref_species, spot_species)
        if refusal is None and col is not None and len(types) < 2:
            refusal = f"'{col}' has fewer than 2 types with {sd.MIN_TYPE_CELLS}+ cells."
        if refusal is None and len(types) > sd.MAX_TYPES:
            refusal = sd.too_many_types(col, len(types))
        return {
            "ok": refusal is None, "reason": refusal, "n_cells": int(len(obs)), "n_genes": int(len(var)),
            "label_columns": columns, "celltype_column": col,
            "types": [{"type": t, "n_cells": int(vc[t]), "small": t in small}
                      for t in [*types, *small]] if vc is not None else [],
            "n_small": len(small), "species": ref_species, "dataset_species": spot_species,
            "suggested_exclude": suggested, "excluded_labels": excluded, "merged_labels": merged,
            "n_excluded_cells": n_out,
            "shared_genes_by_name": shared, "shared_genes": matched, "shared_genes_via": matched_via,
            "min_shared_genes": sd.MIN_SHARED_GENES,
            "estimate": _estimate(paths[0], cached is not None, spot_adaptor, len(types), method),
        }

    try:
        return await asyncio.to_thread(work)
    except sd.SpotDeconvolutionError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    except Exception as e:  # noqa: BLE001 - an unreadable file is reported, not a 500
        logger.warning("Could not read reference %s: %s", reference_id, e, exc_info=True)
        raise HTTPException(status_code=422, detail=f"Could not read the reference: {e}")


@router.get("/datasets/{dataset_id}/spot-deconvolution/reference/{reference_id}")
async def reference_info(
    dataset_id: str,
    reference_id: str,
    celltype_column: str | None = Query(default=None, max_length=256),
    method: Literal["rctd", "nnls"] = "rctd",
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """A candidate reference: its cells, label columns, the chosen (or guessed) column's
    cells per type with those under 25 flagged and the labels whose names look like
    catch-alls (``suggested_exclude``, never applied), species against this dataset's,
    genes shared by name, and the run's memory and time estimate. Reads obs and var only."""
    return await _reference_report(dm, dataset_id, reference_id, celltype_column, method)


@router.post("/datasets/{dataset_id}/spot-deconvolution/reference/{reference_id}/labels")
async def reference_labels(dataset_id: str, reference_id: str, body: LabelsRequest,
                           dm: DatasetManager = Depends(get_dataset_manager)):
    """``reference_info`` after left-out and merged labels: ``types``, whether a run can start and its estimate as
    the run will take them; a 422 for a label the column does not have."""
    return await _reference_report(dm, dataset_id, reference_id, body.celltype_column, body.method, body)


def _types_after(path: str, column: str, edits: LabelEdits) -> int | None:
    """The number of types a run's left-out and merged labels leave (None: the column cannot say; ``prepare`` will).
    Refuses a label the column does not have before anything streams."""
    obs, _var, _umap = _read_frames(path)
    if column not in obs.columns:
        return None
    labels = obs[column].astype(object).where(obs[column].notna(), None)
    excluded, merged = sd.label_edits(labels, edits.exclude_labels, edits.merge_labels, column)
    return len(sd.type_counts(sd.sd_edit_labels(labels, excluded, merged))[0])


async def _setup(dm: DatasetManager, dataset_id: str, reference_id: str, method: str, check: bool = False,
                 column: str = "", edits: LabelEdits | None = None):
    """Shared refusals of both streams; the estimate, the reference's info and paths."""
    if reference_id == dataset_id:
        raise HTTPException(status_code=400, detail="Pick another dataset as the reference.")
    if dataset_id in _running:
        raise HTTPException(status_code=409, detail="A spot composition run is already working on this dataset.")
    paths = dm.h5ad_candidates(reference_id)
    if not paths:
        raise HTTPException(status_code=404, detail="Reference dataset not found.")
    await dm.wait_until_idle(reference_id)  # a pipeline run on it finishes first
    adaptor = await _adaptor(dm, dataset_id)
    reason = _reason(adaptor.adata)
    if reason:
        raise HTTPException(status_code=422, detail=reason)
    cached = dm.get_dataset(reference_id)
    open_in_memory = cached is not None and not getattr(cached.adata, "isbacked", False)  # else read: _preparer
    # The column's own count (after any left-out and merged labels) for the time and the room
    # held; 20 only when the column cannot say. A flat 20 said 46 s for a 33-type run of 79 s.
    n_types = 20
    if column:
        try:
            n_types = await asyncio.to_thread(_types_after, paths[0], column, edits or LabelEdits()) or n_types
        except sd.SpotDeconvolutionError as e:
            raise HTTPException(status_code=e.status, detail=str(e))
    est = await asyncio.to_thread(_estimate, paths[0], open_in_memory, adaptor, n_types, method, check)
    # Room for the reference's copy (a large one's block pass): other datasets closed
    # first (least recently used, never the two read here), a 507 when it cannot fit even
    # then. Held once the stream starts, until the run ends (``hold_read``).
    guard = dm.hold_read((dataset_id, reference_id), 0)
    try:
        await dm.reserve(dataset_id, est["peak_bytes"], what=f"{_WHAT} on {dm.dataset_name(dataset_id)}")
    finally:
        guard()
    info = dm.get_dataset_info(reference_id) or {}
    ref_info = {"id": reference_id, "name": str(info.get("name") or reference_id), "path": paths[0],
                "mtime": round(os.path.getmtime(paths[0]), 3)}
    return adaptor, paths, est, ref_info


def _preparer(dm: DatasetManager, dataset_id: str, reference_id: str, paths: list[str], column: str,
              ref_info: dict, cluster_column: str | None, check: bool, seed: int = sd.SEED,
              min_umi: int | None = None, edits: LabelEdits | None = None):
    def prepare(spot_adaptor) -> sd.Prepared:
        spots = spot_adaptor.adata
        if getattr(spots, "isbacked", False) and not spot_adaptor.is_large:
            # A copy for this run; the shared backed file stays open for other readers
            # (anndata's own to_memory closes it). A large one's counts are read by row blocks.
            spots = _read_in_keeping_open(spots)
        kw = {"celltype_column": column, "ref_info": ref_info, "ref_fallback": paths[1:],
              "spot_fallback": dm.h5ad_candidates(dataset_id)[1:], "cluster_column": cluster_column,
              "check": check, "seed": seed, "min_umi": min_umi,
              "exclude_labels": edits.exclude_labels if edits else None,
              "merge_labels": edits.merge_labels if edits else None}
        if large_mode.file_is_large(paths[0]):  # its obs, var and counts sidecar, never read whole
            with sd.large_reference(paths[0]) as (ref, counts):
                return sd.prepare(ref, spots, ref_counts=counts, **kw)
        cached = dm.get_dataset(reference_id)
        if cached is not None and not getattr(cached.adata, "isbacked", False):
            ref = cached.adata
        else:
            from scview.core import uns_left_out  # large unused uns entries are not read
            ref = uns_left_out.read_h5ad(paths[0])  # read directly: opening it in the cache could close this one
        return sd.prepare(ref, spots, **kw)
    return prepare


async def _save(dm: DatasetManager, dataset_id: str, p: sd.Prepared, out: dict, summary: dict,
                resources: dict, fingerprint: str) -> dict[str, Any]:
    """Write the arrays and columns into the dataset under its edit lock and save it."""
    async with dataset_edit(dataset_id) as held:
        adaptor = await _adaptor(dm, dataset_id)
        if adaptor.cells_fingerprint() != fingerprint:
            raise sd.SpotDeconvolutionError("This dataset's spots changed while the fit ran (a pipeline run or a "
                                            "filter); nothing was saved. Run it again.", 409)
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        # obs, obsm and uns only: a backed dataset is not read in; a large one is written in place.
        backed = await edit_room(dm, dataset_id, adaptor, labels_only=True)

        def work() -> dict[str, Any]:
            data = editable(adaptor, labels_only=True)
            before = uns_snapshot(data)
            result = sd.save(data, p, out, summary, resources=resources)
            save_edit(adaptor, data, output_path, before, obsm_keys=(sd.OBSM_RNA, sd.OBSM_CELLS))
            return result

        try:
            result = await held.run(work)
        except Exception:
            dm.evict(dataset_id)  # the cached copy may hold arrays that were never saved
            raise
        if backed:
            await working_copy.reopen_backed(dm, dataset_id, adaptor)
            adaptor = await _adaptor(dm, dataset_id)
        else:
            dm.saved_in_place(dataset_id, adaptor, output_path)
        sd.remember(adaptor, result, summary["result_id"])
        return result


def _stream(dataset_id: str, kind: str, events_of) -> StreamingResponse:
    return StreamingResponse(keepalive(activity_registry.tracked(dataset_id, kind, events_of())),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _events(dm: DatasetManager, dataset_id: str, start: dict, prepare, iterate, finish_item, label: str,
            need: int = 0, reference_id: str = ""):
    """The stream both endpoints share: prepare in a worker thread, then each item of
    ``iterate(prepared, stop)`` in a worker thread, ``finish_item`` on the last one.
    ``need`` bytes are held for the two datasets until the run ends."""

    async def events():
        if dataset_id in _running:  # another request started between the check and here
            yield _sse("error", {"error": "A spot composition run is already working on this dataset."})
            return
        _running.add(dataset_id)
        release = dm.hold_read((dataset_id, reference_id), need, f"{label} on {dm.dataset_name(dataset_id)}")
        stop = threading.Event()
        watchdog = RunWatchdog()
        sent = 0
        gen = None
        pending: asyncio.Future | None = None

        def finish(fut: asyncio.Future | None = None) -> None:
            if fut is not None and not fut.cancelled():
                fut.exception()  # retrieved: a stopped run is not an error
            if gen is not None:
                gen.close()
            # What the run read sits in reference cycles and glibc's pages: given back before
            # the hold ends (a spot run on a 44,721-cell reference left 1.0 GiB held).
            working_copy.give_back(need, release)
            watchdog.stop()
            _running.discard(dataset_id)

        try:
            watchdog.start()
            yield _sse("start", start)
            yield _sse("progress", {"step": "read", "message": "Reading the reference's and the spots' counts"})
            watchdog.step_started(sd.STEP)
            spot_adaptor = await _adaptor(dm, dataset_id)
            pending = asyncio.ensure_future(asyncio.to_thread(prepare, spot_adaptor))
            del spot_adaptor  # the thread holds it while it copies; the run needs only the copies
            prepared = await asyncio.shield(pending)
            pending = None
            yield _sse("progress", {"step": "prepared", "message": (
                f"{len(prepared.types)} types from {prepared.info.get('n_reference_cells', 0):,} reference cells, "
                f"{prepared.Y.shape[0]:,} spots, {len(prepared.genes):,} shared genes"),
                "n_shared_genes": len(prepared.genes), "types": prepared.types,
                "small_types": prepared.small_types})
            gen = iterate(prepared, stop.is_set)
            while True:
                # Each block in a worker thread. Shielded, so a client going away cancels
                # this wait, not the thread's future, whose callback then closes the run.
                pending = asyncio.ensure_future(asyncio.to_thread(next, gen, _DONE))
                item = await asyncio.shield(pending)
                pending = None
                for warning in watchdog.events[sent:]:
                    yield _sse("watchdog", warning)
                sent = len(watchdog.events)
                if item is _DONE:
                    break
                if item["type"] == "progress":
                    yield _sse("progress", {k: v for k, v in item.items() if k not in ("type", "s_g")})
                else:
                    watchdog.step_finished(sd.STEP)
                    body = await finish_item(prepared, item["out"], watchdog.summary())
                    yield _sse("result", body)
            yield _sse("complete", {})
        except sd.SpotDeconvolutionCancelled:
            return
        except sd.SpotDeconvolutionError as e:
            yield _sse("error", {"error": str(e)})
        except Exception as e:  # noqa: BLE001 - surface to the client, keep the server up
            logger.error("%s failed for %s: %s", label, dataset_id, e, exc_info=True)
            detail = e.detail if isinstance(e, HTTPException) else str(e)
            yield _sse("error", {"error": f"{label} failed: {detail}"})
        finally:
            stop.set()  # a thread mid-block stops before the next one
            if pending is not None and not pending.done():
                pending.add_done_callback(finish)
            else:
                finish()

    return events


@router.post("/datasets/{dataset_id}/spot-deconvolution/run-stream")
async def run_spot_deconvolution(dataset_id: str, body: RunRequest,
                                 dm: DatasetManager = Depends(get_dataset_manager)):
    """Fit the spots and stream it. Events: ``start`` (the estimate), ``progress`` per
    stage and block, ``watchdog`` memory warnings, ``result`` (the saved summary), then
    ``complete``, or ``error``. Saved only when the fit reaches its end."""
    import uuid

    adaptor, paths, est, ref_info = await _setup(dm, dataset_id, body.reference_id, body.method,
                                                 column=body.celltype_column, edits=body)
    cluster_column = adaptor.active_clustering_column()
    fingerprint = await asyncio.to_thread(adaptor.cells_fingerprint)
    prepare = _preparer(dm, dataset_id, body.reference_id, paths, body.celltype_column, ref_info, cluster_column,
                        check=False, min_umi=body.min_umi, edits=body)
    del adaptor

    async def finish_item(prepared, out, res):
        summary = sd.summarize(prepared, out, method=body.method)
        summary["result_id"] = uuid.uuid4().hex[:12]
        resources = {"peak_gb": res["peak_gb"], "limit_gb": res["limit_gb"], "seconds": out.get("seconds")}
        return {**await _save(dm, dataset_id, prepared, out, summary, resources, fingerprint), "resources": res}

    start = {"reference": ref_info["name"], "reference_id": body.reference_id,
             "celltype_column": body.celltype_column, "method": body.method, "estimate": est,
             "min_umi": body.min_umi}
    return _stream(dataset_id, "spot_composition", _events(dm, dataset_id, start, prepare,
                                       lambda p, stop: sd.iter_fit(p, method=body.method, stop=stop),
                                       finish_item, "Spot composition", est["peak_bytes"], body.reference_id))


@router.post("/datasets/{dataset_id}/spot-deconvolution/check-stream")
async def run_check(dataset_id: str, body: CheckRequest, dm: DatasetManager = Depends(get_dataset_manager)):
    """Score both methods on synthetic spots drawn from held-out reference cells (SSE:
    ``progress`` per method and depth, ``result``, ``complete``). Saves nothing in the
    dataset; the check is kept in the results store."""
    adaptor, paths, est, ref_info = await _setup(dm, dataset_id, body.reference_id, "rctd", check=True,
                                                 column=body.celltype_column, edits=body)
    prepare = _preparer(dm, dataset_id, body.reference_id, paths, body.celltype_column, ref_info, None,
                        check=True, seed=body.seed, edits=body)
    del adaptor

    async def finish_item(prepared, out, res):
        adaptor = await _adaptor(dm, dataset_id)
        sd.remember_check(adaptor, out)
        return {**out, "resources": res}

    start = {"reference": ref_info["name"], "reference_id": body.reference_id,
             "celltype_column": body.celltype_column, "n_spots": sd.CHECK_SPOTS}
    return _stream(dataset_id, "spot_composition_check", _events(dm, dataset_id, start, prepare,
                                       lambda p, stop: sd.iter_check(p, stop=stop),
                                       finish_item, "The spot composition self-check", est["peak_bytes"],
                                       body.reference_id))


@router.get("/datasets/{dataset_id}/spot-deconvolution/check")
async def last_check(dataset_id: str, allow_empty: bool = False,
                     dm: DatasetManager = Depends(get_dataset_manager)):
    """The last self-check on this dataset, or 404; with ``allow_empty`` null instead (the panel asks on open,
    and a 404 is a console error in the browser)."""
    c = sd.last_check(await _adaptor(dm, dataset_id))
    if c is None:
        if allow_empty:
            return None
        raise HTTPException(status_code=404, detail="No spot composition self-check on this dataset yet.")
    return c


@router.get("/datasets/{dataset_id}/spot-deconvolution/share")
async def share(
    dataset_id: str,
    type: str = Query(max_length=512),  # noqa: A002 - the API's word
    kind: Literal["rna", "cell"] = "rna",
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """One type's share per spot from the saved run (null: not fitted), in spot order."""
    import numpy as np

    adata = (await _adaptor(dm, dataset_id)).adata
    try:
        values = await asyncio.to_thread(sd.share_values, adata, type, kind)
    except sd.SpotDeconvolutionError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    return {"type": type, "kind": kind,
            "values": [None if not np.isfinite(v) else round(float(v), 5) for v in values.tolist()]}
