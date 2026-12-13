"""Clustering resolution sweep (``core/resolution_sweep.py``) and the
variable-gene sensitivity check (``core/hvg_sensitivity.py``).

``GET /clustering/sweep`` says whether a sweep can run and with what defaults;
``POST /clustering/sweep`` streams one SSE ``result`` per resolution, then the
clustering tree across them, without changing the dataset;``POST /clustering/keep`` saves one resolution's labels
(the sweep's own while it holds them; ``/clustering/keep-stream`` is the same as a stream, for the UI).
``/clustering/hvg-sensitivity`` (GET, POST, POST ``/keep``) does the same for
re-clustering under other variable-gene settings. ``GET /clustering/distances``
gives the distances between a column's groups in the graph's PC space
(``core/cluster_distances.py``). ``/clustering/merge-check`` (GET, POST, POST
``/save``) tests neighbouring clusters on held-out counts (``core/merge_check.py``)
and saves a merged clustering.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from scview.core import activity_registry
from scview.core.sse import keepalive
from scview.core import cluster_distances as cd
from scview.core import large_mode
from scview.core import hvg_sensitivity as hs
from scview.core import merge_check as mc
from scview.core import receptor_genes
from scview.core import resolution_sweep as rs
from scview.core import subcluster as sc_sub
from scview.core import working_copy
from scview.core.confounding import recorded_batch_key
from scview.core.dataset_manager import DatasetManager
from scview.core.obs_writes import (dataset_edit, edit_room, editable, save_edit, skips_read_in,
                                    uns_snapshot)
from scview.dependencies import get_dataset_manager

logger = logging.getLogger(__name__)

router = APIRouter()

_DONE = object()
_running: set[str] = set()  # datasets with a sweep streaming: one at a time each


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class SweepRequest(BaseModel):
    resolutions: list[float] | None = None  # default rs.DEFAULT_RESOLUTIONS
    method: str | None = None  # default: the dataset's clustering method


class KeepRequest(BaseModel):
    resolution: float
    method: str | None = None


class SubclusterRequest(BaseModel):
    column: str
    group: str
    resolution: float = sc_sub.DEFAULT_RESOLUTION
    # Immune receptor genes left out of the group's variable genes (core/receptor_genes.py):
    # vdj (default) | vdj_constant | off; true / false read as vdj / off
    hvg_exclude_receptor: str | bool | None = None


class HvgSetting(BaseModel):
    flavor: str
    n_top_genes: int
    n_neighbors: int | None = None  # default: the recorded graph's
    method: str | None = None  # default: the recorded algorithm


class HvgSensitivityRequest(BaseModel):
    settings: list[HvgSetting] | None = None  # default hs.default_settings
    reference: str | None = None  # default: the active clustering


class HvgKeepRequest(HvgSetting):
    reference: str | None = None


def _method(adata, requested: str | None) -> str:
    method = requested or rs.dataset_method(adata)
    if method not in rs.METHODS:
        raise HTTPException(status_code=400, detail=f"Unknown clustering method '{method}'.")
    return method


async def _adata(dm: DatasetManager, dataset_id: str):
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return adaptor


@router.get("/datasets/{dataset_id}/clustering/sweep")
async def sweep_info(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Whether a sweep can run on this dataset (and if not, why), and its limits."""
    adata = (await _adata(dm, dataset_id)).adata
    try:
        rs.check(adata)
        reason = None
    except rs.SweepError as exc:
        reason = str(exc)
    return {
        "available": reason is None,
        "reason": reason,
        "method": rs.dataset_method(adata),
        "n_cells": int(adata.n_obs),
        "default_resolutions": list(rs.DEFAULT_RESOLUTIONS),
        "max_resolutions": rs.MAX_RESOLUTIONS,
        "min_resolution": rs.MIN_RESOLUTION,
        "max_resolution": rs.MAX_RESOLUTION,
        "max_cells": rs.MAX_CELLS,
        "silhouette_cells": rs.SILHOUETTE_CELLS,
    }


@router.post("/datasets/{dataset_id}/clustering/sweep")
async def run_sweep(
    dataset_id: str,
    body: SweepRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Cluster at each resolution and stream the scores, leaving the dataset as it is.

    Events: ``start`` (method, cells, the silhouette's representation and
    subsample), one ``result`` per resolution, ``tree`` (the clustering tree
    across them), then ``complete``, or ``error``.
    """
    adata = (await _adata(dm, dataset_id)).adata
    method = _method(adata, body.method)
    try:
        resolutions = rs.clean_resolutions(body.resolutions)
        rs.check(adata)
    except rs.SweepError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if dataset_id in _running:
        raise HTTPException(status_code=409, detail="A resolution sweep is already running on this dataset.")

    async def events():
        if dataset_id in _running:  # another request started between the check and here
            yield _sse("error", {"error": "A resolution sweep is already running on this dataset."})
            return
        _running.add(dataset_id)
        gen = rs.iter_sweep(adata, resolutions, method)
        try:
            event = "start"
            while True:
                # Each resolution clusters in a worker thread: the server stays responsive.
                item = await asyncio.to_thread(next, gen, _DONE)
                if item is _DONE:
                    break
                yield _sse("tree" if "tree" in item else event, item)
                event = "result"
            yield _sse("complete", {})
        except Exception as e:  # noqa: BLE001 — surface to the client, keep the server up
            logger.error("Resolution sweep failed for %s: %s", dataset_id, e, exc_info=True)
            yield _sse("error", {"error": str(e)})
        finally:
            _running.discard(dataset_id)
            try:
                gen.close()
            except ValueError:  # client gone mid-resolution: the thread finishes it
                pass

    return StreamingResponse(
        keepalive(activity_registry.tracked(dataset_id, "resolution_sweep", events())),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/datasets/{dataset_id}/clustering/keep")
async def keep_resolution(
    dataset_id: str,
    body: KeepRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Save one resolution's clusters as the pipeline's ``scview_<method>_r<res>``
    column (unchanged when it exists), then reload the dataset."""
    async with dataset_edit(dataset_id) as held:
        adaptor = await _adata(dm, dataset_id)
        adata = adaptor.adata
        method = _method(adata, body.method)
        try:
            resolution = rs.clean_resolutions([body.resolution])[0]
            if rs.existing_column(adata, method, resolution) is not None:
                return rs.keep(adata, method, resolution)
            rs.check(adata)
        except rs.SweepError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))

        backed = await edit_room(dm, dataset_id, adaptor, labels_only=True)

        def _run():
            work = editable(adaptor, labels_only=True)
            before = uns_snapshot(work)
            result = rs.keep(work, method, resolution)
            save_edit(adaptor, work, output_path, before)
            return result

        try:
            result = await held.run(_run)
        except Exception as exc:
            dm.evict(dataset_id)  # the cached copy may hold the column without it being saved
            logger.error("Keeping resolution %s failed for %s: %s", resolution, dataset_id, exc,
                         exc_info=True)
            raise HTTPException(status_code=500, detail=f"Could not save the clustering: {exc!s}")
        if backed:
            await working_copy.reopen_backed(dm, dataset_id, adaptor)
        else:
            # The cached dataset is the edited one and now matches the file.
            dm.saved_in_place(dataset_id, adaptor, output_path)
        return result


@router.post("/datasets/{dataset_id}/clustering/keep-stream")
async def keep_resolution_stream(
    dataset_id: str,
    body: KeepRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """``/clustering/keep`` as a stream, for the UI: keeping a resolution whose labels the
    sweep no longer holds (the server restarted, the graph was remade, or no sweep ran)
    clusters it again, minutes on a large dataset, and a response silent that long is cut
    by the proxy. Events: ``start`` (``reused``: the sweep's labels are used, nothing is
    clustered; ``exists``: the column is there already), then ``complete`` (the plain
    route's reply) or ``error``; keep-alive comments in between."""
    adaptor = await _adata(dm, dataset_id)
    adata = adaptor.adata
    method = _method(adata, body.method)
    try:
        resolution = rs.clean_resolutions([body.resolution])[0]
    except rs.SweepError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    async def events():
        try:
            exists = rs.existing_column(adata, method, resolution) is not None
            reused = exists or await asyncio.to_thread(rs.swept, adata, method, resolution) is not None
            yield _sse("start", {"resolution": resolution, "method": method, "exists": exists,
                                 "reused": bool(reused), "n_cells": int(adata.n_obs)})
            result = await keep_resolution(dataset_id, KeepRequest(resolution=resolution, method=method), dm)
            yield _sse("complete", result)
        except HTTPException as exc:
            yield _sse("error", {"error": str(exc.detail)})
        except Exception as exc:  # noqa: BLE001 - surface to the client, keep the server up
            logger.error("Keeping resolution %s failed for %s: %s", resolution, dataset_id, exc, exc_info=True)
            yield _sse("error", {"error": f"Could not save the clustering: {exc!s}"})

    return StreamingResponse(
        keepalive(activity_registry.tracked(dataset_id, "keep_resolution", events())),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/datasets/{dataset_id}/clustering/subcluster")
async def subcluster_group(
    dataset_id: str,
    body: SubclusterRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Split one group of a column into sub-clusters on its own graph, saved as
    ``<column>_sub`` (core/subcluster.py).

    A dataset opened from disk (backed) stays there: the group's rows are read from its file
    and the labels saved beside its matrices (obs and uns only). Before v0.99 the whole
    dataset was read in first, which a backed atlas cannot do (709k cells at 16 GB: a 507
    for 28.5 GB)."""
    async with dataset_edit(dataset_id) as held:
        adaptor = await _adata(dm, dataset_id)
        large_mode.check(adaptor, "Sub-clustering",
                         "it re-runs variable genes and PCA on the group's values for every gene in memory")
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        try:  # on obs alone, before any memory: a typo is a 400, not a memory refusal
            exclude = receptor_genes.check_mode(body.hvg_exclude_receptor)
            mask = sc_sub.check_request(adaptor.adata, body.column, body.group, body.resolution)
        except (sc_sub.SubclusterError, receptor_genes.ReceptorModeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        # Only the group's rows are read and only obs and uns saved (``labels_only``): no
        # read-in of a backed dataset, unless its file is an older format (read in whole
        # then, as before: ``skips_read_in``).
        from_disk = skips_read_in(adaptor, labels_only=True)
        # The group's stored values are counted from the file's index arrays: off the loop.
        need, read = await held.run(sc_sub.memory_need, adaptor.adata, mask, from_disk)
        n_cells = int(mask.sum())
        del mask
        backed = await edit_room(dm, dataset_id, adaptor, labels_only=True,
                                 alternative=sc_sub.SUBSET_ALTERNATIVE)
        logger.info("Sub-clustering %s '%s' of '%s' (%d cells) reserves %d MiB (%d of them for reading "
                    "its rows from the file)", dataset_id, body.group, body.column, n_cells,
                    (need + read) >> 20, read >> 20)

        def _run():
            work = editable(adaptor, labels_only=True)
            before = uns_snapshot(work)
            result = sc_sub.subcluster(work, body.column, body.group, body.resolution,
                                       batch_key=recorded_batch_key(work), exclude_receptor=exclude)
            save_edit(adaptor, work, output_path, before)
            return result

        # The rows' read and the group's own work (variable genes, PCA, graph, the Leiden
        # child), reserved and held until the worker thread has ended, the file pinned open
        # under it (a client that goes away does not end the read). Reserved nowhere before
        # v0.97: a 620 MB backend was OOM-killed on Kang NK.
        what = working_copy.subject(dm, dataset_id, need + read, "Sub-clustering")
        async with working_copy.reading(dm, dataset_id, need + read, what,
                                        alternative=sc_sub.SUBSET_ALTERNATIVE) as reading:
            try:
                # HVG + PCA + graph + Leiden on the group: seconds, so in a worker thread.
                result = await reading.run_with(held, _run)
            except sc_sub.SubclusterError as exc:
                raise HTTPException(status_code=400, detail=str(exc))  # raised before any change
            except Exception as exc:
                dm.evict(dataset_id)  # the cached copy may hold a column that was never saved
                logger.error("Sub-clustering failed for %s: %s", dataset_id, exc, exc_info=True)
                raise HTTPException(status_code=500, detail=f"Sub-clustering failed: {exc!s}")
        if backed:
            await working_copy.reopen_backed(dm, dataset_id, adaptor)
        else:
            dm.saved_in_place(dataset_id, adaptor, output_path)
        return result


# ---------------------------------------------------------------------------
# Variable-gene sensitivity check (core/hvg_sensitivity.py)
# ---------------------------------------------------------------------------

_hvg_running: set[str] = set()  # datasets with a check running: one at a time each


def _hvg_limits(n_cells: int) -> dict[str, Any]:
    return {
        "max_settings": hs.MAX_SETTINGS,
        "min_genes": hs.MIN_GENES,
        "max_genes": hs.MAX_GENES,
        "max_cells": hs.MAX_CELLS,
        "first_run_seconds": hs.first_run_seconds(n_cells),  # 0 once compiled in this process
    }


@router.get("/datasets/{dataset_id}/clustering/hvg-sensitivity")
async def hvg_sensitivity_info(
    dataset_id: str,
    reference: str | None = Query(None),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Whether the check can run (and if not, why), what the dataset's clustering
    was made with, the default settings and their time estimate."""
    adata = (await _adata(dm, dataset_id)).adata

    def _info() -> dict[str, Any]:
        base = {"n_cells": int(adata.n_obs), "n_genes": int(adata.n_vars), **_hvg_limits(adata.n_obs)}
        try:
            hs.check(adata)
            rec = hs.recorded(adata, reference)
        except hs.SensitivityError as exc:
            return {"available": False, "reason": str(exc), **base}
        settings = hs.default_settings(adata, rec)
        return {
            "available": True,
            "reason": None,
            **base,
            "recorded": rec.to_dict(),
            "current": rec.current.to_dict(),
            "default_settings": [s.to_dict() for s in settings],
            "flavors": [{"flavor": f, "label": hs.FLAVOR_LABELS[f], "unavailable": why}
                        for f, why in hs.flavors_available(adata).items()],
            "estimate_seconds": hs.estimate_seconds(adata.n_obs, len(settings), rec,
                                                    len({s.embedding for s in settings})),
            "seconds_per_setting": hs.estimate_seconds(adata.n_obs, 1, rec),
            # A setting sharing another's genes re-runs only the graph and the clustering.
            "seconds_per_graph_setting": round(hs.estimate_seconds(adata.n_obs, 2, rec, 1)
                                               - hs.estimate_seconds(adata.n_obs, 1, rec), 1),
            "neighbor_choices": {"min": hs.MIN_NEIGHBORS, "max": hs.MAX_NEIGHBORS},
            "methods": [{"method": m, "label": hs.METHOD_LABELS[m]} for m in rs.METHODS],
        }

    # Finding the counts can copy a matrix (counts held in .raw): off the loop.
    return await asyncio.to_thread(_info)


@router.post("/datasets/{dataset_id}/clustering/hvg-sensitivity")
async def run_hvg_sensitivity(
    dataset_id: str,
    body: HvgSensitivityRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Re-cluster under each variable-gene setting and stream the comparison with
    the current clustering, leaving the dataset as it is.

    Events: ``start`` (the recorded settings, the time estimate), one ``result``
    per setting, then ``complete``, or ``error``. A client that goes away stops
    the run before its next sub-step.
    """
    adata = (await _adata(dm, dataset_id)).adata
    requested = [s.model_dump() for s in body.settings] if body.settings else None

    def _plan():
        hs.check(adata)
        rec = hs.recorded(adata, body.reference)
        return rec, hs.clean_settings(adata, rec, requested)

    try:
        rec, settings = await asyncio.to_thread(_plan)
    except hs.SensitivityError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if dataset_id in _hvg_running:
        raise HTTPException(status_code=409, detail="A variable-gene check is already running on this dataset.")
    # Its memory is reserved here (a 507 before the stream starts) and held once the stream
    # starts, until its last thread has ended: unheld, one check took 6 GB beside the dataset
    # and stopped an 8 GB server.
    need = await asyncio.to_thread(hs.memory_need, adata, settings, rec)
    what = working_copy.subject(dm, dataset_id, need, "The variable-gene check")
    if need:
        await dm.reserve(dataset_id, need, what=what, strict=True)

    async def events():
        if dataset_id in _hvg_running:  # another request started between the check and here
            yield _sse("error", {"error": "A variable-gene check is already running on this dataset."})
            return
        _hvg_running.add(dataset_id)
        stop = threading.Event()
        release = working_copy.hold(dm, dataset_id, need, what)
        gen = hs.iter_sensitivity(adata, settings, rec, stop=stop.is_set)
        pending: asyncio.Future | None = None

        def finish(fut: asyncio.Future | None = None) -> None:
            if fut is not None and not fut.cancelled():
                fut.exception()  # retrieved: a cancelled run is not an error
            gen.close()
            release()
            _hvg_running.discard(dataset_id)

        try:
            event = "start"
            while True:
                # Each setting runs in a worker thread: the server stays responsive.
                # Shielded, so a client going away cancels this wait, not the
                # thread's future, whose callback then releases the dataset.
                pending = asyncio.ensure_future(asyncio.to_thread(next, gen, _DONE))
                item = await asyncio.shield(pending)
                pending = None
                if item is _DONE:
                    break
                yield _sse(event, item)
                event = "result"
            yield _sse("complete", {})
        except Exception as e:  # noqa: BLE001 — surface to the client, keep the server up
            logger.error("Variable-gene check failed for %s: %s", dataset_id, e, exc_info=True)
            yield _sse("error", {"error": str(e)})
        finally:
            stop.set()  # a thread mid-setting stops at its next sub-step
            if pending is not None and not pending.done():
                pending.add_done_callback(finish)
            else:
                finish()

    return StreamingResponse(
        keepalive(activity_registry.tracked(dataset_id, "variable_gene_check", events())),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/datasets/{dataset_id}/clustering/hvg-sensitivity/keep")
async def keep_hvg_setting(
    dataset_id: str,
    body: HvgKeepRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Save one setting's clusters as ``scview_<method>_r<res>_hvg_<flavor>_<n>``
    (plus ``_k<n_neighbors>`` / ``_<method>`` when those differ; unchanged when it
    exists): the labels the check showed, while still cached."""
    async with dataset_edit(dataset_id) as held:
        adaptor = await _adata(dm, dataset_id)
        adata = adaptor.adata
        setting_in = [HvgSetting(**body.model_dump(exclude={"reference"})).model_dump()]

        def _plan():
            hs.check(adata)
            rec = hs.recorded(adata, body.reference)
            return rec, hs.clean_settings(adata, rec, setting_in)[0]

        try:
            rec, setting = await held.run(_plan)
        except hs.SensitivityError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        column = hs.column_name(rec, setting)
        if column in adata.obs.columns:
            return {"column": column, "created": False, "n_clusters": int(adata.obs[column].nunique())}
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))

        def _run():
            before = uns_snapshot(adata)
            result = hs.keep(adata, setting, rec)
            save_edit(adaptor, adata, output_path, before)
            return result

        try:
            # A cache miss re-runs the setting (seconds to a minute): in a worker thread.
            result = await held.run(_run)
        except Exception as exc:
            dm.evict(dataset_id)  # the cached copy may hold the column without it being saved
            logger.error("Keeping variable-gene setting %s failed for %s: %s", setting.key, dataset_id,
                         exc, exc_info=True)
            raise HTTPException(status_code=500, detail=f"Could not save the clustering: {exc!s}")
        dm.saved_in_place(dataset_id, adaptor, output_path)
        return result


@router.get("/datasets/{dataset_id}/clustering/distances")
async def group_distances(
    dataset_id: str,
    column: str = Query(..., min_length=1),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Distances between the centroids of ``column``'s groups in the PCs the
    neighbour graph was built on (Harmony PCs when it used them; ``representation``
    says which), with the groups' order under complete-linkage clustering, the
    clustering's tree (scipy linkage rows) and the centroids' Pearson correlation."""
    adata = (await _adata(dm, dataset_id)).adata
    if column not in adata.obs.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")
    try:
        # One pass over every cell's PCs: off the loop.
        return await asyncio.to_thread(cd.group_distances, adata, column)
    except cd.DistanceError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------------------------
# Merge check: neighbouring clusters tested on held-out counts (core/merge_check.py)
# ---------------------------------------------------------------------------

_merge_running: set[str] = set()  # datasets with a merge check running: one at a time each


class MergeCheckRequest(BaseModel):
    reference: str | None = None  # a column (default: the active clustering)
    resolution: float | None = None  # or a sweep resolution of the dataset's graph
    method: str | None = None
    match_count: bool = True
    # Fewer distinguishing genes than this makes a merge candidate; another value
    # re-reads the last run's tests.
    max_genes: int = Field(mc.MERGE_MAX_GENES, ge=1, le=1000)


class MergeSaveRequest(MergeCheckRequest):
    pairs: list[list[str]]


def _merge_limits(n_cells: int) -> dict[str, Any]:
    return {
        "merge_max_genes": mc.MERGE_MAX_GENES,
        "padj": mc.DE_PADJ,
        "log2fc": mc.DE_LOG2FC,
        "max_cells_per_side": mc.MAX_CELLS_PER_SIDE,
        "first_run_seconds": mc.first_run_seconds(n_cells),  # 0 once compiled in this process
    }


@router.get("/datasets/{dataset_id}/clustering/merge-check")
async def merge_check_info(
    dataset_id: str,
    reference: str | None = Query(None),
    resolution: float | None = Query(None),
    method: str | None = Query(None),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Whether the merge check can run on this clustering (and if not, why), and
    its time estimate."""
    adata = (await _adata(dm, dataset_id)).adata

    def _info() -> dict[str, Any]:
        base = {"n_cells": int(adata.n_obs), **_merge_limits(adata.n_obs)}
        try:
            p = mc.plan(adata, reference, resolution, method)
        except mc.MergeCheckError as exc:
            return {"available": False, "reason": str(exc), **base}
        return {"available": True, "reason": None, **base, "reference": p.reference,
                "reference_exists": p.exists, "n_clusters": len(p.names), "recorded": p.rec.to_dict(),
                "estimate_seconds": mc.estimate_seconds(adata.n_obs, p.rec, len(p.names),
                                                        p.match_count)}

    # A sweep resolution is clustered to plan it: off the loop.
    return await asyncio.to_thread(_info)


@router.post("/datasets/{dataset_id}/clustering/merge-check")
async def run_merge_check(
    dataset_id: str,
    body: MergeCheckRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Split the counts, re-cluster the training half and test neighbouring pairs
    on the held-out half, streaming progress; the dataset is not changed.

    Events: ``start`` (the plan, the time estimate), ``progress`` per step,
    ``result``, then ``complete``, or ``error``. A client that goes away stops
    the run before its next step.
    """
    adaptor = await _adata(dm, dataset_id)
    adata = adaptor.adata
    try:
        p = await asyncio.to_thread(mc.plan, adata, body.reference, body.resolution, body.method,
                                    body.match_count)
    except mc.MergeCheckError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if dataset_id in _merge_running:
        raise HTTPException(status_code=409, detail="A merge check is already running on this dataset.")
    # Its memory is reserved here (a 507 before the stream starts) and held once the stream
    # starts, until its last thread has ended: unheld, one check took 6 GB beside the dataset
    # and stopped an 8 GB server.
    need = await asyncio.to_thread(mc.memory_need, adata, p)
    what = working_copy.subject(dm, dataset_id, need, "The merge check")
    if need:
        await dm.reserve(dataset_id, need, what=what, strict=True)

    async def events():
        if dataset_id in _merge_running:  # another request started between the check and here
            yield _sse("error", {"error": "A merge check is already running on this dataset."})
            return
        _merge_running.add(dataset_id)
        stop = threading.Event()
        release = working_copy.hold(dm, dataset_id, need, what)
        gen = mc.iter_merge_check(adata, p, stop=stop.is_set, max_genes=body.max_genes)
        pending: asyncio.Future | None = None

        def finish(fut: asyncio.Future | None = None) -> None:
            if fut is not None and not fut.cancelled():
                fut.exception()  # retrieved: a cancelled run is not an error
            gen.close()
            release()
            _merge_running.discard(dataset_id)

        try:
            first = True
            while True:
                # Each step runs in a worker thread, shielded as in the variable-gene check.
                pending = asyncio.ensure_future(asyncio.to_thread(next, gen, _DONE))
                item = await asyncio.shield(pending)
                pending = None
                if item is _DONE:
                    break
                if first:
                    yield _sse("start", item)
                    first = False
                elif "step" in item:
                    yield _sse("progress", item)
                else:
                    mc.remember(adaptor, item)
                    yield _sse("result", item)
            yield _sse("complete", {})
        except Exception as e:  # noqa: BLE001 — surface to the client, keep the server up
            logger.error("Merge check failed for %s: %s", dataset_id, e, exc_info=True)
            yield _sse("error", {"error": str(e)})
        finally:
            stop.set()  # a thread mid-step stops at its next check
            if pending is not None and not pending.done():
                pending.add_done_callback(finish)
            else:
                finish()

    return StreamingResponse(
        keepalive(activity_registry.tracked(dataset_id, "merge_check", events())),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/datasets/{dataset_id}/clustering/merge-check/save")
async def save_merged(
    dataset_id: str,
    body: MergeSaveRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Save the clustering with the chosen pairs merged as ``<column>_merged``
    (a sweep resolution is kept as its column first), then reload the dataset."""
    async with dataset_edit(dataset_id) as held:
        adaptor = await _adata(dm, dataset_id)
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        # obs and uns only: a backed dataset is not read in (``edit_room(labels_only=True)``).
        backed = await edit_room(dm, dataset_id, adaptor, labels_only=True)

        def _run():
            work = editable(adaptor, labels_only=True)
            p = mc.plan(work, body.reference, body.resolution, body.method, for_save=True)
            mc.clean_merges(p.names, body.pairs)  # a bad request fails before any change
            before = uns_snapshot(work)
            result = mc.save(work, p, body.pairs)
            save_edit(adaptor, work, output_path, before)
            return result

        try:
            result = await held.run(_run)
        except mc.MergeCheckError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            dm.evict(dataset_id)  # the cached copy may hold a column that was never saved
            logger.error("Saving merged clusters failed for %s: %s", dataset_id, exc, exc_info=True)
            raise HTTPException(status_code=500, detail=f"Could not save the merged clustering: {exc!s}")
        if backed:
            await working_copy.reopen_backed(dm, dataset_id, adaptor)
        else:
            dm.saved_in_place(dataset_id, adaptor, output_path)
        return result
