"""Metadata endpoints – obs column info, values, and summaries."""

import asyncio
import logging
from typing import Literal

import numpy as np
import pandas as pd

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from scview.dependencies import get_dataset_manager
from scview.core import category_order, cell_ontology, label_qualifiers, large_layout, preflight, provenance, working_copy
from scview.core.dataset_manager import DatasetManager
from scview.core.arrow_serializer import series_to_arrow_ipc
from scview.core.obs_writes import dataset_edit, edit_room, editable, save_edit, uns_snapshot
from scview.core.uns_keys import enrichment_key, markers_key

router = APIRouter()
logger = logging.getLogger(__name__)

ARROW_CONTENT_TYPE = "application/vnd.apache.arrow.stream"


@router.get("/datasets/{dataset_id}/metadata")
async def list_metadata_columns(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return adaptor.obs_columns_info()


@router.get("/datasets/{dataset_id}/metadata/summary")
async def metadata_summary(
    dataset_id: str,
    groupby: str = Query(default=""),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if not groupby:
        # Default: try common categorical columns
        for candidate in ("leiden", "louvain", "seurat_clusters", "cluster", "celltype"):
            try:
                adaptor.get_obs_column(candidate)
                groupby = candidate
                break
            except KeyError:
                continue

    if not groupby:
        return {"groupby": None, "counts": {}}

    try:
        counts = adaptor.get_obs_summary(groupby)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Column '{groupby}' not found.")

    return {"groupby": groupby, "counts": counts}


@router.get("/datasets/{dataset_id}/metadata/cell/{index}")
async def get_cell_metadata(
    dataset_id: str,
    index: int,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return all obs column values for a single cell at the given index."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        return adaptor.get_cell_metadata(index)
    except IndexError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/datasets/{dataset_id}/metadata/crosstab")
async def get_crosstab(
    dataset_id: str,
    row: str = Query(...),
    col: str = Query(...),
    facet: str = Query(default="", description="Optional third column: counts per its value too"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return a cross-tabulation of two obs columns (optionally per value of a third)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        return adaptor.get_obs_crosstab(row, col, facet or None)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/datasets/{dataset_id}/metadata/{column}")
async def get_metadata_column(
    dataset_id: str,
    column: str,
    format: str = Query(default="arrow", description="Response format: arrow or json"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return values for a single obs column as Arrow IPC or JSON."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    try:
        series = adaptor.get_obs_column(column)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")

    if format == "json":
        # Missing values as null: NaN is not valid JSON and made this a 500. Infinities
        # too (a pseudotime's unreachable cells are inf: describe_column on it was a 500).
        present = series.notna()
        if pd.api.types.is_float_dtype(series):
            present &= np.isfinite(series.to_numpy(dtype=np.float64, na_value=np.nan))
        values = series.astype(object).where(present, None).tolist()
        return {"column": column, "values": values, "dtype": str(series.dtype)}

    ipc_bytes = series_to_arrow_ipc(series, name=column)
    return Response(content=ipc_bytes, media_type=ARROW_CONTENT_TYPE)


def _marker_keys(adata, column: str) -> list[str]:
    keys = [markers_key(column)] if markers_key(column) in adata.uns else []
    rgg = adata.uns.get("rank_genes_groups")
    if isinstance(rgg, dict) and rgg.get("params", {}).get("groupby") == column:
        keys.append("rank_genes_groups")
    return keys


def _follow_rename(adata, column: str, old: str, new: str, merge: bool) -> None:
    """Carry a category rename into the column's markers and cached enrichment,
    which are keyed by group name and otherwise keep the old label."""
    from scview.core import marker_matrix
    from scview.core.ora_background import meta_key
    from scview.core.pipeline import drop_enrichment_cache

    if merge:
        # Two groups became one: markers and enrichment no longer apply.
        drop_enrichment_cache(adata, column)
        keys = _marker_keys(adata, column)
        if keys and large_layout.is_large(adata):
            # A large dataset's matrix stays on disk: the markers go, and are computed
            # again from the gene store on the next visit to the column.
            for key in keys:
                adata.uns.pop(key, None)
        elif keys:
            # by blocks of genes, bit for bit scanpy's (core/rank_genes.py), on log-normalised
            # values (core/marker_matrix.py)
            marker_matrix.rank(adata, column, key_added=markers_key(column))
            if "rank_genes_groups" in keys:
                adata.uns["rank_genes_groups"] = adata.uns[markers_key(column)]
        return
    for key in _marker_keys(adata, column):
        # a new dict: a save that rewrites only the replaced uns entries (``uns_snapshot``)
        # must see this one as changed
        rgg = adata.uns[key] = dict(adata.uns[key])
        for field in ("names", "scores", "logfoldchanges", "pvals", "pvals_adj"):
            arr = rgg.get(field)
            names = getattr(getattr(arr, "dtype", None), "names", None)
            if names and old in names:
                arr.dtype.names = tuple(new if n == old else n for n in names)
        for field in ("pts", "pts_rest"):
            df = rgg.get(field)
            if isinstance(df, pd.DataFrame) and old in df.columns:
                rgg[field] = df.rename(columns={old: new})
    for k_old, k_new in ((enrichment_key(column, old), enrichment_key(column, new)),
                         (meta_key(column, old), meta_key(column, new))):
        if k_old in adata.uns:
            adata.uns[k_new] = adata.uns.pop(k_old)


class CategoryOrderBody(BaseModel):
    # Every category once, in the new order; or a quick sort instead.
    order: list[str] | None = None
    sort: Literal["natural", "size"] | None = None


@router.post("/datasets/{dataset_id}/metadata/{column}/order")
async def set_category_order(
    dataset_id: str,
    column: str,
    body: CategoryOrderBody,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Set the order of a label column's categories (core/category_order.py), which
    the legend, violin, dot plot and composition views list groups by. Persists to
    the derived layer, never the original upload."""
    async with dataset_edit(dataset_id) as held:
        adaptor = await dm.get_or_load_dataset(dataset_id)
        if adaptor is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        backed = await edit_room(dm, dataset_id, adaptor, labels_only=True)

        def _run() -> list[str]:
            adata = editable(adaptor, labels_only=True)
            before = uns_snapshot(adata)
            order = category_order.reorder(adata, column, body.order, body.sort)
            # Only obs (and a colours list in uns) changed: no matrix rewrite.
            save_edit(adaptor, adata, output_path, before)
            return order

        try:
            order = await held.run(_run)
        except category_order.OrderError as exc:  # raised before any change
            raise HTTPException(status_code=exc.status, detail=str(exc))
        except Exception as exc:
            dm.evict(dataset_id)  # may hold an order that was never saved
            raise HTTPException(status_code=500, detail=f"Could not save the order: {exc!s}")
        if backed:
            await working_copy.reopen_backed(dm, dataset_id, adaptor)
        else:
            dm.saved_in_place(dataset_id, adaptor, output_path)
    return {"column": column, "order": order}


def _check_rename(adaptor, column: str, old: str) -> None:
    """404 when ``column`` or its category ``old`` is missing, from obs alone (a backed
    dataset's obs is in memory). The worker checks again after the read-in."""
    obs = adaptor.adata.obs
    if column not in obs.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")
    col = obs[column]
    cats = col.cat.categories if col.dtype.name == "category" else pd.unique(col.dropna().astype(str))
    if old not in set(map(str, cats)):
        raise HTTPException(status_code=404, detail=f"'{old}' is not a category of '{column}'.")


def _rename_is_labels_only(adaptor, column: str, old: str, new: str,
                           stored: label_qualifiers.Stored | None = None) -> bool:
    """Whether this rename changes obs and uns alone, so a dataset on disk need not be read
    in: a new name for one category. A merge of two categories works its markers out again,
    and so does a column's label qualifiers unless their record can follow the new name
    (``stored``: ``label_qualifiers.stored_for_rename``; v1.04, 30 s on a 66,833-cell
    dataset on disk): both read the matrix. A large dataset's qualifiers are dropped, as before."""
    adata = adaptor.adata
    if column not in adata.obs.columns or adata.obs[column].dtype.name != "category":
        return False
    cats = list(adata.obs[column].cat.categories)
    if old not in cats or new in cats:
        return False
    if label_qualifiers.read(adata, column) is None:
        return True
    return stored is not None and not getattr(adaptor, "is_large", False)


MERGE_SAVE_EXTRA = 32 * preflight.MiB

# What a merge (or a rename its label qualifiers cannot follow) can do instead when its read
# does not fit: labels written alone read no matrix (QA round 12: a backed atlas was told only
# to raise the memory limit to 28 GB). Said after ``more_memory_advice``'s "or".
MERGE_ALTERNATIVE = ("label the cells in a user column instead, which reads no matrix (select them "
                     "in Unified View, then Label selection…, or the MCP tool set_labels with a filter)")


def _merge_markers_need(adaptor, column: str, old: str, new: str) -> int:
    """Memory a rename that merges two categories adds by working the column's markers out
    again (``preflight.markers_need``, as the markers route holds); 0 for a new name alone,
    a column with no markers, or a large dataset (its markers go and are computed later).
    Unheld, the merge added 0.5 GB on a 39,934-cell dataset in memory beside whatever the
    page had asked for (QA round 9: Data Assessment and a merge reached 99.5% of 6 GB)."""
    try:
        adata = adaptor.adata
        if getattr(adaptor, "is_large", False) or column not in adata.obs.columns:
            return 0
        col = adata.obs[column]
        cats = list(col.cat.categories) if col.dtype.name == "category" else list(pd.unique(col.dropna()))
        if old not in cats or new not in cats or new == old or not _marker_keys(adata, column):
            return 0
        # + the full save of the dataset (Kang's merge rose 55-60 MB over its GET, 2026-12-09)
        return preflight.markers_need(adaptor, len(cats) - 1) + MERGE_SAVE_EXTRA
    except Exception as e:  # never block the rename on its estimate
        logger.warning("No memory estimate for the markers of '%s' after a merge: %s", column, e)
        return 0


class RenameCategoryBody(BaseModel):
    old: str
    new: str


@router.post("/datasets/{dataset_id}/metadata/{column}/rename")
async def rename_obs_category(
    dataset_id: str,
    column: str,
    body: RenameCategoryBody,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Rename a category in a categorical obs column (e.g. correct a cell-type label).

    Persists to the derived layer, never the original upload. If the new label already
    exists, the two categories are merged.
    """
    new = body.new.strip()
    if not new:
        raise HTTPException(status_code=400, detail="New label must not be empty.")

    # One edit of the dataset's file at a time (markers, labels, a run).
    async with dataset_edit(dataset_id) as held:
        adaptor = await dm.get_or_load_dataset(dataset_id)
        if adaptor is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        # Checked on the tables before anything is read in: a missing label is a 404, not a
        # merge that reads a backed dataset in first (QA round 11: 5.6 GB of 6 for a 404).
        _check_rename(adaptor, column, body.old)
        # the column's label qualifiers, from their record when the new name cannot change them
        stored = await asyncio.to_thread(label_qualifiers.stored_for_rename, adaptor.adata, column, body.old, new)
        light = _rename_is_labels_only(adaptor, column, body.old, new, stored)
        backed = await edit_room(dm, dataset_id, adaptor, labels_only=light, alternative=MERGE_ALTERNATIVE)

        def _run() -> None:
            adata = editable(adaptor, labels_only=light)
            before = uns_snapshot(adata) if light else None
            had = list(adata.uns.keys())  # a merge drops a large dataset's stored markers
            if column not in adata.obs.columns:
                raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")
            col = adata.obs[column]
            if col.dtype.name != "category":
                col = col.astype("category")
            cats = list(col.cat.categories)
            if body.old not in cats:
                raise HTTPException(
                    status_code=404, detail=f"'{body.old}' is not a category of '{column}'."
                )
            merge = new in cats and new != body.old
            if merge:
                # Through the categories, not str: astype(str) made missing values "nan".
                col = col.copy()
                col[col == body.old] = new
                adata.obs[column] = col.cat.remove_unused_categories()
            else:
                adata.obs[column] = col.cat.rename_categories({body.old: new})
            _follow_rename(adata, column, body.old, new, merge)
            category_order.follow_rename(adata, column, body.old, new, merge)
            cell_ontology.follow_rename(adata, column, body.old, new, merge)
            label_qualifiers.follow_rename(adata, column, large=large_layout.is_large(adata),
                                           stored=None if merge else stored)
            try:  # in History and the replay script (QA round 10: a merge was in neither)
                provenance.record_step(adata, step="rename_category", tool="scView label rename",
                                       params={"column": column, "old": body.old, "new": new, "merge": merge})
            except Exception as e:  # provenance must never block the edit
                logger.warning("Could not record the rename in provenance: %s", e)
            # A new name alone: obs and the uns entries it replaced. Otherwise a full write
            # (markers worked out again), beside the file then swapped in.
            save_edit(adaptor, adata, output_path, before,
                      uns_removed=[k for k in had if k not in adata.uns])

        # A merge works the column's markers out again: held in the memory budget while it
        # runs (a backed dataset's read-in is held by ``edit_room``), a 507 before anything
        # changed when it cannot fit.
        need = await asyncio.to_thread(_merge_markers_need, adaptor, column, body.old, new)
        if need:
            logger.info("Marker genes for '%s' after a merge (%s): holding %.2f GB while they run",
                        column, dataset_id, need / 1024**3)
        what = working_copy.subject(dm, dataset_id, need, f"Marker genes for '{column}' after the merge")
        async with working_copy.reading(dm, dataset_id, need, what, alternative=MERGE_ALTERNATIVE) as read:
            try:
                # Markers may be recomputed on a merge: seconds, so in a worker thread.
                await read.run_with(held, _run)
            except HTTPException:
                raise  # raised before anything changed
            except Exception as exc:
                dm.evict(dataset_id)  # may hold a rename that was never saved
                raise HTTPException(status_code=500, detail=f"Could not save the rename: {exc!s}")
        if backed:
            await working_copy.reopen_backed(dm, dataset_id, adaptor)
        else:
            dm.saved_in_place(dataset_id, adaptor, output_path)
    return {"column": column, "old": body.old, "new": new}
