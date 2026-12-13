"""Marker gene endpoints."""

import asyncio
import logging

import math

import anndata as ad
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from scview.dependencies import get_dataset_manager
from scview.core.dataset_manager import DatasetManager
from scview.core import marker_specificity, sparse_markers
from scview.core.arrow_serializer import dataframe_to_arrow_ipc
from scview.core.obs_writes import dataset_edit
from scview.core import preflight, working_copy
from scview.core.large_mode import LargeDatasetError
from scview.core.marker_matrix import on_counts
from scview.core.ora_background import resolve_markers_key
from scview.core.pipeline import drop_enrichment_cache, note_skipped
from scview.core.uns_keys import markers_column, markers_key

logger = logging.getLogger(__name__)

router = APIRouter()

ARROW_CONTENT_TYPE = "application/vnd.apache.arrow.stream"

# The pipeline's limit too: every gene is kept per group, so a column with
# thousands of levels (barcodes, free text) would cost a lot to compute and store.
MAX_MARKER_GROUPS = 100

# No markers is an expected state (an unprocessed upload), not a client error: 200
# with an empty table and this reason, so opening a dataset logs no failed request.
NO_MARKERS = "No marker genes yet: run the pipeline or pick a column."
# The base columns of a marker table (``AnnDataAdaptor.get_markers``), for an empty one.
MARKER_COLUMNS = ("group", "gene", "logfoldchange", "pval", "pval_adj")


SKIPPED_REASON = "fewer than 2 cells: no test (their cells stay in every other group's rest)"


def _skipped_groups(adata, column: str) -> list[str]:
    """The groups the stored markers of ``column`` left out (``pipeline.note_skipped``)."""
    key = resolve_markers_key(adata.uns, column or "")
    rgg = adata.uns.get(key) if key else None
    params = rgg.get("params", {}) if isinstance(rgg, dict) else {}
    raw = params.get("skipped_groups") if isinstance(params, dict) else None
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    return [str(g) for g in list(raw)]


def _stale_default_column(adata) -> str:
    """The column of the default marker table when it was ranked on raw counts and that
    column is still there, else ""."""
    rgg = adata.uns.get("rank_genes_groups")
    if not isinstance(rgg, dict) or not on_counts(rgg, adata):
        return ""
    col = str((rgg.get("params") or {}).get("groupby") or "")
    return col if col in adata.obs.columns else ""


def _ranked_on(adata, column: str) -> str | None:
    """The matrix the stored markers of ``column`` were ranked on (``params["matrix"]``)."""
    key = resolve_markers_key(adata.uns, column or "")
    params = adata.uns[key].get("params") if key else None
    matrix = params.get("matrix") if isinstance(params, dict) else None
    return str(matrix) if matrix else None


def _no_markers(format: str, reason: str):
    """An empty marker table with ``reason``: JSON as the frontend's MarkersResponse
    (no groups) plus ``reason``; Arrow as an empty table, the reason in a header."""
    if format == "json":
        return {"groups": [], "markers": {}, "reason": reason}
    empty = pd.DataFrame({c: pd.Series(dtype=object if c in ("group", "gene") else float)
                          for c in MARKER_COLUMNS})
    return Response(content=dataframe_to_arrow_ipc(empty), media_type=ARROW_CONTENT_TYPE,
                    headers={"X-Scview-Reason": reason})


def _compute_markers(adata: ad.AnnData, column: str) -> dict:
    """Wilcoxon markers for every group of ``column``, as the pipeline computes them
    (by blocks of genes, ``core/rank_genes.py``: bit for bit scanpy's, with the
    specificity frame from the group means unless scanpy ran), on log-normalised values
    (``core/marker_matrix.py``: never the raw counts a CELLxGENE file keeps in .raw).

    Runs on a light AnnData sharing the dataset's matrix rather than on a copy of
    the whole dataset, and leaves the dataset's own obs column as it is.
    """
    from scview.core import marker_matrix, rank_genes

    if getattr(adata, "isbacked", False):
        adata = adata.to_memory()
    labels = adata.obs[column]
    # rank_genes_groups needs a categorical groupby; coerce bool / numeric /
    # object columns (e.g. predicted_doublet) the way the pipeline does.
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype(str).astype("category")
    work, matrix = marker_matrix.light(adata, column, labels)
    groups, skipped = sparse_markers.testable_groups(labels)
    rank_genes.rank_genes_groups(work, column, method="wilcoxon", pts=True, use_raw=False,
                                 specificity=True, groups=groups)
    rgg = work.uns["rank_genes_groups"]
    rgg["params"]["use_raw"] = matrix == marker_matrix.RAW_LOG  # what the ranking actually read
    rgg["params"]["matrix"] = matrix
    note_skipped(rgg, skipped)
    return rgg


def _compute_markers_large(adaptor, column: str) -> dict:
    """``_compute_markers`` for a large dataset: the same Wilcoxon test from the gene
    store (``core/sparse_markers.py``, equal to scanpy's), its specificity columns from
    the group means computed on the way; the matrix stays on disk."""
    from scview.core import large_mode, marker_matrix

    store = adaptor.gene_store()
    if store is None:
        large_mode.refuse("Marker genes for a new column",
                          (adaptor.large_info() or {}).get("gene_store_note")
                          or "the gene-major copy is not ready")
    adata = adaptor.adata
    labels = adata.obs[column]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype(str).astype("category")
    work = ad.AnnData(obs=pd.DataFrame({column: labels.values}, index=adata.obs_names),
                      var=pd.DataFrame(index=adata.var_names))
    if "log1p" in adata.uns:
        work.uns["log1p"] = adata.uns["log1p"]
    groups, skipped = sparse_markers.testable_groups(labels)
    sparse_markers.rank_genes_groups(work, column, store, method="wilcoxon", pts=True, groups=groups,
                                     use_raw=False, specificity=True, check_store=False)
    rgg = work.uns["rank_genes_groups"]
    rgg["params"]["use_raw"] = False
    rgg["params"]["matrix"] = marker_matrix.X_LOG  # a large dataset's X (core/large_layout.py)
    note_skipped(rgg, skipped)
    return rgg


def _compute_and_save(dm: DatasetManager, dataset_id: str, adaptor, column: str) -> None:
    """Compute ``column``'s markers into the dataset and save them with it (in memory:
    a backed dataset is read in first, inside the route's hold (``_markers_read_need``); a large one
    stays on disk, its markers from the gene store)."""
    large = adaptor.is_large
    adata = adaptor.adata if large else working_copy.in_memory(adaptor)
    if column not in adata.obs.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found in obs.")
    n_groups = adata.obs[column].nunique()
    if n_groups < 2:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{column}' has only one group; need at least two to compute markers.",
        )
    if n_groups > MAX_MARKER_GROUPS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Column '{column}' has {n_groups} groups; markers are computed "
                f"for at most {MAX_MARKER_GROUPS}."
            ),
        )
    try:
        key = markers_key(column)
        if large:  # specificity comes with them
            adata.uns[key] = _compute_markers_large(adaptor, column)
        else:
            adata.uns[key] = _compute_markers(adata, column)
        drop_enrichment_cache(adata, column)
        if not marker_specificity.has_specificity(adata.uns[key]):  # scanpy ran: best effort
            marker_specificity.attach(adata, adata.uns[key], column)
        keys = [key]
        default = adata.uns.get("rank_genes_groups")
        if (isinstance(default, dict) and (default.get("params") or {}).get("groupby") == column
                and on_counts(default, adata)):  # the default table, ranked on counts: replaced
            adata.uns["rank_genes_groups"] = adata.uns[key]
            keys.append("rank_genes_groups")
    except LargeDatasetError:
        raise
    except Exception as e:
        logger.error("On-demand marker computation failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Marker computation failed: {e!s}")
    try:
        dm.persist_uns(dataset_id, adaptor, keys)
    except Exception as e:  # still served from memory; recomputed after a reload
        logger.warning("Could not save markers for '%s': %s", column, e)


def _markers_need(adaptor, column: str) -> int:
    """Memory computing ``column``'s markers adds (``preflight.markers_need``); 0 when it
    cannot be estimated (an unknown column is refused by the computation itself)."""
    try:
        adata = adaptor.adata
        if column not in adata.obs.columns:
            return 0
        n_groups = min(int(adata.obs[column].nunique()), MAX_MARKER_GROUPS)
        return preflight.markers_need(adaptor, n_groups)
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # never block the markers on their estimate
        logger.warning("No memory estimate for markers of '%s': %s", column, e)
        return 0


def _markers_read_need(adaptor, column: str) -> tuple[int, int]:
    """All the memory computing ``column``'s markers adds: reading a backed dataset in
    (``working_copy.copy_bytes``; ``make_room`` only frees that room, it holds none) and
    the computation itself (``_markers_need``); and the first of those alone."""
    try:
        copy = max(0, working_copy.copy_bytes(adaptor))
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # never block the markers on their estimate
        logger.warning("No in-memory estimate for markers of '%s': %s", column, e)
        copy = 0
    return copy + _markers_need(adaptor, column), copy


# Said when reading a backed dataset in for markers is refused. Markers rank each gene over every
# cell: a file stored cell by cell gives a gene only by reading all of it, so a backed dataset is
# read in; large mode keeps a gene-major copy and ranks from it in blocks.
MARKERS_INSTEAD = ("In large mode (a pipeline run converts the dataset to it, after asking) marker "
                   "genes are ranked from a gene-by-gene copy on disk, without this read.")


def _specificity_target(adata, column: str) -> tuple[str, str] | None:
    """(uns key, obs column) of stored markers that lack their specificity columns:
    markers saved before they existed, or a file's own."""
    key = resolve_markers_key(adata.uns, column)
    if key is None:
        return None
    rgg = adata.uns[key]
    if not isinstance(rgg, dict) or marker_specificity.has_specificity(rgg):
        return None
    col = column or markers_column(key) or str(rgg.get("params", {}).get("groupby") or "")
    if not col or col not in adata.obs.columns:
        return None
    return key, col


def _attach_and_save(dm: DatasetManager, dataset_id: str, adaptor, key: str, column: str) -> None:
    adata = adaptor.adata
    rgg = adata.uns[key]
    if not marker_specificity.attach(adata, rgg, column):
        return
    # The default key is often the very same entry as the column's own.
    keys = [k for k in dict.fromkeys((key, markers_key(column), "rank_genes_groups"))
            if adata.uns.get(k) is rgg]
    try:
        dm.persist_uns(dataset_id, adaptor, keys)
    except Exception as e:  # still served from memory; recomputed after a reload
        logger.warning("Could not save marker specificity for '%s': %s", column, e)


async def ensure_specificity(dm: DatasetManager, dataset_id: str, adaptor, column: str = ""):
    """Give a column's stored markers their specificity columns, once: computed and
    saved with the markers, as on-demand markers are. Returns the current adaptor."""
    if _specificity_target(adaptor.adata, column) is None:
        return adaptor
    async with dataset_edit(dataset_id) as held:
        adaptor = await dm.get_or_load_dataset(dataset_id)
        if adaptor is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        target = _specificity_target(adaptor.adata, column)
        if target is not None:
            # Group means over the whole matrix: a second or so, in a worker thread.
            await held.run(_attach_and_save, dm, dataset_id, adaptor, *target)
    return adaptor


@router.get("/datasets/{dataset_id}/markers")
async def get_markers(
    dataset_id: str,
    groupby: str = Query(default="", description="Filter to a specific group"),
    groupby_column: str = Query(default="", description="Compute markers for this obs column"),
    format: str = Query(default="arrow", description="Response format: arrow or json"),
    n_genes: int = Query(default=100, ge=1, le=5000, description="Max genes per group"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return marker gene table from rank_genes_groups.

    If groupby_column is provided, returns that column's markers, computing and
    saving them the first time. ``groupby`` limits the table to one group.
    No markers stored and no column named (an unprocessed dataset), or an empty
    table, is 200 with no groups and a ``reason`` (Arrow: the ``X-Scview-Reason``
    header); 404 stays for a dataset or a ``groupby_column`` that does not exist.
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if not groupby_column:
        # The default table ranked on raw counts (core/marker_matrix.py) is computed again
        # for its own column, as a column's would be.
        groupby_column = _stale_default_column(adaptor.adata)

    # Markers for a specific obs column: stored ones, else computed once and stored
    # under the column's key (as the pipeline does), so the next visit is instant.
    if groupby_column:
        read_in = 0
        if not adaptor.has_markers(column=groupby_column):
            # Saving rewrites the dataset's file, so one edit at a time; a request
            # that waited here usually finds the markers already computed.
            async with dataset_edit(dataset_id) as held:
                adaptor = await dm.get_or_load_dataset(dataset_id)
                if adaptor is None:
                    raise HTTPException(status_code=404, detail="Dataset not found.")
                if not adaptor.has_markers(column=groupby_column):
                    need = copy = 0
                    if not adaptor.is_large:  # a large dataset is not read in
                        need, copy = await asyncio.to_thread(_markers_read_need, adaptor, groupby_column)
                    # Seconds to tens of seconds: in a worker thread, so the server
                    # keeps answering meanwhile. Its memory is held, a backed dataset's
                    # read-in included (a first open computes these beside the page's other
                    # requests; unheld, that read OOM-killed a 3 GB backend): a 507 when it
                    # cannot fit.
                    what = working_copy.subject(dm, dataset_id, need,
                                                f"Marker genes for '{groupby_column}'")
                    async with working_copy.reading(dm, dataset_id, need, what, read_in=copy,
                                                    instead=MARKERS_INSTEAD) as read:
                        if copy:
                            working_copy.settle_when_cut(dm, dataset_id, read)
                        await read.run_with(held, _compute_and_save, dm, dataset_id, adaptor,
                                            groupby_column)
                    read_in = copy
        if read_in:
            # Read in from its file for them: the copy stays for the next request only while
            # the working reserve stays free beside it (QA round 11: 4.9 of 6 GB left held,
            # copy number then refused).
            await dm.settle_read_in(dataset_id)
        adaptor = await ensure_specificity(dm, dataset_id, adaptor, groupby_column)
        df = adaptor.get_markers(
            groupby=groupby if groupby else None,
            column=groupby_column,
            n_genes=n_genes,
        )
    else:
        if not adaptor.has_markers():
            return _no_markers(format, NO_MARKERS)
        adaptor = await ensure_specificity(dm, dataset_id, adaptor)
        df = adaptor.get_markers(groupby=groupby if groupby else None, n_genes=n_genes)

    if df is None or df.empty:
        return _no_markers(format, f"No marker genes for group '{groupby}'." if groupby else NO_MARKERS)

    if format == "json":
        records = df.to_dict(orient="records")
        # Replace NaN/Inf with None so JSON serialization succeeds
        for rec in records:
            for key, val in rec.items():
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    rec[key] = None
        # Group by cluster/group to match frontend MarkersResponse shape
        groups = list(dict.fromkeys(r["group"] for r in records))
        markers_by_group = {g: [r for r in records if r["group"] == g] for g in groups}
        out = {"groups": groups, "markers": markers_by_group}
        matrix = _ranked_on(adaptor.adata, groupby_column)
        if matrix:
            out["matrix"] = matrix
        skipped = _skipped_groups(adaptor.adata, groupby_column)
        if skipped:
            out["skipped_groups"] = skipped
            out["skipped_reason"] = SKIPPED_REASON
        return out

    ipc_bytes = dataframe_to_arrow_ipc(df)
    skipped = _skipped_groups(adaptor.adata, groupby_column)
    headers = {"X-Scview-Skipped-Groups": str(len(skipped))} if skipped else None
    return Response(content=ipc_bytes, media_type=ARROW_CONTENT_TYPE, headers=headers)
