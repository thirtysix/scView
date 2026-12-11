"""Trajectory / pseudotime analysis endpoints – Phase 5.

Provides endpoints for discovering, retrieving, and visualising pseudotime
columns and gene expression along pseudotime, for computing diffusion
pseudotime and the PAGA group graph in-app (``core/trajectory.py``), and for
ranking the genes that change along a pseudotime (``core/pseudotime_genes.py``).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from scview.core import large_run, preflight
from scview.core import pseudotime_genes as ptg
from scview.core import activity, activity_registry, large_mode, uns_history, working_copy
from scview.core.dataset_manager import DatasetManager, DatasetMemoryError
from scview.core.obs_writes import uns_snapshot, write_derived
from scview.core.processing import run_exclusive
from scview.core.trajectory import (
    ROOT_CHOICE,
    TARGET_CHOICE,
    TrajectoryError,
    compute_dpt,
    compute_paga,
    dpt_need,
    graph_size,
    graph_size_of_file,
    graph_source,
    paga_need,
    potency_read_bytes,
    paga_view,
    public_params,
    read_params,
    read_runs,
    target_cells,
)
from scview.dependencies import get_dataset_manager

logger = logging.getLogger(__name__)

router = APIRouter()

# RNA velocity needs both (scVelo's names): in the modality store (core/velocity_input.py),
# or still in layers in a file that kept them.
VELOCITY_LAYERS = ("spliced", "unspliced")


def _light_or_memory(adaptor):
    """The dataset for PAGA and pseudotime: without its matrices when it is a large one
    (``large_run.read_light``; they need obs, obsp and uns alone), else the adaptor's own:
    in memory, or a backed one as it is (``run_exclusive(light=True)`` does not read it in;
    saved with ``write_derived``, its matrices copied, never read)."""
    if large_run.large_info(adaptor.h5ad_path) is not None:
        return large_run.read_light(adaptor.h5ad_path)
    return adaptor.adata


def _need(adaptor, need_of, root_checks: bool = False) -> int:
    """Bytes the work adds at its peak (``need_of``: ``trajectory.paga_need`` or ``dpt_need``
    of the graph's size). A large dataset is read without its matrices first, into a copy of
    its own: that read is part of the need. A pseudotime's root checks also read count rows
    of the tree's end groups when a PAGA graph is saved."""
    path = adaptor.h5ad_path
    if large_run.large_info(path) is not None:
        light = preflight.ChunkedShape.from_header(preflight.read_header(path, "h5ad")).other
        return int(light + need_of(graph_size_of_file(path)))
    g = graph_size(adaptor.adata)
    return int(need_of(g, potency_read_bytes(adaptor.adata)) if root_checks else need_of(g))


async def _run_held(dm: DatasetManager, dataset_id: str, kind: str, need_of, work):
    """``work`` with the dataset to itself (``run_exclusive``), the bytes it adds
    (``need_of(adaptor)``) reserved once the dataset is this request's: all of them, a 507
    before anything is done or dropped for a request that is refused. Held and listed in
    ``/activity`` until the work's thread has ended, also when the client has gone.
    QA round 13 (647,366 cells opened from disk): a pseudotime rose 1.7 GB over 100 s with
    nothing reserved and nothing said.

    Reserved after the lock, never before: a request that waits for a run or an edit on
    its dataset holds nothing and is not said to be running (a run's pre-step check
    counted the waiting request's bytes and waited for it in turn)."""
    held: list = []

    async def admit(adaptor) -> None:
        need = await asyncio.to_thread(need_of, adaptor)  # of the dataset as it is now
        what = working_copy.subject(dm, dataset_id, need, activity_registry.LABELS[kind])
        await dm.reserve(dataset_id, need, what=what, strict=True)
        held.append(dm.hold_read(dataset_id, need, what))
        held.append(activity_registry.enter(dataset_id, kind))
        logger.info("%s reserves %.0f MiB", what, need / 1024**2)

    def end() -> None:
        while held:
            held.pop()()

    return await run_exclusive(dm, dataset_id, work, light=True, on_end=end, admit=admit)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/datasets/{dataset_id}/trajectory")
async def list_pseudotime_columns(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """List available pseudotime columns from obs.

    Uses the adaptor's ``available_pseudotime_columns()`` which detects columns
    containing keywords like "pseudotime", "dpt_", "latent_time", "monocle".
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    from scview.core import velocity_input

    columns = adaptor.available_pseudotime_columns()
    adata = adaptor.adata
    runs = {c: public_params(adata, p) for c, p in (read_runs(adata) or {}).items() if c in adata.obs.columns}

    return {
        "dataset_id": dataset_id,
        "pseudotime_columns": columns,
        "n_columns": len(columns),
        # How the in-app column was computed (root group, graph, warnings, stale), if it was.
        "computed": public_params(adata, read_params(adata)),
        # Each root's own column (core/trajectory.root_column_name) with the same record.
        "runs": runs,
        # Spliced/unspliced counts are attached (Unified View > Velocity runs on them).
        "velocity_layers": velocity_input.has_store(dm.data_dir, dataset_id)
        or all(k in adata.layers for k in VELOCITY_LAYERS),
    }


# Before /trajectory/{column}, which would otherwise take "paga" as a column name.
@router.get("/datasets/{dataset_id}/trajectory/paga")
async def get_paga(
    dataset_id: str,
    embedding: str = Query(default="", description="obsm key to place the groups on"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """The saved PAGA graph (null when none), with each group's median position
    on ``embedding``, whether its grouping has changed since, and the group that
    holds the pseudotime root cell."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        view = await asyncio.to_thread(paga_view, adaptor.adata, embedding or None)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0]))
    return {"dataset_id": dataset_id, **view}


class PAGARequest(BaseModel):
    groupby: str  # obs column whose groups become the graph's nodes


@router.post("/datasets/{dataset_id}/trajectory/paga")
async def compute_paga_graph(
    dataset_id: str,
    body: PAGARequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Compute PAGA between the groups of one column on (a copy of) the
    neighbour graph and save it with the dataset: a uns record plus provenance."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if body.groupby not in adaptor.adata.obs.columns:
        raise HTTPException(status_code=404, detail=f"Column '{body.groupby}' not found.")
    try:
        graph_source(adaptor.adata)
    except TrajectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    del adaptor  # no hold on the cached copy through run_exclusive's reload

    def _run(adaptor):
        # In memory (run_exclusive reads a backed dataset in first), or a large dataset
        # without its matrices: PAGA reads the graph and obs alone.
        work = _light_or_memory(adaptor)
        before = uns_snapshot(work)
        record = compute_paga(work, body.groupby)
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        write_derived(work, output_path, adaptor.h5ad_path, before)
        return record

    try:
        # In a worker thread with the dataset to itself; then served from disk.
        record = await _run_held(dm, dataset_id, "paga", lambda a: _need(a, paga_need), _run)
    except (HTTPException, DatasetMemoryError):  # a 507 from reading a backed dataset in
        raise
    except TrajectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))  # raised before any change
    except Exception as exc:
        logger.error("PAGA failed for %s: %s", dataset_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"PAGA failed: {exc!s}")
    return {"dataset_id": dataset_id, **record}


class DPTRequest(BaseModel):
    # The start: a group (root_column = root_value; its most central cell) or one cell.
    root_column: str | None = Field(default=None, description="Obs column holding the start group")
    root_value: str | None = Field(default=None, description="The start group's value in root_column")
    root_cell: str | None = Field(default=None, max_length=512,
                                  description="One cell's name (obs name) to start from, instead of a group")
    # The state the process is followed to (optional; changes no value): the reply then says
    # whether the root reaches it, and advises no lineage subset that would be without it.
    target_column: str | None = Field(default=None, max_length=256, description=(
        "Obs column holding the target; root_column when left out"))
    target_value: str | None = Field(default=None, max_length=256, description=(
        "The state the process is followed to, a value of target_column: checked against the root's lineage"))


def _velocity_check(adaptor, data_dir, dataset_id: str):
    """The saved velocity run's arrows checked from a root group along the PAGA tree of its
    column (core/velocity_direction.py; nothing saved), for the pseudotime's root checks; None
    when there is no run, or its cells changed since."""
    from scview.core import velocity as vel

    if vel.saved(adaptor.adata) is None:
        return None

    def check(column: str, group: str):
        try:
            return vel.recheck(adaptor, data_dir, dataset_id, {"root": group, "group_by": column}, None)
        except vel.VelocityError:  # cells changed since the run, arrows missing: no verdict
            return None

    return check


@router.get("/datasets/{dataset_id}/trajectory/cell-name")
async def cell_name(
    dataset_id: str,
    index: int = Query(..., ge=0, description="The cell's row in the dataset (as the plots order cells)"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """The name of the cell at a row: a cell clicked on a plot, picked as a pseudotime root."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    names = adaptor.adata.obs_names
    if index >= len(names):
        raise HTTPException(status_code=404, detail=f"The dataset has {len(names):,} cells; no row {index}.")
    return {"dataset_id": dataset_id, "index": index, "name": str(names[index])}


@router.post("/datasets/{dataset_id}/trajectory/dpt")
async def compute_pseudotime(
    dataset_id: str,
    body: DPTRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Compute diffusion pseudotime rooted in one group or one cell, save it as an obs
    column of the dataset's derived file, and reload the dataset."""
    by_cell = body.root_cell is not None
    if by_cell == (body.root_column is not None or body.root_value is not None) or (
            not by_cell and (not body.root_column or body.root_value is None)):
        raise HTTPException(status_code=422, detail=ROOT_CHOICE)
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    adata = adaptor.adata
    # Cheap checks first, so a bad request costs no copy, write or reload.
    if by_cell:
        if body.root_cell not in adata.obs_names:
            raise HTTPException(status_code=404, detail=f"No cell is named '{body.root_cell}'.")
    else:
        if body.root_column not in adata.obs.columns:
            raise HTTPException(status_code=404, detail=f"Column '{body.root_column}' not found.")
        col = adata.obs[body.root_column]
        if not (col.astype(str).where(col.notna()) == body.root_value).any():
            raise HTTPException(
                status_code=400,
                detail=f"No cells have {body.root_column} = '{body.root_value}'.",
            )
        del col
    if body.target_column is not None or body.target_value is not None:
        column = body.target_column or (None if by_cell else body.root_column)
        if body.target_value is None or column is None:
            raise HTTPException(status_code=422, detail=TARGET_CHOICE)
        if column not in adata.obs.columns:
            raise HTTPException(status_code=404, detail=f"Column '{column}' not found.")
        try:
            target_cells(adata, column, body.target_value, None)
        except TrajectoryError as exc:  # no cell has the value: said with the closest values
            raise HTTPException(status_code=400, detail=str(exc))
    try:
        graph_source(adata)
    except TrajectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    del adaptor, adata  # no hold on the cached copy through run_exclusive's reload

    target = {"target_column": body.target_column, "target_value": body.target_value}

    def _run(adaptor):
        work = _light_or_memory(adaptor)  # as for PAGA: DPT reads the graph and obs alone
        output_path = str(dm.derived_h5ad_path(dataset_id, adaptor.h5ad_path))
        check = _velocity_check(adaptor, dm.data_dir, dataset_id)
        if large_run.large_info(adaptor.h5ad_path) is not None or getattr(work, "isbacked", False):
            # No matrix in hand: the file keeps its own, obs and uns are rewritten.
            before = uns_snapshot(work)
            params = compute_dpt(work, body.root_column, body.root_value, root_cell=body.root_cell,
                                 velocity_check=check, **target)
            write_derived(work, output_path, adaptor.h5ad_path, before)
            return params
        params = compute_dpt(work, body.root_column, body.root_value, root_cell=body.root_cell,
                             velocity_check=check, **target)
        # Write beside, then swap in: a backed dataset may be reading this path.
        partial = output_path + ".partial"
        uns_history.before_save(output_path, work)
        work.write_h5ad(partial, compression="gzip")
        os.replace(partial, output_path)
        return params

    try:
        # In a worker thread with the dataset to itself (busy, locked until the
        # thread ends even if the client goes away); then served from disk.
        params = await _run_held(dm, dataset_id, "pseudotime", lambda a: _need(a, dpt_need, True), _run)
    except (HTTPException, DatasetMemoryError):  # a 507 from reading a backed dataset in
        raise
    except TrajectoryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Pseudotime failed for %s: %s", dataset_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pseudotime failed: {exc!s}")
    return {"dataset_id": dataset_id, **{k: v for k, v in params.items() if k != "fingerprint"}}


@router.get("/datasets/{dataset_id}/trajectory/{column}")
async def get_pseudotime_values(
    dataset_id: str,
    column: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return pseudotime values for a specific column as a JSON array."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    available = adaptor.available_pseudotime_columns()
    if column not in available:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Column '{column}' is not a recognised pseudotime column.  "
                f"Available: {available}"
            ),
        )

    values = adaptor.adata.obs[column].values.astype(float)
    # Unreachable cells get inf (DPT, Monocle) and unassigned ones NaN: send null
    # for them rather than 0 / 1.8e308, which flattened the colour scale.
    finite = np.isfinite(values)
    if not finite.any():
        raise HTTPException(status_code=422, detail=f"Column '{column}' has no finite values.")

    return {
        "dataset_id": dataset_id,
        "column": column,
        "n_cells": int(len(values)),
        "values": [float(v) if ok else None for v, ok in zip(values, finite)],
        "min": float(values[finite].min()),
        "max": float(values[finite].max()),
    }


@router.get("/datasets/{dataset_id}/trajectory/{column}/genes")
async def get_expression_along_pseudotime(
    dataset_id: str,
    column: str,
    genes: str = Query(
        ...,
        description="Comma-separated list of gene names",
    ),
    n_bins: int = Query(
        default=100,
        ge=10,
        le=500,
        description="Most bins for the trend line: equal cell counts per bin (quantile bins), "
                    "at least 10 cells each",
    ),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return expression values along pseudotime for selected genes.

    For each gene the response includes:
    - raw (pseudotime, expression) pairs
    - binned mean expression for line-plot rendering, in bins of equal cell counts
      (as ``trend-genes`` bins), each at its median pseudotime

    Large datasets are sub-sampled to at most 5 000 points per gene for the
    raw scatter, while the binned values always cover the full dataset.
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    available = adaptor.available_pseudotime_columns()
    if column not in available:
        raise HTTPException(
            status_code=404,
            detail=f"Column '{column}' is not a recognised pseudotime column.",
        )

    gene_list = [g.strip() for g in genes.split(",") if g.strip()]
    if not gene_list:
        raise HTTPException(status_code=400, detail="At least one gene name is required.")

    if len(gene_list) > 10:
        raise HTTPException(
            status_code=400,
            detail="At most 10 genes can be queried at once.",
        )

    pseudotime = adaptor.adata.obs[column].values.astype(float)
    # Cells without a finite pseudotime are left out of the trends.
    finite = np.isfinite(pseudotime)
    if not finite.any():
        raise HTTPException(status_code=422, detail=f"Column '{column}' has no finite values.")
    pseudotime = pseudotime[finite]
    bin_of, bin_pt, bin_counts = ptg.equal_count_bins(pseudotime, n_bins)

    # The same expression layer as every other expression view (log-normalised
    # .raw when present), not X, which the pipeline leaves scaled.
    layer = adaptor.default_expression_layer()
    present = set(adaptor._var_names_for_layer(layer))
    results: dict[str, dict] = {}

    for gene in gene_list:
        if gene not in present:
            results[gene] = {"found": False}
            continue

        expr = adaptor.get_expression([gene], layer=layer)[:, 0].astype(float)[finite]

        # ---- Binned values: equal cell counts per bin, as the trend-genes ranking bins ----
        bin_sums = np.bincount(bin_of, weights=expr, minlength=len(bin_pt))
        bin_means = [float(v) for v in bin_sums / bin_counts]

        # ---- Sub-sampled raw scatter ----
        max_scatter = 5000
        n_cells = len(pseudotime)
        if n_cells > max_scatter:
            idx = np.random.choice(n_cells, max_scatter, replace=False)
            idx.sort()
            scatter_pt = pseudotime[idx].tolist()
            scatter_expr = expr[idx].tolist()
        else:
            scatter_pt = pseudotime.tolist()
            scatter_expr = expr.tolist()

        results[gene] = {
            "found": True,
            "scatter_pseudotime": scatter_pt,
            "scatter_expression": scatter_expr,
            "binned_pseudotime": bin_pt.tolist(),
            "binned_expression": bin_means,
            "binned_counts": bin_counts.astype(int).tolist(),
        }

    return {
        "dataset_id": dataset_id,
        "pseudotime_column": column,
        "n_bins": int(len(bin_pt)),
        "binning": ptg.BINNING,
        "genes": results,
    }


class TrendGenesRequest(BaseModel):
    n_top: int = Field(default=ptg.DEFAULT_TOP, ge=1, le=ptg.MAX_TOP)
    n_bins: int = Field(default=ptg.DEFAULT_BINS, ge=5, le=ptg.MAX_BINS)
    # Only the cells in these groups of this column (a branch: the groups on a PAGA path).
    groups_column: str | None = None
    groups: list[str] | None = Field(default=None, max_length=200)
    # trend: change along the cells used; branch_specific: higher on this branch (groups) than
    # on the other branches of the PAGA tree of groups_column (core/pseudotime_genes.branch_genes).
    rank_by: Literal["trend", "branch_specific"] = "trend"


@router.post("/datasets/{dataset_id}/trajectory/{column}/trend-genes")
async def rank_trend_genes(
    dataset_id: str,
    column: str,
    body: TrendGenesRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """The genes whose log-normalised expression changes most along the
    pseudotime ``column`` (spline F-test, core/pseudotime_genes.py), or with
    ``rank_by=branch_specific`` the genes higher on one branch than on the others,
    each with its binned trend. Changes nothing."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    large_mode.check(adaptor, "Genes along pseudotime",
                     "it fits every gene's values along the cells in memory")
    if column not in adaptor.available_pseudotime_columns():
        raise HTTPException(
            status_code=404,
            detail=f"Column '{column}' is not a recognised pseudotime column.",
        )
    adata = adaptor.adata

    def _run() -> dict:
        return ptg.trend_genes(adata, column, n_top=body.n_top, n_bins=body.n_bins,
                               groups_column=body.groups_column, groups=body.groups, rank_by=body.rank_by)

    try:
        # A backed dataset's tested cells are read: room for them held until the fit ends.
        if body.rank_by == "branch_specific":  # the whole tree's cells: at most every cell with a pseudotime
            idx, _ = ptg.cells_used(adata, column)
        else:
            idx, _ = ptg.cells_used(adata, column, body.groups_column, body.groups)
        try:
            need = await asyncio.to_thread(activity.scoring_bytes, adaptor, len(idx))
        except ValueError:  # nothing to test: trend_genes says so
            need = 0
        what = working_copy.subject(dm, dataset_id, need, "Genes along pseudotime")
        async with working_copy.reading(dm, dataset_id, need, what) as held:
            result = await held.run(_run)
    except ptg.TrendError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"dataset_id": dataset_id, **result}
