"""Expression / gene query endpoints."""

import asyncio
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from scview.dependencies import get_dataset_manager
from scview.core.dataset_manager import DatasetManager
from scview.core.arrow_serializer import expression_to_arrow_ipc
from scview.core import coexpression, density, donor_expression, heatmap_cells, working_copy
from scview.api.v1.embeddings import parse_dims

router = APIRouter()

ARROW_CONTENT_TYPE = "application/vnd.apache.arrow.stream"
# Seconds a co-expression request waits for other requests' reads to end before a 507.
COEXPRESSION_WAIT = 60


@router.get("/datasets/{dataset_id}/expression")
async def get_expression(
    dataset_id: str,
    genes: str = Query(default="", description="Comma-separated gene names"),
    layer: str = Query(default="", description="Expression layer key (e.g. raw, X, counts)"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return expression values for one or more genes as Arrow IPC."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    gene_list = [g.strip() for g in genes.split(",") if g.strip()]
    if not gene_list:
        raise HTTPException(status_code=400, detail="No genes specified.")

    layer_key = layer if layer else None
    try:
        # A backed dataset's genes are read from disk in a pass over the matrix (seconds):
        # off the event loop, which is the one worker's.
        expr = await asyncio.to_thread(adaptor.get_expression, gene_list, layer=layer_key)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Only include genes that were found in the selected layer
    try:
        layer_var = adaptor._var_names_for_layer(layer_key or adaptor.default_expression_layer())
    except KeyError:
        layer_var = adaptor.gene_names()
    found_genes = [g for g in gene_list if g in layer_var]

    if expr.shape[1] == 0:
        layer_label = layer if layer else adaptor.default_expression_layer()
        raise HTTPException(
            status_code=404,
            detail=f"None of the requested genes were found in layer '{layer_label}': {gene_list}. Try switching to a different expression layer.",
        )

    ipc_bytes = expression_to_arrow_ipc(expr, found_genes)
    return Response(content=ipc_bytes, media_type=ARROW_CONTENT_TYPE)


@router.get("/datasets/{dataset_id}/expression/violin")
async def get_expression_violin(
    dataset_id: str,
    gene: str = Query(..., description="Gene name"),
    groupby: str = Query(default="", description="Obs column to group by"),
    layer: str = Query(default="", description="Expression layer key (e.g. raw, X, counts)"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return expression values grouped by obs column for violin plot."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    # Use active clustering column as default if groupby not specified
    if not groupby:
        groupby = adaptor.active_clustering_column() or "leiden"

    layer_key = layer if layer else None
    try:
        # Reads a whole gene column (densified per group): off the event loop.
        result = await asyncio.to_thread(adaptor.get_expression_for_violin, gene, groupby, layer=layer_key)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if not result:
        layer_label = layer if layer else adaptor.default_expression_layer()
        raise HTTPException(
            status_code=404,
            detail=f"Gene '{gene}' not found in layer '{layer_label}'. Try switching to a different expression layer.",
        )

    return {"gene": gene, "groupby": groupby, "groups": result}


@router.get("/datasets/{dataset_id}/expression/per-donor")
async def get_expression_per_donor(
    dataset_id: str,
    gene: str = Query(..., description="Gene name"),
    groupby: str = Query(default="", description="Obs column to group by"),
    sample: str = Query(default="", description="Donor / sample column (default: detected)"),
    condition: str = Query(default="", description="Condition column to split each group by"),
    method: str = Query(default="mean", description="mean (log-normalised) or cpm (log2 CPM of summed counts)"),
    conditions: list[str] = Query(default=[], description="The two condition values to test (repeat)"),
    reference: str = Query(default="", description="The baseline of the two (default: the first)"),
    groups: list[str] = Query(default=[], description="Only these groups (repeat; default: all)"),
    all_cells: bool = Query(default=False, description="One group of every cell (no group column)"),
    layer: str = Query(default="", description="protein or protein_counts: a CITE-seq protein, not a gene"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """One pseudobulk value per donor (x condition) in each group, for a box +
    strip plot (core/donor_expression.py). No donor column: 200 with a message.
    ``conditions`` + ``reference`` pick the two levels the donor-level tests compare.
    ``all_cells``: the whole dataset as one group."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if not groupby and not all_cells:
        groupby = adaptor.active_clustering_column() or ""
    if not groupby and not all_cells:
        raise HTTPException(status_code=400, detail="No grouping column.")

    def _run() -> dict:
        return donor_expression.per_donor_expression(
            adaptor.adata, gene, None if all_cells else groupby, sample_key=sample or None,
            condition_key=condition or None, method=method,  # type: ignore[arg-type]
            conditions=conditions or None, reference=reference or None, groups=groups or None,
            layer=layer or None,
        )

    try:
        # A column of every cell, and the counts' row sums for CPM: off the loop.
        return await asyncio.to_thread(_run)
    except donor_expression.DonorExpressionError as exc:
        status = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc))


@router.get("/datasets/{dataset_id}/expression/by-group")
async def get_expression_by_group(
    dataset_id: str,
    genes: list[str] = Query(..., description="Gene names (repeat the parameter)"),
    groupby: str = Query(default="", description="Obs column to group by"),
    layer: str = Query(default="", description="Expression layer key (e.g. raw, X, counts)"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Mean expression (over all cells and over expressing cells only) and the
    fraction of expressing cells per group, with the layer's fixed colour range,
    for the marker dot plot and heatmap."""
    if len(genes) > 300:
        raise HTTPException(status_code=400, detail="At most 300 genes per request.")
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if not groupby:
        groupby = adaptor.active_clustering_column() or ""
    try:
        # Reads every cell's values for up to 300 genes: off the loop.
        result = await asyncio.to_thread(adaptor.expression_by_group, genes, groupby, layer=layer or None)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not result["genes"]:
        raise HTTPException(status_code=404, detail="None of the requested genes are in this layer.")
    return result


class ByGroupCellsBody(BaseModel):
    genes: list[str] = Field(..., min_length=1, max_length=300)
    groupby: str = ""
    layer: str = ""
    # A selection (lasso, gate, filter): unique row positions.
    cells: list[int] = Field(..., min_length=1)
    # False: only the selection's row (the groups are the GET's, cached by the client).
    include_groups: bool = True


@router.post("/datasets/{dataset_id}/expression/by-group")
async def post_expression_by_group(
    dataset_id: str,
    body: ByGroupCellsBody,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """The GET's per-group summary plus ``selection``: the same mean, mean over
    expressing cells and fraction over a set of cells (C035: the marker dot plot's
    and heatmap's "Selection" row). ``include_groups`` false returns only that row."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    cells = np.unique(np.asarray(body.cells, dtype=np.int64))
    n_obs = adaptor.adata.n_obs
    if cells[0] < 0 or cells[-1] >= n_obs:
        raise HTTPException(status_code=400, detail=f"Cell positions must be in 0..{n_obs - 1}.")
    groupby = body.groupby or adaptor.active_clustering_column() or ""
    layer = body.layer or None

    def _run() -> dict:
        selection = adaptor.expression_for_cells(body.genes, cells, layer=layer)
        if not body.include_groups:
            return {"groupby": groupby, "layer": selection["layer"],
                    "layer_label": adaptor.layer_label(selection["layer"]), "groups": [],
                    "genes": selection["genes"], "selection": selection}
        return {**adaptor.expression_by_group(body.genes, groupby, layer=layer), "selection": selection}

    try:
        # Reads every cell's values (or the selection's) for up to 300 genes: off the loop.
        result = await asyncio.to_thread(_run)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not result["genes"]:
        raise HTTPException(status_code=404, detail="None of the requested genes are in this layer.")
    return result


@router.get("/datasets/{dataset_id}/expression/heatmap-cells")
async def get_heatmap_cells(
    dataset_id: str,
    genes: str = Query(..., description="Comma-separated gene names (at most 100)"),
    groupby: str = Query(default="", description="Label column to group the cells by"),
    layer: str = Query(default="", description="Expression layer key (default: the dataset's)"),
    per_group: int = Query(default=200, ge=1, le=2000, description="Most cells sampled per group"),
    max_cells: int = Query(default=5000, ge=100, le=20000, description="Most cells in all"),
    seed: int = Query(default=0, ge=0, le=2**32 - 1),
    scale: Literal["zscore", "none"] = Query(default="zscore"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Per-cell values of a few genes in a seeded, stratified sample of cells,
    grouped in the column's stored order, for the marker heatmap's "Per cell"
    view (core/heatmap_cells.py). Arrow IPC: ``cell``, ``group``, one column per
    gene; genes, groups, cells sampled and in total per group, the scale and its
    range and the genes not found ride in the schema metadata (``scview``)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if not groupby:
        groupby = adaptor.active_clustering_column() or ""
    if groupby not in adaptor.adata.obs.columns:
        raise HTTPException(status_code=404, detail=f"Column '{groupby}' not found.")
    layer_key = layer or adaptor.default_expression_layer()
    try:
        var_names = adaptor._var_names_for_layer(layer_key)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def _run() -> bytes:
        result = heatmap_cells.heatmap_cells(
            adaptor._get_matrix_for_layer(layer_key), var_names, adaptor.adata.obs[groupby],
            genes.split(","), groupby=groupby, layer=layer_key, per_group=per_group,
            max_cells=max_cells, seed=seed, scale=scale,
            layer_range=adaptor.layer_scale_range(layer_key) if scale == "none" else None,
        )
        # What the values are ("Log-normalized (raw)", "Counts (raw)"), not just the key.
        result["meta"]["layer_label"] = adaptor.layer_label(layer_key)
        return heatmap_cells.to_arrow_ipc(result)

    try:
        # Reads a few thousand rows of the matrix (and the layer's range): off the loop.
        ipc_bytes = await asyncio.to_thread(_run)
    except heatmap_cells.HeatmapCellsError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    return Response(content=ipc_bytes, media_type=ARROW_CONTENT_TYPE)


@router.get("/datasets/{dataset_id}/expression/density")
async def get_expression_density(
    dataset_id: str,
    genes: str = Query(..., description="Comma-separated gene names (at most 9; joint density when more than one)"),
    embedding: str = Query(default="X_umap", description="obsm key of the embedding"),
    dims: str = Query(default="", description="Two 0-based columns as x,y (e.g. '2,3'); default the first two"),
    layer: str = Query(default="", description="Expression layer key (default: the dataset's)"),
    adjust: float = Query(default=1.0, ge=0.25, le=4.0, description="Bandwidth multiplier"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Expression-weighted kernel density of the genes on the embedding, one value
    per cell (core/density.py, Nebulosa-style); several genes give their joint
    density. Arrow IPC: one float32 column ``density``; the genes used and not
    found, the bandwidths and the cells expressing each gene ride in the schema
    metadata (``scview``). A large dataset reads the genes from its gene store."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    asked = [g for g in dict.fromkeys(g.strip() for g in genes.split(",")) if g]
    if not asked:
        raise HTTPException(status_code=400, detail="No genes specified.")
    if len(asked) > density.MAX_GENES:
        raise HTTPException(status_code=400, detail=f"At most {density.MAX_GENES} genes for a joint density.")
    try:
        coords = adaptor.get_embedding(embedding)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise HTTPException(status_code=400, detail=f"'{embedding}' has fewer than two dimensions.")
    idx = parse_dims(dims, coords.shape[1]) if dims else [0, 1]
    layer_key = layer or adaptor.default_expression_layer()
    try:
        present = set(adaptor._var_names_for_layer(layer_key))
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))
    found = [g for g in asked if g in present]
    missing = [g for g in asked if g not in present]
    if not found:
        raise HTTPException(
            status_code=404,
            detail=f"None of the genes are in layer '{layer_key}': {', '.join(missing[:10])}.")

    def _run() -> bytes:
        weights = adaptor.get_expression(found, layer=layer_key)
        values, facts = density.weighted_density(coords[:, idx], weights, adjust=adjust)
        meta = {
            "genes": found, "missing_genes": missing, "embedding": embedding, "dims": idx,
            "layer": layer_key, "joint": len(found) > 1, "n_cells": int(coords.shape[0]), **facts,
        }
        return density.to_arrow_ipc(values, meta)

    try:
        # Every cell's values of a few genes and a lattice convolution: off the loop.
        ipc_bytes = await asyncio.to_thread(_run)
    except density.DensityError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc))
    return Response(content=ipc_bytes, media_type=ARROW_CONTENT_TYPE)


class CoexpressionRequest(BaseModel):
    """A query gene, and the cells to correlate over: every cell, a selection
    (``indices``) or one group (``column`` = ``value``)."""

    gene: str = Field(min_length=1, max_length=200)
    method: Literal["pearson", "spearman"] = "pearson"
    indices: list[int] | None = None
    column: str | None = None
    value: str | None = None
    top_n: int = Field(default=coexpression.TOP_N, ge=1, le=coexpression.MAX_TOP_N)


@router.post("/datasets/{dataset_id}/expression/coexpression")
async def get_coexpression(
    dataset_id: str,
    body: CoexpressionRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """The genes most positively and most negatively correlated with ``gene``
    across the chosen cells, on the log-normalised expression the overlays use
    (core/coexpression.py), with the number of cells used and of genes skipped."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    adata = adaptor.adata
    if body.indices is not None and body.column:
        raise HTTPException(status_code=400, detail="Send a selection or a group, not both.")
    rows = None
    scope = "all cells"
    if body.indices is not None:
        rows = np.asarray(body.indices, dtype=np.int64)
        scope = "selection"
    elif body.column:
        if body.column not in adata.obs.columns:
            raise HTTPException(status_code=404, detail=f"Column '{body.column}' not found.")
        if body.value is None:
            raise HTTPException(status_code=400, detail="Name the group's value too.")
        rows = np.flatnonzero(adata.obs[body.column].astype(str).to_numpy() == body.value)
        scope = f"{body.column} = {body.value}"

    def _run() -> dict:
        return coexpression.coexpression(adata, body.gene, rows=rows, method=body.method,
                                         top_n=body.top_n)

    try:
        # The chosen cells' whole matrix, copied a few times (1.2 GB at 20,000 cells of a
        # 73,260-cell dataset): its room is held while it runs, off the loop.
        need = await asyncio.to_thread(coexpression.need_bytes, adata, None if rows is None else len(rows))
        what = working_copy.subject(dm, dataset_id, need, "Co-expression")
        async with working_copy.reading(dm, dataset_id, need, what, wait=COEXPRESSION_WAIT) as held:
            out = await held.run(_run)
    except coexpression.CoexpressionError as exc:
        status = 404 if "not found" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc))
    return {**out, "scope": scope}


@router.get("/datasets/{dataset_id}/genes")
async def list_genes(
    dataset_id: str,
    layer: str = Query(default="", description="Expression layer key (e.g. raw, X); empty: the default layer"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """The genes ``GET /expression`` finds in ``layer``: a client checks a name here
    first instead of asking for it and getting a 404."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if not layer:
        return {"genes": adaptor.gene_names()}
    try:
        return {"genes": adaptor._var_names_for_layer(layer), "layer": layer}
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/datasets/{dataset_id}/genes/search")
async def search_genes(
    dataset_id: str,
    q: str = Query(default="", description="Search prefix"),
    limit: int = Query(default=20, ge=1, le=100),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if not q:
        return {"query": q, "results": []}

    results = adaptor.search_genes(q, limit=limit)
    return {"query": q, "results": results}
