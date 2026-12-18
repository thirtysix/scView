"""Enrichment analysis endpoints – Phase 5.

Provides pre-computed enrichment retrieval and on-demand enrichment via
marker gene lists.  When gseapy is installed, full pathway enrichment is
performed; otherwise the endpoint returns the top marker genes as a
starting point.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from scview.config import Settings
from scview.core import de_results, gsea, msigdb_fetch
from scview.core import msigdb_species as ms
from scview.core import enrichment_network as network
from scview.core.custom_genesets import get_custom_store, is_custom_id
from scview.core.dataset_manager import DatasetManager
from scview.core.gene_filters import select_query_genes
from scview.core.marker_selection import ora_query_genes
from scview.core.geneset_sources import (
    dataset_gene_names,
    label_records,
    match_query_case,
    resolve_gene_sets,
    tag_records,
)
from scview.core.msigdb_loader import defaults_for, get_msigdb_loader
from scview.core.targeted_panel import enrichment_caution
from scview.core.ora_background import (
    cache_is_current,
    get_background_genes,
    resolve_markers_key,
    write_meta,
)
from scview.core.species import detect_species
from scview.core.uns_keys import enrichment_key
from scview.dependencies import get_dataset_manager, get_settings_dep

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class EnrichmentComputeRequest(BaseModel):
    """Body for the on-demand enrichment endpoint."""

    column: str = ""  # obs column whose markers to use (preferred)
    groupby: str = ""  # kept for backward compat — falls back if column is empty
    group: str
    n_genes: int = 100
    # Drop ribosomal/mitochondrial genes from the query. They dominate scRNA-seq
    # markers as an artifact and cross-react with every cell-type signature; see
    # core/gene_filters.py. Opt out for a ribosome-biology study.
    exclude_ribo_mito: bool = True
    gene_sets: list[str] = [
        "GO_Biological_Process_2025",
        "GO_Molecular_Function_2025",
        "GO_Cellular_Component_2025",
        "KEGG_2026",
        "MSigDB_Hallmark_2020",
        "Reactome_Pathways_2024",
    ]


class LocalEnrichmentRequest(BaseModel):
    """Body for the local MSigDB enrichment endpoint."""

    column: str = ""
    group: str
    n_genes: int = 100
    # See EnrichmentComputeRequest.exclude_ribo_mito.
    exclude_ribo_mito: bool = True
    # None: the defaults for the dataset's species (mouse: MH, M2, M5, M8).
    collections: list[str] | None = None


class EnrichmentNetworkRequest(LocalEnrichmentRequest):
    """Body for the enrichment-network endpoint.

    Extends the local enrichment request, so the network is built from exactly the
    result the compute-local endpoint would return for the same parameters.
    """

    fdr: float = network.DEFAULT_FDR
    metric: str = network.DEFAULT_METRIC
    min_similarity: float = network.DEFAULT_MIN_SIMILARITY
    resolution: float = network.DEFAULT_RESOLUTION
    seed: int = network.DEFAULT_SEED
    min_term_size: int = network.DEFAULT_MIN_TERM_SIZE
    max_term_size: int = network.DEFAULT_MAX_TERM_SIZE
    # The collapsed cluster view needs no edges, and there are tens of thousands of
    # them (10,379 for one CD14 Mono run). Callers rendering only clusters/nodes
    # should turn this off rather than pay for the payload.
    include_edges: bool = True


class EnrichmentResult(BaseModel):
    """A single enrichment hit."""

    term: str
    pvalue: float
    adjusted_pvalue: float
    overlap_count: int
    gene_count: int
    genes: list[str]
    collection: str = ""
    # A custom collection's name (MSigDB results leave it empty), and whether
    # the collection has been deleted since this result was computed.
    collection_name: str = ""
    collection_deleted: bool = False
    # The MSigDB collection's species (human | mouse); empty for a custom one.
    species: str = ""
    # The set's source: MSigDB's exactSource (R-HSA-/R-MMU- Reactome, WP... WikiPathways,
    # N... KEGG Medicus) and externalDetailsURL; empty when the set has none.
    source_id: str = ""
    source_url: str = ""


class EnrichmentResponse(BaseModel):
    """Full enrichment response."""

    group: str
    groupby: str
    n_genes_used: int
    results: list[EnrichmentResult]
    source: str  # "gseapy" | "precomputed" | "marker_list" | "msigdb_local"
    # Set when the gene sets (human symbols) may not fit the dataset's species.
    warning: str = ""
    panel_caution: str | None = None  # a targeted panel biases enrichment (core/targeted_panel.py)
    # The collections used, and the dataset's species (human | mouse | unknown).
    collections: list[str] = []
    species: str = ""


# Far above any genome; caps the request body, not a real list.
MAX_GENE_LIST = 100_000


class GeneListEnrichmentRequest(BaseModel):
    """Body for ORA on explicit gene lists (a DE result's significant genes)."""

    up: list[str] = Field(default=[], max_length=MAX_GENE_LIST)
    down: list[str] = Field(default=[], max_length=MAX_GENE_LIST)
    # The genes that were tested, i.e. the universe both lists were drawn from.
    background: list[str] = Field(min_length=1, max_length=MAX_GENE_LIST)
    collections: list[str] | None = None  # None: the dataset species' defaults
    # See EnrichmentComputeRequest.exclude_ribo_mito (query only, never the background).
    exclude_ribo_mito: bool = True
    # Most significant terms returned per list. A 500-gene DE list overlaps ~8,000
    # terms of the default collections (Kang CD14 Mono STIM vs CTRL: 4.5 MB of
    # JSON); past the first thousand they are 1-gene overlaps with p near 1.
    max_terms: int = Field(default=1000, ge=1, le=20_000)


class GeneListSide(BaseModel):
    """ORA of one list: how many genes went in, and the enriched terms."""

    n_genes_requested: int
    n_genes_used: int  # in the background and not filtered out
    n_excluded_ribo_mito: int
    n_terms: int  # terms sharing a gene with the list; ``results`` keeps the top max_terms
    n_significant: int  # of n_terms, adjusted p < 0.05
    results: list[EnrichmentResult]


class GeneListEnrichmentResponse(BaseModel):
    background_n: int  # tested genes the dataset measures
    collections: list[str]
    exclude_ribo_mito: bool
    up: GeneListSide
    down: GeneListSide
    source: str = "msigdb_local"
    warning: str = ""  # e.g. a mouse dataset against human gene sets
    species: str = ""  # the dataset's
    panel_caution: str | None = None


class GseaGene(BaseModel):
    """One gene of a DE result: GSEA ranks by ``score`` when every gene has one."""

    gene: str
    logfoldchange: float | None = None
    pval: float | None = None
    score: float | None = None


class GseaRequest(BaseModel):
    """Body for preranked GSEA: a DE result, or a marker group."""

    # A DE result by the id its response carried (core/de_results.py) ...
    de_result_id: str = ""
    # ... or its genes: every gene the DE tested (core/gsea.py says how they are
    # ranked); a whole transcriptome does not fit the request size cap ...
    genes: list[GseaGene] = Field(default=[], max_length=MAX_GENE_LIST)
    # ... or a marker group of an obs column, ranked by scanpy's score.
    column: str = ""
    group: str = ""
    rank_by: Literal["auto", "score", "signed_p"] = "auto"
    # A stored DE result's linear result (every DE), or the bend of a trend that tested one
    # (/de/trend with trend="linear+quadratic"): positive NES = the set peaks at the middle levels.
    ranking: Literal["linear", "bend"] = "linear"
    collections: list[str] | None = None  # None: the dataset species' defaults
    # Left out of the ranking altogether (see EnrichmentComputeRequest.exclude_ribo_mito).
    exclude_ribo_mito: bool = True
    min_size: int = Field(default=gsea.MIN_SIZE, ge=5, le=500)
    max_size: int = Field(default=gsea.MAX_SIZE, ge=15, le=2000)
    # None: as many as the cost budget allows (core/gsea.py permutations_for).
    permutations: int | None = Field(default=None, ge=gsea.MIN_PERMUTATIONS, le=gsea.MAX_PERMUTATIONS)
    seed: int = 123
    # Terms returned per direction, most significant first.
    max_terms: int = Field(default=500, ge=1, le=20_000)


class GseaTerm(BaseModel):
    term: str
    es: float
    nes: float  # > 0: the set's genes sit at the top of the ranking
    pvalue: float  # nominal, from permutations; 0 means below 1/permutations
    fdr: float  # GSEA's FDR q-value
    set_size: int  # the set's genes in the ranking
    leading_edge: list[str]
    collection: str = ""
    collection_name: str = ""
    collection_deleted: bool = False
    species: str = ""
    source_id: str = ""  # as EnrichmentResult
    source_url: str = ""


class GseaSide(BaseModel):
    n_terms: int
    n_significant: int  # FDR < 0.05
    results: list[GseaTerm]


class GseaResponse(BaseModel):
    panel_caution: str | None = None
    rank_metric: str  # wilcoxon_score | signed_log10_p | marker_score | bend_stat ...
    rank_metric_label: str
    ranking: str = "linear"  # linear | bend (GseaRequest.ranking)
    n_genes_ranked: int
    n_excluded_ribo_mito: int
    n_sets_tested: int
    permutations: int
    min_size: int
    max_size: int
    collections: list[str]
    exclude_ribo_mito: bool
    up: GseaSide  # NES > 0
    down: GseaSide  # NES < 0
    seconds: float  # compute time of the run (0 when served from the cache)
    cached: bool = False
    column: str = ""
    group: str = ""
    warning: str = ""
    species: str = ""  # the dataset's
    # A stored DE result's detection prefilter (core/de_prefilter.py): the
    # ranking holds only the genes that DE tested.
    de_min_pct: float | None = None
    de_n_genes_skipped: int | None = None
    # A stored DE result's test: wilcoxon | t-test | logreg | pseudobulk.
    de_method: str | None = None
    # The run in the dataset's results store (GET /results/{id}); None when not stored.
    result_id: str | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/datasets/{dataset_id}/enrichment")
async def get_enrichment(
    dataset_id: str,
    group: str = Query(default="", description="Specific group to retrieve"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return pre-computed enrichment results from adata.uns if available."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    adata = adaptor.adata

    # Check for pre-computed enrichment stored in adata.uns
    enrichment_key = "enrichment_results"
    if enrichment_key not in adata.uns:
        # Also check common alternative keys
        alt_keys = ["enrich_results", "pathway_enrichment", "gsea_results"]
        found_key = None
        for k in alt_keys:
            if k in adata.uns:
                found_key = k
                break

        if found_key is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No pre-computed enrichment results found.  "
                    "Use the POST /enrichment/compute endpoint to run enrichment analysis."
                ),
            )
        enrichment_key = found_key

    raw = adata.uns[enrichment_key]

    # Try to parse into our response format
    results = _parse_precomputed_enrichment(raw, group)

    return {
        "dataset_id": dataset_id,
        "source": "precomputed",
        "enrichment_key": enrichment_key,
        "results": results,
    }


@router.get("/enrichment/msigdb-collections")
async def get_msigdb_collections(
    dataset_id: str = Query(default="", description="List the collections for this dataset's species"),
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """Return available MSigDB collections with hierarchical structure.

    With ``dataset_id`` of a mouse dataset: the mouse collections first (and the
    defaults), the human ones after them; the first such request starts fetching
    the mouse collections in the background (``mouse_download`` says how it goes).
    Without it, or for a human dataset: the human collections, as always.
    """
    species = "unknown"
    if dataset_id:
        adaptor = await dm.get_or_load_dataset(dataset_id)
        if adaptor is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        species = await asyncio.to_thread(ms.dataset_species, adaptor.adata)
    defaults = defaults_for(species)
    loader = get_msigdb_loader(settings.MSIGDB_DIR)
    if loader is None:
        return {"collections": [], "hierarchy": [], "defaults": defaults, "species": species}

    out: dict[str, Any] = {"species": species, "defaults": defaults}
    if species == "mouse":
        if settings.MSIGDB_AUTO_DOWNLOAD:
            msigdb_fetch.start_mouse_download(loader.dir)
        out["mouse_download"] = msigdb_fetch.mouse_status(loader.dir, settings.MSIGDB_AUTO_DOWNLOAD)

    def listing() -> dict[str, Any]:  # reads every collection on disk: off the loop
        return {"collections": loader.available_collections(species),
                "hierarchy": loader.available_collections_hierarchical(species)}

    return {**await asyncio.to_thread(listing), **out}


@router.get("/datasets/{dataset_id}/enrichment/columns")
async def list_enrichment_columns(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """List obs columns available for enrichment (marker columns + all categorical)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    marker_cols = adaptor.marker_columns()

    # Also return all categorical obs columns (for enrichment even without markers)
    categorical_columns: list[str] = []
    for col_name in adaptor.adata.obs.columns:
        dtype = adaptor.adata.obs[col_name].dtype
        if hasattr(dtype, "name") and dtype.name == "category":
            categorical_columns.append(col_name)
        elif dtype == "object":
            categorical_columns.append(col_name)
        elif str(dtype).startswith("int"):
            n_unique = adaptor.adata.obs[col_name].nunique()
            if n_unique <= 100:
                categorical_columns.append(col_name)

    return {
        "dataset_id": dataset_id,
        "columns": marker_cols,
        "categorical_columns": categorical_columns,
    }


@router.get("/datasets/{dataset_id}/enrichment/groups")
async def list_enrichment_groups(
    dataset_id: str,
    column: str = Query(default="", description="Obs column to get groups for"),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """List groups for which markers are available (for enrichment analysis)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    # The column's own markers, or scanpy's bare key when its groupby matches.
    uns_key = resolve_markers_key(adaptor.adata.uns, column)
    if uns_key is None:
        if column:
            raise HTTPException(status_code=404, detail=f"No markers for column '{column}'.")
        raise HTTPException(
            status_code=404,
            detail="No marker genes found. Run sc.tl.rank_genes_groups first.",
        )

    rgg = adaptor.adata.uns[uns_key]
    groups: list[str] = []
    if hasattr(rgg["names"].dtype, "names") and rgg["names"].dtype.names:
        groups = list(rgg["names"].dtype.names)

    # Check which groups have pre-computed enrichment that is still servable.
    # A payload predating the background fix is reported as not computed, since
    # requesting it will recompute rather than return the cached result.
    col_name = column or rgg.get("params", {}).get("groupby", "")
    enrichment_computed = {
        g: (
            enrichment_key(col_name, g) in adaptor.adata.uns
            and cache_is_current(adaptor.adata, col_name, g)
        )
        for g in groups
    }

    return {
        "dataset_id": dataset_id,
        "column": col_name,
        "groups": groups,
        "enrichment_computed": enrichment_computed,
    }


@router.post("/datasets/{dataset_id}/enrichment/network")
async def enrichment_network(
    dataset_id: str,
    body: EnrichmentNetworkRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """Collapse an enrichment result into a term-similarity network.

    Significant terms become nodes, gene overlap becomes edges, and Leiden groups
    the redundant terms into communities, so a few hundred near-duplicate GO terms
    read as a handful of programs instead of a top-N list of rephrasings.

    Delegates to compute-local for the enrichment itself, so the network always
    reflects exactly what the table would show for the same parameters.
    """
    enrichment = await compute_enrichment_local(
        dataset_id,
        LocalEnrichmentRequest(
            column=body.column,
            group=body.group,
            n_genes=body.n_genes,
            collections=body.collections,
            exclude_ribo_mito=body.exclude_ribo_mito,
        ),
        dm=dm,
        settings=settings,
    )

    try:
        # Leiden over the term-similarity graph: off the event loop too.
        graph = await asyncio.to_thread(
            lambda: network.build_network(
                [r.model_dump() for r in enrichment.results],
                fdr=body.fdr,
                metric=body.metric,
                min_similarity=body.min_similarity,
                resolution=body.resolution,
                seed=body.seed,
                min_term_size=body.min_term_size,
                max_term_size=body.max_term_size,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    n_edges = len(graph["edges"])
    if not body.include_edges:
        graph["edges"] = []

    return {
        "dataset_id": dataset_id,
        "group": enrichment.group,
        "groupby": enrichment.groupby,
        "n_genes_used": enrichment.n_genes_used,
        "warning": enrichment.warning,
        "n_significant": graph["n_terms"],
        "n_edges": n_edges,
        **graph,
    }


@router.post("/datasets/{dataset_id}/enrichment/compute-local")
async def compute_enrichment_local(
    dataset_id: str,
    body: LocalEnrichmentRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """Compute enrichment using local MSigDB subcategory files and custom collections.

    Uses the top N marker genes for the specified group and runs them through
    gseapy.enrich() with gene sets loaded from local MSigDB JSON files and/or
    the user's custom collections (ids starting "custom-").
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    # The background genes and gseapy take seconds: in a worker thread, so the
    # server keeps answering meanwhile.
    return await asyncio.to_thread(_compute_local, dataset_id, adaptor, body, settings)


def _compute_local(
    dataset_id: str, adaptor, body: LocalEnrichmentRequest, settings: Settings
) -> EnrichmentResponse:
    loader = get_msigdb_loader(settings.MSIGDB_DIR)
    store = get_custom_store(settings.DATA_DIR)
    # Custom collections need no MSigDB, so only an MSigDB-only request fails here.
    species = ms.dataset_species(adaptor.adata)
    collections = ms.resolve(body.collections, species)
    if loader is None and not any(is_custom_id(c) for c in collections):
        raise HTTPException(status_code=500, detail="MSigDB directory not configured.")
    _require_msigdb(collections, settings)
    warning = ms.warning(species, collections)

    col = body.column
    if not col:
        if not adaptor.has_markers():
            raise HTTPException(
                status_code=404,
                detail="No marker genes available. Run differential expression first.",
            )
    else:
        if not adaptor.has_markers(column=col) and not adaptor.has_markers():
            raise HTTPException(
                status_code=404,
                detail=f"No marker genes available for column '{col}'.",
            )

    # Check for cached result. Payloads without a current provenance sidecar were
    # computed against gseapy's implicit universe and are recomputed rather than served.
    if col:
        cached_key = enrichment_key(col, body.group)
        if cached_key in adaptor.adata.uns and cache_is_current(
            adaptor.adata,
            col,
            body.group,
            n_genes=body.n_genes,
            collections=collections,
            exclude_ribo_mito=body.exclude_ribo_mito,
        ):
            cached = adaptor.adata.uns[cached_key]
            if isinstance(cached, str):
                cached = json.loads(cached)
            normalized = [_normalize_gseapy_record(r) for r in cached] if cached else []
            # A custom collection deleted since then is shown as deleted.
            results = [EnrichmentResult(**r) for r in label_records(normalized, store, loader)]
            return EnrichmentResponse(
                group=body.group,
                groupby=col,
                n_genes_used=0,
                results=results,
                source="precomputed",
                warning=warning,
                collections=collections,
                species=species,
                panel_caution=enrichment_caution(adaptor.adata),
            )

    # Existence check. n_genes must be passed through: get_markers defaults to 100,
    # which previously capped this endpoint no matter what the caller asked for.
    df = adaptor.get_markers(
        groupby=body.group, column=col if col else None, n_genes=body.n_genes
    )
    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No marker genes found for group '{body.group}'.",
        )

    # The background is the full ranked marker list (every gene the test saw). The
    # query is marker_selection's choice (genes in >= 20% of the group, adjusted
    # p < 0.05, up by fold change, ribosomal/mitochondrial genes left out), not the
    # top of the wilcoxon score order, which leads with broadly abundant transcripts.
    background = get_background_genes(adaptor.adata, col, body.group)
    top_genes = ora_query_genes(
        adaptor.adata, col or "", body.group, body.n_genes,
        exclude_ribo_mito=body.exclude_ribo_mito,
    )

    try:
        all_results = _ora_records(top_genes, background, collections, loader, store, species=species)

        # Cache the result
        if col:
            cache_key = enrichment_key(col, body.group)
            adaptor.adata.uns[cache_key] = json.dumps(all_results)
            write_meta(
                adaptor.adata,
                col,
                body.group,
                background_n=len(background) if background else None,
                n_genes=body.n_genes,
                collections=collections,
                exclude_ribo_mito=body.exclude_ribo_mito,
            )

        return EnrichmentResponse(
            group=body.group,
            groupby=col,
            n_genes_used=len(top_genes),
            results=[EnrichmentResult(**r) for r in label_records(all_results, store, loader)],
            source="msigdb_local",
            warning=warning,
            collections=collections,
            species=species,
            panel_caution=enrichment_caution(adaptor.adata),
        )

    except ImportError:
        raise HTTPException(
            status_code=500, detail="gseapy is required for enrichment analysis."
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Local enrichment failed for dataset %s group %s: %s",
            dataset_id, body.group, e,
        )
        raise HTTPException(status_code=500, detail=f"Enrichment analysis failed: {e!s}")


@router.post("/datasets/{dataset_id}/enrichment/compute")
async def compute_enrichment(
    dataset_id: str,
    body: EnrichmentComputeRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Compute enrichment for a specific cluster / group.

    Uses the top N marker genes for the specified group and runs them through
    gseapy.enrich() when available.  Falls back to returning the raw marker
    gene list if gseapy is not installed.
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    # As compute-local: off the event loop.
    return await asyncio.to_thread(_compute, dataset_id, adaptor, body)


def _compute(dataset_id: str, adaptor, body: EnrichmentComputeRequest) -> EnrichmentResponse:
    # The Enrichr libraries are human gene symbols.
    warning = ms.warning(detect_species(adaptor.adata).species, human_library=True)
    # Resolve which obs column's markers to use
    col = body.column or body.groupby
    if not col:
        # Fall back to whatever markers are available
        if not adaptor.has_markers():
            raise HTTPException(
                status_code=404,
                detail="No marker genes available. Run differential expression first.",
            )
    else:
        if not adaptor.has_markers(column=col) and not adaptor.has_markers():
            raise HTTPException(
                status_code=404,
                detail=f"No marker genes available for column '{col}'.",
            )

    # Check for cached enrichment result. Payloads without a current provenance
    # sidecar predate the background fix and are recomputed rather than served.
    if col:
        cached_key = enrichment_key(col, body.group)
        if cached_key in adaptor.adata.uns and cache_is_current(
            adaptor.adata,
            col,
            body.group,
            n_genes=body.n_genes,
            collections=body.gene_sets,
            exclude_ribo_mito=body.exclude_ribo_mito,
        ):
            cached = adaptor.adata.uns[cached_key]
            # uns values may be JSON strings (h5ad-safe) or already parsed lists
            if isinstance(cached, str):
                cached = json.loads(cached)
            normalized = [_normalize_gseapy_record(r) for r in cached] if cached else []
            results = [EnrichmentResult(**r) for r in normalized]
            return EnrichmentResponse(
                group=body.group,
                groupby=col,
                n_genes_used=0,
                results=results,
                source="precomputed",
                warning=warning,
                panel_caution=enrichment_caution(adaptor.adata),
            )

    # Existence check; see compute-local above for the query/background split.
    df = adaptor.get_markers(
        groupby=body.group, column=col if col else None, n_genes=body.n_genes
    )
    if df is None or df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No marker genes found for group '{body.group}'.",
        )

    # Attempt gseapy enrichment
    try:
        import gseapy as gp

        background = get_background_genes(adaptor.adata, col, body.group)
        top_genes = ora_query_genes(
            adaptor.adata, col or "", body.group, body.n_genes,
            exclude_ribo_mito=body.exclude_ribo_mito,
        )

        enr = gp.enrich(
            gene_list=top_genes,
            gene_sets=body.gene_sets,
            background=background,
            outdir=None,
            no_plot=True,
            cutoff=0.5,
        )

        results: list[dict[str, Any]] = []
        if enr.results is not None and not enr.results.empty:
            for _, row in enr.results.iterrows():
                results.append(_normalize_gseapy_record(row.to_dict()))

        # Cache the result for future lookups
        if col:
            cache_key = enrichment_key(col, body.group)
            adaptor.adata.uns[cache_key] = json.dumps(results)
            write_meta(
                adaptor.adata,
                col,
                body.group,
                background_n=len(background) if background else None,
                n_genes=body.n_genes,
                collections=body.gene_sets,
                exclude_ribo_mito=body.exclude_ribo_mito,
            )

        return EnrichmentResponse(
            group=body.group,
            groupby=col or body.groupby,
            n_genes_used=len(top_genes),
            results=[EnrichmentResult(**r) for r in results],
            source="gseapy",
            warning=warning,
            panel_caution=enrichment_caution(adaptor.adata),
        )

    except ImportError:
        logger.info(
            "gseapy not installed; returning marker gene list for group '%s'",
            body.group,
        )

        # Fallback: return the marker genes themselves as pseudo-enrichment
        marker_results = []
        for _, row in df.head(body.n_genes).iterrows():
            pval = float(row.get("pval", 1.0))
            pval_adj = float(row.get("pval_adj", 1.0))

            # Handle NaN values
            if np.isnan(pval):
                pval = 1.0
            if np.isnan(pval_adj):
                pval_adj = 1.0

            marker_results.append(
                EnrichmentResult(
                    term=str(row["gene"]),
                    pvalue=pval,
                    adjusted_pvalue=pval_adj,
                    overlap_count=1,
                    gene_count=1,
                    genes=[str(row["gene"])],
                )
            )

        return EnrichmentResponse(
            group=body.group,
            groupby=body.groupby,
            n_genes_used=len(top_genes),
            results=marker_results,
            source="marker_list",
            warning=warning,
            panel_caution=enrichment_caution(adaptor.adata),
        )

    except Exception as e:
        logger.error("Enrichment failed for dataset %s group %s: %s", dataset_id, body.group, e)
        raise HTTPException(status_code=500, detail=f"Enrichment analysis failed: {e!s}")


@router.post(
    "/datasets/{dataset_id}/enrichment/gene-lists",
    response_model=GeneListEnrichmentResponse,
)
async def compute_enrichment_gene_lists(
    dataset_id: str,
    body: GeneListEnrichmentRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
) -> GeneListEnrichmentResponse:
    """Over-representation of explicit gene lists, e.g. a DE result's up and down genes.

    ``background`` is the set the lists were drawn from (the genes the DE tested),
    so the hypergeometric test asks "more of this set than chance among the tested
    genes", not among every gene MSigDB names. Each list is tested on its own:
    pooling up and down would mix two programs into one weaker one.
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    # Two gseapy runs over the selected collections: off the event loop.
    return await asyncio.to_thread(_compute_gene_lists, dataset_id, adaptor, body, settings)


def _compute_gene_lists(
    dataset_id: str, adaptor, body: GeneListEnrichmentRequest, settings: Settings
) -> GeneListEnrichmentResponse:
    loader = get_msigdb_loader(settings.MSIGDB_DIR)
    store = get_custom_store(settings.DATA_DIR)
    species = ms.dataset_species(adaptor.adata)
    collections = ms.resolve(body.collections, species)
    if loader is None and not any(is_custom_id(c) for c in collections):
        raise HTTPException(status_code=500, detail="MSigDB directory not configured.")
    _require_msigdb(collections, settings)

    # Only genes this dataset measures: a list from another dataset (or a typo)
    # must not widen the universe the test is conditioned on.
    measured = dataset_gene_names(adaptor)
    background = [g for g in dict.fromkeys(body.background) if g in measured]
    if not background:
        raise HTTPException(
            status_code=400, detail="None of the background genes are in this dataset."
        )
    universe = set(background)

    def side(genes: list[str]) -> GeneListSide:
        # A query gene outside the universe would break the hypergeometric test.
        query = [g for g in dict.fromkeys(genes) if g in universe]
        kept = select_query_genes(query, len(query), exclude_ribo_mito=body.exclude_ribo_mito)
        records = (_ora_records(kept, background, collections, loader, store, species=species)
                   if kept else [])
        top = records[: body.max_terms]  # already most significant first
        return GeneListSide(
            n_genes_requested=len(genes),
            n_genes_used=len(kept),
            n_excluded_ribo_mito=len(query) - len(kept),
            n_terms=len(records),
            n_significant=sum(r.get("adjusted_pvalue", 1.0) < 0.05 for r in records),
            results=[EnrichmentResult(**r) for r in label_records(top, store, loader)],
        )

    try:
        up, down = side(body.up), side(body.down)
    except ImportError:
        raise HTTPException(status_code=500, detail="gseapy is required for enrichment analysis.")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Gene-list enrichment failed for dataset %s: %s", dataset_id, e)
        raise HTTPException(status_code=500, detail=f"Enrichment analysis failed: {e!s}")

    return GeneListEnrichmentResponse(
        background_n=len(background),
        collections=collections,
        exclude_ribo_mito=body.exclude_ribo_mito,
        up=up,
        down=down,
        warning=ms.warning(species, collections),
        species=species,
        panel_caution=enrichment_caution(adaptor.adata),
    )


@router.post("/datasets/{dataset_id}/enrichment/gsea", response_model=GseaResponse)
async def compute_gsea(
    dataset_id: str,
    body: GseaRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
) -> GseaResponse:
    """Preranked GSEA of a DE result (``de_result_id``, or its ``genes``) or a marker
    group (``column`` + ``group``) against the chosen collections: NES, nominal p, FDR and the
    leading-edge genes of each set. The same ranking and parameters again are
    served from a cache."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    # Seconds to tens of seconds of permutations: in a worker thread (gseapy's
    # Rust core releases the GIL), so the server keeps answering meanwhile.
    return await asyncio.to_thread(_compute_gsea, dataset_id, adaptor, body, settings)


BEND_NEEDS_TREND = (
    "Ranking by bend needs a DE trend result that tested a bend: run Ordered (trend) with "
    "'Also test a bend' (trend=\"linear+quadratic\"), then GSEA on that result."
)


def _gsea_ranking(dataset_id: str, adaptor, body: GseaRequest) -> gsea.Ranking:
    sources = sum(bool(x) for x in (body.de_result_id, body.genes, body.group))
    if sources != 1:
        raise HTTPException(
            status_code=400, detail="Send one of: a DE result's id, its genes, or a marker group."
        )
    if body.ranking == "bend" and not body.de_result_id:
        raise HTTPException(status_code=422, detail=BEND_NEEDS_TREND)
    try:
        if body.de_result_id:
            stored = de_results.recall(dataset_id, body.de_result_id)
            if stored is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"The server no longer holds this DE result (it keeps the last "
                        f"{de_results.KEEP}); run the DE again, then GSEA."
                    ),
                )
            if body.ranking == "bend":
                if stored.bend is None:
                    raise HTTPException(status_code=422, detail=BEND_NEEDS_TREND)
                return gsea.ranking_from_bend(stored.bend, rank_by=body.rank_by,
                                              exclude_ribo_mito=body.exclude_ribo_mito)
            return gsea.ranking_from_de(
                stored.rows(), rank_by=body.rank_by, exclude_ribo_mito=body.exclude_ribo_mito,
                score_metric=stored.score_metric,
            )
        if body.genes:
            return gsea.ranking_from_de(
                [g.model_dump() for g in body.genes],
                rank_by=body.rank_by, exclude_ribo_mito=body.exclude_ribo_mito,
            )
        key = resolve_markers_key(adaptor.adata.uns, body.column)
        if key is None:
            raise HTTPException(status_code=404, detail=f"No marker genes for column '{body.column}'.")
        return gsea.ranking_from_markers(
            adaptor.adata.uns[key], body.group, exclude_ribo_mito=body.exclude_ribo_mito
        )
    except gsea.GseaError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _de_prefilter_fields(dataset_id: str, body: GseaRequest) -> dict:
    """A stored DE result's test and detection prefilter, for the response (none for the
    other sources)."""
    stored = de_results.recall(dataset_id, body.de_result_id) if body.de_result_id else None
    if stored is None:
        return {}
    out = {"de_method": stored.method}
    if stored.min_pct is not None:
        out.update(de_min_pct=stored.min_pct, de_n_genes_skipped=stored.n_skipped)
    return out


def _collections_fingerprint(collections: list[str], store) -> list[str]:
    """Collection ids for the cache key; a custom collection can be edited, so its
    current contents count too (MSigDB files are versioned and fixed)."""
    out = []
    for cid in collections:
        if is_custom_id(cid):
            sets = store.get_sets(cid) if store else None
            blob = json.dumps(sets, sort_keys=True, default=str).encode()
            cid = f"{cid}:{hashlib.sha256(blob).hexdigest()[:16]}"
        out.append(cid)
    return out


def _compute_gsea(dataset_id: str, adaptor, body: GseaRequest, settings: Settings) -> GseaResponse:
    loader = get_msigdb_loader(settings.MSIGDB_DIR)
    store = get_custom_store(settings.DATA_DIR)
    species = ms.dataset_species(adaptor.adata)
    collections = ms.resolve(body.collections, species)
    if loader is None and not any(is_custom_id(c) for c in collections):
        raise HTTPException(status_code=500, detail="MSigDB directory not configured.")
    _require_msigdb(collections, settings)
    ranking = _gsea_ranking(dataset_id, adaptor, body)
    prefilter = _de_prefilter_fields(dataset_id, body)

    params = {
        "min_size": body.min_size, "max_size": body.max_size,
        "permutations": body.permutations, "seed": body.seed,
    }
    if body.ranking != "linear":  # linear keys (and stored result ids) stay as before
        params["ranking"] = body.ranking
    key = gsea.cache_key(ranking, _collections_fingerprint(collections, store), params)
    run = gsea.cached(key)
    hit = run is not None
    if run is None:
        resolved = resolve_gene_sets(collections, loader, store, species=species)
        if resolved.missing_custom:
            raise HTTPException(
                status_code=400,
                detail=(
                    "A selected custom collection no longer exists (it was deleted): "
                    f"{', '.join(resolved.missing_custom)}. Deselect it and run again."
                ),
            )
        if not resolved.gene_sets:
            raise HTTPException(status_code=400, detail="No gene sets found for the selected collections.")
        sets = match_query_case(resolved, ranking.genes, ranking.genes)
        try:
            run = gsea.run_prerank(
                ranking, sets, min_size=body.min_size, max_size=body.max_size,
                permutations=body.permutations, seed=body.seed,
            )
        except gsea.GseaError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except ImportError:
            raise HTTPException(status_code=500, detail="gseapy is required for GSEA.")
        except Exception as e:
            logger.error("GSEA failed: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail=f"GSEA failed: {e!s}")
        tag_records(run.up + run.down, resolved)
        gsea.remember(key, run)
        logger.info(
            "GSEA: %d genes, %d sets, %d permutations in %.1f s",
            len(ranking.genes), run.n_sets, run.permutations, run.seconds,
        )

    result_id = _keep_gsea(dataset_id, adaptor, body, ranking, collections, run, key, params)

    def side(records: list[dict]) -> GseaSide:
        top = records[: body.max_terms]
        return GseaSide(
            n_terms=len(records),
            n_significant=sum(r["fdr"] < gsea.SIGNIFICANT_FDR for r in records),
            results=[GseaTerm(**r) for r in label_records(top, store, loader)],
        )

    return GseaResponse(
        panel_caution=enrichment_caution(adaptor.adata),
        rank_metric=ranking.metric,
        rank_metric_label=gsea.RANK_LABELS[ranking.metric],
        ranking=body.ranking,
        n_genes_ranked=len(ranking.genes),
        n_excluded_ribo_mito=ranking.n_excluded_ribo_mito,
        n_sets_tested=run.n_sets,
        permutations=run.permutations,
        min_size=body.min_size,
        max_size=body.max_size,
        collections=collections,
        exclude_ribo_mito=body.exclude_ribo_mito,
        up=side(run.up),
        down=side(run.down),
        seconds=0.0 if hit else round(run.seconds, 2),
        cached=hit,
        column=body.column if body.group else "",
        group=body.group,
        warning=ms.warning(species, collections),
        species=species,
        result_id=result_id,
        **prefilter,
    )


def _keep_gsea(dataset_id: str, adaptor, body: GseaRequest, ranking, collections: list[str],
               run, key: str, params: dict) -> str | None:
    """Store the run with the dataset's results (every tested set, both signs), as DE and
    composition results are, so list_results / get_result find it (Liu 2021: a GSEA's other
    rows meant running it again). The id comes from the run's cache key: the same run
    again is the same result, stored once."""
    from scview.core import results_store

    result_id = key[:32]
    if any(e["id"] == result_id for e in results_store.entries(dataset_id, "gsea")):
        return result_id
    if body.de_result_id:
        stored = de_results.recall(dataset_id, body.de_result_id)
        what = f"DE '{stored.label}'" if stored is not None else f"DE {body.de_result_id}"
        source = body.de_result_id
        if body.ranking == "bend":  # its own key: a newer result of the same key supersedes
            what, source = f"{what} ranked by bend", f"{source}|bend"
    elif body.group:
        what, source = f"'{body.column}' = {body.group}", f"{body.column}|{body.group}"
    else:
        what, source = "a gene ranking", "genes"
    terms = [{"side": "up", **r} for r in run.up] + [{"side": "down", **r} for r in run.down]
    value = {"terms": terms, "rank_metric": ranking.metric, "ranking": body.ranking,
             "n_genes_ranked": len(ranking.genes),
             "n_sets_tested": run.n_sets, "permutations": run.permutations}
    fut = results_store.keep(
        dataset_id, "gsea", value, key=f"{source}|{','.join(collections)}", result_id=result_id,
        label=f"GSEA of {what} ({', '.join(collections)})", adaptor=adaptor,
        params={**params, "permutations": run.permutations, "collections": collections,
                "rank_metric": ranking.metric, "ranking": body.ranking,
                "de_result_id": body.de_result_id or None, "column": body.column or None,
                "group": body.group or None, "exclude_ribo_mito": body.exclude_ribo_mito})
    return result_id if fut is not None else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_msigdb(collections: list[str], settings: Settings) -> None:
    """Fetch asked-for mouse collections on first use; a 503 with the reason when they
    cannot be (offline, or MSIGDB_AUTO_DOWNLOAD off). Blocks: call off the event loop."""
    try:
        msigdb_fetch.require(collections, Path(settings.MSIGDB_DIR) if settings.MSIGDB_DIR else None,
                             settings.MSIGDB_AUTO_DOWNLOAD)
    except msigdb_fetch.MSigDBUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


def _ora_records(
    query: list[str],
    background: list[str] | None,
    collections: list[str],
    loader,
    store,
    species: str | None = None,
) -> list[dict[str, Any]]:
    """gseapy ORA of ``query`` against the selected MSigDB/custom collections over
    ``background``: normalised records tagged with their collection, most
    significant first. A deleted custom collection or an empty selection is a 400.
    ``species``: the dataset's (``resolve_gene_sets``)."""
    import gseapy as gp

    # Load the selected MSigDB and custom collections as one merged dict
    resolved = resolve_gene_sets(collections, loader, store, species=species)
    if resolved.missing_custom:
        raise HTTPException(
            status_code=400,
            detail=(
                "A selected custom collection no longer exists (it was deleted): "
                f"{', '.join(resolved.missing_custom)}. Deselect it and run again."
            ),
        )
    if not resolved.gene_sets:
        raise HTTPException(
            status_code=400,
            detail="No gene sets found for the selected collections.",
        )
    gene_sets_dict = match_query_case(resolved, query, background)

    enr = gp.enrich(
        gene_list=query,
        gene_sets=gene_sets_dict,
        background=background,
        outdir=None,
        no_plot=True,
        cutoff=0.5,
    )

    records: list[dict[str, Any]] = []
    # With no overlap at all gseapy leaves results as an empty list, not a frame.
    if not getattr(enr.results, "empty", True):
        for _, row in enr.results.iterrows():
            records.append(_normalize_gseapy_record(row.to_dict()))
    # Which collection each term came from (and a custom one's name)
    tag_records(records, resolved)

    # Sort by adjusted p-value
    records.sort(key=lambda r: r.get("adjusted_pvalue", 1.0))
    return records


def _normalize_gseapy_record(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw gseapy result dict to our EnrichmentResult schema."""
    # Already in our schema (has 'term' key) — return as-is
    if "term" in row:
        return row

    overlap_str = str(row.get("Overlap", "0/0"))
    parts = overlap_str.split("/")
    overlap_count = int(parts[0]) if len(parts) >= 1 and parts[0].isdigit() else 0
    gene_count = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    genes_str = str(row.get("Genes", ""))
    # Sorted: gseapy lists them in set order, which differs between processes (hash
    # seeds), so the same result read twice would look like two (core/uns_history.py).
    genes = sorted(g.strip() for g in genes_str.split(";") if g.strip())

    return {
        "term": str(row.get("Term", "")),
        "pvalue": float(row.get("P-value", 1.0)),
        "adjusted_pvalue": float(row.get("Adjusted P-value", 1.0)),
        "overlap_count": overlap_count,
        "gene_count": gene_count,
        "genes": genes,
    }


def _parse_precomputed_enrichment(raw: Any, group_filter: str) -> list[dict]:
    """Best-effort parsing of pre-computed enrichment stored in adata.uns."""
    results: list[dict] = []

    # If it is a DataFrame-like (pandas)
    try:
        import pandas as pd

        if isinstance(raw, pd.DataFrame):
            for _, row in raw.iterrows():
                entry = row.to_dict()
                # Normalise NaN -> None
                entry = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in entry.items()}
                results.append(entry)
            return results
    except Exception:
        pass

    # If it is a dict of dicts or list of dicts
    if isinstance(raw, dict):
        if group_filter and group_filter in raw:
            sub = raw[group_filter]
            if isinstance(sub, list):
                return sub
            if isinstance(sub, dict):
                return [sub]
        # Return all values flattened
        for k, v in raw.items():
            if isinstance(v, list):
                results.extend(v)
            elif isinstance(v, dict):
                results.append({"group": k, **v})

    if isinstance(raw, list):
        return raw

    return results
