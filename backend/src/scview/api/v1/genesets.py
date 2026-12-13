"""Gene set endpoints – Phase 5.

Provides gene set collection listing, search (MSigDB and custom collections),
and per-cell scoring: ``scanpy.tl.score_genes`` (the set's mean expression minus a
binned control set), AUCell (ranks within each cell, ``core/aucell.py``), ssGSEA
(a rank-weighted walk within each cell, ``core/ssgsea.py``) or GSVA (each gene placed
in its own distribution over the cells first, ``core/gsva.py``), and a check of which
of them follows sequencing depth on the dataset.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from scview.api.v1 import saved_scores as saved_scores_api
from scview.config import Settings
from scview.core import aucell, gsva, msigdb_species, ssgsea, targeted_panel, working_copy
from scview.core import large_mode, preflight
from scview.core.custom_genesets import get_custom_store, is_custom_id
from scview.core.dataset_manager import DatasetManager
from scview.core.geneset_sources import custom_collections_for_dataset
from scview.core.msigdb_loader import get_msigdb_loader
from scview.dependencies import get_dataset_manager, get_settings_dep

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# MSigDB collection catalogue — now uses subcategory-level loader
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


ScoreMethod = Literal["score_genes", "aucell", "ssgsea", "gsva"]
METHOD_LABELS = {"score_genes": "score_genes", "aucell": "AUCell", "ssgsea": "ssGSEA", "gsva": "GSVA"}
_WALKS = {"ssgsea": ssgsea.score_set, "gsva": gsva.score_set}  # method -> scorer


class GeneSetScoreRequest(BaseModel):
    """Body for the gene-set scoring endpoint. ``max_rank``: AUCell's top genes per
    cell (default 5% of the detected genes); ignored by score_genes."""

    gene_set: list[str]
    score_name: str = "gene_set_score"
    method: ScoreMethod = "score_genes"
    max_rank: int | None = Field(default=None, ge=2)
    # Also keep the score as an obs column named after ``score_name`` (core/saved_scores.py);
    # the same set scored again replaces it.
    save: bool = False


class GeneSetScoreResponse(BaseModel):
    """Per-cell scores returned by the scoring endpoint."""

    score_name: str
    n_cells: int
    scores: list[float]
    min_score: float
    max_score: float
    genes_found: list[str]
    genes_missing: list[str]
    method: ScoreMethod = "score_genes"
    panel_caution: str | None = None  # a targeted panel biases enrichment (core/targeted_panel.py)
    # AUCell only: the top genes per cell counted, the matrix ranked, the set's genes
    # the dataset has but no cell expresses (left out, as decoupler does), and the share
    # of cells detecting fewer genes than max_rank (their lowest counted ranks are ties
    # among undetected genes).
    max_rank: int | None = None
    source: str | None = None
    genes_undetected: list[str] = []
    share_below_max_rank: float | None = None
    # ssGSEA / GSVA: how the score was computed, in one line (genes ranked, the CDF).
    # GSVA's genes_undetected: the set's genes it leaves out (the same in every cell).
    note: str | None = None
    # With ``save``: the obs column the score went into, or why it was not saved.
    saved_column: str | None = None
    save_note: str | None = None


class ScoreCompareRequest(BaseModel):
    """Body for the depth check: the set, AUCell's ``max_rank``, the grouping the
    within-group correlations use (default: the active clustering), and the methods
    (default all; score_genes and AUCell always)."""

    gene_set: list[str]
    max_rank: int | None = Field(default=None, ge=2)
    groupby: str | None = None
    methods: list[ScoreMethod] | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/datasets/{dataset_id}/genesets/collections")
async def list_geneset_collections(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """List available gene-set collections (subcategory-level).

    MSigDB collections first (on a mouse dataset the mouse ones, then the human
    ones), then the custom ones (category "Custom"), which also say how many of
    their genes this dataset measures. ``species``: the dataset's.
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    species = await asyncio.to_thread(msigdb_species.dataset_species, adaptor.adata)
    loader = get_msigdb_loader(settings.MSIGDB_DIR)
    if loader is not None and species == "mouse" and settings.MSIGDB_AUTO_DOWNLOAD:
        from scview.core.msigdb_fetch import start_mouse_download

        start_mouse_download(loader.dir)  # first use: fetched in the background
    # Reads every collection on disk the first time: off the event loop.
    collections = (await asyncio.to_thread(loader.available_collections, species)
                   if loader is not None else [])
    collections += custom_collections_for_dataset(
        adaptor, get_custom_store(settings.DATA_DIR)
    )
    return {
        "dataset_id": dataset_id,
        "collections": collections,
        "species": species,
    }


@router.get("/datasets/{dataset_id}/genesets/search")
async def search_genesets(
    dataset_id: str,
    q: str = Query(default="", description="Search query for gene set name"),
    collection: str = Query(default="", description="Filter by collection id"),
    limit: int = Query(default=50, ge=1, le=200, description="Max results"),
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """Search gene-set collections (MSigDB, then custom) by name.

    An empty query lists the collection's sets. A set whose name matches the
    query exactly comes first, so looking a result term up by name finds that
    term rather than the first longer name containing it.
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    loader = get_msigdb_loader(settings.MSIGDB_DIR)
    store = get_custom_store(settings.DATA_DIR)
    custom = is_custom_id(collection)
    query = q.strip()
    # Across all collections, a mouse dataset's own (mouse) collections come first.
    species = None if collection else msigdb_species.dataset_species(adaptor.adata)

    results: list[dict] = []
    if query:
        exact = None
        if not custom and loader is not None:
            exact = loader.get_gene_set(query, collection=collection, species=species)
        if exact is None and (custom or not collection):
            exact = store.get_gene_set(query, collection=collection)
        if exact is not None:
            results.append(exact)
    if not custom and loader is not None:
        results += loader.search(query, collection=collection, limit=limit, species=species)
    if custom or not collection:
        results += store.search(query, collection=collection, limit=limit)

    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for r in results:
        key = (r["collection"], r["name"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    unique = unique[:limit]

    body = {
        "results": unique,
        "total": len(unique),
        "query": q,
        "collection": collection,
    }
    if loader is None and not custom:
        body["message"] = "MSigDB directory not configured. Set MSIGDB_DIR environment variable."
    return body


def _match(available, gene_set: list[str]) -> tuple[list[str], list[str]]:
    """(found, missing): a name matches exactly, else ignoring case, the way ORA matches
    MSigDB's upper-case human symbols (and custom sets, stored upper-case) to a mouse
    dataset's Cd3e."""
    available = set(available)
    by_upper: dict[str, str] = {}
    for g in available:
        by_upper.setdefault(g.upper(), g)
    found: list[str] = []
    missing: list[str] = []
    for g in gene_set:
        hit = g if g in available else by_upper.get(g.upper())
        if hit is None:
            missing.append(g)
        elif hit not in found:
            found.append(hit)
    return found, missing


def _none_found(gene_set: list[str]) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=f"None of the {len(gene_set)} provided genes were found in the dataset.",
    )


def _score_genes(adata, genes_found: list[str], gene_set: list[str], score_key: str):
    """``sc.tl.score_genes`` on log-normalised values: (scores, genes used, genes missing,
    where from). Call in a worker thread.

    ``.raw`` when it holds log values, else X when it does, else the shifted log of the
    counts (``activity.lognorm_matrix``). ``.raw`` was taken whenever present: a published
    file's ``.raw`` often holds the raw COUNTS (CELLxGENE), and scores of counts follow
    depth (Liu 2021: a maximum of 31 on data whose log values top out at 8.5)."""
    from scview.core.activity import lognorm_matrix

    # A dataset opened backed is read in first by the endpoint (core/working_copy.py), or
    # scored from its file (``_score_genes_backed``).
    M, names, source = lognorm_matrix(adata)
    return _score_genes_matrix(M, names, source, adata.obs_names, genes_found, gene_set, score_key)


def _score_genes_matrix(M, names, source: str, obs_names, genes_found: list[str], gene_set: list[str],
                        score_key: str):
    """``_score_genes`` on the matrix ``M`` (cells x ``names``) in memory."""
    import anndata as ad

    from scview.core.score_genes import score_genes

    # A light AnnData on the chosen matrix, so the score column is not written into the dataset.
    work = ad.AnnData(X=M, obs=pd.DataFrame(index=obs_names.copy()),
                      var=pd.DataFrame(index=pd.Index(names).astype(str)))
    present = set(work.var_names)
    gene_list = [g for g in genes_found if g in present]
    if gene_list:
        try:
            score_genes(work, gene_list, score_name=score_key, use_raw=False)
        except Exception as inner_err:  # noqa: BLE001 - too few genes to bin: said below
            logger.warning("score_genes failed on the %s: %s", source, inner_err)
        else:
            used = {g.upper() for g in gene_list}
            missing = [g for g in gene_set if g.upper() not in used]
            scores = np.nan_to_num(work.obs[score_key].values.astype(float), nan=0.0)
            return scores, gene_list, missing, source

    raise _could_not_score(genes_found)


def _score_genes_backed(adata, genes_found: list[str], gene_set: list[str], choice=None):
    """``_score_genes`` on a dataset opened backed, read from its file a block at a time
    (``score_genes.score_on_disk``): the same scores, bit for bit, without reading the dataset
    into memory. None when scanpy's own function is needed (a NaN in the matrix): the caller
    then reads the dataset in. ``choice``: the matrix to score when the caller has judged it
    already (``_disk_choice``; judging reads the first cells of each matrix). Call in a worker
    thread."""
    from scview.core import score_genes as sg
    from scview.core.activity import lognorm_source

    if choice is None:
        choice = lognorm_source(adata)
    present = set(pd.Index(np.asarray(choice.names, dtype=str)))
    gene_list = [g for g in genes_found if g in present]
    if gene_list:
        try:
            if choice.on_disk:
                scores, _, _ = sg.score_on_disk(adata, choice, gene_list)
            else:  # counts in a layer: in memory already
                return _score_genes_matrix(choice.whole(), choice.names, choice.source, adata.obs_names,
                                           genes_found, gene_set, "_scview_score")
        except sg.NeedsReadIn as e:
            logger.info("Scoring reads the dataset in: %s", e)
            return None
        except HTTPException:
            raise
        except Exception as inner_err:  # noqa: BLE001 - too few genes to bin: said below
            logger.warning("score_genes failed on the %s: %s", choice.source, inner_err)
        else:
            used = {g.upper() for g in gene_list}
            missing = [g for g in gene_set if g.upper() not in used]
            return np.nan_to_num(scores, nan=0.0), gene_list, missing, choice.source
    raise _could_not_score(genes_found)


def _could_not_score(genes_found: list[str]) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=(
            f"Could not score gene set. {len(genes_found)} genes were found "
            "but scoring failed. This may happen if too few genes overlap "
            "with the expression matrix."
        ),
    )


def _disk_choice(adata):
    """The matrix a backed dataset is scored on (``activity.lognorm_source``), judged once per
    request; None when there is none to score (the score itself says why)."""
    from scview.core.activity import lognorm_source

    try:
        return lognorm_source(adata)
    except Exception as e:  # noqa: BLE001
        logger.warning("No matrix judged for scoring from disk: %s", e)
        return None


def _disk_need(adata, choice, genes_found: list[str]) -> int:
    """Memory ``_score_genes_backed`` holds (``score_genes.on_disk_bytes``; counts in a layer in
    memory: ``in_memory_bytes``); 0 when it cannot be estimated (never block a score on its
    estimate)."""
    from scview.core import score_genes as sg

    try:
        if choice is None:
            return 0
        if choice.on_disk:
            return sg.on_disk_bytes(adata, choice, genes_found)
        return sg.in_memory_bytes(choice.M, choice.counts, len(choice.names))
    except Exception as e:  # noqa: BLE001
        logger.warning("No memory estimate for scoring from disk: %s", e)
        return 0


def _disk_means_first(adata, choice) -> bool:
    """Whether the genes' means are taken (and held) before the score's own estimate
    (``score_genes.means_first``: counts stored by columns)."""
    from scview.core import score_genes as sg

    try:
        return choice is not None and choice.on_disk and sg.means_first(adata, choice)
    except Exception:  # noqa: BLE001
        return False


def _disk_means(adata, choice) -> None:
    """The genes' means of the matrix scored, kept for the score (``score_genes.disk_means``);
    what the pass leaves in the heap is given back before the score's own hold. A matrix
    scanpy's own function takes (a NaN) is left to the score: it reads the dataset in."""
    from scview.core import memory_budget
    from scview.core import score_genes as sg

    try:
        sg.disk_means(adata, choice)
    except sg.NeedsReadIn:
        pass
    memory_budget.release_memory()


# Why ssGSEA, GSVA and the method comparison are not run on a large dataset (AUCell is: a
# block of cells at a time, ``aucell.build``).
_RANKS_EVERY_GENE = "it ranks every gene in every cell, which needs the whole matrix"


def _score_genes_large(adaptor, genes_found: list[str], gene_set: list[str]):
    """``_score_genes`` for a large dataset: scanpy's score_genes from the gene store
    (``core/large_views.py``, the same scores), on X (log-normalised)."""
    from scview.core import large_views

    store = adaptor.gene_store()
    if store is None:
        large_mode.refuse("Gene set scoring", (adaptor.large_info() or {}).get("gene_store_note")
                          or "the gene-major copy is not ready")
    scores, used, _ = large_views.score_genes(store, adaptor.adata.var_names, genes_found,
                                              means=adaptor.gene_means())
    upper = {g.upper() for g in used}
    missing = [g for g in gene_set if g.upper() not in upper]
    return np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0), list(used), missing, "X"


def _aucell(adata, gene_set: list[str], max_rank: int | None):
    """(scores, the set matched, the rankings). Call in a worker thread."""
    rk = aucell.rankings(adata, max_rank)
    m = aucell.match(rk, gene_set)
    if not m.idx:
        if m.undetected:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"None of the set's genes is expressed in any cell ({len(m.undetected)} "
                    "found but never detected), so AUCell cannot rank them."
                ),
            )
        raise _none_found(gene_set)
    return aucell.score(rk, m.idx), m, rk


# Memory scoring one gene set adds to a dataset in memory, in bytes per stored value of the
# matrix scored. Measured 2026-11-29 on two datasets in memory (102M and 77M values,
# research/v088/notes.md section 7): AUCell 8.6 / 8.0, ssGSEA 10.1 / 6.7, the method
# comparison 18.1 / 18.5. GSVA was not measured: the comparison's figure. score_genes is not
# in this table: core/score_genes.py holds nothing per stored value but the shifted log of
# counts (``score_genes.in_memory_bytes``; 2 B per value here was 9-11x its rise on 178M
# values, research/v099/score/notes.md).
# AUCell after a give-back, 185M values by rows (2026-12-11): 12.0-12.5, the non-zero values'
# gene indices and numpy's int64 copy of them while the detected genes are counted
# (``aucell.detected_genes``); 10 was 17-20% under.
SCORE_BYTES_PER_VALUE = {"aucell": 13, "ssgsea": 11, "gsva": 21, "compare": 21}
# AUCell (and the comparison, which runs it) ranks a CSR: a matrix stored by genes is made one
# first, held beside it (its values and indices again: 20.0 B per value measured in all on
# float32 values with int32 indices, where 10 was said).
BY_GENES_METHODS = ("aucell", "compare")
AUCELL_FIXED_BYTES = 32 * 1024**2  # 13,836 cells, 9.7M values: 119-128 MiB against 120 per value


def _ranks_on_disk(adaptor) -> bool:
    """AUCell ranks this dataset from its file, never read in: a large dataset, or one opened
    backed. Stored by cells (CSR) or dense, a block of cells at a time; stored by columns, the
    ranked matrix alone is read and kept by rows while ranking (``aucell.build``). Before 0.96 a
    backed CSC was read in whole first: PSC liver +6.4 GB, the backend killed at 6 GB."""
    if adaptor.is_large:
        return True
    return bool(getattr(adaptor.adata, "isbacked", False))


def _stored(M) -> int:
    import scipy.sparse as sp

    if sp.issparse(M):
        return int(M.nnz)
    if hasattr(M, "group"):  # a sparse matrix on disk
        return int(M.group["data"].shape[0])
    return int(M.shape[0]) * int(M.shape[1])


def _ranking_need(adaptor, max_rank: int | None) -> int:
    """Memory AUCell holds ranking a dataset from its file (``aucell.ranking_bytes``); 0 when its
    rankings are kept already, or it cannot be estimated. Reads no matrix."""
    adata = adaptor.adata
    try:
        if aucell.cached(adata, max_rank):
            return 0
        from scview.core.sparse_sums import csc_on_disk

        M = adata.raw.X if adata.raw is not None else adata.X
        return aucell.ranking_bytes(int(M.shape[0]), int(M.shape[1]), _stored(M), max_rank,
                                    csc=csc_on_disk(M))
    except Exception as e:  # never block a score on its estimate
        logger.warning("No memory estimate for AUCell from disk: %s", e)
        return 0


def _scoring_need(adaptor, method: str) -> int:
    """Estimated memory scoring a gene set by ``method`` adds (``SCORE_BYTES_PER_VALUE``;
    score_genes: ``score_genes.in_memory_bytes``), a backed dataset's read-in included
    (``working_copy.copy_bytes``); 0 for a large dataset (scored from its gene store) or when
    it cannot be estimated. Reads no matrix."""
    import scipy.sparse as sp

    from scview.core import score_genes as sg
    from scview.core.activity import lognorm_source

    try:
        if adaptor.is_large:
            return 0
        adata = adaptor.adata
        counts = False
        try:
            choice = lognorm_source(adata)
            M, counts = choice.M, choice.counts
        except ValueError:
            M = adata.raw.X if adata.raw is not None else adata.X
        if method == "score_genes":
            return int(working_copy.copy_bytes(adaptor) + sg.in_memory_bytes(M, counts))
        if method == "aucell":  # ranks .raw when the dataset has one (``aucell.rank_matrix``)
            M = adata.raw.X if adata.raw is not None else adata.X
        nnz, b, i = sg._sizes(M)
        need = nnz * SCORE_BYTES_PER_VALUE[method]
        by_rows = getattr(M, "format", "csr") == "csr"
        if method in BY_GENES_METHODS and (sp.issparse(M) or hasattr(M, "group")) and not by_rows:
            need += nnz * (b + i)
        if method == "aucell":
            need += AUCELL_FIXED_BYTES
        return int(working_copy.copy_bytes(adaptor) + need)
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # never block a score on its estimate
        logger.warning("No memory estimate for %s scoring: %s", method, e)
        return 0


# What scores a backed dataset without reading it in, said when the read-in is refused: AUCell
# ranks a large dataset's cells from its file (score_genes reads a backed file in blocks anyway).
_INSTEAD = {"aucell": "In large mode (a pipeline run converts the dataset to it, after asking) AUCell "
                      "ranks the cells from the file in blocks, without this read."}


def _read_in_bytes(adaptor) -> int:
    try:
        return max(0, working_copy.copy_bytes(adaptor))
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception:  # noqa: BLE001 - the estimate itself said so
        return 0


async def _held_score(dm, dataset_id: str, adaptor, method: str, what: str, fn):
    """``fn`` in a worker thread, its estimated memory (``_scoring_need``) held in the budget
    until it ends; a 507 naming the dataset when it cannot fit (saying when reading a backed
    dataset in is most of it). Scoring 20 genes on a 39,934-cell dataset in memory added 1.5 GB
    with nothing reserved."""
    need = await asyncio.to_thread(_scoring_need, adaptor, method)
    copy = await asyncio.to_thread(_read_in_bytes, adaptor) if need else 0
    async with working_copy.reading(dm, dataset_id, need, working_copy.subject(dm, dataset_id, need, what),
                                    read_in=copy, instead=_INSTEAD.get(method, ""), kind="geneset_score") as held:
        if copy:
            working_copy.settle_when_cut(dm, dataset_id, held)
        out = await _in_thread(fn, dataset_id, held)
    if copy:  # read in from its file: kept only while the working reserve stays free beside it
        await dm.settle_read_in(dataset_id)
    return out


async def _in_thread(fn, dataset_id: str, held=None):
    try:
        # Seconds on a large dataset: in a worker thread, so the server keeps answering.
        # ``held`` (``working_copy.read_in``): its reservation waits for the thread.
        return await (held.run(fn) if held is not None else asyncio.to_thread(fn))
    except HTTPException:
        raise
    except ValueError as e:  # nothing to rank, max_rank out of range, too large
        raise HTTPException(status_code=422, detail=str(e))
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="scanpy is required for gene set scoring but is not installed.",
        )
    except Exception as e:
        logger.error("Gene set scoring failed for dataset %s: %s", dataset_id, e)
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e!s}")


@router.post("/datasets/{dataset_id}/genesets/score")
async def score_genesets(
    dataset_id: str,
    body: GeneSetScoreRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Per-cell gene-set scores for every cell of the dataset.

    ``method``: ``score_genes`` (the default: ``scanpy.tl.score_genes``, on .raw when
    present), ``aucell`` (``core/aucell.py``; ``max_rank`` top genes per cell),
    ``ssgsea`` (``core/ssgsea.py``) or ``gsva`` (``core/gsva.py``); the last two refuse
    (422) a dataset above ``ssgsea.MAX_VALUES`` non-zero values. With ``save`` the
    score is also kept as an obs column (``saved_column``; ``save_note`` says why not).
    """
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if not body.gene_set or len(body.gene_set) == 0:
        raise HTTPException(
            status_code=400,
            detail="gene_set must contain at least one gene name.",
        )

    cells = adaptor.cells_fingerprint() if body.save else None
    res = await _score_response(dm, dataset_id, adaptor, body)
    if body.save:
        res.saved_column, res.save_note = await saved_scores_api.persist(
            dm, dataset_id, cells, kind="geneset", name=body.score_name, values=res.scores,
            method=res.method, genes=res.genes_found, genes_missing=res.genes_missing,
            source=res.source, extra={"max_rank": res.max_rank})
    return res


async def _score_response(dm: DatasetManager, dataset_id: str, adaptor, body: GeneSetScoreRequest
                          ) -> GeneSetScoreResponse:
    """The scores by the method asked for (``score_genesets``)."""
    adata = adaptor.adata

    if body.method == "aucell":
        # Ranked a block of cells at a time from a large dataset's file or a backed one stored
        # by cells (the rankings kept, ``aucell.ranking_bytes``); otherwise in memory, a backed
        # dataset read in first.
        from_disk = _ranks_on_disk(adaptor)

        def _run_aucell() -> GeneSetScoreResponse:
            data = adata if from_disk or not adata.isbacked else working_copy.in_memory(adaptor)
            scores, m, rk = _aucell(data, body.gene_set, body.max_rank)
            return GeneSetScoreResponse(
                score_name=body.score_name,
                n_cells=int(len(scores)),
                scores=scores.tolist(),
                min_score=float(np.min(scores)),
                max_score=float(np.max(scores)),
                genes_found=m.found,
                genes_missing=m.missing,
                method="aucell",
                panel_caution=targeted_panel.enrichment_caution(adata),
                max_rank=rk.max_rank,
                source=rk.source,
                genes_undetected=m.undetected,
                share_below_max_rank=round(rk.share_below_max_rank(), 4),
            )

        if from_disk:
            need = await asyncio.to_thread(_ranking_need, adaptor, body.max_rank)
            what = working_copy.subject(dm, dataset_id, need, "AUCell scoring")
            async with working_copy.reading(dm, dataset_id, need, what, kind="geneset_score") as held:
                return await _in_thread(_run_aucell, dataset_id, held)
        return await _held_score(dm, dataset_id, adaptor, "aucell", "AUCell scoring", _run_aucell)

    if body.method in _WALKS:
        label = METHOD_LABELS[body.method]
        large_mode.check(adaptor, f"{label} scoring", _RANKS_EVERY_GENE)

        def _run_walk() -> GeneSetScoreResponse:
            r = _WALKS[body.method](adata, body.gene_set)
            return GeneSetScoreResponse(
                score_name=body.score_name,
                n_cells=int(len(r.scores)),
                scores=r.scores.tolist(),
                min_score=float(np.min(r.scores)),
                max_score=float(np.max(r.scores)),
                genes_found=r.match.found,
                genes_missing=r.match.missing,
                method=body.method,
                panel_caution=targeted_panel.enrichment_caution(adata),
                source=r.source,
                genes_undetected=r.match.undetected,
                note=r.note,
            )

        return await _held_score(dm, dataset_id, adaptor, body.method, f"{label} scoring", _run_walk)

    # Determine which genes are present in the dataset.
    genes_found, _ = _match(adaptor.gene_names(), body.gene_set)
    if len(genes_found) == 0:
        raise _none_found(body.gene_set)

    large = adaptor.is_large
    backed = not large and bool(getattr(adata, "isbacked", False))

    def _score(from_disk: bool = False, choice=None) -> GeneSetScoreResponse | None:
        if large:
            scores, used, missing, source = _score_genes_large(adaptor, genes_found, body.gene_set)
        elif from_disk:
            got = _score_genes_backed(adata, genes_found, body.gene_set, choice)
            if got is None:
                return None
            scores, used, missing, source = got
        else:
            scores, used, missing, source = _score_genes(
                working_copy.in_memory(adaptor), genes_found, body.gene_set, body.score_name)
        return GeneSetScoreResponse(
            score_name=body.score_name,
            n_cells=int(len(scores)),
            scores=scores.tolist(),
            min_score=float(np.min(scores)),
            max_score=float(np.max(scores)),
            genes_found=used,
            genes_missing=missing,
            source=source,
            panel_caution=targeted_panel.enrichment_caution(adata),
        )

    if large:  # scored from its gene store, never read in (listed in /activity while it runs)
        async with working_copy.reading(dm, dataset_id, 0, "", kind="geneset_score") as held:
            return await _in_thread(_score, dataset_id, held)
    if backed:  # scored from its file a block at a time, never read in (a NaN aside)
        choice = await asyncio.to_thread(_disk_choice, adata)
        for means_only in (True, False):  # counts stored by columns: the genes' means first
            if means_only and not await asyncio.to_thread(_disk_means_first, adata, choice):
                continue
            need = await asyncio.to_thread(_disk_need, adata, choice, genes_found)
            what = working_copy.subject(dm, dataset_id, need, "Scoring this gene set")
            async with working_copy.reading(dm, dataset_id, need, what, kind="geneset_score") as held:
                if means_only:
                    await _in_thread(lambda: _disk_means(adata, choice), dataset_id, held)
                else:
                    res = await _in_thread(lambda: _score(True, choice), dataset_id, held)
        if res is not None:
            return res
    # Held until the scoring ends, a backed dataset's read-in with it.
    return await _held_score(dm, dataset_id, adaptor, "score_genes", "Scoring this gene set", _score)


def _group_codes(adata, column: str | None) -> np.ndarray | None:
    """Each cell's group index (-1: no label), or None without a grouping."""
    if not column or column not in adata.obs.columns:
        return None
    codes, _ = pd.factorize(adata.obs[column], use_na_sentinel=True)
    return np.asarray(codes, dtype=np.int64)


@router.post("/datasets/{dataset_id}/genesets/score/compare")
async def compare_score_methods(
    dataset_id: str,
    body: ScoreCompareRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Which scoring method follows sequencing depth on this dataset (C097).

    Scores the set with each method (score_genes, AUCell, ssGSEA, GSVA; ``methods``
    narrows the last two), then Spearman's rho of each score with the cell's total
    counts and with its detected genes: over all cells, and the median of the rhos
    within each group of the clustering (groups of 20+ cells), so cell types that
    differ in depth and in score do not pass for depth sensitivity. Also the rho
    between score_genes and AUCell (``between``), of each method with score_genes
    (``agreement``), and one sentence saying what the numbers show. ssGSEA or GSVA on
    a dataset above their size limit is left out, with the reason in ``skipped``.
    """
    from scview.core.transcriptome_size import per_cell_totals

    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    large_mode.check(adaptor, "Comparing scoring methods (AUCell)", _RANKS_EVERY_GENE)
    if not body.gene_set:
        raise HTTPException(status_code=400, detail="gene_set must contain at least one gene name.")
    adata = adaptor.adata
    groupby = body.groupby or adaptor.active_clustering_column()
    if body.groupby and body.groupby not in adata.obs.columns:
        raise HTTPException(status_code=404, detail=f"Column '{body.groupby}' not found.")
    active = groupby == adaptor.active_clustering_column()
    genes_found, _ = _match(adaptor.gene_names(), body.gene_set)
    if not genes_found:
        raise _none_found(body.gene_set)

    def _check() -> dict:
        adata = working_copy.in_memory(adaptor)
        au, m, rk = _aucell(adata, body.gene_set, body.max_rank)
        sg, _, _, _ = _score_genes(adata, genes_found, body.gene_set, "_scview_depth_check")
        scores = {"score_genes": sg, "aucell": au}
        skipped: dict[str, str] = {}
        for name, run in _WALKS.items():
            if body.methods is not None and name not in body.methods:
                continue
            try:
                scores[name] = run(adata, body.gene_set).scores
            except ValueError as e:  # too large, or no gene it can rank
                skipped[name] = str(e)
        depth: dict[str, np.ndarray] = {}
        totals = per_cell_totals(adata)
        if totals is not None:
            depth["total_counts"] = totals[0]
        depth["n_genes"] = rk.n_detected.astype(np.float64)
        codes = _group_codes(adata, groupby)
        check = aucell.depth_check(scores, depth, codes)
        check["between"] = aucell.correlations(sg, au, codes)
        metric = aucell.strongest_metric(check)
        where = "within clusters" if active else f"within {groupby} groups"
        n_groups = check["methods"]["aucell"][metric]["n_groups"]
        return {
            "n_cells": int(rk.n_cells),
            "groupby": groupby if n_groups else None,
            "n_groups": n_groups,
            "min_group_cells": aucell.MIN_GROUP_CELLS,
            "depth": {
                "total_counts": totals[1] if totals is not None else None,
                "n_genes": f"genes detected per cell in the {rk.source}",
            },
            "metric": metric,
            "methods": check["methods"],
            "between": check["between"],
            "agreement": {k: aucell.correlations(sg, v, codes) for k, v in scores.items() if k != "score_genes"},
            "skipped": skipped,
            "max_rank": rk.max_rank,
            "share_below_max_rank": round(rk.share_below_max_rank(), 4),
            "genes_found": m.found,
            "genes_missing": m.missing,
            "sentence": aucell.sentence(check, {k: METHOD_LABELS[k] for k in scores}, metric, where),
        }

    # Held until the check ends, a backed dataset's read-in with it.
    return await _held_score(dm, dataset_id, adaptor, "compare", "Comparing scoring methods", _check)
