"""The MCP tools for copy number and the clustering checks: wrappers over the routes the UI's
Copy number card and the Markers / Clusters checks call (``api/v1/cnv.py``,
``api/v1/split_markers.py``, ``api/v1/clustering.py``).

Each run streams (SSE) for seconds to many minutes (copy number on 100,000 cells: about 10),
so each is a job (``mcp/jobs.py``): the tool says first whether the run can start (the route's
own GET: its reason when not, and its time estimate), waits up to 20 s and answers with the
result, else with the job id for ``job_status``. Only the arguments given are sent, so the
routes' defaults apply, and a result's fields this module does not name (a newer route's)
come through compact (``spatial._rest``). The tools register on import (``mcp/server.py``).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from scview.mcp import api, jobs
from scview.mcp.compact import DEFAULT_LIMIT, clamp, dumps, num, pick, table
from scview.mcp.spatial import NEXT, WAIT_SECONDS, _body, _rest, _result
from scview.mcp.tools import READ, WRITE, DatasetId, Limit, _ds, _get, _line, _max_chars, _post, tool

GENES_SHOWN = 6  # of a group's or pair's gene lists


def _genes(v: Any) -> str:
    return ", ".join(map(str, (v or [])[:GENES_SHOWN]))


async def _start(job: jobs.Job, limit: int, extra: dict[str, Any]) -> str:
    """The job's result when it ends within WAIT_SECONDS, else its id, with ``extra`` (the
    route's estimate) beside it."""
    job.max_chars = _max_chars(limit)
    await jobs.wait(job, WAIT_SECONDS)
    out = job.summary()
    if job.status == "running":
        out.update(extra)
        out["next"] = NEXT
    return dumps(out, _max_chars(limit))


def _step_line(event: str, data: Any) -> str | None:
    """A check's progress: the step's own words ("Re-clustering the training half")."""
    if event == "progress" and isinstance(data, dict) and data.get("label"):
        return str(data["label"])[:200]
    if event == "start" and isinstance(data, dict) and data.get("estimate_seconds") is not None:
        return f"started: about {num(data['estimate_seconds'])} s"
    return _line(event, data)


def _busy(dataset_id: str, kind: str) -> None:
    for j in jobs.running(kind):
        if j.dataset_id == dataset_id:
            raise ToolError(f"Job {j.id} ({kind}) is still running on this dataset; wait for it with "
                            "job_status or stop it with cancel_job.")


# --- copy number --------------------------------------------------------------------------------

_CNV_PARTS = {"pca": "PCA of the profiles", "neighbours": "neighbour graph", "leiden": "Leiden"}


def _cnv_reply(r: dict[str, Any], dataset_id: str, n: int) -> dict[str, Any]:
    """The saved result: the per-group score boxes and the CNV clusters as tables (gains and
    losses named), every other field of the route compact; the chromosome spans (for drawing) left out."""
    out: dict[str, Any] = {"dataset_id": dataset_id}
    clusters = [{**c, "gains": _genes(c.get("gains")), "losses": _genes(c.get("losses"))}
                for c in r.get("clusters") or []]
    rest = {k: v for k, v in r.items() if k not in ("clusters", "by_group")}
    out.update(_rest(rest, ("chromosomes", "defaults"), n))
    by_group = r.get("by_group") or {}
    if by_group:
        groups = by_group.get("groups") or []
        out["by_group"] = {"column": by_group.get("column"),
                           **table(groups, ["group", "n", "mean", "median", "q1", "q3", "ratio", "reference"],
                                   n)}
    if clusters:
        cols = list(dict.fromkeys(["cluster", "n", "mean", "ratio", "reference_share", "status", "rule", "gains",
                                   "losses", *[k for c in clusters for k in c]]))
        out["clusters"] = table(clusters, cols, n)
        call = r.get("call") or {}
        floor = f" ({num(call['floor'])}x here)" if call.get("floor") is not None else ""
        out["note"] = ("status: 'called' = called CNV-high (its cells are CNV-high in obs cnv_call); 'candidate' = "
                       "passes the CNV-high rule but is NOT called, because the call is made only on tumour cells; "
                       "'none' = does not pass. rule, the part of the rule a cluster passes, under half of it being "
                       "reference cells either way: 'ratio' = mean score at least 2 times the reference cells' "
                       f"(ratio); 'floor' = above every cluster made mostly of reference cells{floor} with a "
                       "chromosome gained or lost. Per cell: obs cnv_score and cnv_leiden (the CNV cluster); "
                       "get_cnv(groupby=...) gives the score per group of any column.")
        context = r.get("tumour") or {}
        if context and not context.get("tumour"):
            n_cand = sum(c.get("status") == "candidate" for c in clusters)
            out["note"] += (f" No CNV-high call here: {context.get('why')}. {n_cand} candidate cluster(s), none "
                            "called; run cnv again with tumour=true if these cells do come from a tumour.")
    return out


@tool(WRITE)
async def cnv(
    dataset_id: DatasetId,
    reference_column: Annotated[str, Field(min_length=1, description=(
        "The obs column naming the normal cells, e.g. the cell-type column."))],
    reference_groups: Annotated[list[str], Field(min_length=1, description=(
        "Its values that are normal (diploid) cells, e.g. ['T cells', 'B cells', 'Endothelial']: the "
        "reference every cell is compared against."))],
    window: Annotated[int | None, Field(ge=1, description=(
        "Genes per window along each chromosome (default 100, 11 to 501)."))] = None,
    step: Annotated[int | None, Field(ge=1, le=100, description="Genes between window starts (default 10).")] = None,
    exclude_chromosomes: Annotated[list[str] | None, Field(description=(
        "Chromosomes left out (default ['chrY', 'chrMT'])."))] = None,
    min_frac: Annotated[float | None, Field(ge=0, le=1, description=(
        "Genes expressed in at least this share of the cells are used (default 0.01)."))] = None,
    threshold: Annotated[float | None, Field(ge=0, description=(
        "Denoising: values within this many SDs of 0 are set to 0 (default 1.5)."))] = None,
    denoise: Annotated[bool, Field(description="False: no denoising (threshold off).")] = True,
    genome: Annotated[Literal["auto", "human", "mouse"], Field(description=(
        "The gene positions (auto: told from the gene names)."))] = "auto",
    tumour: Annotated[bool | None, Field(description=(
        "Whether the cells come from a tumour. CNV-high clusters are called (obs cnv_call) only then; "
        "null: the dataset's metadata decides (obs disease or the title naming a cancer)."))] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Copy-number inference from expression, inferCNV-style: each cell's expression along the
    genome in windows of genes, relative to the reference (normal) cells, then the cells
    clustered on that profile. Saves per cell obs cnv_score and cnv_leiden (the CNV cluster), and the
    profile; answers with each CNV cluster's score against the reference's, its share of reference
    cells, its gained and lost chromosomes and its status (called CNV-high, a candidate only, or
    none), and each reference-column group's score. A job
    (about 10 minutes on 100,000 cells): returns job_id unless it ends within 20 s. Refused on a
    large-dataset-mode dataset; get_cnv first says whether it can run and its estimate."""
    _busy(dataset_id, "cnv")
    info = await _get(f"{_ds(dataset_id)}/cnv")
    runnable = info.get("runnable") or {}
    if not runnable.get("ok"):
        raise ToolError(f"Copy number cannot run on this dataset: {runnable.get('reason')}")
    if info.get("running"):
        raise ToolError("Copy number is already running on this dataset (started in the UI or another client).")
    body = _body(reference_column=reference_column, reference_groups=reference_groups, window=window, step=step,
                 exclude_chromosomes=exclude_chromosomes, min_frac=min_frac, threshold=threshold, genome=genome,
                 tumour=tumour)
    if not denoise:
        body["threshold"] = None
    n = clamp(limit)

    def progress(event: str, data: Any) -> str | None:
        if event == "progress" and isinstance(data, dict) and data.get("part"):
            # the long stage: which part of the clustering, and the time so far (the route
            # sends the event again while the part works)
            return (f"clusters: {_CNV_PARTS.get(data['part'], data['part'])} (part {data.get('part_index')} of "
                    f"{data.get('parts')}), {data.get('total')} cells, {num(data.get('elapsed_s'))} s so far")
        if event == "progress" and isinstance(data, dict) and data.get("total"):
            return (f"{data.get('stage')}: {data.get('done')} of {data.get('total')} cells, "
                    f"{num(data.get('elapsed_s'))} s")
        if event == "start" and isinstance(data, dict):
            return (f"started: {data.get('n_cells')} cells, {data.get('n_windows')} windows, about "
                    f"{num(data.get('estimate_seconds'))} s")
        return _line(event, data)

    def finish(job: jobs.Job) -> dict[str, Any]:
        return _cnv_reply(_result(job), dataset_id, n)

    job = jobs.new("cnv", dataset_id, f"{_ds(dataset_id)}/cnv/run", body, progress_line=progress, finish=finish)
    est = info.get("estimate") or {}
    return await _start(job, limit, {"estimate": {"seconds": num(est.get("seconds")),
                                                  "memory_gb": num((est.get("need_bytes") or 0) / 2**30),
                                                  "level": est.get("level")}})


@tool(READ)
async def get_cnv(
    dataset_id: DatasetId,
    groupby: Annotated[str, Field(description=(
        "Score per group of this obs column (default: the run's reference column), e.g. donor or cluster."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The saved copy-number result (see cnv), its score per group of any column, or, before a
    run, whether it can run (genome, genes with a position) with its time and memory estimate
    and the defaults; running says whether a run is working on the dataset now."""
    d = await _get(f"{_ds(dataset_id)}/cnv", groupby=groupby or None)
    n = clamp(limit)
    if not d.get("available"):
        out = {"dataset_id": dataset_id, "available": False,
               **pick(d, "runnable", "defaults", "n_cells_total", "running", "by_group_error")}
        est = d.get("estimate") or {}
        if est:
            out["estimate"] = {"seconds": num(est.get("seconds")), "memory_gb": num((est.get("need_bytes") or 0) / 2**30),
                               "available_gb": num((est.get("available_bytes") or 0) / 2**30), "level": est.get("level")}
        return dumps(out)
    return dumps(_cnv_reply(d, dataset_id, n), _max_chars(limit))


# --- count-split marker check ---------------------------------------------------------------------

def _split_reply(r: dict[str, Any], dataset_id: str, n: int) -> dict[str, Any]:
    groups = [{**pick(g, "group", "n_cells", "tested", "reason", "train_cluster", "jaccard", "n_ordinary",
                      "n_kept", "n_lost", "n_split_only"),
               "kept": _genes(g.get("kept")), "lost": _genes(g.get("lost"))} for g in r.get("groups") or []]
    out = {"dataset_id": dataset_id,
           **_rest({k: v for k, v in r.items() if k != "groups"}, (), n),
           "groups": table(groups, ["group", "n_cells", "tested", "reason", "train_cluster", "jaccard", "n_ordinary",
                                    "n_kept", "n_lost", "n_split_only", "kept", "lost"], n),
           "note": ("Each group's markers tested again on held-out counts (count splitting): kept = markers still "
                    "up on the held-out half, lost = markers the ordinary test found only because the same counts "
                    "made the clusters (double dipping). A group keeping few markers may not be a real type.")}
    return out


@tool(WRITE)
async def count_split_check(
    dataset_id: DatasetId,
    column: Annotated[str | None, Field(description="Grouping column (default: the active clustering).")] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Count-split marker check: the counts are split into two halves, the training half is
    clustered again, and each group's markers are tested on the held-out half. Says per group
    how many of its ordinary markers hold up (kept) and which do not (lost). Changes nothing in
    the dataset. A job: returns job_id unless it ends within 20 s. Needs raw counts; refused
    in large-dataset mode (the reason says)."""
    _busy(dataset_id, "count_split_check")
    info = await _get(f"{_ds(dataset_id)}/markers/count-split", column=column)
    if not info.get("available"):
        raise ToolError(f"The count-split check cannot run here: {info.get('reason')}")
    n = clamp(limit)

    def finish(job: jobs.Job) -> dict[str, Any]:
        return _split_reply(_result(job), dataset_id, n)

    job = jobs.new("count_split_check", dataset_id, f"{_ds(dataset_id)}/markers/count-split", _body(column=column),
                   progress_line=_step_line, finish=finish)
    return await _start(job, limit, pick(info, "reference", "n_groups", "estimate_seconds", "cached"))


# --- merge check -----------------------------------------------------------------------------------

def _merge_reply(r: dict[str, Any], dataset_id: str, n: int) -> dict[str, Any]:
    pairs = [{**pick(p, "a", "b", "adjacency", "evidence", "candidate", "n_genes", "n_cells_a", "n_cells_b"),
              "up": _genes(p.get("up")), "down": _genes(p.get("down"))} for p in r.get("pairs") or []]
    train = r.get("train") or {}
    out = {"dataset_id": dataset_id,
           **_rest({k: v for k, v in r.items() if k not in ("pairs", "train", "train_pairs", "overdispersion")}, (), n),
           "train": pick(train, "n_clusters", "ari", "ami", "n_groups"),
           "pairs": table(pairs, ["a", "b", "candidate", "evidence", "n_genes", "adjacency", "n_cells_a", "n_cells_b",
                                  "up", "down"], n),
           "note": ("Neighbouring clusters tested against each other on held-out counts: a candidate pair has "
                    "fewer than max_genes distinguishing genes there (up / down: some of them). "
                    "merge_check(merge_pairs=[[a, b], ...]) saves the clustering with those pairs merged as "
                    "'<column>_merged'.")}
    return out


@tool(WRITE)
async def merge_check(
    dataset_id: DatasetId,
    reference: Annotated[str | None, Field(description="Clustering column (default: the active clustering).")] = None,
    resolution: Annotated[float | None, Field(gt=0, le=10, description=(
        "Or a sweep resolution of the dataset's graph instead of a column."))] = None,
    method: Annotated[Literal["leiden", "louvain"] | None, Field(description=(
        "The algorithm with resolution (default: the dataset's)."))] = None,
    match_count: Annotated[bool, Field(description=(
        "Re-cluster the training half to the same number of clusters (default true)."))] = True,
    max_genes: Annotated[int | None, Field(ge=1, le=1000, description=(
        "A pair with fewer distinguishing genes than this is a merge candidate (default 10)."))] = None,
    merge_pairs: Annotated[list[list[str]] | None, Field(description=(
        "Instead of a check: save the clustering with these pairs merged (e.g. [['3', '7']]) as "
        "'<column>_merged', after a check with the same settings."))] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Merge check: neighbouring clusters tested against each other on held-out counts (count
    splitting), so a pair the ordinary markers separate only because the same counts made the
    clusters shows up as a merge candidate. Changes nothing unless merge_pairs is given. A job:
    returns job_id unless it ends within 20 s. On a large-dataset-mode dataset or one over 100,000 cells it
    runs on a sample of up to 30,000 cells, up to the same number from each cluster (`sample` says)."""
    settings = _body(reference=reference, resolution=resolution, method=method)
    if merge_pairs is not None:
        if not merge_pairs or any(len(p) != 2 for p in merge_pairs):
            raise ToolError("merge_pairs lists pairs of two cluster names, e.g. [['3', '7']].")
        r = await _post(f"{_ds(dataset_id)}/clustering/merge-check/save",
                        {**settings, "match_count": match_count, "pairs": merge_pairs})
        return dumps({"dataset_id": dataset_id, **r,
                      "next": "colour by the new column (plot color_by) or run markers on it (get_markers)"})
    _busy(dataset_id, "merge_check")
    info = await _get(f"{_ds(dataset_id)}/clustering/merge-check", **settings)
    if not info.get("available"):
        raise ToolError(f"The merge check cannot run here: {info.get('reason')}")
    n = clamp(limit)

    def finish(job: jobs.Job) -> dict[str, Any]:
        return _merge_reply(_result(job), dataset_id, n)

    job = jobs.new("merge_check", dataset_id, f"{_ds(dataset_id)}/clustering/merge-check",
                   {**settings, "match_count": match_count, **_body(max_genes=max_genes)},
                   progress_line=_step_line, finish=finish)
    return await _start(job, limit, pick(info, "reference", "n_clusters", "estimate_seconds", "sample"))


# --- variable-gene check ----------------------------------------------------------------------------

class HvgSetting(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flavor: Annotated[str, Field(description="seurat, cell_ranger, seurat_v3 or pearson_residuals.")]
    n_top_genes: Annotated[int, Field(ge=1, description="Variable genes to use.")]
    n_neighbors: Annotated[int | None, Field(description="Graph neighbours (default: the recorded graph's).")] = None
    method: Annotated[str | None, Field(description="leiden or louvain (default: the recorded algorithm).")] = None


def _hvg_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for s in results:
        weakest = sorted(s.get("clusters") or [], key=lambda c: c.get("jaccard") or 0)[:3]
        rows.append({**pick(s, "key", "flavor", "n_top_genes", "n_neighbors", "method", "is_current", "n_hvgs",
                            "shared_hvgs", "ari", "ami", "n_clusters", "column", "exists", "seconds"),
                     "least_stable": "; ".join(f"{c.get('cluster')} (Jaccard {num(c.get('jaccard'))}, {c.get('status')})"
                                               for c in weakest)})
    return rows


@tool(WRITE)
async def variable_gene_check(
    dataset_id: DatasetId,
    reference: Annotated[str | None, Field(description="Clustering compared against (default: the active one).")] = None,
    settings: Annotated[list[HvgSetting] | None, Field(max_length=12, description=(
        "Variable-gene settings to re-cluster under (default: the route's set around the recorded one)."))] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Variable-gene (HVG) sensitivity: the clustering made again under other variable-gene
    choices (flavour, number of genes, optionally neighbours and algorithm), each compared with
    the current clustering: ARI, AMI and the clusters least stable (lowest Jaccard and what
    became of them). The control setting reproduces the stored clusters. Changes nothing. A
    job: returns job_id unless it ends within 20 s. Refused in large-dataset mode."""
    _busy(dataset_id, "variable_gene_check")
    info = await _get(f"{_ds(dataset_id)}/clustering/hvg-sensitivity", reference=reference)
    if not info.get("available"):
        raise ToolError(f"The variable-gene check cannot run here: {info.get('reason')}")
    n = clamp(limit)
    results: list[dict[str, Any]] = []
    path = f"{_ds(dataset_id)}/clustering/hvg-sensitivity"
    body = _body(reference=reference, settings=[s.model_dump(exclude_none=True) for s in settings] if settings else None)

    async def run(job: jobs.Job, on_event) -> None:
        async def each(event: str, data: Any) -> None:
            if event == "result" and isinstance(data, dict):
                results.append(data)
            await on_event(event, data)

        await api.stream(path, body, each, job.disconnect)

    def progress(event: str, data: Any) -> str | None:
        if event == "result" and isinstance(data, dict):
            return f"{len(results)} setting(s) done; last {data.get('key')}: ARI {num(data.get('ari'))}"
        if event == "start" and isinstance(data, dict):
            return f"started: {len(data.get('settings') or [])} settings, about {num(data.get('estimate_seconds'))} s"
        return _line(event, data)

    def finish(job: jobs.Job) -> dict[str, Any]:
        start = job.events.get("start") or {}
        rows = _hvg_rows(results)
        return {"dataset_id": dataset_id, **pick(start, "reference", "recorded", "n_current_hvgs"),
                "settings": table(rows, ["key", "is_current", "n_hvgs", "shared_hvgs", "ari", "ami", "n_clusters",
                                         "least_stable", "column", "exists", "n_neighbors", "method", "seconds"], n),
                "note": ("ARI / AMI against the reference clustering (1 = the same). least_stable: the reference "
                         "clusters with the lowest best-match Jaccard under that setting. column: the name a kept "
                         "setting gets (the UI's Keep saves it).")}

    job = jobs.new("variable_gene_check", dataset_id, path, body, progress_line=progress, finish=finish, runner=run)
    return await _start(job, limit, {**pick(info, "estimate_seconds"),
                                     "default_settings": [s.get("key") for s in info.get("default_settings") or []]})
