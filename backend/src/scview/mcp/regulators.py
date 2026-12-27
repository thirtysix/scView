"""The MCP tools for what regulates the groups' expression: TF and pathway activity (CollecTRI,
PROGENy; per group, one source per cell, or from a DE result), cytokine response (CytoSig) and
upstream TF candidates from promoter motifs (JASPAR). Wrappers over the routes the UI's Activity
tab, its DE activity card and its Cytokines and TF candidates cards call (``api/v1/activity.py``,
``cytokines.py``, ``tf_motifs.py``). QA round 13 reached all of them by REST.

Each may take minutes on a large dataset (a backed atlas is read whole; a motif table is built
once in minutes), so each is a quick call or a job (``jobs.quick_or_job``): answered at once
when it ends within 20 s, else the job id for ``job_status``. Only the arguments given are sent,
so the routes' defaults apply, and fields of a route's answer this module does not name (a newer
route's) come through compact (``spatial._rest``). A 507 says when the memory does not fit and
names what does. The tools register on import (``mcp/server.py``).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from scview.mcp import api, jobs
from scview.mcp.compact import DEFAULT_LIMIT, clamp, dumps, num, pick, rows, table
from scview.mcp.spatial import _body, _rest
from scview.mcp.tools import READ, WRITE, DatasetId, Limit, _ds, _get, _max_chars, _obs_values, _post, tool

Network = Annotated[Literal["progeny", "collectri"], Field(description=(
    "progeny: 14 signalling pathways (PROGENy; JAK-STAT, NFkB, TNFa, hypoxia, ...); collectri: ~600 "
    "transcription factors (CollecTRI). Scored with ULM on the log-normalised values, as decoupler does "
    "(mouse: mapped through orthologs). The network is fetched once on first use."))]
NAMED_SHOWN = 12  # named sources side by side in a per-group table


async def _groupby(dataset_id: str, groupby: str) -> str:
    if groupby:
        return groupby
    g = (await _get(_ds(dataset_id))).get("active_clustering") or ""
    if not g:
        raise ToolError("No grouping column: give groupby (e.g. the cell types or clusters).")
    return g


# --- TF and pathway activity per group or per cell ---------------------------------------------

def _spread_table(d: dict[str, Any], n: int) -> dict[str, Any]:
    """Each source across the groups, most varying first (the UI heatmap's order): the SD of
    the group means, the highest and lowest group."""
    sources, groups = d.get("sources") or [], d.get("groups") or []
    means = np.asarray(d.get("mean") or [], dtype=np.float64)  # groups x sources
    targets = d.get("n_targets") or [None] * len(sources)
    recs = []
    for j, s in enumerate(sources):
        col = means[:, j] if means.size else np.array([])
        ok = np.isfinite(col)
        rec: dict[str, Any] = {"source": s, "n_targets": targets[j]}
        if ok.any():
            hi, lo = int(np.nanargmax(np.where(ok, col, -np.inf))), int(np.nanargmin(np.where(ok, col, np.inf)))
            rec.update(spread=float(np.std(col[ok])), top_group=groups[hi], top_mean=float(col[hi]),
                       low_group=groups[lo], low_mean=float(col[lo]))
        recs.append(rec)
    recs.sort(key=lambda r: (-(r.get("spread") or 0.0), str(r["source"])))
    return table(recs, ["source", "n_targets", "spread", "top_group", "top_mean", "low_group", "low_mean"], n)


def _named(d: dict[str, Any], names: list[str]) -> tuple[dict[str, Any], list[str]]:
    """The group means of the named sources (case-insensitive match), one column each."""
    sources = d.get("sources") or []
    by_upper = {s.upper(): j for j, s in enumerate(sources)}
    hits = [(by_upper[x.upper()], sources[by_upper[x.upper()]]) for x in names if x.upper() in by_upper]
    missing = [x for x in names if x.upper() not in by_upper]
    hits = hits[:NAMED_SHOWN]
    means = d.get("mean") or []
    recs = [{"group": g, "n_cells": (d.get("group_sizes") or [None] * len(means))[i],
             **{s: means[i][j] for j, s in hits}} for i, g in enumerate(d.get("groups") or [])]
    return table(recs, ["group", "n_cells", *[s for _, s in hits]], max(len(recs), 1)), missing


async def _per_cell(dataset_id: str, network: str, source: str, groupby: str, save: bool, n: int) -> dict[str, Any]:
    d = await _get(f"{_ds(dataset_id)}/activity/{network}/cells", source=source, save=str(save).lower())
    scores = np.asarray(d.pop("scores"), dtype=np.float64)
    out = {"dataset_id": dataset_id, **pick(d, "network", "source", "n_targets", "matrix_source",
                                            "saved_column", "save_note"),
           "n_cells": int(scores.size), "mean": float(np.nanmean(scores)) if scores.size else None}
    labels = await _obs_values(dataset_id, groupby)
    frame = pd.DataFrame({"g": labels.astype(str).where(labels.notna()), "s": scores})
    agg = frame.groupby("g", observed=True)["s"].agg(n="size", mean="mean", median="median")
    agg = agg.sort_values("mean", ascending=False).reset_index().rename(columns={"g": "group"})
    out["groupby"] = groupby
    out["by_group"] = rows(agg.to_dict("records"), limit=n)
    out["note"] = ("Each cell's ULM activity of the source (a t-value: positive = its targets up in that cell), "
                   "by group, highest mean first."
                   + (" Saved as an obs column: colour by it in the UI, remove_saved_score drops it."
                      if d.get("saved_column") else ""))
    return out


@tool(WRITE)
async def tf_pathway_activity(
    dataset_id: DatasetId,
    network: Network = "progeny",
    groupby: Annotated[str, Field(max_length=256, description=(
        "Obs column of the groups (clusters, cell types; at most 100 groups). Default: the active clustering."
    ))] = "",
    sources: Annotated[list[str] | None, Field(max_length=NAMED_SHOWN, description=(
        "Pathways or TFs to show for every group side by side (e.g. ['JAK-STAT', 'NFkB'] or ['STAT1', "
        "'IRF7']); the reply always ranks every source by how much its group means differ."))] = None,
    source: Annotated[str | None, Field(max_length=128, description=(
        "One pathway or TF scored per cell instead: its per-cell activity summarised by groupby, and with "
        "save kept as an obs column activity_<source> (to colour by, or compare)."))] = None,
    save: Annotated[bool, Field(description="With source: keep the per-cell activity as an obs column.")] = False,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """TF or pathway activity in every cell (ULM on the log-normalised values, = decoupler; CollecTRI
    TFs or PROGENy pathways), averaged per group as the UI's Activity tab shows it: each source ranked
    by the spread of its group means, with the group where it is highest and lowest; sources named
    give each group's mean. With source: that one source per cell, by group (save keeps it as a
    column). Not saved otherwise. A backed dataset is read whole (a 507 says when it does not fit:
    tf_pathway_activity_de scores a DE result instead, and reads no matrix). Long on a large dataset:
    a job past 20 s (job_status)."""
    if save and not source:
        raise ToolError("save keeps one source's per-cell activity: give source too.")
    n = clamp(limit)
    group = await _groupby(dataset_id, groupby)

    async def reply() -> dict[str, Any]:
        if source:
            return await _per_cell(dataset_id, network, source, group, save, n)
        d = await _get(f"{_ds(dataset_id)}/activity/{network}", groupby=group)
        out: dict[str, Any] = {
            "dataset_id": dataset_id,
            **pick(d, "network", "label", "kind", "citation", "species", "matrix_source", "n_cells",
                   "n_genes_measured", "groupby", "panel_caution", "orthologs", "elapsed_seconds"),
            "n_sources": len(d.get("sources") or []), "n_groups": len(d.get("groups") or []),
            "sources_by_spread": _spread_table(d, n)}
        if sources:
            out["by_group"], missing = _named(d, sources)
            if missing:
                out["not_scored"] = (f"{', '.join(missing)}: not among the {len(d.get('sources') or [])} sources scored "
                                     "here (a source needs enough of its targets among the dataset's genes).")
        out.update(_rest(d, ("sources", "n_targets", "groups", "group_sizes", "mean", *out), n))
        out["note"] = ("mean: a group's ULM t-value averaged over its cells (positive = the source's targets are "
                       "up). spread: the SD of the group means; the top sources are the ones that tell the groups "
                       "apart. Per cell: source=<name>.")
        return out

    return await jobs.quick_or_job("tf_pathway_activity", dataset_id, reply, _max_chars(limit),
                                   body=_body(network=network, groupby=group, source=source), saves=save)


@tool(READ)
async def tf_pathway_activity_de(
    dataset_id: DatasetId,
    result_id: Annotated[str, Field(min_length=1, max_length=64, description=(
        "A stored DE result's id (differential_expression's result_id, or list_results)."))],
    network: Network = "progeny",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Which TFs or pathways a DE comparison moves: ULM on the DE result's per-gene statistic (the
    Wilcoxon z, Welch t, logreg coefficient or pseudobulk statistic), each source's activity score,
    p and BH-adjusted p, strongest first, as the UI's DE activity card shows. Reads no matrix: the
    route that works on a dataset too large to score per cell (a pseudobulk DE by donor is the
    donor-aware choice)."""
    n = clamp(limit)

    async def reply() -> dict[str, Any]:
        d = await _post(f"{_ds(dataset_id)}/activity/{network}/de", {"result_id": result_id})
        res = d.get("results") or []
        out = {"dataset_id": dataset_id, "result_id": result_id,
               **pick(d, "network", "label", "kind", "citation", "n_genes", "species", "orthologs_note",
                      "de_method", "de_min_pct", "de_n_genes_skipped"),
               "n_significant": sum(1 for r in res if (r.get("padj") if r.get("padj") is not None else 1) < 0.05),
               "sources": table(res, ["source", "score", "pvalue", "padj", "n_targets"], n)}
        out.update(_rest(d, ("results", *out), n))
        out["note"] = ("score: ULM t of the source's targets in the DE statistic (positive = its targets up in the "
                       "tested group); strongest |score| first; n_significant: padj < 0.05.")
        return out

    return await jobs.quick_or_job("tf_pathway_activity_de", dataset_id, reply, _max_chars(limit),
                                   body={"result_id": result_id, "network": network})


# --- cytokine response -------------------------------------------------------------------------

def _cytokine_reply(d: dict[str, Any], dataset_id: str, n: int) -> dict[str, Any]:
    groups, cytokines = d.get("groups") or [], d.get("cytokines") or []
    z, p = d.get("z") or [], d.get("p") or []
    from scview.core.cytokine_activity import verdict

    across = d.get("donors")  # the test across donors (conditions mode)
    recs = []
    for gi, g in enumerate(groups):
        for j, c in enumerate(cytokines):
            zz = z[gi][j] if gi < len(z) and j < len(z[gi]) else None
            if zz is not None:
                recs.append({"group": g, "cytokine": c, "z": zz,
                             "p": p[gi][j] if gi < len(p) and j < len(p[gi]) else None,
                             **({"donor_p": across["p"][gi][j], "donor_fdr": across["fdr"][gi][j],
                                 "across_donors": verdict(across, gi, j, zz)}
                                if across else {})})
    recs.sort(key=lambda r: -(r["z"] if r["z"] is not None else -np.inf))
    out = {"dataset_id": dataset_id,
           **pick(d, "mode", "groupby", "reference", "condition", "test", "baseline", "species", "mapped_by",
                  "matrix_source", "n_shared_genes", "n_signature_genes", "n_permutations", "reused",
                  "elapsed_seconds", "citation"),
           "n_groups": len(groups),
           "top_per_group": [{"group": t.get("group"),
                              "cytokines": [f"{c.get('cytokine')} z {num(c.get('z'))} p {num(c.get('p'))}"
                                            + (f" donor_fdr {num(c['donor_fdr'])}" + (f" ({c['across']})" if c.get("across") else "")
                                               if c.get("donor_fdr") is not None else "")
                                            for c in (t.get("cytokines") or [])[:5]]}
                             for t in (d.get("top") or [])[:n]],
           "strongest": table(recs, ["group", "cytokine", "z", "p",
                                      *(["donor_p", "donor_fdr", "across_donors"] if across else [])], n)}
    if d.get("donor_note"):
        out["donor_note"] = d["donor_note"]
    if across:
        out["donors"] = {"column": across["key"], "groups": across["groups"][:n]}
    if d.get("skipped"):
        out["skipped"] = d["skipped"][:n]
    out.update(_rest(d, ("groups", "cytokines", "z", "p", "coef", "top", "group_cells", "a", "b", "skipped",
                         "lambda", "seed", "source_url", "licence", "donors_missing", *out), n))
    out["note"] = ("z: ridge regression of the group's profile on CytoSig's signatures, against permutations "
                   "(positive = the profile looks like a response to that cytokine); p: gene-shuffle p on all "
                   "cells pooled, small for almost any large difference: in conditions mode judge by donor_fdr (the "
                   "test across donors) and across_donors: holds, not shown, or opposite (the donors go the other way). groups mode: "
                   "each group vs the rest (or all cells); conditions mode: test minus baseline within each group. "
                   "A response signature, not the cytokine's own expression.")
    return out


@tool(READ)
async def cytokine_response(
    dataset_id: DatasetId,
    groupby: Annotated[str, Field(max_length=256, description=(
        "Obs column of the groups (at most 100). Without condition: each group vs the rest (reference). "
        "With condition: the groups the two conditions are compared within (empty: all cells as one group)."
    ))] = "",
    condition: Annotated[str, Field(max_length=256, description=(
        "Condition column: compare test vs baseline within each group instead of group vs rest."))] = "",
    test: Annotated[str, Field(max_length=256, description=(
        "With condition: the tested value (e.g. 'STIM'); profiles are test minus baseline."))] = "",
    baseline: Annotated[str, Field(max_length=256, description=(
        "With condition: the baseline value (e.g. 'CTRL')."))] = "",
    reference: Annotated[Literal["rest", "all"], Field(description=(
        "Without condition: each group against the other cells (rest) or against all cells (all)."))] = "rest",
    sample_key: Annotated[str, Field(max_length=256, description=(
        "With condition: the donor or sample column of the test across donors (empty: detected)."))] = "",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Which cytokines' signalling each group's expression looks like (CytoSig: 43 cytokines,
    ridge regression + permutation z), as the UI's Cytokines card: each group vs the rest, or test
    vs baseline of a condition within each group, then also tested across donors. The strongest group x cytokine pairs and each
    group's top five. Kept for the loaded dataset (asking again is instant). A backed dataset is
    read whole (a 507 says when it does not fit). Long on a large dataset: a job past 20 s."""
    if condition and not (test and baseline):
        raise ToolError("With condition give test and baseline, the two values to compare.")
    if (test or baseline) and not condition:
        raise ToolError("test and baseline are values of a condition column: give condition too.")
    group = groupby if (groupby or condition) else await _groupby(dataset_id, "")
    body = _body(mode="conditions" if condition else "groups", groupby=group or None,
                 condition=condition or None, a=test or None, b=baseline or None,
                 reference=reference if not condition else None,
                 sample_key=(sample_key or None) if condition else None)
    n = clamp(limit)

    async def reply() -> dict[str, Any]:
        return _cytokine_reply(await _post(f"{_ds(dataset_id)}/cytokines/activity", body), dataset_id, n)

    return await jobs.quick_or_job("cytokine_response", dataset_id, reply, _max_chars(limit), body=body)


# --- upstream TF candidates from promoter motifs ----------------------------------------------

def _motif_reply(d: dict[str, Any], dataset_id: str, n: int, per_group: int) -> dict[str, Any]:
    groups = []
    for g in d.get("groups") or []:
        rows_ = []
        for r in (g.get("rows") or [])[:per_group]:
            expressed = r.get("tf_expressed") or {}
            rows_.append({"motif": r.get("motif"), "tfs": r.get("tfs"), "k": r.get("k"), "n": r.get("n"),
                          "odds_ratio": r.get("odds_ratio"), "padj": r.get("padj"), "gc_rich": r.get("gc_rich"),
                          "overlap": (r.get("overlap") or [])[:6],
                          **({"tf_expressed": pick(expressed, "gene", "pct", "logfc")} if expressed else {}),
                          **({"activity_agrees": r["activity_agrees"]} if r.get("activity_agrees") is not None
                             else {})})
        groups.append({**pick(g, "group", "n_cells", "n_markers", "n", "n_significant", "n_reported", "note"),
                       "top": rows_})
    out = {"dataset_id": dataset_id,
           **pick(d, "result_id", "column", "assembly", "species", "n_markers_requested", "N", "n_motifs",
                  "n_motifs_tested", "p_threshold", "promoter_bp", "matrix_source", "elapsed_seconds", "created_at",
                  "activity", "caveats", "citation"),
           "n_groups": len(groups), "groups": groups[:n]}
    if len(groups) > n:
        out["groups_shown"] = f"{n} of {len(groups)}"
    out["note"] = ("Per group: motifs whose promoter hits are over-represented among its marker genes "
                   "(hypergeometric, BH padj; k of n markers hit, odds_ratio). A candidate, not a binding: "
                   "tf_expressed says whether the TF itself is expressed in the group, activity_agrees whether "
                   "its CollecTRI activity is up there (score CollecTRI first). gc_rich motifs hit CpG promoters "
                   "broadly.")
    return out


@tool(WRITE)
async def tf_motif_candidates(
    dataset_id: DatasetId,
    column: Annotated[str | None, Field(max_length=256, description=(
        "Obs column of the groups whose marker genes are tested (cell types or clusters with stored markers, "
        "at most 100 groups). Leave out to read the last run and whether the motif table is built."))] = None,
    n_markers: Annotated[int | None, Field(ge=10, le=500, description=(
        "Marker genes per group tested (default 100)."))] = None,
    prepare: Annotated[bool, Field(description=(
        "Build the promoter motif table first when it is not built yet (a one-off download from JASPAR and "
        "UCSC and a scan of a few minutes)."))] = False,
    per_group: Annotated[int, Field(ge=1, le=50, description="Motifs shown per group (default 5).")] = 5,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Upstream TF candidates from promoter motifs, as the UI's TF candidates card: each group's
    marker genes against a JASPAR 2024 x promoter (1 kb upstream) hit table, the over-represented
    motifs, whether the TF is expressed in the group and whether its CollecTRI activity agrees.
    Saved with the dataset (provenance). Without column: the last run, and whether the table is
    built. The table is built once (prepare=True: minutes). A job past 20 s (job_status)."""
    n = clamp(limit)
    status = await _get("/tf-motifs/status", dataset_id=dataset_id)
    ds = status.get("dataset") or {}
    state = {"species": ds.get("species"), "assembly": ds.get("assembly"), "table_built": ds.get("prepared")}
    if column is None:
        last = await _get(f"{_ds(dataset_id)}/tf-motifs", allow_empty="true")
        out = {"dataset_id": dataset_id, **state}
        if last:
            out["last_run"] = _motif_reply(last, dataset_id, n, per_group)
        else:
            out["note"] = ("No run yet: tf_motif_candidates(column=<cell types>)" +
                           ("" if ds.get("prepared") else ", prepare=True to build the motif table first (minutes)"))
        return dumps(out, _max_chars(limit))
    if not ds.get("assembly"):
        raise ToolError("The species of this dataset's genes is unknown: promoter motifs need human or mouse gene "
                        "symbols.")
    if not ds.get("prepared") and not prepare:
        raise ToolError(f"The promoter motif table for {ds.get('assembly')} is not built yet: call again with "
                        "prepare=True (a one-off download and scan of a few minutes, then the run).")
    body = _body(column=column, n_markers=n_markers)

    async def reply() -> dict[str, Any]:
        if not ds.get("prepared"):
            await _prepare(ds["species"], ds["assembly"])
        try:
            d = await _post(f"{_ds(dataset_id)}/tf-motifs/run", body)
        except ToolError as e:
            if "No marker genes" in str(e):  # the route names the UI's tab
                raise ToolError(f"{e} Here: get_markers(dataset_id, column={column!r}) computes them, then call "
                                "this again (the motif table stays built).") from None
            raise
        return {**state, "table_built": True, **_motif_reply(d, dataset_id, n, per_group)}

    return await jobs.quick_or_job("tf_motif_candidates", dataset_id, reply, _max_chars(limit), body=body,
                                   saves=True)


async def _prepare(species: str, assembly: str) -> None:
    """The motif table built (the prepare route's stream, read to its end)."""
    error: list[str] = []

    def on_event(event: str, data: Any) -> None:
        if event == "error":
            error.append(str(data.get("error") if isinstance(data, dict) else data))

    try:
        await api.stream("/tf-motifs/prepare", {"species": species, "assembly": assembly}, on_event)
    except api.RouteError as e:
        raise ToolError(e.detail) from None
    if error:
        raise ToolError(f"The motif table could not be built: {error[0]}")

