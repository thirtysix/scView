"""What the user has on screen, for the co-pilot: "Explain this result".

The view context names the open Unified View subtab (``subtab``), the Compare
tab and, in ``on_screen``, the result shown there:

- ``{"kind": "de", "id": <result id>, "label": ...}``: a DE result, read back from
  ``core/de_results.py`` by its id;
- ``{"kind": "enrichment", "column": ..., "group": ...}``: the enrichment of one
  group's markers, read from ``uns`` (``enrichment__<column>__<group>``);
- ``{"kind": "compare", "tab": ...}``: the open Compare tab, whose results are in
  the groups facts already.

``view_lines`` says what is shown in the "currently viewing" block; ``fact_lines``
gives the on-screen result's numbers under the ``[result:screen]`` tag. A DE result computed
before the data changed gives its title and why it is stale, never its numbers. An enrichment
has no such state: it is dropped from ``uns`` with the markers or groups it was computed from
(``pipeline.drop_enrichment_cache``).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

TAG = "result:screen"
SIG_PADJ = 0.05
SIG_LFC = 1.0
TOP_GENES = 8
TOP_TERMS = 5

SUBTAB_NAMES = {
    "markers": "Markers", "expression": "Expression", "protein": "Protein",
    "genesets": "Gene sets", "enrichment": "Enrichment", "de": "DE", "activity": "Activity",
    "genelists": "Gene lists", "communication": "Communication", "report": "Report",
    "programs": "Programs", "cnv": "Copy number", "clonotypes": "Clonotypes",
    "perturbation": "Perturbation",
}
# The Compare panel's tabs (frontend ComparePanel.tsx); Milo and miloDE sit under Composition.
COMPARE_TABS = {"joint": "Joint embedding", "composition": "Composition", "planner": "Plan a study"}


def _screen(vc: dict | None) -> dict:
    scr = (vc or {}).get("on_screen")
    return scr if isinstance(scr, dict) else {}


def _short(value: Any, limit: int = 120) -> str:
    s = str(value or "").strip()
    return s[:limit]


def view_lines(vc: dict | None) -> list[str]:
    """Lines for the "currently viewing" block: the open subtab or Compare tab and
    the result on screen."""
    vc = vc or {}
    out = []
    sub = vc.get("subtab")
    if sub:
        out.append(f"- Unified View tab open: {SUBTAB_NAMES.get(str(sub), _short(sub, 40))}")
    scr = _screen(vc)
    kind = str(scr.get("kind") or "")
    if kind == "compare" and scr.get("tab"):
        out.append(f"- Compare tab open: {COMPARE_TABS.get(str(scr['tab']), _short(scr['tab'], 40))}")
    elif kind == "de" and (scr.get("label") or scr.get("id")):
        out.append(f"- On screen: the DE result \"{_short(scr.get('label')) or 'unnamed'}\" "
                   f"(facts under [{TAG}] when given)")
    elif kind == "enrichment" and scr.get("group"):
        out.append(f"- On screen: the enrichment of {_short(scr.get('column'), 60)} = "
                   f"{_short(scr.get('group'), 60)}'s markers (facts under [{TAG}] when given)")
    return out


def stale_reason(adaptor, vc: dict | None) -> str | None:
    """Why the DE result on screen no longer describes the data; None while it does."""
    from scview.core import results_store

    scr = _screen(vc)
    dataset_id = results_store.dataset_id_of(adaptor)
    if scr.get("kind") != "de" or not scr.get("id") or not dataset_id:
        return None
    return results_store.entry_stale(dataset_id, str(scr["id"]), adaptor)


def fact_lines(adaptor, vc: dict | None, stale: str | None = None) -> tuple[list[str], str]:
    """The on-screen result's facts (header line first), and a one-line detail.
    Empty when nothing readable is on screen. ``stale``: its ``stale_reason``."""
    scr = _screen(vc)
    kind = scr.get("kind")
    try:
        if kind == "de" and scr.get("id"):
            return _de_lines(adaptor, str(scr["id"]), stale)
        if kind == "enrichment" and scr.get("column") and scr.get("group") is not None:
            return _enrichment_lines(adaptor, str(scr["column"]), str(scr["group"]))
    except Exception as exc:  # pragma: no cover - defensive: never break an answer
        logger.debug("screen facts failed: %s", exc)
    return [], ""


def _de_lines(adaptor, result_id: str, stale: str | None = None) -> tuple[list[str], str]:
    from scview.core import de_results, results_store

    dataset_id = results_store.dataset_id_of(adaptor)
    r = de_results.recall(dataset_id, result_id) if dataset_id else None
    if r is None or results_store.was_deleted(result_id):
        return [], ""
    if stale:
        return [
            f"\n## The DE result on screen [{TAG}]",
            f"- {r.label}: STALE, {stale}; numbers not given. It must be re-run: say so, and never give or "
            f"guess its numbers, not even from earlier in the conversation [{TAG}]",
        ], f"{r.label} (stale: {stale})"
    head, lines, detail = de_text(r)
    return [f"\n## The DE result on screen [{TAG}]", f"- {head} [{TAG}]", *(f"- {ln} [{TAG}]" for ln in lines),
            *(_bend_lines(r.bend) if getattr(r, "bend", None) is not None else [])], detail


def de_text(r, top: int = TOP_GENES) -> tuple[str, list[str], str]:
    """A DE result in words: what it compared and how many genes pass, its ``top`` genes each
    way, and a one-line detail."""
    c = r.comparison or {}
    lfc = np.asarray(r.logfoldchanges, dtype=np.float64)
    padj = (np.asarray(r.pvals_adj, dtype=np.float64) if r.pvals_adj is not None
            else np.full(lfc.shape, np.nan))
    ok = np.isfinite(padj) & (padj < SIG_PADJ)
    up = np.flatnonzero(ok & (lfc >= SIG_LFC))
    down = np.flatnonzero(ok & (lfc <= -SIG_LFC))
    up = up[np.argsort(-lfc[up], kind="stable")][:top]
    down = down[np.argsort(lfc[down], kind="stable")][:top]

    def genes(idx) -> str:
        return ", ".join(f"{r.genes[i]} ({lfc[i]:+.2f})" for i in idx) or "none"

    trend = c.get("mode") == "trend"
    if trend:  # a linear trend over ordered levels: log2FC is the change per level step
        levels = c.get("levels") or []
        a = f"the later levels ({levels[-1]} end)" if levels else "the later levels"
        what = f"linear trend over {' < '.join(map(str, levels))} in '{c.get('column')}', log2FC per level step"
        if c.get("within_column") and c.get("within_value") is not None:
            w = c["within_value"]
            what += f", within {c['within_column']} = {', '.join(w) if isinstance(w, list) else w}"
    elif c.get("mode") == "groups":
        a, b = c.get("group_a"), c.get("group_b")
        what = f"{a} vs {b} in '{c.get('column')}'"
        if c.get("within_column") and c.get("within_value") is not None:
            w = c["within_value"]
            what += f", within {c['within_column']} = {', '.join(w) if isinstance(w, list) else w}"
    else:
        a, b = c.get("label") or "the selection", "the rest"
        what = f"{a} vs the rest"
    sizes = ""
    if trend and isinstance(c.get("n_a"), int):
        sizes = f"; {c['n_a']:,} cells"
    elif isinstance(c.get("n_a"), int) and isinstance(c.get("n_b"), int):
        sizes = f"; {c['n_a']:,} vs {c['n_b']:,} cells"
    if c.get("replicate_key"):
        sizes += f", donors/samples from '{c['replicate_key']}'"
    if trend:  # a change per step is small beside a two-group fold change: no |log2FC| floor
        up = np.flatnonzero(ok & (lfc > 0))
        down = np.flatnonzero(ok & (lfc < 0))
        up = up[np.argsort(-lfc[up], kind="stable")][:top]
        down = down[np.argsort(lfc[down], kind="stable")][:top]
        n_up, n_down = int((ok & (lfc > 0)).sum()), int((ok & (lfc < 0)).sum())
        return (f"{r.label}: {what}{sizes}; {len(r.genes):,} genes tested; {n_up} genes rise and {n_down} "
                f"fall along the levels (linear trend, adjusted p < {SIG_PADJ:g})",
                [f"Rising most (log2FC per step): {genes(up)}", f"Falling most (log2FC per step): {genes(down)}"],
                f"{r.label}: {n_up} rise, {n_down} fall")
    if np.isfinite(padj).any():
        n_up, n_down = int((ok & (lfc >= SIG_LFC)).sum()), int((ok & (lfc <= -SIG_LFC)).sum())
        sig = f"{n_up} genes up and {n_down} down in {a} (adjusted p < {SIG_PADJ:g}, |log2FC| >= {SIG_LFC:g})"
        lines = [f"Most up in {a} (log2FC): {genes(up)}",
                 f"Most down in {a}, i.e. up in {b} (log2FC): {genes(down)}"]
        short = f"{n_up} up, {n_down} down"
    else:  # a logistic regression: stored with NaN p values, ranked by its coefficient
        logreg = r.method == "logreg"
        rank = np.asarray(r.stats, dtype=np.float64) if logreg else lfc
        name = "coefficient" if logreg else "log2FC"

        def ranked(sign: int) -> str:
            idx = np.flatnonzero(np.isfinite(rank) & (sign * rank > 0))
            idx = idx[np.argsort(-sign * rank[idx], kind="stable")][:top]
            return ", ".join(f"{r.genes[i]} ({rank[i]:+.2g})" for i in idx) or "none"

        short = "no p values" + (" (logistic regression gives coefficients only)" if logreg else "")
        sig = f"{short}, so no genes can be counted as significant"
        lines = [f"Highest in {a} by {name}: {ranked(1)}", f"Lowest in {a}, i.e. higher in {b}, by {name}: {ranked(-1)}"]
    if r.n_skipped:
        lines.append(f"{r.n_skipped:,} genes were not tested (detected in too few cells of either group)")
    return (f"{r.label}: {what}{sizes}; {len(r.genes):,} genes tested; {sig}", lines,
            f"{r.label}: {short}")


def _bend_lines(bend: dict) -> list[str]:
    """A trend's bend (the quadratic term): genes that peak or dip along the levels at bend FDR
    < SIG_PADJ, by the size of the bend (log2 height of the mid-range over the end line)."""
    eff = np.asarray(bend["bend"], dtype=np.float64)
    q = np.asarray(bend["pvals_adj"], dtype=np.float64)
    ok = np.isfinite(q) & (q < SIG_PADJ)
    peak, dip = np.flatnonzero(ok & (eff > 0)), np.flatnonzero(ok & (eff < 0))

    def shown(idx) -> str:
        return ", ".join(f"{bend['genes'][i]} ({eff[i]:+.2f})" for i in idx[:TOP_GENES]) or "none"

    return [
        f"- Bend tested (the middle levels above or below the line joining the end levels; above is a peak or "
        f"a rise that levels off, check a gene's donors per level): {len(peak)} genes "
        f"peak and {len(dip)} dip (bend FDR < {SIG_PADJ:g}) [{TAG}]",
        f"- Peaking most (log2 above the line): {shown(peak[np.argsort(-eff[peak], kind='stable')])} [{TAG}]",
        f"- Dipping most (log2 below the line): {shown(dip[np.argsort(eff[dip], kind='stable')])} [{TAG}]",
    ]


def _enrichment_lines(adaptor, column: str, group: str) -> tuple[list[str], str]:
    from scview.core.uns_keys import enrichment_key

    raw = adaptor.adata.uns.get(enrichment_key(column, group))
    if raw is None:
        return [], ""
    rows = json.loads(raw) if isinstance(raw, str) else list(raw)
    terms = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        term = row.get("term", row.get("Term"))
        padj = row.get("adjusted_pvalue", row.get("Adjusted P-value"))
        if term is None or padj is None:
            continue
        terms.append((float(padj), str(term), row.get("overlap_count")))
    terms.sort(key=lambda t: t[0])
    n_sig = sum(1 for p, _, _ in terms if p < SIG_PADJ)
    top = "; ".join(f"{t} (adj p {p:.2g}" + (f", {n} genes" if isinstance(n, int) else "") + ")"
                    for p, t, n in terms[:TOP_TERMS]) or "none"
    lines = [
        f"\n## The enrichment on screen [{TAG}]",
        f"- {column} = {group} markers: {len(terms)} gene sets tested, {n_sig} with adjusted p < "
        f"{SIG_PADJ:g}; top: {top} [{TAG}]",
    ]
    return lines, f"enrichment of {column} = {group}: {n_sig} gene sets"
