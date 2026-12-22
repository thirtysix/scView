"""The last few DE results, kept so a follow-up request can name one by id.

A DE result lives in the browser, but sending it back for GSEA does not fit:
every tested gene with its fold change, p and statistic is ~1.3 MB of JSON for
Kang's 14k genes, past the 512 KB request cap (``MAX_JSON_BODY_KB``). So each DE
response carries an id, and GSEA asks for the result by it. The last KEEP are in
process memory, like the dataset cache (the production backend is one worker);
every result is also saved in the results store on disk (``core/results_store.py``,
in the background), which ``recall`` falls back to after KEEP newer ones or a restart.

Each result also keeps a readable label ("CD14 Mono: STIM vs CTRL (Wilcoxon)"),
when it was run and what it compared, so the overlap of several results
(core/de_overlap.py) can list them by name.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scview.core import result_facts, results_store

KEEP = 8  # ~1 MB each for 14k genes
KIND = "de"  # in the results store
TAG = "result:cellde"  # the co-pilot's tag for a cell-level run (pseudobulk has its own)
COPILOT_GENES = 5  # top genes each way in the co-pilot's fact
# The cell-level methods, whose statistic GSEA ranks by, and its metric name.
SCORE_METRICS = {"wilcoxon": "wilcoxon_score", "t-test": "t_score", "logreg": "logreg_coef"}
# How a label names each test.
METHOD_NAMES = {"wilcoxon": "Wilcoxon", "t-test": "t-test", "logreg": "logistic regression",
                "pseudobulk": "pseudobulk DESeq2"}
# A pseudobulk result's model (comparison["pb_method"]; absent = DESeq2).
PB_METHOD_NAMES = {"deseq2": "DESeq2", "voom": "limma-voom", "voombygroup": "voomByGroup",
                   "edger_ql": "edgeR QL"}


@dataclass(frozen=True)
class StoredResult:
    dataset_id: str
    genes: list[str]
    logfoldchanges: np.ndarray
    pvals: np.ndarray
    stats: np.ndarray  # the test statistic; NaN where there is none
    # wilcoxon | t-test | logreg (cell-level, core/de_methods.py) | pseudobulk
    method: str = "wilcoxon"
    # The DE's detection prefilter (core/de_prefilter.py): GSEA ranks and
    # activity scores only the genes it tested, so their responses say so.
    min_pct: float | None = None
    n_skipped: int = 0
    # The adjusted p-values the response carried (BH within the result; DESeq2's
    # padj for pseudobulk). None when only raw p-values were kept.
    pvals_adj: np.ndarray | None = None
    label: str = ""  # human readable, from describe()
    created_at: float = field(default_factory=time.time)  # epoch seconds
    # What was compared (mode, groups, column, within, method, replicate key).
    comparison: dict[str, Any] = field(default_factory=dict)
    # A trend with its bend tested (/de/trend, trend="linear+quadratic"): "genes", "bend" (log2,
    # + = a peak), "stats", "pvals", "pvals_adj". Kept beside the linear arrays, never in them:
    # GSEA, enrichment, activity, overlap and the co-pilot read the linear statistic.
    bend: dict[str, np.ndarray] | None = None

    @property
    def score_metric(self) -> str:
        """What GSEA calls a ranking by this result's statistic (core/gsea.py
        RANK_LABELS)."""
        return SCORE_METRICS.get(self.method, "wilcoxon_score")

    def rows(self) -> list[dict[str, Any]]:
        """The genes as GSEA takes them (core/gsea.py ranking_from_de). GSEA ranks
        a cell-level result by its statistic (Wilcoxon z, Welch t, logistic
        regression coefficient) and a pseudobulk one by signed -log10 p, so a
        pseudobulk result's Wald statistic is not passed as a score. A logistic
        regression has no p-value: its pval is NaN."""
        use_stat = self.method in SCORE_METRICS
        out = []
        for g, lfc, p, s in zip(self.genes, self.logfoldchanges, self.pvals, self.stats):
            out.append({
                "gene": g,
                "logfoldchange": float(lfc),
                "pval": float(p),
                "score": float(s) if use_stat and np.isfinite(s) else None,
            })
        return out

    def profile(self) -> tuple[list[str], list[float]]:
        """Genes with a finite statistic, and the statistic: what TF and pathway
        activity is scored on (core/activity.py score_profile)."""
        keep = np.isfinite(self.stats)
        return [g for g, k in zip(self.genes, keep) if k], self.stats[keep].tolist()


_results: OrderedDict[str, StoredResult] = OrderedDict()
_lock = threading.Lock()


def describe(comparison: dict[str, Any]) -> str:
    """A result's readable label from its comparison: "selection (412 cells) vs
    rest (t-test)", "CD14 Mono: STIM vs CTRL (Wilcoxon)", "All cells: STIM vs
    CTRL (pseudobulk DESeq2)"."""
    method = METHOD_NAMES.get(comparison.get("method", "wilcoxon"), str(comparison.get("method")))
    pb = PB_METHOD_NAMES.get(comparison.get("pb_method") or "")
    if comparison.get("method") == "pseudobulk" and pb:  # core/pseudobulk.py options
        method = f"pseudobulk {pb}" + (f" + RUV k={comparison['ruv_k']}" if comparison.get("ruv_k") else "")
        if comparison.get("covariates"):
            method += " + " + ", ".join(comparison["covariates"])
    if comparison.get("layer"):  # the CITE-seq proteins were tested (api/v1/de.py)
        method += ", " + ("protein CLR" if comparison["layer"] == "protein" else "protein counts")
    if comparison.get("mode") == "selection":
        n = comparison.get("n_a")
        size = f" ({n:,} cells)" if isinstance(n, int) else ""
        return f"{comparison.get('label') or 'selection'}{size} vs rest ({method})"
    if comparison.get("mode") == "trend":  # api/v1/de.py /de/trend
        from scview.core.trend import order_text

        within = comparison.get("within_value")
        if isinstance(within, list):
            within = ", ".join(map(str, within))
        scope = within if comparison.get("within_column") and within is not None else "All cells"
        bend = " + bend" if comparison.get("trend") == "linear+quadratic" else ""
        return (f"{scope}: trend{bend} over "
                f"{order_text(comparison.get('levels') or [], comparison.get('scores'))} ({method})")
    if comparison.get("mode") != "groups":
        return f"DE result ({method})"
    within = comparison.get("within_value")
    if isinstance(within, list):  # several subgroups pooled
        within = ", ".join(map(str, within))
    scope = within if comparison.get("within_column") and within is not None else "All cells"
    return f"{scope}: {comparison.get('group_a')} vs {comparison.get('group_b')} ({method})"


def remember(
    dataset_id: str,
    genes: Iterable[Any],
    method: str = "wilcoxon",
    min_pct: float | None = None,
    n_skipped: int = 0,
    comparison: dict[str, Any] | None = None,
    adaptor: Any = None,
    bend: Iterable[Any] | None = None,
) -> str:
    """Keep a DE result's genes (objects with gene, logfoldchange, pval, and
    optionally pval_adj and stat), the prefilter that chose them and what was
    compared; returns the id to ask for them by. Also kept in the results store
    (with the data's fingerprint when the adaptor is given), so the id still
    works after a restart. ``bend``: a trend's bend rows (objects with gene, bend, stat, pval,
    pval_adj), kept as ``StoredResult.bend``."""
    rows = list(genes)
    comparison = {**(comparison or {}), "method": method}
    adj = None
    if any(hasattr(g, "pval_adj") for g in rows):
        adj = np.array([np.nan if getattr(g, "pval_adj", None) is None else g.pval_adj for g in rows],
                       dtype=np.float64)
    stored = StoredResult(
        dataset_id=dataset_id,
        genes=[str(g.gene) for g in rows],
        logfoldchanges=np.array([g.logfoldchange for g in rows], dtype=np.float64),
        pvals=np.array([np.nan if g.pval is None else g.pval for g in rows], dtype=np.float64),
        stats=np.array(
            [np.nan if getattr(g, "stat", None) is None else g.stat for g in rows], dtype=np.float64
        ),
        method=method,
        min_pct=min_pct,
        n_skipped=n_skipped,
        pvals_adj=adj,
        label=describe(comparison),
        comparison=comparison,
        bend=_bend_arrays(bend) if bend is not None else None,
    )
    result_id = uuid.uuid4().hex
    with _lock:
        _results[result_id] = stored
        while len(_results) > KEEP:
            _results.popitem(last=False)
    future = results_store.keep(dataset_id, KIND, stored, key=stored.label, label=stored.label,
                                params=comparison, result_id=result_id, adaptor=adaptor)
    if adaptor is not None and method in SCORE_METRICS:
        result_facts.remember_last(adaptor, KIND, stored, result_id if future is not None else None, stored.label)
    return result_id


def _bend_arrays(rows: Iterable[Any]) -> dict[str, np.ndarray]:
    rows = list(rows)
    return {
        "genes": np.array([str(b.gene) for b in rows], dtype=str),
        "bend": np.array([b.bend for b in rows], dtype=np.float64),
        "stats": np.array([np.nan if b.stat is None else b.stat for b in rows], dtype=np.float64),
        "pvals": np.array([b.pval for b in rows], dtype=np.float64),
        "pvals_adj": np.array([b.pval_adj for b in rows], dtype=np.float64),
    }


def _put(result_id: str, stored: StoredResult) -> None:
    with _lock:
        _results[result_id] = stored
        while len(_results) > KEEP:
            _results.popitem(last=False)


def recall(dataset_id: str, result_id: str) -> StoredResult | None:
    """The stored result, or None when it is gone (deleted too) or belongs to another dataset."""
    if results_store.was_deleted(result_id):
        return None
    with _lock:
        stored = _results.get(result_id)
        if stored is not None:
            if stored.dataset_id != dataset_id:
                return None
            _results.move_to_end(result_id)
            return stored
    stored = results_store.recall(dataset_id, result_id, KIND)
    if not isinstance(stored, StoredResult) or stored.dataset_id != dataset_id:
        return None
    _put(result_id, stored)
    return stored


def list_results(dataset_id: str) -> list[tuple[str, StoredResult]]:
    """This dataset's kept results with their ids, newest first (without
    touching the order in which they drop out); after a restart, the newest
    KEEP from the results store."""
    with _lock:
        items = {rid: r for rid, r in _results.items()
                 if r.dataset_id == dataset_id and not results_store.was_deleted(rid)}
    for e in results_store.entries(dataset_id, KIND):
        if len(items) >= KEEP:
            break
        if e["id"] in items or e["status"] == "superseded":
            continue
        stored = results_store.recall(dataset_id, e["id"], KIND)
        if isinstance(stored, StoredResult) and stored.dataset_id == dataset_id:
            items[e["id"]] = stored
    out = sorted(items.items(), key=lambda item: item[1].created_at, reverse=True)
    return out[:KEEP]


def _describe(r: StoredResult) -> result_facts.Described:
    """One cell-level run for the co-pilot: what it compared, its hits and top genes."""
    from scview.core.screen_facts import de_text

    c = r.comparison or {}
    head, lines, _ = de_text(r, COPILOT_GENES)
    within = c.get("within_value")
    names = [c.get("group_a"), c.get("group_b"), c.get("group"), c.get("column"), c.get("within_column"),
             *(within if isinstance(within, list) else [within]), METHOD_NAMES.get(r.method)]
    return result_facts.Described(
        detail=head, lines=[f"- {ln}" for ln in lines], terms=tuple(str(x) for x in names if x is not None),
        columns=(c.get("column"), c.get("within_column")))


def grounding_lines(adaptor, obs: Any, query: str = "", view_context: dict | None = None,
                    ) -> tuple[list[str], list[result_facts.Cite]]:
    """For the co-pilot: every stored cell-level DE run (core/result_facts.py: an index line each,
    the numbers of the newest and those the question names, stale ones listed only)."""
    facts = result_facts.collect(
        adaptor, KIND, TAG, _describe, obs, need_fingerprint=True,
        only=lambda e: (e.get("params") or {}).get("method") in SCORE_METRICS)
    return result_facts.block(
        "Cell-level DE", facts, query, view_context,
        ["- Cell-level tests take every cell as a replicate, so their p values overstate the evidence across donors."],
        fill=False)


def clear() -> None:
    with _lock:
        _results.clear()
