"""Each cluster's evidence in plain words: what scView's rules read, and what they decided.

A per-cluster probability model (type / low quality / random markers / doublet) failed its
pre-registered checks against the hard rules it softened (2026-11-12, research/cluster-probabilities:
worse Brier, 7 of 12 visible doublets against 12 of 12), so the decisions stay rules (cluster QC
flags, ``pipeline.decide_clusters``) and this module only says why, never as a probability:

- markers vs random genes: the list's best marker-database p against the p that 1 in 10 random
  lists of the same number of database genes reach (``core/marker_randomness.py``, the annotator's
  own check, on the annotator's own lists), over the types of the dataset's tissue when it is known
  (obs ``tissue``, else the title: ``marker_db.tissue_types``; v0.80, kidney clusters "matched"
  Paneth cells and retinal bipolar cells);
- QC: median genes and % mito against the typical cluster (the median across clusters), with the
  cluster QC flags that fired;
- doublet-like: the two clusters ``cluster_qc.doublet_like_pair`` picked, the markers they share
  and the RNA against the larger of the two;
- typing, on author or curated groupings only (not cluster numbers): the marker databases' types
  as shares of the evidence, softmax(-log10 p / ``TYPE_TAU``) over the best ``TYPE_TOP`` types,
  summed up the Cell Ontology. On Leiden clusters the top share was over-confident (0.97 stated,
  0.80 on the truth's path); on author groups it held;
- copy number (v0.92): the share of the cluster's cells in CNV-high clusters of the saved
  copy-number result (``cnv.high_groups``), when there is one; a mostly CNV-high cluster is never
  labelled by scView, and its one-donor line says tumour cells are private to a patient;
- absent markers (v1.02): a label of the grouping (any annotation step's ``<target>_qualified`` record)
  whose type lacks a gene most of the cluster's cells detect (``core/absent_markers.py``);
- the decision: what the latest AI annotation of the grouping recorded, else what it would decide.

Reads stored results only (markers, cluster QC, the databases and ontology on disk: never
downloads, never runs markers), cached per loaded dataset object.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from scview.core import cluster_qc, marker_randomness, marker_selection
from scview.core.object_cache import ObjectCache

logger = logging.getLogger(__name__)

TAG = "result:evidence"
N_MARKERS = 25  # the annotator's list (pipeline._top_markers_per_group)
TYPE_TAU = 3.37  # fitted on author groups of 6 datasets (research/cluster-probabilities, LODO 3.06-3.37)
TYPE_TOP = 30
TYPE_MIN_SHARE = 0.15  # a deeper type is named from this share of the evidence
TYPE_SHOWN = 3
CALL_SHARE = 0.5
GENERIC_SHARE = 0.25  # CL terms above this share of all terms say nothing about cell type
_NUMBERS = re.compile(r"^\d+(?:[,._-]\d+)*$")

FLAG_WORDS = {
    "low_quality": "low quality (few genes and high mito)",
    "high_mito": "high mito",
    "low_genes": "few genes",
    "doublet_rich": "doublet-rich",
    "doublet_like": "doublet-like",
    "stress_driven": "stress-driven",
    "hb_ambient": "ambient haemoglobin",
    "cycling": "cycling",
    "low_malat1": "low MALAT1",
    "small": "very small",
    "nuclei_mito": "mito RNA in nuclei",
    "low_content": "low RNA for its identity",
    "noncoding_markers": "non-coding markers",
    "sex_markers": "sex genes lead its markers",
    "one_donor": "mostly one donor",
    "receptor_split": "split by immune receptor V genes",
    "receptor_clone": "clonal (immune receptor V genes lead)",
    "one_gene": "set apart by one gene alone",
}
_DAMAGE = ("low_quality", "high_mito")


class Line(BaseModel):
    kind: Literal["markers", "qc", "doublet", "content", "makeup", "cnv", "typing", "absent", "decision"]
    text: str
    fired: bool = False  # this is why a rule fired


class ClusterEvidence(BaseModel):
    group: str
    n_cells: int = 0
    label: str | None = None  # the label scView gave (or would give) itself, without the AI
    decided: bool = False  # True: recorded by an AI annotation run; False: what the rules would do
    flags: list[str] = []
    lines: list[Line] = []


class EvidenceReport(BaseModel):
    column: str
    n_groups: int = 0
    markers: bool = False  # the column has stored markers
    typing: bool = False  # database typing shown (author or curated grouping)
    annotation: str | None = None  # the output column of the recorded AI annotation, if any
    notes: list[str] = []
    clusters: list[ClusterEvidence] = []


# ---------------------------------------------------------------------------
# Words


def p_text(log10p: float) -> str:
    """-log10 p as the app writes small p values in evidence: 1e-3.4."""
    if log10p >= 300:
        return "below 1e-300"
    if log10p < 0.05:
        return "1"
    return f"1e-{log10p:.1f}"


def _n(v: float) -> str:
    return f"{v:,.0f}"


def _share(m: float) -> str:
    return f"{round(100 * m)}%"


def is_curated(labels: list[str]) -> bool:
    """Named groupings (an author's cell types, curated labels) get typing lines; cluster numbers
    ("3", a subcluster's "3,1") do not, whatever the column is called (Kang's cell types are 'cluster')."""
    return not all(_NUMBERS.match(str(v)) for v in labels)


def databases_text(check: marker_randomness.RandomCheck | None) -> str:
    """The source the lists were scored against when there is one ("PanglaoDB": QA round 13 read "the
    marker databases" for PanglaoDB alone), else "the marker databases"."""
    srcs = check.sources if check is not None else []
    return srcs[0] if len(srcs) == 1 else "the marker databases"


def _unused_note(adata, db, check: marker_randomness.RandomCheck) -> str | None:
    """The databases the marker lines could not use, and why (``marker_db.unused_note``); best effort."""
    from scview.core import marker_db as mdb

    try:
        return mdb.unused_note(mdb.unused("annotate", mdb._species(adata, None)[0], db), check.sources,
                               "the marker lines")
    except Exception as exc:  # noqa: BLE001 - a note only
        logger.info("Evidence: unused marker databases not read: %s", exc)
        return None


def markers_line(group: str, check: marker_randomness.RandomCheck | None, has_list: bool) -> Line | None:
    if check is None:
        return None
    if not has_list:
        return Line(kind="markers", text="No stored markers pass the marker filters, so they cannot be compared.")
    sc = check.scores.get(group)
    where = databases_text(check)
    if not sc:
        return Line(kind="markers", text=f"None of its markers are in {where}, so they cannot be "
                                         "compared with random genes.")
    best, kind, n = sc["best_log10p"], sc["best_type"], sc["named"]
    cut = sc.get("null_cut")
    if cut is None:
        short = sc.get("short_cut")
        if short is None:
            return Line(kind="markers", text=(
                f"Only {n} of its markers are in {where} (best match {kind}, p {p_text(best)}): too few "
                f"to compare with random genes (that needs {marker_randomness.MIN_NAMED_WEAK})."))
        # 2-9 database genes (v1.01): the weak-match bar only; a label on such a list was named with no doubt
        weak = marker_randomness.weak_match(check, group)
        head = f"Only {n} of its markers are in {where}"
        if weak and weak["random"]:
            return Line(kind="markers", fired=True, text=(
                f"{head}, and they do not beat 9 of 10 random lists of {n} database genes: best p {p_text(best)} "
                f"({kind}), while 1 in 10 random lists reach {p_text(short)}. A label from them is a guess."))
        return Line(kind="markers", fired=weak is not None, text=(
            f"{head}; their best match, {kind} at p {p_text(best)}, beats 9 of 10 random lists of {n} database "
            f"genes (1 in 10 reach {p_text(short)})"
            + (", but by less than 10-fold: a weak match." if weak else ".")))
    # The bar is the 90th percentile of random lists: "beats 9 of 10", never "better than random".
    if group in check.flagged:
        return Line(kind="markers", fired=True, text=(
            f"Markers do not beat 9 of 10 random lists of {n} database genes: best p {p_text(best)} ({kind}), "
            f"while 1 in 10 random lists reach {p_text(cut)}."))
    # Less than 10-fold past the bar (marker_randomness.weak_match, v0.97): said, as the annotator says it
    weak = marker_randomness.weak_match(check, group) is not None
    return Line(kind="markers", fired=weak, text=(
        f"Markers match {kind} at best p {p_text(best)}, which beats 9 of 10 random lists of {n} database "
        f"genes (1 in 10 reach {p_text(cut)})"
        + (", but by less than 10-fold: a weak match." if weak else ".")))


def qc_line(row: cluster_qc.ClusterQC, typical: dict[str, float]) -> Line:
    parts = []
    if row.median_genes is not None and typical.get("median_genes"):
        parts.append(f"{_n(row.median_genes)} genes vs {_n(typical['median_genes'])} typical")
    if row.median_pct_mt is not None and typical.get("median_pct_mt") is not None:
        mito = f"{cluster_qc.mito_text(row.median_pct_mt)} vs {cluster_qc.mito_text(typical['median_pct_mt'])} mito"
        if typical["median_pct_mt"] < cluster_qc.NUCLEI_MITO_MEDIAN and row.mt_detected is not None \
                and typical.get("mt_detected") is not None:
            # Nuclei: the median cell has no mito read, so say how many cells have one
            mito += (f" (mito reads in {row.mt_detected:.0%} of its cells vs {typical['mt_detected']:.0%}, mean "
                     f"{cluster_qc.mito_text(row.mean_pct_mt or 0.0)} vs "
                     f"{cluster_qc.mito_text(typical.get('mean_pct_mt') or 0.0)})")
        parts.append(mito)
    if "doublet_rich" in row.flags and row.doublet_fraction is not None and typical.get("doublet_fraction") is not None:
        parts.append(f"{row.doublet_fraction:.0%} vs {typical['doublet_fraction']:.0%} predicted doublets")
    text = "; ".join(parts) or f"{row.n_cells:,} cells"
    if row.flags:
        text += ". Cluster QC flags it " + ", ".join(FLAG_WORDS.get(f, f.replace("_", " ")) for f in row.flags) + "."
    else:
        text += ". No cluster QC flag."
    # nuclei_mito is a caution read from these numbers: the line is why it fired
    return Line(kind="qc", text=text, fired=any(f in (*_DAMAGE, "nuclei_mito") for f in row.flags))


def doublet_line(row: cluster_qc.ClusterQC, rows: dict[str, cluster_qc.ClusterQC]) -> Line | None:
    if "doublet_like" not in row.flags or len(row.doublet_like_of) != 2:
        return None
    a, b = row.doublet_like_of
    ra, rb = rows.get(a), rows.get(b)
    shared = ""
    if len(row.doublet_like_shared) == 4:
        in_a, in_b, either, k = row.doublet_like_shared
        shared = f": {either} of its {k} top markers are theirs ({in_a} of {a}'s, {in_b} of {b}'s)"
    rna = ""
    if ra and rb and row.median_counts and ra.median_counts and rb.median_counts:
        big = ra if ra.median_counts >= rb.median_counts else rb
        rna = (f", and its cells carry {row.median_counts / big.median_counts:.1f}x the RNA of {big.group} "
               f"({_n(row.median_counts)} vs {_n(big.median_counts)} median counts)")
    return Line(kind="doublet", fired=True, text=f"Looks like a mix of {a} and {b}{shared}{rna}.")


def content_line(row: cluster_qc.ClusterQC, rows: dict[str, cluster_qc.ClusterQC]) -> Line | None:
    """``low_content``: the cluster whose identity it shares, and how much less RNA it carries."""
    o = rows.get(row.low_content_of or "")
    if "low_content" not in row.flags or o is None or len(row.low_content_shared) != 2:
        return None
    shared, k = row.low_content_shared
    if not (row.median_counts and o.median_counts and row.median_genes and o.median_genes):
        return None
    return Line(kind="content", fired=True, text=(
        f"Looks like {o.group} with less RNA: {shared} of its {k} top markers are {o.group}'s, but its cells carry "
        f"{row.median_counts / o.median_counts:.2f}x the counts ({_n(row.median_counts)} vs {_n(o.median_counts)} "
        f"median) and {row.median_genes / o.median_genes:.2f}x the genes. Damaged cells, nuclei losing RNA or "
        "ambient droplets split off by depth; its markers against "
        f"{o.group} are likely ambient genes of other types."))


def makeup_line(row: cluster_qc.ClusterQC, cnv_high: bool = False) -> Line | None:
    """``sex_markers`` / ``noncoding_markers``: what leads the marker list; ``one_donor``: whose
    cells it holds (QA-6 and QA-7: a one-patient state read as a type of the disease). A mostly
    CNV-high cluster (``cnv_high``) of one donor is what tumour cells look like (QA round 10)."""
    parts = []
    if "one_donor" in row.flags and row.top_donor and row.top_donor_share is not None:
        if cnv_high:
            parts.append(f"Mostly one donor: {_share(row.top_donor_share)} of its cells are from {row.top_donor}. "
                         "It is CNV-high, and tumour cells are private to each patient: expected, not a batch "
                         "effect.")
        else:
            parts.append(f"Mostly one donor: {_share(row.top_donor_share)} of its cells are from {row.top_donor}, "
                         f"who holds {_share(row.top_donor_share_of_data or 0.0)} of all cells; it may be that "
                         "donor's own state rather than a type or a state of the condition.")
    if "sex_markers" in row.flags and row.sex_markers:
        parts.append(f"Sex genes lead its markers ({', '.join(row.sex_markers)}): it may be one sex's cells "
                     "(or one donor's) of a type split by sex, not a type of its own.")
    if "noncoding_markers" in row.flags and row.noncoding_markers:
        parts.append(f"Its top markers are mostly non-coding or unnamed ({', '.join(row.noncoding_markers[:6])}): "
                     "little to name a cell type by, typical of a technical cluster.")
    v = ", ".join(row.receptor_markers)
    if "receptor_split" in row.flags and v:
        parts.append(f"Split by immune receptor V genes ({v} lead its markers, and they were among the variable "
                     "genes): cells of one type split by the receptor each clone uses. Consider re-running with "
                     "V genes left out of the variable genes before naming it.")
    elif "receptor_clone" in row.flags and v:
        parts.append(f"Receptor V genes lead its markers ({v}): "
                     + ("likely that donor's expanded clone." if "one_donor" in row.flags else
                        "many of its cells share a receptor, an expanded clone or clonal family."))
    if "one_gene" in row.flags and row.one_gene and len(row.one_gene_detection) == 2:
        inside, rest = row.one_gene_detection
        parts.append(f"One gene sets it apart ({row.one_gene}: {cluster_qc.share_text(inside)} of its cells, "
                     f"{cluster_qc.share_text(rest)} of the others; no other gene comes close): it may be cells "
                     "of a neighbouring type split on that gene. Check it with the merge check before naming it.")
    return Line(kind="makeup", fired=True, text=" ".join(parts)) if parts else None


def cnv_line(group: str, cnv_high: dict[str, dict] | None, n_cells: int) -> Line | None:
    """The share of the cluster's cells that the copy-number result calls CNV-high; None without a
    result or when the cluster has none (``cnv_shares``)."""
    if cnv_high is None or group not in cnv_high:
        return None
    g = cnv_high[group]
    share, k = g["share"], g["n_high"]
    if share >= 0.5:
        return Line(kind="cnv", fired=True, text=(
            f"Copy number: {_share(share)} of its cells ({k:,} of {n_cells:,}) are in CNV-high clusters (obs "
            "'cnv_call'): likely malignant by copy number inferred from expression, not a diagnosis."))
    return Line(kind="cnv", text=(f"Copy number: {_share(share)} of its cells ({k:,} of {n_cells:,}) are in "
                                  "CNV-high clusters (obs 'cnv_call')."))


def _cnv_note(adata) -> str:
    """The evidence note on the saved copy-number result: what CNV-high means, or (v0.94) why no
    cell is called."""
    from scview.core import cnv

    try:
        info = cnv.stored(adata)
        context = cnv.summary_context(adata, info) if info is not None else None
    except Exception:  # noqa: BLE001 - a note only
        context = None
    if context is not None and not context["tumour"]:
        return (f"Copy number: no cell is called CNV-high ({context['why']}): the call is made only on tumour "
                "cells (Copy number tab).")
    return ("Copy number: from the saved copy-number result; CNV-high is inferred from expression "
            "(likely malignant cells), not a diagnosis.")


def cnv_shares(adata, column: str) -> tuple[dict[str, dict] | None, dict[str, dict] | None]:
    """(groups with any CNV-high cell, groups mostly CNV-high) for ``column``; (None, None) without a
    copy-number result. Best effort."""
    from scview.core import cnv

    try:
        some = cnv.high_groups(adata, column, min_share=1e-9)
    except Exception as exc:  # noqa: BLE001
        logger.info("Evidence: CNV call not read: %s", exc)
        return None, None
    if some is None:
        return None, None
    return some, {g: v for g, v in some.items() if v["share"] >= 0.5}


# ---------------------------------------------------------------------------
# Typing: database types as shares of the evidence, up the Cell Ontology


class _Hierarchy:
    """Cell Ontology ancestors-or-self without the generic terms."""

    def __init__(self, index):
        self.index = index
        self.terms = index.terms
        self._anc: dict[str, frozenset] = {}
        counts: dict[str, int] = {}
        for cid in self.terms:
            for a in self.up(cid):
                counts[a] = counts.get(a, 0) + 1
        self.generic = frozenset(a for a, n in counts.items() if n > GENERIC_SHARE * len(self.terms))

    def up(self, cid: str) -> frozenset:
        hit = self._anc.get(cid)
        if hit is None:
            seen, stack = {cid}, [cid]
            while stack:
                for p in self.terms[stack.pop()].parents:
                    if p in self.terms and p not in seen:
                        seen.add(p)
                        stack.append(p)
            hit = self._anc[cid] = frozenset(seen)
        return hit

    def anc(self, cid: str | None) -> frozenset:
        return self.up(cid) - self.generic if cid in self.terms else frozenset()


_HIER: dict[int, _Hierarchy] = {}


def _hierarchy(index) -> _Hierarchy | None:
    if index is None:
        return None
    h = _HIER.get(id(index))
    if h is None or h.index is not index:
        h = _HIER[id(index)] = _Hierarchy(index)
    return h


def type_candidates(scorer, genes: list[str], index=None, names: list[str] | None = None) -> list[dict]:
    """The ``TYPE_TOP`` database types (of ``names``, default every open one) by hypergeometric
    score (full sets, as the marker-DB annotation), each placed on the Cell Ontology by its own id,
    else a strict name match."""
    from scview.core import cell_ontology as co

    Q = scorer.query(genes)
    names = scorer.open_names if names is None else names
    if not Q or not names:
        return []
    s, k, _ = scorer.scores(Q, names, full=True)
    out = []
    for i in np.argsort(-s, kind="stable")[:TYPE_TOP]:
        if k[i] <= 0 or s[i] <= 0:
            continue
        name = names[i]
        cl = None
        if index is not None:
            cl = co.clean_id(scorer.sdb.types[name].get("cl") or "")
            if cl not in index.terms:
                cl = co.match_label(name, index)[0]
        out.append({"cell_type": name, "cl_id": cl, "score": float(s[i])})
    return out


def type_shares(cands: list[dict], hier: _Hierarchy | None) -> tuple[list[tuple[str, float]], bool]:
    """([(name, share)], nested): the deepest Cell Ontology term with at least ``CALL_SHARE`` of
    the evidence and the database types below it with at least ``TYPE_MIN_SHARE``, general to
    specific (nested True); else the best types by share (nested False)."""
    if not cands:
        return [], False
    s = np.array([c["score"] for c in cands]) / TYPE_TAU
    p = np.exp(s - s.max())
    p /= p.sum()
    if hier is not None:
        mass: dict[str, float] = {}
        for c, pi in zip(cands, p):
            for a in hier.anc(c["cl_id"]):
                mass[a] = mass.get(a, 0.0) + float(pi)
        ok = [(len(hier.anc(t)), m, t) for t, m in mass.items() if m >= CALL_SHARE]
        if ok:
            _, m, call = max(ok)
            below = {c["cl_id"] for c in cands if c["cl_id"] in hier.terms and c["cl_id"] != call
                     and call in hier.up(c["cl_id"]) and mass.get(c["cl_id"], 0.0) >= TYPE_MIN_SHARE}
            deeper = sorted(below, key=lambda t: (-mass[t], -len(hier.anc(t))))[: TYPE_SHOWN - 1]
            return [(hier.index.name(t) or t, mass[t]) for t in [call, *deeper]], True
    by: dict[str, float] = {}
    for c, pi in zip(cands, p):
        by[c["cell_type"]] = by.get(c["cell_type"], 0.0) + float(pi)
    top = sorted(by.items(), key=lambda kv: -kv[1])[:TYPE_SHOWN]
    return [(n, m) for n, m in top if m >= TYPE_MIN_SHARE] or top[:1], False


def typing_line(shares: list[tuple[str, float]], nested: bool) -> Line | None:
    if not shares:
        return None
    (n0, m0), rest = shares[0], shares[1:]
    head = f"{n0} ({_share(m0)} of the evidence)"
    more = ", ".join(f"{n} ({_share(m)})" for n, m in rest)
    if nested:  # the term holding most of the evidence, then the types below it
        return Line(kind="typing", text=f"Marker databases: {head}" + (f" > {more}." if more else "."))
    return Line(kind="typing", text="Marker databases, split: " + ", ".join([head, *([more] if more else [])]) + ".")


# ---------------------------------------------------------------------------
# The decision


def absent_lines(adata, column: str) -> dict[str, list[Line]]:
    """{group: lines} for the labels of ``column``'s groups that an absent marker contradicts, from every
    annotation's qualifier record grouped by ``column`` (``label_qualifiers``: entries with ``absent``)."""
    from scview.core import label_qualifiers

    out: dict[str, list[Line]] = {}
    for key in sorted(str(k) for k in adata.uns.keys()):
        if not key.endswith(label_qualifiers.RECORD_SUFFIX):
            continue
        target = key[: -len(label_qualifiers.RECORD_SUFFIX)]
        rec = label_qualifiers.read(adata, target)
        if not rec or rec.get("groupby") != column or target not in adata.obs.columns:
            continue
        # a record outlives label edits and moved cells: only groups still carrying the judged label
        labels = label_qualifiers.cluster_labels(adata, column, target) or {}
        for g, e in (rec.get("clusters") or {}).items():
            absent = e.get("absent") if isinstance(e, dict) else None
            if labels.get(str(g)) != e.get("label"):
                continue
            if isinstance(absent, dict) and absent.get("evidence"):
                out.setdefault(str(g), []).append(Line(kind="absent", fired=True, text=(
                    f"Labelled {e.get('label')} in '{target}', but {absent['evidence']}: its cells may be another "
                    "type or a mixture.")))
    return out


def recorded_annotation(adata, column: str) -> dict | None:
    """The latest AI annotation step on ``column``: {target, mapping, record} (None: none, or the
    grouping's latest annotation was another method)."""
    from scview.core import provenance

    active = adata.uns.get("scview_active_clustering")
    for h in reversed(provenance.read_provenance(adata).get("history", [])):
        if h.get("step") != "cell_type_annotation":
            continue
        p = h.get("params") or {}
        if (p.get("annotation_groupby") or active) != column:
            continue
        target = p.get("annotation_target") or "cell_type"
        mapping = adata.uns.get(f"{target}_llm_mapping")
        if not hasattr(mapping, "keys"):
            return None
        return {"target": target, "mapping": {str(k): str(v) for k, v in dict(mapping).items()}, "record": p}
    return None


def _ids(v) -> list[str]:
    return [str(x) for x in v] if isinstance(v, list | tuple | np.ndarray) else []


def decision_line(group: str, rec: dict | None, rules: dict[str, list[str]],
                  check: marker_randomness.RandomCheck | None) -> tuple[Line | None, str | None, bool]:
    """(line, scView's own label, recorded): from the annotation's record when there is one,
    else what ``pipeline.decide_clusters`` would decide now."""
    from scview.core.pipeline import (
        CNV_NOTED,
        HIGH_MITO_RICH,
        IMMATURE_MARKERS,
        LOW_QUALITY_LABEL,
        RANDOM_NOTED,
        RANDOM_RICH,
        UNCHECKED_TO_AI,
        UNIDENTIFIED_LABEL,
    )

    best = (check.best.get(group) if check else None) or "a type"
    src = rec["record"] if rec else rules
    # llm_random_markers: an annotation of v0.71.0-v0.74.0 labelled those clusters Unidentified itself
    low, unid, noted, to_ai, unchecked, rich, cnv = (_ids(src.get(k)) for k in (
        "llm_decided_low_quality", "llm_random_markers", RANDOM_NOTED, "llm_high_mito_type_to_ai",
        UNCHECKED_TO_AI, RANDOM_RICH, CNV_NOTED))
    mito_rich = _ids(src.get(HIGH_MITO_RICH))
    told_mito = ("its cells have high mitochondrial RNA but at least the typical number of genes "
                 "(damaged cells lose genes), so it may not be damaged")
    label = LOW_QUALITY_LABEL if group in low else UNIDENTIFIED_LABEL if group in unid else None
    told = "its markers do not beat 9 of 10 random gene lists of the same size against the marker databases"
    if group in rich:
        told += ", and that its cells have at least the typical number of genes (unusual, not damaged)"
    told_cnv = "it is CNV-high in the copy-number result (likely tumour cells), so it is not low quality"
    if rec:
        where = f"'{rec['target']}'"
        if label:
            return Line(kind="decision", fired=True, text=(
                f"scView labelled this {label} itself in {where}, without asking the AI.")), label, True
        named = rec["mapping"].get(group)
        if group in cnv:
            return Line(kind="decision", text=(
                f"The AI was told that {told_cnv}{f', and named it {named}' if named else ''} in {where}.")), \
                None, True
        if group in noted:
            return Line(kind="decision", text=(
                f"The AI was told that {told}"
                f"{f', and named it {named}' if named else ''} in {where}.")), None, True
        if group in to_ai:
            return Line(kind="decision", text=(
                f"High mito, but its markers best match {best}, a cell type with much mitochondrial RNA by nature, "
                f"so the AI was asked{f' and named it {named}' if named else ''} in {where}.")), None, True
        if group in mito_rich:
            return Line(kind="decision", text=(
                f"The AI was told that {told_mito}{f', and named it {named}' if named else ''} in {where}.")), \
                None, True
        if group in unchecked:
            return Line(kind="decision", text=(
                "Damaged by cluster QC, but the marker databases were not available to read its type, so the AI "
                f"was asked{f' and named it {named}' if named else ''} in {where}.")), None, True
        immature = (src.get(IMMATURE_MARKERS) or {}).get(group) if isinstance(src.get(IMMATURE_MARKERS), dict) \
            else None
        if named and isinstance(immature, dict):
            return Line(kind="decision", fired=True, text=(
                f"The AI named it {named} in {where}, but its markers best match {immature.get('best_type')}, a "
                f"progenitor or immature type, so '{rec['target']}_qualified' says so.")), None, True
        if named:
            return Line(kind="decision", text=f"The AI named it {named} in {where}."), None, True
        return None, None, False
    if label:
        return Line(kind="decision", fired=True, text=(
            f"AI annotation would label this {label} itself, without asking the AI.")), label, False
    if group in cnv:
        return Line(kind="decision", text=(
            f"AI annotation would ask the AI with a note that {told_cnv}.")), None, False
    if group in noted:
        return Line(kind="decision", text=(
            f"AI annotation would ask the AI with a note that {told}: a state the databases lack "
            "can look like this.")), None, False
    if group in to_ai:
        return Line(kind="decision", text=(
            f"High mito, but its markers best match {best}, a cell type with much mitochondrial RNA by nature: "
            "AI annotation would still ask the AI.")), None, False
    if group in mito_rich:
        return Line(kind="decision", text=(
            f"AI annotation would ask the AI with a note that {told_mito}.")), None, False
    if group in unchecked:
        return Line(kind="decision", text=(
            "Damaged by cluster QC. AI annotation downloads the marker databases first and labels it Low-quality "
            "cells itself unless its markers match a cell type with much mitochondrial RNA by nature; without "
            "them it asks the AI.")), None, False
    return None, None, False


# ---------------------------------------------------------------------------
# All together


def build(adata, column: str, report: cluster_qc.ClusterQCReport, db=None, index=None) -> EvidenceReport:
    """Every cluster's evidence lines (call in a worker thread: reads the dataset, changes nothing).
    ``db`` / ``index``: the marker databases and the Cell Ontology on disk, or None."""
    from scview.core import marker_db as mdb
    from scview.core.pipeline import decide_clusters

    out = EvidenceReport(column=column, n_groups=report.n_groups)
    markers = marker_selection.group_markers(adata, column, n=N_MARKERS)
    out.markers = bool(markers)
    check = None
    if not markers:
        out.notes.append(f"No marker genes for '{column}': compute them (Unified View > Markers) to compare "
                         "each cluster's markers with the marker databases and with random genes.")
    elif db is None:
        out.notes.append("The marker databases are not downloaded yet, so markers are not compared with them "
                         "(they download on first use of the marker database check or annotation).")
    else:
        try:
            check = marker_randomness.check(adata, markers, db)
            if note := _unused_note(adata, db, check):
                out.notes.append(note)
            if check.tissue:
                out.notes.append(f"Marker databases: only the cell types of {', '.join(check.tissue['organs'])} "
                                 f"and those found in every tissue are compared (the tissue from "
                                 f"{check.tissue['from']}).")
            if check.skipped:
                out.notes.append(f"Markers not compared with the databases: {check.skipped}.")
                check = None
        except Exception as exc:  # noqa: BLE001 - best effort, as in the annotator
            logger.info("Evidence: random-marker check skipped: %s", exc)
            check = None
    # No check (databases not on disk, or it failed): no type is read, as in the annotator
    cnv_some, cnv_high = cnv_shares(adata, column)
    rules = decide_clusters(check or marker_randomness.RandomCheck(skipped="not compared"), report,
                            markers, cnv_high)[1] if markers else {}
    if cnv_some is not None:
        out.notes.append(_cnv_note(adata))
    rec = recorded_annotation(adata, column)
    out.annotation = rec["target"] if rec else None

    groups = [r.group for r in report.clusters]
    scorer = hier = names = None
    if check is not None and is_curated(groups):
        try:
            sp, _ = mdb._species(adata, None)
            scorer = mdb.Scorer(db.species(sp, db.view("annotate", sp)), mdb.measured_genes(adata))
            names, _ = mdb.tissue_names(db, scorer, adata)  # the same types as the check above
            hier = _hierarchy(index)
            out.typing = True
        except Exception as exc:  # noqa: BLE001
            logger.info("Evidence: typing skipped: %s", exc)
    elif check is not None:
        out.notes.append("Database types are shown as shares of the evidence on named groupings only: on "
                         "clusters they read more certain than they are.")

    rows = {r.group: r for r in report.clusters}
    try:
        absent = absent_lines(adata, column)
    except Exception as exc:  # noqa: BLE001 - a line only
        logger.info("Evidence: absent-marker lines skipped: %s", exc)
        absent = {}
    for r in report.clusters:
        g = r.group
        ev = ClusterEvidence(group=g, n_cells=r.n_cells, flags=list(r.flags))
        if (m := markers_line(g, check, bool(markers.get(g)))) is not None:
            ev.lines.append(m)
        ev.lines.append(qc_line(r, report.typical))
        if (d := doublet_line(r, rows)) is not None:
            ev.lines.append(d)
        for extra in (content_line(r, rows), makeup_line(r, bool(cnv_high and g in cnv_high)),
                      cnv_line(g, cnv_some, r.n_cells)):
            if extra is not None:
                ev.lines.append(extra)
        if scorer is not None and markers.get(g):
            shares, nested = type_shares(type_candidates(scorer, markers[g], index, names), hier)
            if (t := typing_line(shares, nested)) is not None:
                ev.lines.append(t)
        ev.lines += absent.get(g, [])
        line, label, recorded = decision_line(g, rec, rules, check)
        if line is not None:
            ev.lines.append(line)
            ev.label, ev.decided = label, recorded
        out.clusters.append(ev)
    return out


_CACHE = ObjectCache()


def _key(adata, column: str, db, index) -> tuple:
    from scview.core import provenance
    from scview.core.ora_background import resolve_markers_key

    codes = pd.factorize(adata.obs[column].astype(str))[0]
    labels = hashlib.sha1(np.ascontiguousarray(codes).tobytes()).hexdigest()
    mkey = resolve_markers_key(adata.uns, column)
    return ("evidence", column, labels, mkey, id(adata.uns.get(mkey)) if mkey else 0,
            id(adata.uns.get(provenance.UNS_KEY)), id(adata.uns.get("scview_cnv")),  # cnv.UNS_KEY
            tuple(map(str, adata.obs.columns)), id(db), id(index),
            tuple(id(v) for k, v in adata.uns.items() if str(k).endswith("_qualifiers")))  # absent-marker lines


def _on_disk():
    """(marker databases, Cell Ontology index) from disk, never fetched; None for each missing."""
    from scview.core import cell_ontology
    from scview.core import marker_db as mdb

    try:
        db = mdb.load(mdb.marker_db_dir())
    except Exception as exc:  # noqa: BLE001
        logger.info("Evidence: marker databases unreadable: %s", exc)
        db = None
    try:
        index = cell_ontology.loaded() if db is not None else None
    except Exception as exc:  # noqa: BLE001
        logger.info("Evidence: Cell Ontology unreadable: %s", exc)
        index = None
    return db, index


def for_adaptor(adaptor, column: str | None = None) -> EvidenceReport:
    """``build`` for a loaded dataset, answered from memory while nothing it reads has changed.
    Raises ``ValueError`` for a column cluster QC cannot group by."""
    adata = adaptor.adata
    col = column or cluster_qc.default_grouping(adata)
    if not col:
        raise ValueError("No clustering yet: run clustering, or pick a grouping column.")
    if col not in adata.obs.columns:
        raise ValueError(f"Column '{col}' not found in obs.")
    db, index = _on_disk()
    key = _key(adata, col, db, index)
    hit = _CACHE.get(adata, key)
    if hit is None:
        hit = build(adata, col, cluster_qc.for_adaptor(adaptor, col), db, index)
        _CACHE.put(adata, hit, key)
    return hit


def cached(adaptor, column: str | None = None) -> EvidenceReport | None:
    """The cached report for ``column`` (default grouping), or None: never computes (the co-pilot
    builds its facts on the event loop; ``api/v1/assistant`` warms this in a thread)."""
    adata = adaptor.adata
    col = column or cluster_qc.default_grouping(adata)
    if not col or col not in adata.obs.columns:
        return None
    db, index = _on_disk()
    return _CACHE.get(adata, _key(adata, col, db, index))


def evidence_tag(column: str, group: str) -> str:
    return f"{TAG}:{column}:{group}"


def grounding_block(report: EvidenceReport, max_clusters: int = 20) -> tuple[list[str], list[tuple[str, str]]]:
    """Prompt lines + ``(tag, detail)`` citations: every cluster with a decision, a flag or a line
    that fired, then one line for the rest."""
    if not report.clusters:
        return [], []
    listed = [c for c in report.clusters if c.label or c.flags or any(ln.fired for ln in c.lines)]
    head = f"{TAG}:{report.column}"
    lines = [f"\n## Why each cluster was labelled or flagged (evidence for scView's rules, no probabilities; "
             f"column '{report.column}') [{head}]"]
    cites: list[tuple[str, str]] = [(head, f"{report.column}: evidence for {len(report.clusters)} clusters")]
    for c in listed[:max_clusters]:
        tag = evidence_tag(report.column, c.group)
        lines.append(f"- **{c.group}** [{tag}]: " + " ".join(ln.text for ln in c.lines))
        cites.append((tag, f"{c.group}: " + (c.label or ", ".join(c.flags) or "evidence")))
    if len(listed) > max_clusters:
        lines.append(f"- {len(listed) - max_clusters} more clusters have a flag or a decided label (Data Assessment "
                     f"> Cluster QC) [{head}]")
    if rest := len(report.clusters) - len(listed):
        lines.append(f"- The other {rest} clusters: no cluster QC flag and no label decided by scView [{head}]")
    for n in report.notes:
        lines.append(f"- Note: {n}")
    return lines, cites
