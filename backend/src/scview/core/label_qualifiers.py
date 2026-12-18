"""Marker qualifiers for cluster labels that do not tell clusters apart.

An annotator often gives two clusters the same name ("CD14+ monocytes" for the
control and the stimulated cells), or a name that says little about the cluster
("T cells / NK cells", "Unknown", "Low-quality cells"). Such a cluster gets a
short qualifier from the genes that set it apart, "CD14+ monocytes (ISG15+ IFIT3+)",
in a column beside the labels (``<target>_qualified``). The labels themselves stay
clean, so their Cell Ontology match is unchanged.

Deterministic (no LLM), from the per-cluster means and detection fractions of the
matrix the cluster markers were ranked on (log-normalised):

- a label shared by several clusters: each is compared with the others of that
  label, pooled. Up to ``MAX_PLUS`` genes clearly higher (``gene+``) and, more
  sparingly, ``MAX_MINUS`` gene the others clearly express and it does not (``gene-``),
  only in a slot the higher genes left free (two genes at most);
- a mixture, doublet or no-type label of one cluster: compared with all other
  clusters, pooled; higher genes only (a gene missing against everything else
  says nothing).

A gene must clear every cutoff to stand out; when none does, the cluster keeps its
plain label rather than a weak qualifier. Immunoglobulin genes qualify only B and plasma
labels, T-cell receptor genes only T and NK labels (``_IG`` / ``_TR``, v0.92): elsewhere they
are ambient RNA of plasma or T cells (QA round 10, breast tumours: "LummHR-SCGB (IGKV3-20+
IGKV3-15+)" on luminal cells and "CD4-Treg (IGKV1-5+ IGKV3-20+)" on T cells). The record (``uns["<target>_qualifiers"]``,
JSON) keeps each cluster's genes, what it was compared with and the cutoffs.

Since v0.97 the annotator can also hand over an evidence note per cluster (``apply(notes=)``), shown
before the genes: "Oligodendrocytes (weak marker match)" for a marker-score label its markers match
weakly, "Astrocytes (radial glia markers)" for an AI label whose markers best match a progenitor type
(``pipeline._label_notes``). A note stays through a rename of other labels, not of its own. Since v1.02 a
label whose type lacks a gene most of the cluster's cells detect gets "Plasma cells (absent marker MS4A1
detected)" (``core/absent_markers.py``; the entry keeps ``absent``, read by ``cluster_evidence``).
Since v1.04 a new name for one label keeps the recorded genes when they cannot change
(``stored_for_rename``): a dataset on disk is then renamed without reading its matrix.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scview.core.gene_filters import is_ribo_mito

logger = logging.getLogger(__name__)

COLUMN_SUFFIX = "_qualified"
RECORD_SUFFIX = "_qualifiers"

MIN_CELLS = 10  # a cluster, and the cells it is compared with
MAX_PLUS = 2
MAX_MINUS = 1
# Higher: detected in at least PLUS_MIN_DETECTION of the cluster, PLUS_MIN_GAIN more of
# it than of the reference, and a mean log expression at least MIN_LOG_DIFF above the
# reference's (natural log of normalised counts + 1: ~2.7-fold).
PLUS_MIN_DETECTION = 0.5
PLUS_MIN_GAIN = 0.3
MIN_LOG_DIFF = 1.0
# Lower (same-label comparisons only): the reference detects it in at least
# MINUS_MIN_REFERENCE of its cells, the cluster in at most MINUS_MAX_DETECTION.
MINUS_MIN_REFERENCE = 0.5
MINUS_MAX_DETECTION = 0.1

# The version of the rules that pick a cluster's genes, written into the record. BUMP IT whenever
# anything a pick depends on changes (cutoffs, ``informative``, ``lineage_gene_ok``, ``plan``, the minus
# slot, the scores): ``stored_for_rename`` reuses a record's genes only when it was made by these rules
# (v1.04; a record from before v0.92 kept IGKC on luminal cells, which the lineage rule now refuses).
RULES_VERSION = 1

CUTOFFS = {
    "min_cells": MIN_CELLS, "plus_min_detection": PLUS_MIN_DETECTION, "plus_min_gain": PLUS_MIN_GAIN,
    "min_log_diff": MIN_LOG_DIFF, "minus_min_reference": MINUS_MIN_REFERENCE,
    "minus_max_detection": MINUS_MAX_DETECTION, "max_plus": MAX_PLUS, "max_minus": MAX_MINUS,
}

# Names that tell a reader nothing: Ensembl ids, unnamed lncRNAs and clones, antisense,
# mouse Gm / Rik models, versioned ids.
_UNINFORMATIVE = re.compile(
    r"^(?:ENS[A-Z]*G\d|LINC\d|LOC\d|A[CLP]\d{6}|RP\d+-|CT[ABCD]-|Gm\d+$)|-AS\d+$|Rik$|\.\d+$", re.I)
# Immunoglobulin genes (variable, joining and constant segments, JCHAIN) and T-cell receptor
# segments; and the labels of the cells that make them (B / plasma; T / NK / ILC).
_IG = re.compile(r"^(?:IG[HKL][VJ]\d|IG[HKL][VJ]-|IGKC$|IGLC\d|IGH[GAMDE]\d?$|IGLL\d|JCHAIN$)", re.I)
_TR = re.compile(r"^TR[ABDG](?:[VJ]\d|C\d?$)", re.I)
_B_LABEL = re.compile(r"\bB\b|\bB[- ]?cells?\b|plasma|plasmablast|\bPC\b|germinal|naive B|memory B", re.I)
_T_LABEL = re.compile(r"\bT\b|\bT[- ]?cells?\b|T-?reg|\bCD[48]\b|CD[48][+-]|\bNK|\bILC|MAIT|gamma|delta|"
                      r"thymocyte|\bTh\d|Tfh|\bT[- ]?(?:helper|reg)", re.I)
# One-cluster labels that call for a qualifier: a mixture, doublets, or no cell type.
_MIXTURE = re.compile(r"/|\bdoublets?\b|\bmultiplets?\b", re.I)
_NO_TYPE = {"unknown", "unassigned", "unidentified", "low-quality cells", "low quality cells", "none", "other"}


# Progenitor and immature cell types (v0.97), the ONE list: an AI label of another, mature type on a
# cluster whose markers best match one of these gets "(<type> markers)" (``pipeline.immature_markers``).
# QA round 12 (mid-gestation cortex): the AI called radial glia / IPC "Astrocytes" while the marker
# databases matched Radial glia cells. "Plasmablast" and "fibroblast" are not here: effector and mature.
IMMATURE_TYPE = re.compile(
    r"progenitor|precursor|\bstem\b|radial[ -]?gli|neuroblast|glioblast|neuroepithel|\bOPCs?\b|\bIPCs?\b|"
    r"\bimmature\b|myoblast|erythroblast|\bblasts?\b", re.I)


def is_immature(label: str) -> bool:
    return bool(IMMATURE_TYPE.search(str(label or "")))


def is_no_type(label: str) -> bool:
    return str(label or "").strip().lower() in _NO_TYPE


def type_words(name: str) -> str:
    """A database type as words inside a note: 'Radial glia cells' -> 'radial glia', 'Neuroblasts' ->
    'neuroblast', 'OPCs' -> 'OPC'."""
    w = re.sub(r"\s+cells?$", "", str(name).strip(), flags=re.I)
    w = re.sub(r"(?<=[A-Za-z])(?<![su])s$", "", w)
    return w[:1].lower() + w[1:] if w[:1].isupper() and w[1:2].islower() else w


def column_name(target: str) -> str:
    return f"{target}{COLUMN_SUFFIX}"


def record_key(target: str) -> str:
    return f"{target}{RECORD_SUFFIX}"


def informative(gene: str) -> bool:
    return not (is_ribo_mito(gene) or _UNINFORMATIVE.search(gene))


def lineage_gene_ok(names: np.ndarray, label: str) -> np.ndarray:
    """Per gene: may it qualify ``label``? Immunoglobulin genes only on B / plasma labels, T-cell
    receptor genes only on T / NK labels."""
    ig = np.fromiter((bool(_IG.match(str(n))) for n in names), dtype=bool, count=names.size)
    tr = np.fromiter((bool(_TR.match(str(n))) for n in names), dtype=bool, count=names.size)
    ok = np.ones(names.size, dtype=bool)
    if not _B_LABEL.search(label):
        ok &= ~ig
    if not _T_LABEL.search(label):
        ok &= ~tr
    return ok


def needs_context(label: str) -> bool:
    """A one-cluster label that says little about the cluster on its own."""
    return bool(_MIXTURE.search(label)) or label.strip().lower() in _NO_TYPE


def cluster_labels(adata, groupby: str, target: str) -> dict[str, str] | None:
    """{cluster: label} when every cluster of ``groupby`` carries one label of
    ``target`` (cluster-level annotation), else None (per-cell labels)."""
    if groupby not in adata.obs.columns or target not in adata.obs.columns:
        return None
    pairs = pd.DataFrame({"g": adata.obs[groupby].astype(str).to_numpy(),
                          "l": adata.obs[target].astype(str).to_numpy()}).drop_duplicates()
    if pairs["g"].duplicated().any():
        return None
    order = ([str(c) for c in adata.obs[groupby].cat.categories] if hasattr(adata.obs[groupby], "cat")
             else sorted(pairs["g"]))
    lab = dict(zip(pairs["g"], pairs["l"]))
    return {g: lab[g] for g in order if g in lab}


def plan(labels: dict[str, str]) -> dict[str, tuple[str, list[str]]]:
    """{cluster: (versus, reference clusters)} for the clusters that get a qualifier."""
    by_label: dict[str, list[str]] = defaultdict(list)
    for g, lab in labels.items():
        by_label[lab].append(g)
    out: dict[str, tuple[str, list[str]]] = {}
    for g, lab in labels.items():
        siblings = [s for s in by_label[lab] if s != g]
        if siblings:
            out[g] = ("same_label", siblings)
        elif needs_context(lab):
            out[g] = ("all", [o for o in labels if o != g])
    return out


def _pick(score: np.ndarray, ok: np.ndarray, names: np.ndarray, n: int) -> list[str]:
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return []
    return names[idx[np.argsort(-score[idx], kind="stable")[:n]]].tolist()


def qualifiers(sums: np.ndarray, detected: np.ndarray, sizes: np.ndarray, names: np.ndarray,
               groups: list[str], todo: dict[str, tuple[str, list[str]]],
               labels: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Each planned cluster's higher / lower genes from per-group sums of the log matrix
    and of detection (rows = ``groups``, as ``marker_specificity._group_sums`` gives).
    ``labels``: each cluster's label, for ``lineage_gene_ok``."""
    pos = {g: i for i, g in enumerate(groups)}
    informative_ = np.fromiter((informative(str(n)) for n in names), dtype=bool, count=names.size)
    out: dict[str, dict[str, Any]] = {}
    for g, (versus, ref) in todo.items():
        keep = informative_ & lineage_gene_ok(names, labels[g]) if labels and g in labels else informative_
        i, r = pos[g], [pos[x] for x in ref if x in pos]
        n_c, n_r = float(sizes[i]), float(sizes[r].sum()) if r else 0.0
        entry: dict[str, Any] = {"versus": versus, "reference": ref, "n_cells": int(n_c),
                                 "n_reference": int(n_r), "plus": [], "minus": []}
        if n_c < MIN_CELLS or n_r < MIN_CELLS:
            entry["skipped"] = "too few cells to compare"
            out[g] = entry
            continue
        mean_c, det_c = sums[i] / n_c, detected[i] / n_c
        mean_r, det_r = sums[r].sum(axis=0) / n_r, detected[r].sum(axis=0) / n_r
        diff, gain = mean_c - mean_r, det_c - det_r
        up = keep & (det_c >= PLUS_MIN_DETECTION) & (gain >= PLUS_MIN_GAIN) & (diff >= MIN_LOG_DIFF)
        entry["plus"] = _pick(gain + 1e-3 * diff, up, names, MAX_PLUS)
        if versus == "same_label" and len(entry["plus"]) < MAX_PLUS:
            down = keep & (det_r >= MINUS_MIN_REFERENCE) & (det_c <= MINUS_MAX_DETECTION) \
                & (-diff >= MIN_LOG_DIFF)
            entry["minus"] = _pick(-gain - 1e-3 * diff, down, names, min(MAX_MINUS, MAX_PLUS - len(entry["plus"])))
        out[g] = entry
    return out


def gene_text(entry: dict[str, Any]) -> str:
    """'ISG15+ IFIT3+ CD4-', or '' when no gene stands out."""
    return " ".join([f"{x}+" for x in entry.get("plus", [])] + [f"{x}-" for x in entry.get("minus", [])])


def text(entry: dict[str, Any]) -> str:
    """The qualifier: the evidence note first, then the genes ('radial glia markers; GLI3+'), or ''."""
    return "; ".join(x for x in (str(entry.get("note") or ""), gene_text(entry)) if x)


def qualified_label(label: str, entry: dict[str, Any] | None) -> str:
    q = text(entry) if entry else ""
    return f"{label} ({q})" if q else label


def drop(adata, target: str) -> None:
    adata.obs.drop(columns=[column_name(target)], inplace=True, errors="ignore")
    adata.uns.pop(record_key(target), None)


def apply(adata, groupby: str, target: str, matrix=None, on_failure=None,
          notes: dict[str, dict[str, Any]] | None = None, stored: Stored | None = None) -> dict[str, Any]:
    """Write ``<target>_qualified`` and its record for the clusters of ``groupby``.

    Returns what the step records ({} when nothing was qualified). Any earlier
    qualifier column of ``target`` is dropped first: its comparisons named other
    labels. Best effort: a failure is logged, leaves no gene qualifier and is handed to
    ``on_failure`` (the annotation step says so in its result). ``matrix``: (the matrix
    the markers were ranked on, its gene names) when ``adata`` holds none (a large-dataset
    run: its X on disk, read by blocks).

    ``notes`` (v0.97): {cluster: {"note", "kind", "label", "evidence"}}, an evidence note the
    annotator gives a label ("weak marker match", "radial glia markers"), shown before the genes.
    A note is kept only while the cluster still carries the ``label`` it was given for.

    ``stored`` (v1.04, ``stored_for_rename``): the gene qualifiers taken from the record, in place
    of the matrix."""
    # Held until the new record is set: a freed record's address can be the new one's, and a
    # labels-only save (``obs_writes.uns_snapshot``) tells a replaced entry by its id.
    previous = adata.uns.get(record_key(target))  # noqa: F841
    drop(adata, target)
    try:
        labels = cluster_labels(adata, groupby, target)
    except Exception as exc:  # never fail the annotation for a qualifier
        logger.warning("Label qualifiers for '%s' failed: %s", target, exc)
        if on_failure is not None:
            on_failure(exc)
        return {}
    if not labels:
        return {}
    kept = {str(g): n for g, n in (notes or {}).items()
            if str(g) in labels and n.get("note") and n.get("label") in (None, labels[str(g)])}
    todo = plan(labels)
    if not todo and not kept:
        return {}
    found: dict[str, dict[str, Any]] | None = {}
    try:
        if todo and stored is not None:
            found = None if stored.found is None else {g: dict(stored.found[g]) for g in todo}
        elif todo:
            found = _gene_qualifiers(adata, groupby, labels, todo, matrix)
    except Exception as exc:  # never fail the annotation for a qualifier
        logger.warning("Label qualifiers for '%s' failed: %s", target, exc)
        if on_failure is not None:
            on_failure(exc)
        if not kept:
            return {}
    if found is None:  # no stored markers to compare with
        if not kept:
            return {}
        found = {}
    n_q = sum(bool(gene_text(e)) for e in found.values())
    for g, n in kept.items():
        entry = found.setdefault(g, {"plus": [], "minus": []})
        entry.update(note=str(n["note"]), note_kind=n.get("kind"),
                     **({"evidence": n["evidence"]} if n.get("evidence") else {}),
                     **({"absent": n["absent"]} if n.get("absent") else {}))
    if n_q == 0 and not kept:
        return {"qualifiers": 0, "qualifiers_considered": len(todo)}
    shown = {g: qualified_label(labels[g], found.get(g)) for g in labels}
    adata.obs[column_name(target)] = pd.Categorical(
        adata.obs[groupby].astype(str).map(shown).to_numpy(),
        categories=list(dict.fromkeys(shown[g] for g in labels)))
    adata.uns[record_key(target)] = json.dumps({
        "groupby": groupby,
        "clusters": {g: {"label": labels[g], **e} for g, e in found.items()},
        "cutoffs": CUTOFFS,
        "rules": RULES_VERSION,
    })
    logger.info("Label qualifiers: %d of %d clusters considered, %d notes -> obs['%s']",
                n_q, len(todo), len(kept), column_name(target))
    return {"qualifiers": n_q, "qualifiers_considered": len(todo), "qualifier_column": column_name(target),
            **({"qualifier_notes": len(kept)} if kept else {})}


def _gene_qualifiers(adata, groupby: str, labels: dict[str, str], todo: dict[str, tuple[str, list[str]]],
                     matrix=None) -> dict[str, dict[str, Any]] | None:
    """``qualifiers`` from the matrix the markers were ranked on (None without stored markers)."""
    from scview.core.marker_specificity import _group_sums, _ranked_matrix
    from scview.core.ora_background import resolve_markers_key

    key = resolve_markers_key(adata.uns, groupby)
    ranked = adata.uns.get(key) if key else None
    if ranked is None:
        return None
    X, var_names = matrix if matrix is not None else _ranked_matrix(adata, ranked)
    groups = list(labels)
    codes = pd.Categorical(adata.obs[groupby].astype(str).to_numpy(), categories=groups).codes.astype(np.int64)
    sums, detected = _group_sums(X, codes, len(groups))
    sizes = np.bincount(codes[codes >= 0], minlength=len(groups)).astype(np.float64)
    return qualifiers(sums, detected, sizes, np.asarray(var_names).astype(str), groups, todo, labels)


def read(adata, target: str) -> dict[str, Any] | None:
    raw = adata.uns.get(record_key(target))
    if not isinstance(raw, str):
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def follow_rename(adata, column: str, large: bool = False, stored: Stored | None = None) -> None:
    """After a label of ``column`` was renamed or merged: work the qualifiers out again
    (a merge changes which clusters share a label); a large dataset's are dropped.
    ``stored``: ``stored_for_rename`` taken before the rename, so no matrix is read."""
    rec = read(adata, column)
    if rec is None:
        return
    if large:
        drop(adata, column)
        return
    # The annotator's evidence notes stay on the clusters whose label did not change
    notes = {g: {"note": e["note"], "kind": e.get("note_kind"), "label": e.get("label"),
                 **({"evidence": e["evidence"]} if e.get("evidence") else {}),
                 **({"absent": e["absent"]} if e.get("absent") else {})}
             for g, e in (rec.get("clusters") or {}).items() if isinstance(e, dict) and e.get("note")}
    apply(adata, str(rec.get("groupby") or ""), column, notes=notes, stored=stored)


# What ``qualifiers`` writes for a cluster (the record adds the label and any note)
_GENE_FIELDS = ("versus", "reference", "n_cells", "n_reference", "plus", "minus", "skipped")


@dataclass(frozen=True)
class Stored:
    """The gene qualifiers ``apply`` would work out after a rename, read from the record:
    ``found`` as ``_gene_qualifiers`` gives it (None when the grouping has no stored markers)."""
    found: dict[str, dict[str, Any]] | None


def stored_for_rename(adata, column: str, old: str, new: str) -> Stored | None:
    """Before the label ``old`` of ``column`` gets the new name ``new`` (not a label yet: no
    merge): the gene qualifiers ``apply`` would work out again after the rename, taken from
    the record, or None when only the matrix can say (and with no record).

    The genes depend on a label only through ``plan`` (siblings, which a fresh name keeps,
    and ``needs_context``) and ``lineage_gene_ok``. So the recorded genes stand when every
    cluster planned after the rename was planned before with the same comparison, is in
    the record for its current label, size and reference size (cells filtered since change the
    pooled reference), the record was made by today's rules (``RULES_VERSION``), and the new name neither lets in an immune
    receptor gene the old one kept out nor keeps out one of its genes. A cluster the rename
    takes out of the plan ("Unknown" -> "Monocytes") loses its genes; one it puts in
    ("Monocytes" -> "Unknown") needs the matrix."""
    rec = read(adata, column)
    if rec is None or column not in adata.obs.columns:
        return None
    try:
        col = adata.obs[column]
        if col.dtype.name != "category":
            return None
        cats = set(map(str, col.cat.categories))
        if old not in cats or new in cats:
            return None
        groupby = str(rec.get("groupby") or "")
        before = cluster_labels(adata, groupby, column)
        if not before:
            return Stored(found={})  # per-cell labels: ``apply`` drops the record
        after = {g: new if lab == old else lab for g, lab in before.items()}
        todo = plan(after)
        from scview.core.ora_background import resolve_markers_key

        key = resolve_markers_key(adata.uns, groupby)
        if todo and (key is None or adata.uns.get(key) is None):
            return Stored(found=None)  # as ``_gene_qualifiers`` without stored markers
        if todo and rec.get("rules") != RULES_VERSION:
            return None  # made by other picking rules (or before v1.04): worked out again once
        planned = plan(before)
        clusters = rec.get("clusters") or {}
        sizes = adata.obs[groupby].astype(str).value_counts()
        found: dict[str, dict[str, Any]] = {}
        for g, (versus, ref) in todo.items():
            e = clusters.get(g)
            if (planned.get(g) != (versus, ref) or not isinstance(e, dict) or e.get("versus") != versus
                    or e.get("reference") != ref or e.get("label") != before[g]
                    or e.get("n_cells") != int(sizes.get(g, 0))
                    or e.get("n_reference") != int(sum(int(sizes.get(x, 0)) for x in ref))):
                return None
            if after[g] != before[g] and not _same_lineage_genes(e, before[g], after[g]):
                return None
            found[g] = {k: e[k] for k in e if k in _GENE_FIELDS}
        return Stored(found=found)
    except Exception as exc:  # the matrix then decides, as before
        logger.warning("Label qualifiers of '%s' not read for a rename: %s", column, exc)
        return None


def _same_lineage_genes(entry: dict[str, Any], old: str, new: str) -> bool:
    """Whether ``entry``'s genes, picked under the label ``old``, are the ones ``new`` picks:
    ``new`` lets in no immune receptor gene ``old`` kept out (one might outrank them), and keeps
    out none of them (a gene it keeps out that was not picked ranked below them anyway)."""
    if any(rx.search(new) and not rx.search(old) for rx in (_B_LABEL, _T_LABEL)):
        return False
    genes = np.asarray([str(x) for x in (*entry.get("plus", []), *entry.get("minus", []))], dtype=object)
    return bool(lineage_gene_ok(genes, new).all())
