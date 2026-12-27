"""Absent markers: genes a labelled cell type lacks, read in the cells that carry the label (v1.02).

Marker databases say what a type expresses, never what it lacks, so a label can rest on genes two types
share. QA round 13 (Stephenson 2021 COVID PBMC, B-cell subset): the marker-score annotator called a
13,449-cell cluster of switched-memory and naive B cells "Plasma cells" at p 1e-9.9 on class-switch genes
(CD27, IGHA1, IGHG1-3, TNFRSF13B) that plasma cells share with switched memory B cells, while MS4A1 (CD20),
which plasma cells lose, was in 96.9% of its cells. ``absent_markers.json`` (in the package, versioned, each
row with its source and DOI) lists for 24 well-defined types the genes a flow-cytometry gate or the
plasma-cell program defines as absent; the choice and the numbers behind it are in research/v102/negmarkers.

A label matches table types (``match``): by name (or alias), then by Cell Ontology term, the label's own or
else its ancestors with a row (a descendant lacks what its parent type lacks), then by the words of a type
name all found in the label ("B cells memory" -> B cell; never for a progenitor or precursor label). A label
that reaches two types ("NKT" = natural killer + T, or two ancestors) is held to the genes both lack.
Mixtures, doublets and no-type labels are not checked.

The rule (``check``): a group of at least ``MIN_CELLS`` cells whose label's type lacks gene g is contradicted
when g is detected (count > 0) in at least ``MIN_SHARE`` of its cells. No comparison with the other groups:
on a one-lineage subset every other cluster is a B cell, so a "plasma cell" cluster's MS4A1 never stands out
against them, and that is exactly the case the table is for. The highest share among the other groups is
reported beside it.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from scview.core.marker_names import NEGATIONS, STATE_WORDS, is_code, norm, toks

logger = logging.getLogger(__name__)

TABLE_FILE = Path(__file__).with_name("absent_markers.json")
MIN_CELLS = 20  # a group smaller than this is not judged
MIN_SHARE = 0.5  # an absent gene detected in at least this share of a group's cells contradicts its label
NEAR_SHARE = 0.25  # a share from here up to MIN_SHARE is named in the summary, not called "as expected"
MAX_ANCESTOR_STEPS = 12
NOTE_KIND = "absent_marker"
RULE = {"min_cells": MIN_CELLS, "min_share": MIN_SHARE}


@lru_cache(maxsize=1)
def table() -> dict[str, Any]:
    return json.loads(TABLE_FILE.read_text(encoding="utf-8"))


def version() -> str:
    return str(table()["version"])


def short_source(key: str) -> str:
    """'Nutt 2015' from a source's citation."""
    src = table()["sources"][key]
    year = re.search(r"\((\d{4})\)", src["citation"])
    return f"{src['citation'].split()[0]} {year.group(1) if year else ''}".strip()


def type_words(name: str, plural: bool = True) -> str:
    """'Plasma cell' -> 'plasma cells', 'T cell' -> 'T cells'."""
    w = name[:1].lower() + name[1:] if name[1:2].islower() else name
    return f"{w}s" if plural else w


def _names(row: dict) -> list[str]:
    return [row["type"], *row.get("aliases", [])]


@lru_cache(maxsize=1)
def _keys() -> dict[frozenset, list[int]]:
    out: dict[frozenset, list[int]] = {}
    for i, row in enumerate(table()["types"]):
        for n in _names(row):
            k = norm(n, abbr=True)
            if k and i not in out.setdefault(k, []):
                out[k].append(i)
    return out


def _by_cl() -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, row in enumerate(table()["types"]):
        out.setdefault(row["cl"], []).append(i)
    return out


def _needs_context(label: str) -> bool:
    from scview.core.label_qualifiers import needs_context

    return needs_context(label)


def _immature(label: str) -> bool:
    from scview.core.label_qualifiers import is_immature

    return is_immature(label) or is_immature(" ".join(toks(label, abbr=True)))  # "GMP" spelled out


def match(label: str, ontology=None) -> tuple[list[dict], str]:
    """(table rows the label means, how: exact | cl | cl-ancestor | words | none). ``ontology``: a
    ``marker_names.Ontology`` (the marker databases' Cell Ontology), or None for names and words only."""
    rows = table()["types"]
    label = str(label or "").strip()
    if not label or _needs_context(label):
        return [], "none"
    k = norm(label, abbr=True)
    if not k:
        return [], "none"
    keys = _keys()
    if k in keys:
        return [rows[i] for i in keys[k]], "exact"
    if ontology is not None:
        by_cl = _by_cl()
        hit: list[int] = []
        how = "cl"
        for cid in sorted(ontology.label_ids(label, abbr=True)):
            if cid in by_cl:
                hit += by_cl[cid]
                continue
            # every ancestor with a row, held to the genes they all lack: an odd edge cannot add genes
            # (cl-basic makes CD141+ myeloid DC is_a plasmacytoid DC too)
            found = [i for step in ontology.ancestors_by_step(cid, MAX_ANCESTOR_STEPS)
                     for a in sorted(step) for i in by_cl.get(a, ())]
            if found:
                hit += found
                how = "cl-ancestor"
        if hit:
            return [rows[i] for i in dict.fromkeys(hit)], how
    # "non-B cells" is not a B cell; a progenitor is not its mature type by words ("GMP" spells out
    # granulocyte monocyte progenitor, not a monocyte)
    if is_code(label, abbr=True) or k & NEGATIONS or _immature(label):
        return [], "none"
    found_keys = [d for d in keys if d <= k and not d <= STATE_WORDS]
    found_keys = [d for d in found_keys if not any(d < e for e in found_keys)]  # the most specific names
    idx = list(dict.fromkeys(i for d in sorted(found_keys, key=sorted) for i in keys[d]))
    return ([rows[i] for i in idx], "words") if idx else ([], "none")


def absent_genes(rows: list[dict], species: str) -> list[str]:
    """The genes every matched type lacks, in the first type's order."""
    if not rows:
        return []
    sp_key = "mouse" if species == "mouse" else "human"
    common = set(rows[0][sp_key])
    for r in rows[1:]:
        common &= set(r[sp_key])
    return [g for g in rows[0][sp_key] if g in common]


def sources(rows: list[dict]) -> list[dict[str, str]]:
    keys = list(dict.fromkeys(k for r in rows for k in r["sources"]))
    return [{"short": short_source(k), "citation": table()["sources"][k]["citation"],
             "doi": table()["sources"][k]["doi"]} for k in keys]


# ---------------------------------------------------------------------------
# Reading detection


def measured(names: Sequence[str], genes: Sequence[str]) -> dict[str, str]:
    """{table gene: the dataset's name for it}, matched without case."""
    upper = {}
    for n in names:
        upper.setdefault(str(n).upper(), str(n))
    return {g: upper[g.upper()] for g in genes if g.upper() in upper}


def _non_negative(M) -> bool:
    """No negative value in a sample of ``M``: activity's rule, which samples a backed CSC by its first
    columns (cutting its first rows would read the whole matrix, ``sparse_sums.csc_on_disk``)."""
    from scview.core.activity import _non_negative as sample_non_negative

    return sample_non_negative(M)


def matrix_source(adata) -> tuple[Any, pd.Index, str] | None:
    """(matrix, gene names, where) to read detection from: ``.raw``, X or layers['counts'], the first whose
    values are not negative (counts or log-normalised: count > 0 is value > 0 in both); None when all are
    scaled. A large dataset's X on disk (row blocks only) is never chosen: its run reads the gene store."""
    cands = []
    if adata.raw is not None:
        cands.append((adata.raw.X, adata.raw.var_names, ".raw"))
    cands.append((adata.X, adata.var_names, "X"))
    if "counts" in getattr(adata, "layers", {}):
        cands.append((adata.layers["counts"], adata.var_names, "layers['counts']"))
    for M, names, where in cands:
        if M is None or hasattr(M, "row_blocks"):
            continue
        try:
            if _non_negative(M):
                return M, pd.Index(names), where
        except Exception as exc:  # noqa: BLE001 - try the next source
            logger.info("Absent markers: %s not read: %s", where, exc)
    return None


def read_columns(M, names: pd.Index, genes: list[str]) -> np.ndarray:
    """Cells x genes (dense float32) of ``genes`` (names of ``names``): an on-disk CSR in blocks, never whole."""
    from scview.core.anndata_adaptor import is_on_disk_csr, on_disk_csr_columns

    idx = np.array([names.get_loc(g) for g in genes], dtype=np.int64)
    order, inverse = np.unique(idx, return_inverse=True)
    if is_on_disk_csr(M):
        data = on_disk_csr_columns(M, order)
    else:
        block = M[:, order]
        if hasattr(block, "to_memory"):
            block = block.to_memory()
        data = block.toarray() if sp.issparse(block) else np.asarray(block)
    return np.asarray(data, dtype=np.float32)[:, inverse]


Reader = Callable[[list[str]], np.ndarray]


def adata_reader(adata) -> tuple[Reader, pd.Index] | None:
    """(read(genes) -> cells x genes, gene names) over ``matrix_source``, or None."""
    src = matrix_source(adata)
    if src is None:
        return None
    M, names, _where = src
    return (lambda genes: read_columns(M, names, genes)), names


def group_shares(values: np.ndarray, codes: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """(share of each group's cells with a value > 0, per gene; group sizes). Code -1 is left out."""
    keep = codes >= 0
    sizes = np.bincount(codes[keep], minlength=n_groups).astype(np.float64)
    det = np.zeros((n_groups, values.shape[1]))
    for j in range(values.shape[1]):
        det[:, j] = np.bincount(codes[keep], weights=(values[keep, j] > 0).astype(np.float64), minlength=n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = np.where(sizes[:, None] > 0, det / sizes[:, None], 0.0)
    return shares, sizes


# ---------------------------------------------------------------------------
# The check


def plan(labels: dict[str, str], species: str, ontology=None) -> dict[str, dict]:
    """{group: {label, rows, how, genes}} for the labels that match a table type with genes."""
    out = {}
    for g, lab in labels.items():
        rows, how = match(lab, ontology)
        genes = absent_genes(rows, species)
        if genes:
            out[g] = {"label": lab, "rows": rows, "how": how, "genes": genes}
    return out


def check(labels: dict[str, str], cell_groups: Sequence[str] | np.ndarray, read: Reader, names: Sequence[str],
          species: str, ontology=None, clusters: Sequence[str] | np.ndarray | None = None) -> dict[str, dict[str, Any]]:
    """{group: entry} for every group whose label matches a table type: the genes checked, the ones not
    measured, each checked gene's share of the group's cells and the highest share among the other groups,
    and ``contradicted`` (a gene at >= ``MIN_SHARE`` in a group of >= ``MIN_CELLS`` cells).

    ``labels``: {group: label}; ``cell_groups``: each cell's group; ``read(genes)``: cells x genes values
    (counts or log-normalised; the dataset's own gene names).

    ``clusters``: each cell's cluster, when the groups are labels that may pool several (each cluster in one
    group). A wrong cluster pooled with right ones stays under the bar in the label as a whole (QA round 14:
    6,365 CD8 T cells among 26,487 NK cells, CD3D "absent as expected"), so a label that is not itself
    contradicted also names its clusters that are, in ``clusters``."""
    todo = plan(labels, species, ontology)
    if not todo:
        return {}
    have = measured(names, sorted({g for t in todo.values() for g in t["genes"]}))
    groups = list(labels)
    codes = pd.Categorical(np.asarray(cell_groups).astype(str), categories=groups).codes.astype(np.int64)
    wanted = sorted(set(have.values()))
    values = read(wanted) if wanted else None
    shares, sizes = (group_shares(values, codes, len(groups)) if values is not None
                     else (np.zeros((len(groups), 0)), np.bincount(codes[codes >= 0], minlength=len(groups))))
    parts = _cluster_shares(values, codes, clusters) if clusters is not None and values is not None else {}
    col = {n: j for j, n in enumerate(wanted)}
    pos = {g: i for i, g in enumerate(groups)}
    big = sizes >= MIN_CELLS
    out: dict[str, dict[str, Any]] = {}
    for g, t in todo.items():
        i = pos[g]
        entry: dict[str, Any] = {
            "label": t["label"], "types": [r["type"] for r in t["rows"]], "cl_ids": [r["cl"] for r in t["rows"]],
            "how": t["how"], "n_cells": int(sizes[i]), "genes": [], "not_measured": [],
            "sources": sources(t["rows"]), "contradicted": False,
        }
        others = big.copy()
        others[i] = False
        for gene in t["genes"]:
            name = have.get(gene)
            if name is None:
                entry["not_measured"].append(gene)
                continue
            j = col[name]
            share = float(shares[i, j])
            entry["genes"].append({"gene": name, "share": round(share, 4),
                                   "others_max": round(float(shares[others, j].max()), 4) if others.any() else None,
                                   "detected": bool(sizes[i] >= MIN_CELLS and share >= MIN_SHARE)})
        if sizes[i] < MIN_CELLS:
            entry["skipped"] = f"fewer than {MIN_CELLS} cells"
        elif not entry["genes"]:
            entry["skipped"] = "none of its absent genes is measured"
        entry["contradicted"] = any(x["detected"] for x in entry["genes"])
        if len(parts.get(i, [])) > 1 and not entry["contradicted"]:
            found = []
            for name_, n_, row in parts[i]:
                hit = [{"gene": x["gene"], "share": round(float(row[col[x["gene"]]]), 4)} for x in entry["genes"]
                       if row[col[x["gene"]]] >= MIN_SHARE]
                if n_ >= MIN_CELLS and hit:
                    found.append({"cluster": name_, "n_cells": n_, "genes": hit})
            if found:
                entry["clusters"] = found
        out[g] = entry
    return out


def _cluster_shares(values: np.ndarray, codes: np.ndarray, clusters) -> dict[int, list[tuple[str, int, np.ndarray]]]:
    """{group: [(cluster, cells, share detecting each gene)]}, largest cluster first."""
    s = pd.Series(np.asarray(clusters, dtype=object))
    cl, names = pd.factorize(s.where(s.isna(), s.astype(str)), sort=True)  # a cell without a cluster: -1
    cl = np.where(codes >= 0, cl, -1)
    shares, sizes = group_shares(values, cl, len(names))
    out: dict[int, list[tuple[str, int, np.ndarray]]] = {}
    for c in np.argsort(-sizes, kind="stable"):
        if sizes[c] > 0:
            group = int(codes[np.flatnonzero(cl == c)[0]])
            out.setdefault(group, []).append((str(names[c]), int(sizes[c]), shares[c]))
    return out


MAX_CLUSTERS = 200  # more values than this is not a clustering


def cluster_column(adata, column: str) -> str | None:
    """The column whose groups ``column``'s labels were given to: every group carries one label, and some label
    has several groups. The one its qualifier record names, else a clustering by name, else the coarsest that
    is no donor or sample column. Cells without a label or without a group do not count against a column that
    covers half of the labelled cells. None when no column nests in the labels (per-cell labels, or one label
    per cluster)."""
    from scview.core import label_qualifiers, replicates

    lab = adata.obs[column]
    has = lab.notna().to_numpy()
    lab = lab.astype(str).to_numpy()
    n_labels = pd.unique(lab[has]).size
    skip = {column, label_qualifiers.column_name(column), *replicates.donor_candidates(adata.obs)}
    fits: list[tuple[int, str]] = []
    for name in map(str, adata.obs.columns):
        s = adata.obs[name]
        if name in skip or isinstance(s, pd.DataFrame) or pd.api.types.is_float_dtype(s):
            continue
        n = s.nunique(dropna=True)
        if not n_labels < n <= MAX_CLUSTERS:
            continue
        both = has & s.notna().to_numpy()
        if 2 * both.sum() < has.sum():
            continue
        pairs = pd.DataFrame({"c": s.astype(str).to_numpy()[both], "l": lab[both]}).drop_duplicates()
        if len(pairs) > pairs["l"].nunique() and not pairs["c"].duplicated().any():
            fits.append((n, name))
    if not fits:
        return None
    try:
        named = json.loads(adata.uns.get(label_qualifiers.record_key(column)) or "{}").get("groupby")
    except (TypeError, ValueError, AttributeError):
        named = None
    if named in [name for _, name in fits]:
        return str(named)
    return min(fits, key=lambda x: (not re.search(r"leiden|louvain|cluster", x[1], re.I), x[0], x[1]))[1]


def contradicted(found: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {g: e for g, e in found.items() if e.get("contradicted")}


def detected_genes(entry: dict[str, Any]) -> list[str]:
    return [x["gene"] for x in entry.get("genes", []) if x.get("detected")]


def note(entry: dict[str, Any]) -> str:
    """The qualifier note: 'absent marker MS4A1 detected' (one style with 'weak marker match')."""
    genes = detected_genes(entry)
    return f"absent marker{'s' if len(genes) > 1 else ''} {' '.join(genes)} detected"


def type_text(entry: dict[str, Any]) -> str:
    types = [type_words(t) for t in entry.get("types", [])]
    return " and ".join(types) if types else "this type"


def evidence(entry: dict[str, Any]) -> str:
    """'MS4A1 in 97% of its cells; plasma cells lack it (Nutt 2015, doi 10.1038/nri3795)'."""
    det = [x for x in entry.get("genes", []) if x.get("detected")]
    genes = ", ".join(f"{x['gene']} in {round(100 * x['share'])}%" for x in det)
    src = "; ".join(f"{s['short']}, doi {s['doi']}" for s in entry.get("sources", []))
    return (f"{genes} of its cells; {type_text(entry)} lack {'it' if len(det) == 1 else 'them'}"
            + (f" ({src})" if src else ""))


def ontology_on_disk():
    """The marker databases' Cell Ontology from disk (never fetched), or None."""
    from scview.core import marker_db

    try:
        db = marker_db.load(marker_db.marker_db_dir())
    except Exception as exc:  # noqa: BLE001 - names and words still match
        logger.info("Absent markers: Cell Ontology not read: %s", exc)
        return None
    return db.ontology if db is not None else None


def summary(entry: dict[str, Any] | None) -> str:
    """One line for a table cell: 'MS4A1 in 97% of cells (plasma cells lack it)', 'CD3E, CD3D, CD14 absent as
    expected (at most 5%)', why it was not judged, or '' for a label no table type matches."""
    if not entry:
        return ""
    det = [x for x in entry.get("genes", []) if x.get("detected")]
    if det:
        genes = ", ".join(f"{x['gene']} in {round(100 * x['share'])}%" for x in det)
        return f"{genes} of cells ({type_text(entry)} lack {'it' if len(det) == 1 else 'them'})"
    if entry.get("skipped"):
        return f"not judged: {entry['skipped']}"
    inside = entry.get("clusters") or []
    if inside:  # right as a whole, not in every cluster that carries the label
        name = entry.get("cluster_column")
        shown = "; ".join(f"{name or 'cluster'} {c['cluster']} ({c['n_cells']:,} of the {entry['n_cells']:,} cells): " + ", ".join(
            f"{x['gene']} in {round(100 * x['share'])}%" for x in c["genes"]) for c in inside[:3])
        more = f"; and {len(inside) - 3} more" if len(inside) > 3 else ""
        return f"not absent in every group it covers: {shown}{more} ({type_text(entry)} lack these)"
    top = max(entry.get("genes", []), key=lambda x: x["share"])
    if top["share"] >= NEAR_SHARE:  # under the bar, but not absent: say so rather than "as expected"
        return (f"{top['gene']} in {round(100 * top['share'])}% of cells, under the {round(100 * MIN_SHARE)}% bar "
                f"({type_text(entry)} lack it)")
    return (f"{', '.join(x['gene'] for x in entry['genes'])} absent as expected "
            f"(at most {round(100 * top['share'])}% of cells)")


def for_column(adata, column: str, groups: list[str], species: str, ontology=None,
               reader: tuple[Reader, Sequence[str]] | None = None) -> tuple[dict[str, dict[str, Any]], str | None]:
    """``check`` with each label of ``column`` as its own group: ({label: entry}, why nothing was read).
    ``reader``: (read, gene names) when the caller has a better one (a large dataset's gene store)."""
    got = reader or adata_reader(adata)
    if got is None:
        return {}, "no counts or log-normalised values to read detection from (the matrices are scaled)"
    read, names = got
    within = cluster_column(adata, column)
    found = check({g: g for g in groups}, adata.obs[column].astype(str).to_numpy(), read, names, species,
                  ontology, clusters=None if within is None else adata.obs[within].astype(object).to_numpy())
    for e in found.values():
        if e.get("clusters"):
            e["cluster_column"] = within
    return found, None
