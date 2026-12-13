"""Immune receptor genes (the IG and TR loci) and the variable-gene rule that leaves them out.

Each B or T cell expresses the one heavy (or beta / delta) V gene and the one light (or alpha /
gamma) V gene its V(D)J recombination chose, out of dozens per locus. A V gene's level marks the
cell's receptor, so its clone, not its type or state; but among the variable genes those genes
split B and T cells by receptor. QA round 13 (Stephenson 2021 COVID PBMC, B-cell subset, 66,833
cells, Harmony on Site, Leiden 0.5): 12 of the 19 clusters of the default run were naive B cells
each led by one V gene (IGHV3-23, IGKV3-15, IGHV1-69 ...), every one spread over 48-93 donors.
The usual practice (Seurat and scirpy BCR / TCR workflows; Sturm 2020) leaves the
variable-region genes out of the variable genes before the PCA.

``hvg_exclude_receptor`` (``PipelineParams``, the variable-gene check, sub-clustering):

- ``vdj`` (the default for new runs): V, D and J segment genes left out: human IGHV IGKV IGLV,
  IGHD1-1.. IGHJ IGKJ IGLJ, TRAV TRBV TRGV TRDV, TRBD TRDD, TRAJ TRBJ TRGJ TRDJ, with the
  orphons and pseudogenes of those loci (IGHV1OR15-1, IGKV1D-13, IGHVII-1-1); mouse the same
  names in mouse case (Ighv1-72, Igkv3-2, Trbv13-2 ...);
- ``vdj_constant``: the constant-region genes too (IGHM IGHD IGHG1-4 IGHA1/2 IGHE IGKC IGLC*,
  TRAC TRBC1/2 TRDC TRGC1/2; mouse Ighm Ighg2c Igkc Trac ...), which carry isotype and lineage;
- ``off``: every gene may be chosen (what a run recorded before 1.01 did).

The genes are left out AFTER the flavour has ranked and chosen its variable genes, as those
workflows do: every other gene's rank and statistics are those of the same run with the rule off,
and the run keeps fewer than ``n_top_genes`` (the record says how many and which). Genes are
matched on their names and on any symbol column of var (and raw.var), so a dataset named by
Ensembl id (a CELLxGENE file) is matched by its symbols.

The functions in ``REPLAY_CODE`` use only ``re`` and pandas: the replay script copies their
source, so a replay leaves out the genes scView left out.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

OFF = "off"
VDJ = "vdj"
VDJ_CONSTANT = "vdj_constant"
MODES: tuple[str, ...] = (OFF, VDJ, VDJ_CONSTANT)
DEFAULT_MODE = VDJ
LABELS = {
    OFF: "kept (may be variable genes)",
    VDJ: "V, D and J genes left out",
    VDJ_CONSTANT: "V, D, J and constant genes left out",
}
# A record keeps the names left out up to this many (a B-cell run leaves out about 100-200).
MAX_NAMES = 500

# V, D, J segment genes of the seven loci, any case: V with any suffix (IGHV3-23, IGHV1OR15-1,
# IGKV1D-13, IGHVII-1-1, Trbv13-2), J followed by a digit or P (TRGJP1), D by a digit, so the
# constant IGHD (IgD) and Ighd are not D segments.
RECEPTOR_SEGMENT_PATTERN = r"^(?:IG[HKL]V|TR[ABGD]V|IG[HKL]J[P\d]|TR[ABGD]J[P\d]|IGHD\d|TR[BD]D\d)"
# Constant-region genes: IGHM IGHD IGHE IGHA1/2 (mouse Igha) IGHG1-4 (mouse Ighg1 Ighg2b Ighg2c
# Ighg3), IGHGP, IGKC, IGLC1-7, TRAC, TRBC1/2, TRDC, TRGC1/2 (mouse Trgc1-4).
RECEPTOR_CONSTANT_PATTERN = r"^(?:IGH[MDE]|IGHA\d?|IGHG\d?[A-C]?P?|IGKC|IGLC\d*|TRAC|TRBC\d|TRDC|TRGC\d)$"
# var columns that may hold symbols next to Ensembl-id names (= cellxgene_export.SYMBOL_COLUMNS).
RECEPTOR_SYMBOL_COLUMNS = ("feature_name", "gene_symbols", "gene_symbol", "symbol", "symbols",
                           "gene_name", "gene_names", "name")


def receptor_gene_names(tables, mode):
    """The gene names (index values of the var tables in ``tables``) that ``mode`` leaves out:
    those whose name, or a symbol column's value, is a receptor segment gene ("vdj") or a
    segment or constant gene ("vdj_constant"). Empty for "off"."""
    if mode not in ("vdj", "vdj_constant"):
        return set()
    pattern = RECEPTOR_SEGMENT_PATTERN
    if mode == "vdj_constant":
        pattern = "(?:" + RECEPTOR_SEGMENT_PATTERN + ")|(?:" + RECEPTOR_CONSTANT_PATTERN + ")"
    out = set()
    for var in tables:
        if var is None:
            continue
        names = pd.Index(var.index).astype(str)
        hit = pd.Series(names).str.match(pattern, flags=re.IGNORECASE).to_numpy(dtype=bool)
        for col in RECEPTOR_SYMBOL_COLUMNS:
            if col in var.columns:
                hit |= var[col].astype(str).str.match(pattern, flags=re.IGNORECASE).to_numpy(dtype=bool)
        out.update(names[hit])
    return out


def leave_out_receptor_genes(adata, mode):
    """Take the receptor genes ``mode`` names out of ``adata.var["highly_variable"]``; their
    names, in var order (none for "off")."""
    raw = adata.raw.var if getattr(adata, "raw", None) is not None else None
    genes = receptor_gene_names([adata.var, raw], mode)
    if not genes or "highly_variable" not in adata.var.columns:
        return []
    hv = adata.var["highly_variable"].to_numpy(dtype=bool).copy()
    out = adata.var_names.astype(str).isin(sorted(genes)) & hv
    hv[out] = False
    adata.var["highly_variable"] = hv
    return [str(g) for g in adata.var_names[out]]


REPLAY_CONSTANTS = ("RECEPTOR_SEGMENT_PATTERN", "RECEPTOR_CONSTANT_PATTERN", "RECEPTOR_SYMBOL_COLUMNS")
REPLAY_CODE = (receptor_gene_names, leave_out_receptor_genes)


class ReceptorModeError(ValueError):
    """An unknown ``hvg_exclude_receptor`` value."""


def check_mode(value: Any) -> str:
    """``value`` as one of ``MODES``: true / false read as vdj / off, None as the default."""
    if value is None:
        return DEFAULT_MODE
    if isinstance(value, bool):
        return VDJ if value else OFF
    mode = str(value).strip().lower()
    if mode not in MODES:
        raise ReceptorModeError(f"Unknown hvg_exclude_receptor '{value}'; choose from {', '.join(MODES)}.")
    return mode


def recorded_mode(params: dict[str, Any] | None) -> str:
    """The rule a recorded variable-gene step (or sub-clustering) used; "off" when the record
    predates it (a run before 1.01 chose among every gene)."""
    value = (params or {}).get("hvg_exclude_receptor")
    if value is None:
        return OFF
    try:
        return check_mode(value)
    except ReceptorModeError:
        return OFF


def segment_mask(var: pd.DataFrame, raw_var: pd.DataFrame | None = None) -> pd.Series:
    """True for var's V, D and J segment genes (by name or symbol column)."""
    names = receptor_gene_names([var, raw_var], VDJ)
    return pd.Series(var.index.astype(str).isin(sorted(names)), index=var.index)


def is_segment(gene: str) -> bool:
    """True if ``gene`` (a symbol) is a V, D or J segment gene of an IG or TR locus."""
    return bool(re.match(RECEPTOR_SEGMENT_PATTERN, str(gene), re.IGNORECASE))


def apply(adata, mode: str) -> dict[str, Any]:
    """The variable-gene step's rule on ``adata`` (``var["highly_variable"]`` set by a flavour):
    the genes ``mode`` names left out, and what the step records: the rule, the names left out,
    how many variable genes are left; with the rule off, how many V, D, J genes were chosen."""
    mode = check_mode(mode)
    record: dict[str, Any] = {"hvg_exclude_receptor": mode}
    if mode == OFF:
        raw = adata.raw.var if getattr(adata, "raw", None) is not None else None
        genes = receptor_gene_names([adata.var, raw], VDJ)
        hv = adata.var["highly_variable"].to_numpy(dtype=bool)
        chosen = adata.var_names.astype(str).isin(sorted(genes)) & hv
        record["receptor_genes_variable"] = int(chosen.sum())
        return record
    left = leave_out_receptor_genes(adata, mode)
    record["receptor_genes_left_out"] = left[:MAX_NAMES]
    record["n_receptor_genes_left_out"] = len(left)
    record["n_variable_genes"] = int(adata.var["highly_variable"].to_numpy(dtype=bool).sum())
    return record


def step_text(params: dict[str, Any]) -> str:
    """One sentence on the rule a recorded variable-gene step used (History, the run's notes);
    empty for a step recorded before the rule existed."""
    if "hvg_exclude_receptor" not in (params or {}):
        return ""
    mode = recorded_mode(params)
    if mode == OFF:
        k = int(params.get("receptor_genes_variable") or 0)
        if not k:
            return "Immune receptor genes were not left out (none was among the variable genes)."
        return (f"{k} immune receptor V, D or J gene{'s' if k != 1 else ''} "
                f"{'are' if k != 1 else 'is'} among the variable genes: B or T cells may cluster "
                "by receptor (clone) rather than by type.")
    k = int(params.get("n_receptor_genes_left_out") or 0)
    what = "V, D, J and constant" if mode == VDJ_CONSTANT else "V, D and J"
    if not k:
        return f"Immune receptor {what} genes left out of the variable genes: none was chosen."
    names = list(params.get("receptor_genes_left_out") or [])
    shown = ", ".join(names[:5]) + (" ..." if k > 5 else "")
    n = params.get("n_variable_genes")
    tail = f"; {int(n):,} variable genes kept" if n is not None else ""
    return f"Immune receptor {what} genes left out of the variable genes: {k} ({shown}){tail}."


def segment_symbols(adata) -> dict[str, str]:
    """Gene name -> symbol for every V, D, J segment gene of ``adata`` (var and raw.var); the name
    itself when it is the symbol (a dataset named by Ensembl id reads its symbol columns)."""
    out: dict[str, str] = {}
    tables = [adata.var]
    if getattr(adata, "raw", None) is not None:
        tables.append(adata.raw.var)
    for var in tables:
        names = pd.Index(var.index).astype(str)
        own = pd.Series(names).str.match(RECEPTOR_SEGMENT_PATTERN, flags=re.IGNORECASE).to_numpy(dtype=bool)
        for name in names[own]:
            out.setdefault(name, name)
        for col in RECEPTOR_SYMBOL_COLUMNS:
            if col not in var.columns:
                continue
            vals = var[col].astype(str)
            hit = vals.str.match(RECEPTOR_SEGMENT_PATTERN, flags=re.IGNORECASE).to_numpy(dtype=bool)
            for name, sym in zip(names[hit], vals[hit]):
                out.setdefault(name, sym)
    return out


YES, NO, UNKNOWN = "yes", "no", "unknown"


def clustered_on(adata, column: str) -> str:
    """Whether the clustering ``column`` was made on variable genes that held V, D, J genes:
    "yes", "no", or "unknown" for a column scView's clustering did not make (an author's labels).
    A sub-clustering reads its own record (off: the group's genes may have held them); the
    pipeline's clustering reads var's variable genes, else the variable-gene record."""
    from scview.core import provenance

    prov = provenance.read_provenance(adata)
    history = [h for h in prov.get("history", []) if isinstance(h, dict)]
    if column.endswith("_sub"):
        sub = next((h.get("params") or {} for h in reversed(history)
                    if h.get("step") == "subcluster" and (h.get("params") or {}).get("target") == column), None)
        if sub is None:
            return UNKNOWN
        return NO if recorded_mode(sub) != OFF else YES
    current = (prov.get("current") or {}).get("clustering") or {}
    ours = (column.startswith("scview_") or column == adata.uns.get("scview_active_clustering")
            or column == current.get("column"))
    if not ours:
        return UNKNOWN
    if "highly_variable" in adata.var.columns:
        hv = adata.var["highly_variable"].to_numpy(dtype=bool)
        seg = adata.var_names.astype(str).isin(sorted(segment_symbols(adata)))
        return YES if (hv & seg).any() else NO
    hvg = next((h.get("params") or {} for h in reversed(history) if h.get("step") == "highly_variable_genes"),
               None)
    if hvg is None:
        return UNKNOWN
    if recorded_mode(hvg) != OFF:
        return NO
    return YES if int(hvg.get("receptor_genes_variable", 1) or 0) else NO
