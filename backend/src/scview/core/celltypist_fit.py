"""How well a CellTypist model suits a dataset, and how sure its calls were.

Three checks around the CellTypist annotation step (``pipeline._annotate_celltypist``):

1. Species: each catalog model is human, mouse or another species (read from its
   name and description). A model of the other species shares almost no gene
   symbols with the data (human CD3E, mouse Cd3e), so the UI lists the dataset's
   species first and warns on a mismatch.
2. Gene overlap: CellTypist matches gene names exactly and predicts from the
   model genes the dataset has, dropping the rest of the model's weights. With
   under half of them (``MIN_OVERLAP``) the scores rest on a minority of what the
   model learned, and labels drift towards types whose genes happen to be present.
3. Tissue: a model knows the cell types of the tissues it was trained on (``model_organs``, read
   from its name and description into ``core/marker_tissues.py``'s organs). On a dataset of
   another known tissue (the hint, else obs ``tissue``) its cells get the nearest class the model
   has, at high confidence: the immune model on kidney named 25,916 tubule nuclei "Epithelial
   cells" and podocytes "Alveolar macrophages" (QA round 6, v0.80). ``tissue_caution`` says so.
4. Disease (v0.92): most catalog models were trained on healthy tissue. On a dataset that says
   it is from a disease (obs ``disease``, else its title: ``disease_context.dataset_disease``), or
   that has CNV-high cells in its copy-number result, ``disease_caution`` says the model has no
   class for diseased or malignant cells, and how many CNV-high cells got one of its labels. QA
   round 10 (Wu 2021 breast cancer): the normal-breast model named 17,599 of 24,489 cancer cells
   mature luminal at median confidence 0.89, and every caution passed.
5. Prediction confidence per label: ``{target}_confidence`` is each cell's highest
   class probability. CellTypist's probabilities are one-vs-rest (a sigmoid per
   class), and 0.5 (``LOW_CONFIDENCE``) is its own cut for calling a class in
   probability-match mode, so a cell below it fits no class of the model well. A
   label whose median cell is below it is flagged, and a dataset whose median cell
   is below it gets a "model may not match this tissue" caution.

The run's model, species and overlap are kept in uns ``scview_celltypist`` (a JSON
registry by column); the per-label table is computed from obs on request, so it
follows later renames of the labels.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RUNS_KEY = "scview_celltypist"
MIN_OVERLAP = 0.5  # share of the model's genes the dataset must have
LOW_CONFIDENCE = 0.5  # CellTypist's own probability cut (p_thres)

ModelSpecies = Literal["human", "mouse", "other"]

_MOUSE_RE = re.compile(r"mouse|\bmice\b|murine", re.IGNORECASE)
_OTHER_RE = re.compile(r"macaque|monkey|\bpig\b|zebrafish|\brat\b", re.IGNORECASE)

OVERLAP_NOTE = (
    "CellTypist predicts from the model genes the dataset has and drops the rest of "
    "the model's weights, so with under half of them the labels rest on a minority of "
    "what the model learned."
)
CONFIDENCE_NOTE = (
    "Confidence is each cell's highest class probability. CellTypist scores every class "
    "on its own, and below 0.5 (its own cut) a cell fits no class of the model well."
)


def model_species(name: str, description: str = "") -> ModelSpecies:
    """Which species a catalog model was trained on, from its name and description.
    Every model in the catalog that names no species is a human one."""
    text = f"{name.replace('_', ' ')} {description}"
    if _MOUSE_RE.search(text):
        return "mouse"
    if _OTHER_RE.search(text):
        return "other"
    return "human"


def species_warning(model: ModelSpecies | str, dataset: str) -> str:
    """A sentence when the model's species is not the dataset's ("" when it is, or
    when either is unknown)."""
    if dataset not in ("human", "mouse") or model == dataset:
        return ""
    cells = "cells of another species" if model == "other" else f"{model} cells"
    return (
        f"This looks like a {dataset} dataset, but the model was trained on {cells}: "
        "gene symbols are matched exactly (human CD3E, mouse Cd3e), so few genes will be "
        "shared and the labels are unreliable."
    )


# Blood and immune tissues hold the same cells; vessels and stroma are found in every tissue.
_SAME_ORGAN = {"blood": "immune"}


def model_organs(name: str, description: str = "") -> list[str]:
    """The coarse organs (``marker_tissues.ORGANS``) a model's name and description name;
    [] when they name none (then nothing is said about its tissue)."""
    from scview.core.marker_tissues import organs

    return sorted(organs(f"{name.replace('_', ' ')} {description}"))


def tissue_caution(model: Iterable[str] | None, dataset: Iterable[str] | None, source: str = "") -> str:
    """A sentence when the dataset's tissue is known and the model was trained on none of it
    ("" when either is unknown or they share an organ). ``source``: where the dataset's tissue
    was read (``marker_tissues.dataset_tissue``)."""
    from scview.core.marker_tissues import EVERYWHERE

    m = {_SAME_ORGAN.get(o, o) for o in model or ()}
    d = {_SAME_ORGAN.get(o, o) for o in dataset or ()}
    if not m or not d or m & d:
        return ""
    where = f" ({source})" if source else ""
    tissue = ", ".join(sorted(dataset or ()))
    if m <= EVERYWHERE:  # immune (or vessel, stromal) cells only
        kinds = ", ".join(sorted(m))
        return (f"The model knows only {kinds} cell types, and this dataset is {tissue}{where}: its other "
                "cells have no class in the model and get the nearest one, often at high confidence "
                "(kidney podocytes were called alveolar macrophages). Trust only the labels of "
                f"{kinds} cells; for the rest use a model of this tissue, or the AI or marker-score method.")
    return (f"The model was trained on {', '.join(sorted(model or ()))} cells, and this dataset is {tissue}{where}: "
            "cell types the model does not know get the nearest one it has. Pick a model of this "
            "tissue, or use the AI or marker-score method.")


OUTSIDE_SHARE = 0.2  # cells of a known tissue the model was not trained on: caution from this share
OUTSIDE_MIN_CELLS = 50
_OBS_TISSUE = re.compile(r"^obs '([^']+)'")


def cells_outside(adata, entry: dict) -> dict | None:
    """Of the cells whose obs tissue names a known organ, those from organs the model was not
    trained on: {column, n_known, n_outside, share, tissues: [[value, n], ...] largest first}.
    None when the tissue was given as a hint or not read from obs, the model names no organ or
    only ones found in every tissue (immune, vessels, stroma), or no cell's tissue is known.
    Read from obs on request, so it follows a later subset of the cells."""
    from scview.core.marker_tissues import EVERYWHERE, organs

    m = {_SAME_ORGAN.get(o, o) for o in entry.get("model_organs") or ()}
    found = _OBS_TISSUE.match(str(entry.get("dataset_tissue_from") or ""))
    column = entry.get("dataset_tissue_column") or (found.group(1) if found else None)
    if not m or m <= EVERYWHERE or not column or column not in adata.obs.columns:
        return None
    counts = adata.obs[column].astype(object).dropna().astype(str).value_counts()
    n_known, outside = 0, []
    for value, n in counts.items():
        d = {_SAME_ORGAN.get(o, o) for o in organs(value)}
        if not d:
            continue  # "axilla", "pleural effusion": no organ known, counted neither way
        n_known += int(n)
        if not d & m:
            outside.append([str(value), int(n)])
    if not n_known:
        return None
    n_out = sum(n for _, n in outside)
    return {"column": column, "n_known": n_known, "n_outside": n_out,
            "share": round(n_out / n_known, 4), "tissues": outside}


def outside_caution(model: Iterable[str] | None, out: dict | None) -> str:
    """A sentence when ``OUTSIDE_SHARE`` or more of the cells of a known tissue (and at least
    ``OUTSIDE_MIN_CELLS``) come from tissues the model was not trained on; "" otherwise."""
    if not out or out["n_outside"] < OUTSIDE_MIN_CELLS or out["share"] < OUTSIDE_SHARE:
        return ""
    shown = ", ".join(f"{v} {n:,}" for v, n in out["tissues"][:4])
    more = f" and {len(out['tissues']) - 4} more" if len(out["tissues"]) > 4 else ""
    return (f"{out['share'] * 100:.0f}% of the cells with a known tissue ({out['n_outside']:,} of "
            f"{out['n_known']:,}, obs '{out['column']}': {shown}{more}) come from tissues the model "
            f"was not trained on ({', '.join(sorted(model or ()))}): cell types the model does not "
            "know get the nearest one it has, often at high confidence. Trust the labels of those "
            "cells only after a check, or use a model of their tissue, or the AI or marker-score method.")


def disease_caution(adata, column: str, entry: dict) -> str:
    """A sentence when a model trained on healthy (or non-tumour) tissue labelled a disease dataset
    or one with CNV-high cells; "" otherwise. With a copy-number result, the CNV-high cells that got
    one of the model's labels and the commonest of them."""
    from scview.core import cnv
    from scview.core.disease_context import dataset_disease, model_condition

    model = str(entry.get("model") or "")
    condition = entry.get("model_condition") or model_condition(model)
    if condition == "cancer":
        return ""
    disease = dataset_disease(adata)
    high = cnv.called_cells(adata)
    n_high = int(high.sum()) if high is not None else 0
    cancer = n_high > 0 or (disease is not None and disease["kind"] == "cancer")
    if disease is None and not n_high:
        return ""
    if not cancer and condition != "healthy":
        return ""  # a disease model on a (non-cancer) disease dataset
    name = f" ({model})" if model else ""
    if disease is not None:
        where = f"This dataset is from {disease['text']} ({disease['from']})"
    else:
        where = "The copy-number result calls some cells CNV-high"
    if not cancer:
        return (f"{where}, and the model{name} was trained on healthy tissue: disease states it has not seen get "
                "the nearest healthy type, often at high confidence. Read its labels as the nearest healthy type.")
    text = (f"{where}, and the model{name} was trained on {'non-tumour' if condition == 'disease' else 'healthy'} "
            "tissue: it has no class for malignant cells, so they get the nearest normal type, often at high "
            "confidence.")
    if n_high and column in adata.obs.columns:
        labels = adata.obs[column].astype(str).to_numpy()[high]
        counts = pd.Series(labels).value_counts()
        common = counts[counts >= 0.05 * n_high].head(2)  # a stray few cells are noise, not a call
        top = ", ".join(f"{lab} ({n:,})" for lab, n in (common if len(common) else counts.head(1)).items())
        text += (f" {n_high:,} of {adata.n_obs:,} cells are CNV-high in the copy-number result; all of them got a "
                 f"normal label of this model, most often {top}.")
    else:
        text += " Run Copy number (Unified View) to see which cells are likely malignant."
    return text + " Treat the labels of tumour cells as their nearest normal type, not as normal cells."


def gene_overlap(model_genes: Iterable[str], dataset_genes: Iterable[str]) -> dict:
    """How many of the model's genes the dataset has, matched exactly as CellTypist
    matches them."""
    genes = pd.Index([str(g) for g in model_genes]).unique()
    shared = int(genes.isin(pd.Index([str(g) for g in dataset_genes])).sum())
    n = int(len(genes))
    return {"n_model_genes": n, "n_shared_genes": shared,
            "gene_overlap": round(shared / n, 4) if n else 0.0}


def overlap_caution(
    overlap: float | None, n_shared: int | None = None, n_model: int | None = None
) -> str:
    if overlap is None or overlap >= MIN_OVERLAP:
        return ""
    share = f"{overlap:.0%}" if overlap >= 0.01 else f"{overlap:.2%}"
    has = (f"{n_shared:,} of the model's {n_model:,} genes ({share})"
           if n_shared is not None and n_model else f"{share} of the model's genes")
    return (
        f"The dataset has only {has}, under {MIN_OVERLAP:.0%}. "
        f"{OVERLAP_NOTE} Check the species, the gene naming (symbols, not Ensembl ids) "
        "and whether the matrix holds all genes or only the variable ones."
    )


def _registry(adata) -> dict:
    raw = adata.uns.get(RUNS_KEY)
    try:
        data = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def record_run(adata, column: str, entry: dict) -> None:
    """Keep what a CellTypist run into ``column`` used (model, species, overlap).
    Replaces the uns entry rather than editing it, as obs_writes needs."""
    reg = _registry(adata)
    reg[column] = entry
    adata.uns[RUNS_KEY] = json.dumps(reg)


def drop_run(adata, column: str) -> None:
    """Forget the record of ``column`` (it was annotated again another way)."""
    reg = _registry(adata)
    if reg.pop(column, None) is not None:
        adata.uns[RUNS_KEY] = json.dumps(reg)


def run_columns(adata) -> list[str]:
    """Columns with a recorded CellTypist run whose labels are still in obs."""
    return [c for c in _registry(adata) if c in adata.obs.columns]


def _disease_caution_or_none(adata, column: str, entry: dict) -> str:
    try:
        return disease_caution(adata, column, entry)
    except Exception:  # noqa: BLE001 - a caution only: the summary stands
        logger.warning("CellTypist disease caution skipped", exc_info=True)
        return ""


def summarize(adata, column: str) -> dict | None:
    """The run's record plus a per-label confidence table, or None when ``column``
    has no CellTypist confidence beside it."""
    conf_col = f"{column}_confidence"
    if column not in adata.obs.columns or conf_col not in adata.obs.columns:
        return None
    entry = _registry(adata).get(column)
    entry = entry if isinstance(entry, dict) else {}
    labels = adata.obs[column].astype(object).where(adata.obs[column].notna(), None)
    conf = pd.to_numeric(adata.obs[conf_col], errors="coerce").to_numpy(dtype=float)
    percell_col = f"{column}_percell"
    percell = (adata.obs[percell_col].astype(str).to_numpy()
               if percell_col in adata.obs.columns else None)
    lab = labels.to_numpy()
    col = adata.obs[column]
    order = ([str(c) for c in col.cat.categories] if isinstance(col.dtype, pd.CategoricalDtype)
             else sorted({str(v) for v in lab if v is not None}))

    rows = []
    lab_str = np.array([str(v) if v is not None else "" for v in lab], dtype=object)
    for name in order:
        mask = lab_str == name
        n = int(mask.sum())
        if n == 0:
            continue
        c = conf[mask]
        c = c[np.isfinite(c)]
        median = float(np.median(c)) if c.size else None
        row = {
            "label": name,
            "n_cells": n,
            "median_confidence": round(median, 4) if median is not None else None,
            "pct_below": round(float((c < LOW_CONFIDENCE).mean() * 100), 1) if c.size else None,
            "low_confidence": median is not None and median < LOW_CONFIDENCE,
        }
        if percell is not None:
            # Cells whose own best class is the label the majority vote gave them.
            row["pct_agree"] = round(float((percell[mask] == name).mean() * 100), 1)
        rows.append(row)

    finite = conf[np.isfinite(conf)]
    overall = float(np.median(finite)) if finite.size else None
    cautions: list[str] = []
    whole = tissue_caution(entry.get("model_organs"), entry.get("dataset_organs"),
                           entry.get("dataset_tissue_from", ""))
    outside = cells_outside(adata, entry)
    for text in (
        whole or outside_caution(entry.get("model_organs"), outside),
        species_warning(entry.get("model_species", ""), entry.get("dataset_species", "")),
        overlap_caution(entry.get("gene_overlap"), entry.get("n_shared_genes"),
                        entry.get("n_model_genes")),
        _disease_caution_or_none(adata, column, entry),
    ):
        if text:
            cautions.append(text)
    if overall is not None and overall < LOW_CONFIDENCE:
        cautions.append(
            f"The median cell's confidence is {overall:.2f}, under {LOW_CONFIDENCE}: most cells "
            "fit no class of this model well. The model may not match this tissue; try one "
            "trained on it, or the AI or marker-score method."
        )
    n_low = sum(r["low_confidence"] for r in rows)
    return {
        "column": column,
        "confidence_column": conf_col,
        "percell_column": percell_col if percell is not None else None,
        "model": entry.get("model"),
        "model_species": entry.get("model_species"),
        "dataset_species": entry.get("dataset_species"),
        "model_organs": entry.get("model_organs"),
        "dataset_organs": entry.get("dataset_organs"),
        "cells_outside_model_tissue": outside,
        "gene_overlap": entry.get("gene_overlap"),
        "n_model_genes": entry.get("n_model_genes"),
        "n_shared_genes": entry.get("n_shared_genes"),
        "n_cells": int(finite.size),
        "median_confidence": round(overall, 4) if overall is not None else None,
        "pct_below": round(float((finite < LOW_CONFIDENCE).mean() * 100), 1) if finite.size else None,
        "n_low_labels": int(n_low),
        "labels": rows,
        "cautions": cautions,
        "low_confidence": LOW_CONFIDENCE,
        "min_overlap": MIN_OVERLAP,
        "note": CONFIDENCE_NOTE,
    }
