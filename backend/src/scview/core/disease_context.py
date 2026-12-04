"""What a dataset says about disease, and whether a reference model knows it.

QA round 10 (Wu 2021 breast cancer atlas, v0.91): obs ``disease`` said "breast carcinoma" for
every cell, yet the AI annotator named two thirds of the cancer cells "Low-quality cells" and
CellTypist's normal-breast model named most of them mature luminal cells at confidence 0.89,
with no caution. Nothing read the disease. This module reads it, from obs ``disease`` (the
CELLxGENE schema's column, and a few common names) else the dataset's title (uns ``about_*``,
``title``), for:

- the AI annotator (``pipeline._annotate_llm``): a cancer dataset without a copy-number
  result gets a note to run Copy number first;
- CellTypist (``celltypist_fit.summarize``): a caution when a model trained on healthy (or
  non-tumour) cells labels a disease dataset.

Reads obs and uns only.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

CANCER_RE = re.compile(
    r"cancer|carcinoma|tumou?r|malignan|neoplas|sarcoma|melanoma|gliom|glioblastoma|lymphoma|"
    r"leuka?emia|myeloma|blastoma|metasta|adenocarcinoma|mesothelioma", re.I)
_NORMAL = re.compile(r"^\s*(?:normal|healthy|control|ctrl|none|no|na|nan|n/a|unknown|)\s*$", re.I)
DISEASE_COLUMNS = ("disease", "disease_state", "diagnosis")
# Words in a CellTypist model's name or description that say it was trained on diseased tissue
_MODEL_DISEASE = re.compile(
    r"covid|sars|fibrosis|disease|patients|crohn|myelodysplastic|cytopenia|\bipf\b|\bcopd\b|"
    r"infect|allograft|lethal|autopsy", re.I)
_TITLE_KEYS = ("about_title", "title", "about_publication", "about_collection")


def _disease_column(adata) -> str | None:
    cols = {str(c).lower(): str(c) for c in adata.obs.columns}
    for name in DISEASE_COLUMNS:
        if name in cols:
            return cols[name]
    return None


def dataset_disease(adata) -> dict[str, Any] | None:
    """{kind: "cancer" | "disease", text, share, from} when the dataset says its cells come
    from a disease; None when it says nothing or only "normal". ``share``: of the cells (obs
    column), None when read from the title."""
    col = _disease_column(adata)
    if col is not None:
        s = adata.obs[col]
        values = s.astype(str).where(s.notna(), "").to_numpy(dtype=object)
        ill = pd.Series([v for v in values if not _NORMAL.match(str(v))], dtype=object)
        if len(ill):
            counts = ill.value_counts()
            cancer = [str(v) for v in counts.index if CANCER_RE.search(str(v))]
            top = cancer[0] if cancer else str(counts.index[0])
            share = float((counts[cancer].sum() if cancer else counts.sum()) / max(len(values), 1))
            return {"kind": "cancer" if cancer else "disease", "text": top, "share": round(share, 3),
                    "from": f"obs '{col}'"}
        return None  # the column says normal: the title is not asked
    for key in _TITLE_KEYS:
        v = adata.uns.get(key) if key in adata.uns else None
        if isinstance(v, str) and (m := CANCER_RE.search(v)):
            return {"kind": "cancer", "text": m.group(0).lower(), "share": None, "from": f"the dataset's {key}"}
    return None


def model_condition(name: str, details: str = "") -> str:
    """"cancer" when a CellTypist model was trained on tumour tissue, "disease" on other diseased
    tissue (with or without controls), else "healthy" (most of the catalog)."""
    text = f"{name.replace('_', ' ')} {details}"
    if CANCER_RE.search(text):
        return "cancer"
    if _MODEL_DISEASE.search(text):
        return "disease"
    return "healthy"
