"""Cytokine response (CytoSig signatures, ridge regression + permutation z): which
cytokines' signalling each group's expression looks like. See ``core/cytokine_activity.py``.

Per group vs the rest (or all cells), or condition A vs B within each group. Group
sums come from the log-normalised matrix in memory, or from a large dataset's gene
store (only the ~4,900 signature genes are read). Results are kept for the loaded
dataset (the same request answers from the store) and the last one is a co-pilot fact.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from scview.config import Settings
from scview.core import activity, cytokine_activity as ca, large_mode, orthologs, working_copy
from scview.core.dataset_manager import DatasetManager
from scview.core.species import detect_species
from scview.dependencies import get_dataset_manager, get_settings_dep

router = APIRouter()

MAX_GROUPS = 100


class CytokineRequest(BaseModel):
    mode: Literal["groups", "conditions"] = "groups"
    # groups: required; conditions: optional (empty = all cells as one group).
    groupby: str = Field(default="", max_length=256)
    reference: Literal["rest", "all"] = "rest"
    condition: str = Field(default="", max_length=256)
    # Side convention (kept: scripts, replays and clients depend on it): a = TEST, b = BASELINE,
    # profile = a minus b. The communication compare has them the other way round
    # (api/v1/communication.py).
    a: str = Field(default="", max_length=256, description=(
        "conditions mode: the TEST value of `condition`. Each profile is a minus b, so a positive z "
        "means a looks more like a response to the cytokine than b does. The response names it as `test`."))
    b: str = Field(default="", max_length=256, description=(
        "conditions mode: the BASELINE (reference) value of `condition`, subtracted from a. "
        "The response names it as `baseline`."))
    sample_key: str = Field(default="", max_length=256, description=(
        "conditions mode: the donor or sample column whose values are the replicates of the test across "
        "donors (empty: detected)."))
    n_permutations: int = Field(default=ca.N_PERMUTATIONS, ge=100, le=ca.N_PERMUTATIONS)


def _dest(settings: Settings) -> Path:
    return Path(settings.DATA_DIR) / "networks" / "cytosig"  # the data volume


@router.get("/cytokines/signature")
async def signature_status(settings: Settings = Depends(get_settings_dep)):
    """Whether the CytoSig signature is downloaded, and where it comes from."""
    meta = ca.read_meta(_dest(settings))
    return {"downloaded": meta is not None, "url": ca.URL, "licence": ca.LICENCE,
            "citation": ca.CITATION, "sha256": ca.SHA256,
            "auto_download": settings.CYTOSIG_AUTO_DOWNLOAD, **({"meta": meta} if meta else {})}


def _check(req: CytokineRequest, obs) -> None:
    for col in (req.groupby, req.condition, req.sample_key):
        if col and col not in obs.columns:
            raise HTTPException(status_code=404, detail=f"Column '{col}' not found.")
    if req.mode == "groups" and not req.groupby:
        raise HTTPException(status_code=400, detail="Choose a group column (groupby).")
    if req.mode == "conditions":
        if not req.condition or not req.a or not req.b or req.a == req.b:
            raise HTTPException(status_code=400,
                                detail="Choose a condition column and two different values (a, b).")
        if req.sample_key and req.sample_key in (req.condition, req.groupby):
            raise HTTPException(status_code=400,
                                detail="The donor column must differ from the condition and group columns.")
        present = set(obs[req.condition].dropna().astype(str))
        for v in (req.a, req.b):
            if v not in present:
                raise HTTPException(status_code=400, detail=f"'{v}' is not a value of '{req.condition}'.")
    if req.groupby:
        n = obs[req.groupby].nunique(dropna=True)
        if not 1 <= n <= MAX_GROUPS:
            raise HTTPException(status_code=400,
                                detail=f"'{req.groupby}' has {n} groups; at most {MAX_GROUPS}.")


def _sides(req: CytokineRequest) -> dict[str, str | None]:
    """The two conditions by role: a is the test and b the baseline (both None per group)."""
    cond = req.mode == "conditions"
    return {"test": (req.a or None) if cond else None, "baseline": (req.b or None) if cond else None}


# ``group_sums`` on a backed dataset's matrix L read whole: the signature genes' columns copied
# (s L), then ``S @ sub`` with a float64 S casts them to float64 (1.5 s L for float32 values with
# int32 indices); on a CSC scipy also converts them to CSR (+ s L). PSC liver opened from disk:
# 2,598-2,790 MiB on CSR, 3,053-3,393 on CSC vs 1,357 reserved before 0.96 (n = 2 fresh servers);
# s (CytoSig genes' share of the stored values) 0.48 on PSC, 0.50 on Kang. research/v097/est-refit 4.5.
CYTOKINE_PER_SHARE = {False: 2.5, True: 3.5}  # by CSC on disk
# s when it cannot be read from the file (no signature on disk yet, no index arrays): above the
# measured 0.48-0.50.
CYTOKINE_SIGNATURE_SHARE = 0.6
# A CSR's s is read from its first rows (sparse_sums.stored_share): PSC 47.6% sampled vs 48.2% whole.
CYTOKINE_SAMPLE_MARGIN = 1.05


def _signature_share(adaptor, settings: Settings) -> float:
    """s: the matched CytoSig genes' share of the stored values of the matrix the request
    reads, from the file's index arrays; the stand-in when that cannot be read."""
    from scview.core.sparse_sums import stored_share

    try:
        adata = adaptor.adata
        choice = activity.lognorm_source(adata)
        sig = ca.load(_dest(settings), auto_download=False)
        species = detect_species(adata).species
        table = None
        if species == "mouse":
            try:
                table = orthologs.load(Path(settings.DATA_DIR) / "networks", auto_download=False)
            except orthologs.OrthologsUnavailable:
                pass
        pos = ca.match_genes(sig, choice.names, species, table).positions
        cols = pos if choice.cols is None else np.asarray(choice.cols)[pos]
        s = stored_share(choice.M, cols)
    except Exception:  # noqa: BLE001 - an estimate never fails the request
        s = None
    if s is None:
        return CYTOKINE_SIGNATURE_SHARE
    return min(1.0, s if getattr(choice.M, "format", None) == "csc" else s * CYTOKINE_SAMPLE_MARGIN)


# The donor-split sums (profiles x genes, float64) and what ``score`` makes of them: 459 MB on top of 150 MB of sums
# at 3,900 profiles x 4,800 genes (review of 1.10), 4.06 x.
DONOR_SUMS = 4.5
SIGNATURE_GENES = 4900
SMALL_SPLIT = 64 * 1024 * 1024  # below this, and nothing else read, nothing is reserved


def _donors(req: CytokineRequest, obs) -> tuple[str, int]:
    """(the donor column a comparison uses, "" for none; the group x condition x donor profiles it makes)."""
    group = req.groupby or None
    key = req.sample_key or ca.donor_column(obs, req.condition, group, req.a, req.b)
    if not key:
        return "", 0
    donors = ca.design_donors(ca.design_conditions(obs, group, req.condition, req.a, req.b), obs, key)
    return key, len(donors.combos) if donors is not None else 0


def _need(adaptor, settings: Settings) -> int:
    L = activity.lognorm_bytes(adaptor)
    if not L:
        return 0
    a = CYTOKINE_PER_SHARE[activity.lognorm_by_columns(adaptor)]
    return int(L * (1 + a * _signature_share(adaptor, settings)))


@router.post("/datasets/{dataset_id}/cytokines/activity")
async def cytokine_activity(
    dataset_id: str,
    body: CytokineRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """z-score, permutation p and ridge coefficient per group x cytokine (CytoSig's 43)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    adata = adaptor.adata
    _check(body, adata.obs)
    # The donor column is part of the request once known: a column added or renamed since is a new request.
    sample_key, n_profiles = (await asyncio.to_thread(_donors, body, adata.obs) if body.mode == "conditions"
                              else ("", 0))
    key = tuple(body.model_dump(exclude={"sample_key"}).values())
    if body.mode == "conditions":
        key = (*key, sample_key)
    stored = ca.recall(adaptor, key)
    if stored is not None:
        ca.remember(adaptor, key, stored)  # the co-pilot's fact follows what is shown
        return {**stored, **_sides(body), "reused": True}  # also one stored before the sides were named

    def _run() -> dict:
        t0 = time.time()
        sig = ca.load(_dest(settings), auto_download=settings.CYTOSIG_AUTO_DOWNLOAD)
        species = detect_species(adata).species
        table, why = None, ""
        if species == "mouse":
            try:
                table = orthologs.load(Path(settings.DATA_DIR) / "networks",
                                       auto_download=settings.ORTHOLOGS_AUTO_DOWNLOAD)
            except orthologs.OrthologsUnavailable as e:
                why = str(e)
        donors, missing, repeated = None, None, None
        if body.mode == "groups":
            design = ca.design_groups(adata.obs, body.groupby)
        else:
            design = ca.design_conditions(adata.obs, body.groupby or None, body.condition, body.a, body.b)
            if sample_key:
                donors = ca.design_donors(design, adata.obs, sample_key)
                if donors is None:
                    missing = (f"Not tested across '{sample_key}': it makes more than "
                               f"{ca.MAX_DONOR_PROFILES:,} group x condition x '{sample_key}' profiles. z and p "
                               "compare all cells pooled with shuffled genes, not donors.")
            else:
                missing = ca.NO_DONORS
        codes, k = (donors.codes, len(donors.combos)) if donors else (design.codes, design.k)
        if large_mode.is_large(adaptor):
            store = adaptor.gene_store()
            if store is None:
                large_mode.refuse("Cytokine response", (adaptor.large_info() or {}).get("gene_store_note")
                                  or "the gene-major copy is not ready")
            match = ca.match_genes(sig, adata.var_names, species, table, why)
            sums, sizes = ca.group_sums_store(store, match.positions, codes, k)
            source = "log-normalised X (gene store)"
        else:
            M, genes, source = activity.lognorm_matrix(adata, read=True)  # room held below
            match = ca.match_genes(sig, genes, species, table, why)
            sums, sizes = ca.group_sums(M, match.positions, codes, k)
        if donors is not None and body.sample_key:  # a detected column is never one of repeated samples
            repeated = ca.repeated_samples(adata.obs, sample_key, body.condition, body.groupby or None,
                                           body.a, body.b)
        res = ca.score(match, design, sums, sizes, reference=body.reference,
                       n_perm=body.n_permutations, donors=donors, repeated=repeated)
        out = {
            **res, "mode": body.mode, "groupby": body.groupby or None, "reference": body.reference,
            "condition": body.condition or None, "a": body.a or None, "b": body.b or None, **_sides(body),
            "species": species, "mapped_by": match.mapped_by, "matrix_source": source,
            "citation": ca.CITATION, "source_url": ca.URL, "licence": ca.LICENCE,
            **({"sample_key": sample_key or None} if body.mode == "conditions" else {}),
            **({"donors_missing": missing} if missing else {}),
        }
        out["donor_note"] = ca.donor_note(out)
        out["elapsed_seconds"] = round(time.time() - t0, 2)
        return out

    try:
        # A backed dataset's matrix is read whole (the gene store of a large one is not).
        need = 0 if large_mode.is_large(adaptor) else await asyncio.to_thread(_need, adaptor, settings)
        split = int(DONOR_SUMS * 8 * SIGNATURE_GENES * n_profiles)
        if need or split > SMALL_SPLIT:
            need += split
        async with working_copy.reading(dm, dataset_id, need,
                                        working_copy.subject(dm, dataset_id, need, "Cytokine response"),
                                        kind="cytokines") as held:
            result = await held.run(_run)
    except ca.SignatureUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    ca.remember(adaptor, key, result)
    return {**result, "reused": False}
