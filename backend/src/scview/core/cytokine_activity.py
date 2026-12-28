"""Cytokine response, CytoSig-style: which cytokines' signalling a group's expression looks like.

CytoSig (Jiang et al. 2021, Nat Methods, PMID 33972734) built a signature matrix of
43 cytokines x 4,881 genes: each gene's median log fold change over more than 2,000
cytokine-treatment experiments. A profile (a group's expression minus a reference,
per gene) is regressed on the signatures with ridge regression (lambda 10,000) over
the genes both share, both sides scaled to mean 0 and SD 1 per column first (CytoSig's
default normalisation), and each coefficient is turned into a z-score against
coefficients from profiles with the gene labels shuffled (1,000 permutations in the
paper): z = coefficient / standard deviation of the permuted coefficients, p = the
share of permuted coefficients at least as large in absolute value. Implemented here
from that description (the CytoSig code is GPL-3 and is not used). Against CytoSig
0.0.3 (commit ce53cc7, data_significance 1.3, defaults) on Kang STIM vs CTRL per cell
type, 13 types x 43 cytokines: Spearman of the z-scores 0.9997 (per type >= 0.998);
IFN1 tops every type in both.

A positive z says the profile moves the genes the cytokine's treatment moved, the way
it moved them: a response to the signal, not production of the cytokine.

Two kinds of profile, both on log-normalised expression (one solve for all groups):

- ``groups``: each group's mean minus the mean of the rest (or of all cells);
- ``conditions``: within each group, condition A's mean minus condition B's.

The z and p compare a profile with shuffled genes. They say the profile looks like the signature
beyond chance, over all cells pooled; they say nothing about whether another set of donors would
show it (QA round 14: 6 donors, z 20-30, every p at the floor). So ``conditions`` also tests the
replicates (``donor_test``): each donor's (or sample's) own profile gets the same ridge coefficients,
left unscaled so they stay linear in the profile, and a t-test compares them between the conditions
(paired when at least half of them are in both, else Welch).

The signature file (``signature.centroid``) is fetched once, on first use, into
``DATA_DIR/networks/cytosig`` from a pinned commit of the CytoSig repository and
checked against its sha256; it is GPL-3.0 data, fetched at runtime and never shipped.
``CYTOSIG_AUTO_DOWNLOAD=false`` turns fetching off (a file placed there by hand is
still used when its sha256 matches). Human symbols: for a mouse dataset each
signature gene is paired with one mouse ortholog from HGNC HCOP (``core/orthologs.py``,
decoupler's evidence and one-to-many cuts), so a gene whose mouse name differs is
still found. When the ortholog table cannot be had (offline, switched off) the mouse
symbols are upper-cased instead (Ifng -> IFNG), and the result says so.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import logging
import threading
import uuid
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scview.core import results_store

logger = logging.getLogger(__name__)

COMMIT = "ce53cc7f496f996dc0f759652e21afcd0f20bb8e"
URL = f"https://raw.githubusercontent.com/data2intelligence/CytoSig/{COMMIT}/CytoSig/signature.centroid"
SHA256 = "60a3152afe429a7dbb41fa0597ab9730141ce858af16a35f7063e64bfc239bde"
LICENCE = "GPL-3.0 (data file, fetched at runtime, not redistributed)"
CITATION = "Jiang et al. 2021, Nat Methods (PMID 33972734)"
FILENAME = "signature.centroid"
MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024  # the file is 4.3 MB

LAMBDA = 10_000.0  # the paper's ridge penalty
N_PERMUTATIONS = 1000  # the paper's
SEED = 0
MIN_SHARED_GENES = 500
MIN_CELLS = 10  # per side of a profile
MIN_DONORS = 3  # per condition (or pairs) for the test across donors
FEW_DONORS = 5  # fewer pairs, or fewer on a side: said in the result
MAX_DONOR_PROFILES = 4000  # group x condition x donor sums held at once (4,900 genes: ~150 MB)
MIN_FILE_CYTOKINES, MIN_FILE_GENES = 20, 1000  # a smaller file is not the signature
DONOR_ALPHA = 0.05  # FDR of the test across donors
TAG = "result:cytokines"
KIND = "cytokine"  # in the results store
MAX_RUNS = 12  # stored runs the co-pilot reads


class SignatureUnavailable(RuntimeError):
    """The signature is not on disk and could not be fetched (offline, off, bad file)."""


# ---------------------------------------------------------------------------
# The signature file


def parse(raw: bytes) -> pd.DataFrame:
    """genes x cytokines; raises ValueError when the bytes are not the signature."""
    try:
        # The header names the cytokines only, so the gene column becomes the index.
        df = pd.read_csv(io.BytesIO(raw), sep="\t", index_col=0)
    except Exception as e:  # noqa: BLE001 - any parse failure means a bad file
        raise ValueError(f"not a tab-separated table ({e})") from None
    df.index = df.index.astype(str)
    df.columns = [str(c) for c in df.columns]
    if df.shape[1] < MIN_FILE_CYTOKINES or df.shape[0] < MIN_FILE_GENES:
        raise ValueError(f"expected ~43 cytokines x ~4,900 genes, got {df.shape[1]} x {df.shape[0]}")
    for c in ("IFN1", "IFNG", "TNFA"):
        if c not in df.columns:
            raise ValueError(f"no '{c}' signature")
    values = df.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite signature values")
    df = df[~df.index.duplicated()]
    return df.astype(np.float64)


def _meta_path(dest: Path) -> Path:
    return dest / "cytosig.json"


def read_meta(dest: Path) -> dict | None:
    if not (dest / FILENAME).is_file():
        return None
    try:
        return json.loads(_meta_path(dest).read_text())
    except (OSError, ValueError):
        return {}


def download(dest: Path, client: httpx.Client | None = None) -> None:
    """Fetch, check (sha256, parse) and store the signature. Raises on any failure,
    leaving no partial file behind."""
    dest.mkdir(parents=True, exist_ok=True)
    part = dest / f"{FILENAME}.part"
    own = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        digest, size = hashlib.sha256(), 0
        with client.stream("GET", URL) as resp:
            resp.raise_for_status()
            with open(part, "wb") as fh:
                for chunk in resp.iter_bytes():
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise ValueError(f"download exceeds {MAX_DOWNLOAD_BYTES} bytes")
                    digest.update(chunk)
                    fh.write(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError(f"sha256 {digest.hexdigest()[:12]}... is not the pinned {SHA256[:12]}...")
        sig = parse(part.read_bytes())
        part.replace(dest / FILENAME)
        _meta_path(dest).write_text(json.dumps({
            "name": "CytoSig signature.centroid", "url": URL, "version": f"commit {COMMIT[:12]}",
            "licence": LICENCE, "citation": CITATION, "sha256": SHA256, "download_bytes": size,
            "n_genes": int(sig.shape[0]), "n_cytokines": int(sig.shape[1]),
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, indent=1))
        logger.info("Fetched the CytoSig signature: %d genes x %d cytokines", *sig.shape)
    finally:
        part.unlink(missing_ok=True)
        if own:
            client.close()


_lock = threading.Lock()
_loaded: dict[str, tuple[float, pd.DataFrame]] = {}


def load(dest: Path, *, auto_download: bool = True, client: httpx.Client | None = None) -> pd.DataFrame:
    """The signature (genes x cytokines), fetched first when missing. Raises
    ``SignatureUnavailable`` with what to do."""
    path = dest / FILENAME
    with _lock:
        if not path.is_file():
            if not auto_download:
                raise SignatureUnavailable(
                    "The CytoSig signature is not downloaded and CYTOSIG_AUTO_DOWNLOAD is off. "
                    f"Place {FILENAME} (from {URL}) in {dest}, or turn the switch on.")
            try:
                dest.mkdir(parents=True, exist_ok=True)
                with open(dest / ".cytosig.lock", "w") as lk:
                    fcntl.flock(lk, fcntl.LOCK_EX)
                    if not path.is_file():
                        download(dest, client=client)
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not fetch the CytoSig signature: %s", e)
                raise SignatureUnavailable(
                    f"The CytoSig signature is not downloaded yet and fetching it failed ({e}). "
                    "scView fetches it once from raw.githubusercontent.com; check the internet "
                    "connection and try again.") from e
        mtime = path.stat().st_mtime
        cached = _loaded.get(str(path))
        if cached and cached[0] == mtime:
            return cached[1]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise SignatureUnavailable(
                f"{path} is not the pinned CytoSig signature (sha256 differs); delete it to fetch again.")
        sig = parse(raw)
        _loaded[str(path)] = (mtime, sig)
        return sig


def signature_dir() -> Path:
    from scview.config import get_settings

    return Path(get_settings().DATA_DIR) / "networks" / "cytosig"


# ---------------------------------------------------------------------------
# Matching the dataset's genes


@dataclass
class GeneMatch:
    positions: np.ndarray  # dataset gene positions, aligned with ``signature`` rows
    signature: pd.DataFrame  # the shared genes x cytokines
    mapped_by: str


def _ortholog_pairs(sig: pd.DataFrame, names: pd.Index, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """One dataset gene per signature gene and vice versa: each human gene's HCOP
    orthologs present in the dataset, best supported first (then the one spelled like
    the human symbol), and a mouse gene already taken is not used twice.
    Returns (signature row positions, dataset gene positions)."""
    from scview.core import orthologs

    m = orthologs.mapping(table)
    strength = table[table["evidence"] >= orthologs.MIN_EVIDENCE].groupby(["human", "mouse"])["evidence"].max()
    lookup = pd.Series(np.arange(len(names)), index=names)
    lookup = lookup[~lookup.index.duplicated(keep=False)]
    rows, cols, taken = [], [], set()
    for i, h in enumerate(sig.index):
        cands = [g for g in m.get(h, []) if g in lookup.index and g not in taken]
        if not cands:
            continue
        best = max(cands, key=lambda g: (strength.get((h, g), 0), g.upper() == h.upper()))
        taken.add(best)
        rows.append(i)
        cols.append(int(lookup[best]))
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def match_genes(sig: pd.DataFrame, genes, species: str, orthologs_table: pd.DataFrame | None = None,
                unavailable: str = "") -> GeneMatch:
    """The signature genes found in the dataset: exact symbols for human (and unknown);
    for mouse, HCOP orthologs (``orthologs_table``), or upper-cased symbols when there
    is no table (``unavailable`` says why). A symbol two dataset genes share is left out."""
    names = pd.Index(np.asarray(genes, dtype=str))
    if species == "mouse" and orthologs_table is not None:
        from scview.core import orthologs

        rows, cols = _ortholog_pairs(sig, names, orthologs_table)
        return GeneMatch(positions=cols, signature=sig.iloc[rows],
                         mapped_by=f"human signature genes mapped to mouse through {orthologs.describe()}")
    if species == "mouse":
        key = names.str.upper()
        mapped_by = "mouse symbols upper-cased to human (orthologues with the same name)" + (
            f"; HCOP orthologs unavailable: {unavailable}" if unavailable else "")
    else:
        key = names
        mapped_by = "human gene symbols"
    lookup = pd.Series(np.arange(len(key)), index=key)
    lookup = lookup[~lookup.index.duplicated(keep=False)]
    pos = lookup.reindex(sig.index).fillna(-1).to_numpy(np.int64)
    ok = pos >= 0
    return GeneMatch(positions=pos[ok], signature=sig.loc[ok], mapped_by=mapped_by)


# ---------------------------------------------------------------------------
# Group sums -> profiles


def group_sums(M, cols: np.ndarray, codes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(k x len(cols) sums of each code's cells over the genes ``cols``, cells per code)
    of a cells x genes matrix in memory (code -1 = left out)."""
    codes = np.asarray(codes)
    ok = codes >= 0
    sizes = np.bincount(codes[ok], minlength=k).astype(np.int64)
    S = sp.csr_matrix((np.ones(int(ok.sum())), (codes[ok], np.flatnonzero(ok))), shape=(k, len(codes)))
    sub = M[:, cols] if sp.issparse(M) else np.asarray(M)[:, cols]
    out = S @ sub
    out = out.toarray() if sp.issparse(out) else np.asarray(out)
    return np.asarray(out, dtype=np.float64), sizes


def group_sums_store(store, cols: np.ndarray, codes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``group_sums`` from a large dataset's gene store (``core/gene_store.py``): one pass
    over the gene-major blocks, only the wanted genes of each."""
    codes = np.asarray(codes)
    ok = codes >= 0
    sizes = np.bincount(codes[ok], minlength=k).astype(np.int64)
    S = sp.csr_matrix((np.ones(int(ok.sum())), (codes[ok], np.flatnonzero(ok))), shape=(k, len(codes)))
    cols = np.asarray(cols, dtype=np.int64)
    out = np.zeros((k, len(cols)), dtype=np.float64)
    order = np.argsort(cols)
    sorted_cols = cols[order]
    for g0, g1, block in store.blocks():
        a, b = np.searchsorted(sorted_cols, g0), np.searchsorted(sorted_cols, g1)
        if a == b:
            continue
        sub = block[:, sorted_cols[a:b] - g0]
        out[:, order[a:b]] = np.asarray((S @ sub).toarray(), dtype=np.float64)
    return out, sizes


# ---------------------------------------------------------------------------
# Ridge regression with a permutation z-score


def standardise(A: np.ndarray) -> np.ndarray:
    """Each column to mean 0 and standard deviation 1 over the genes (a flat column to 0)."""
    A = A - A.mean(axis=0)
    sd = A.std(axis=0, ddof=1)
    return np.divide(A, sd, out=np.zeros_like(A), where=sd > 0)


def ridge_z(X: np.ndarray, Y: np.ndarray, *, lam: float = LAMBDA, n_perm: int = N_PERMUTATIONS,
            seed: int = SEED, chunk: int = 50, normalise: bool = True) -> dict[str, np.ndarray]:
    """Ridge coefficients of every profile (columns of ``Y``, genes x profiles) on the
    signatures (``X``, genes x cytokines), and their permutation z-scores and p-values.
    With ``normalise`` (CytoSig's default), the columns of X and Y are first scaled to
    mean 0 and SD 1 over the shared genes, so lambda means the same on any data.

    beta = (X'X + lam I)^-1 X'Y: one k x genes operator for every profile. Each
    permutation shuffles the gene labels of Y (the same shuffle for all profiles);
    z = beta / sd(permuted beta), p = (#|permuted| >= |beta| + 1) / (n_perm + 1)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if normalise:
        X, Y = standardise(X), standardise(Y)
    g, k = X.shape
    T = np.linalg.solve(X.T @ X + lam * np.eye(k), X.T)  # k x g
    beta = T @ Y
    rng = np.random.default_rng(seed)
    s1 = np.zeros_like(beta)
    s2 = np.zeros_like(beta)
    hits = np.zeros_like(beta)
    absb = np.abs(beta)
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        perms = np.stack([rng.permutation(g) for _ in range(m)])  # m x g
        Yp = Y[perms]  # m x g x s
        B = np.einsum("kg,mgs->mks", T, Yp, optimize=True)
        s1 += B.sum(axis=0)
        s2 += (B * B).sum(axis=0)
        hits += (np.abs(B) >= absb).sum(axis=0)
        done += m
    mean = s1 / n_perm
    sd = np.sqrt(np.maximum(s2 / n_perm - mean**2, 0.0) * n_perm / max(n_perm - 1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, beta / sd, 0.0)
    p = (hits + 1.0) / (n_perm + 1.0)
    return {"beta": beta, "z": z, "p": p, "sd": sd}


# ---------------------------------------------------------------------------
# One request


@dataclass
class Design:
    """Which cells make each profile: ``codes`` per cell and how to read the sums."""

    mode: str  # "groups" | "conditions"
    groups: list[str]
    codes: np.ndarray
    k: int  # number of codes


def labels_of(col: pd.Series) -> tuple[list[str], np.ndarray]:
    """The groups present (the column's order when categorical) and each cell's index."""
    labels = col.astype(str).where(col.notna())
    present = set(labels.dropna())
    if isinstance(col.dtype, pd.CategoricalDtype):
        order = [str(c) for c in col.cat.categories if str(c) in present]
    else:
        order = sorted(present)
    return order, pd.Index(order).get_indexer(labels)


def design_groups(obs: pd.DataFrame, groupby: str) -> Design:
    groups, codes = labels_of(obs[groupby])
    return Design("groups", groups, codes, len(groups))


def design_conditions(obs: pd.DataFrame, groupby: str | None, condition: str, a: str, b: str) -> Design:
    cond = obs[condition].astype(str).where(obs[condition].notna())
    side = np.where(cond == a, 0, np.where(cond == b, 1, -1))
    if groupby:
        groups, gcodes = labels_of(obs[groupby])
    else:
        groups, gcodes = ["all cells"], np.zeros(len(obs), dtype=np.int64)
    codes = np.where((gcodes >= 0) & (side >= 0), gcodes * 2 + side, -1)
    return Design("conditions", groups, codes, 2 * len(groups))


@dataclass
class DonorDesign:
    """The cells of a ``conditions`` design split further by donor: ``codes`` per cell index
    ``combos`` rows (design code, donor), which add up to the design's own sums."""

    key: str
    codes: np.ndarray
    combos: np.ndarray  # n x 2: design code, donor index (-1 = no donor)
    donors: list[str]


def donor_column(obs: pd.DataFrame, condition: str, groupby: str | None, a: str, b: str) -> str | None:
    """The replicate column a comparison uses when none is named: the best donor or sample column
    (``replicates.donor_candidates``) with two values or more in each condition; the person column
    instead when some person gave several of its samples (they are not independent replicates)."""
    from scview.core import replicates

    skip = [c for c in (condition, groupby) if c]
    sides = _sides(obs, condition, a, b)
    key = replicates.pick_donor(obs, replicates.donor_candidates(obs, skip), sides)
    rep = replicates.repeated_donors(obs, key, sides, exclude=skip) if key else None
    return rep["donor_key"] if rep else key


def _sides(obs: pd.DataFrame, condition: str, a: str, b: str) -> list[np.ndarray]:
    cond = obs[condition].astype(str).where(obs[condition].notna())
    return [(cond == v).to_numpy() for v in (a, b)]


def repeated_samples(obs: pd.DataFrame, key: str, condition: str, groupby: str | None, a: str, b: str) -> str | None:
    """Why the values of a chosen ``key`` are not independent (several samples of one person), or None."""
    from scview.core import replicates

    rep = replicates.repeated_donors(obs, key, _sides(obs, condition, a, b),
                                     exclude=[c for c in (condition, groupby) if c])
    return rep["message"] if rep else None


def design_donors(design: Design, obs: pd.DataFrame, key: str) -> DonorDesign | None:
    """``design`` split by the values of ``key``; None when that makes too many profiles."""
    donors, dcodes = labels_of(obs[key])
    ok = design.codes >= 0
    width = len(donors) + 1
    joint = design.codes[ok].astype(np.int64) * width + (dcodes[ok] + 1)
    present, inverse = np.unique(joint, return_inverse=True)
    if len(present) > MAX_DONOR_PROFILES:
        return None
    codes = np.full(len(design.codes), -1, dtype=np.int64)
    codes[ok] = inverse
    return DonorDesign(key, codes, np.column_stack([present // width, present % width - 1]), donors)


def pooled(dd: DonorDesign, design: Design, sums: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The design's own sums and sizes from the donor-split ones."""
    S = np.zeros((design.k, sums.shape[1]))
    np.add.at(S, dd.combos[:, 0], sums)
    return S, np.bincount(dd.combos[:, 0], weights=sizes, minlength=design.k).astype(np.int64)


def _t_test(x: np.ndarray, y: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(t, p) per column: one-sample on the rows of ``x`` (pairs), or Welch between ``x`` and ``y``."""
    from scipy import stats

    with np.errstate(divide="ignore", invalid="ignore"):
        if y is None:
            se2, df = x.var(axis=0, ddof=1) / len(x), len(x) - 1
            t = x.mean(axis=0) / np.sqrt(se2)
        else:
            vx, vy = x.var(axis=0, ddof=1) / len(x), y.var(axis=0, ddof=1) / len(y)
            t = (x.mean(axis=0) - y.mean(axis=0)) / np.sqrt(vx + vy)
            df = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
        p = 2 * stats.t.sf(np.abs(t), df)
    bad = ~np.isfinite(t)
    return np.where(bad, np.nan, t), np.where(bad, np.nan, p)


def donor_test(X: np.ndarray, design: Design, dd: DonorDesign, sums: np.ndarray, sizes: np.ndarray,
               kept: list[int], min_cells: int = MIN_CELLS) -> dict[str, Any]:
    """Whether each kept group's cytokine responses hold across donors (``conditions`` mode).

    ``X``: signature genes x cytokines; ``sums`` / ``sizes``: per row of ``dd.combos``. A donor counts
    in a condition with ``min_cells`` cells of the group there. Donors in both conditions are compared
    within themselves when there are ``MIN_DONORS`` of them and they are at least half of the smaller side
    (a donor in one condition only is then left out, and counted in ``left_out``); otherwise the donors'
    values are compared between the conditions (Welch; the few in both count as independent, which makes
    the test cautious when a donor's two values go together). FDR over every group x cytokine tested."""
    Xs = standardise(np.asarray(X, dtype=np.float64))
    T = np.linalg.solve(Xs.T @ Xs + LAMBDA * np.eye(Xs.shape[1]), Xs.T)  # blind to a profile's level
    ok = (sizes >= min_cells) & (dd.combos[:, 1] >= 0)
    act = np.full((len(sizes), Xs.shape[1]), np.nan)
    act[ok] = (sums[ok] / sizes[ok][:, None]) @ T.T
    row = {(int(c), int(d)): i for i, (c, d) in enumerate(dd.combos) if ok[i]}
    n_c = Xs.shape[1]
    t, p = np.full((len(kept), n_c), np.nan), np.full((len(kept), n_c), np.nan)
    diff = np.full((len(kept), n_c), np.nan)
    agree: list[list[int] | None] = []
    groups: list[dict[str, Any]] = []
    for gi, g in enumerate(kept):
        side = [{d: row[c, d] for c, d in row if c == 2 * g + s} for s in (0, 1)]
        both = sorted(set(side[0]) & set(side[1]))
        n = [len(side[0]), len(side[1])]
        info: dict[str, Any] = {"group": design.groups[g], "n_a": n[0], "n_b": n[1], "design": None}
        agree.append(None)
        groups.append(info)
        if len(both) >= MIN_DONORS and 2 * len(both) >= min(n):
            d = act[[side[0][x] for x in both]] - act[[side[1][x] for x in both]]
            t[gi], p[gi] = _t_test(d, None)
            diff[gi] = d.mean(axis=0)
            agree[-1] = (np.sign(d) == np.sign(diff[gi])).sum(axis=0).tolist()
            info.update(design="paired", n_pairs=len(both), left_out=n[0] + n[1] - 2 * len(both))
        elif min(n) >= MIN_DONORS:
            xa, xb = act[list(side[0].values())], act[list(side[1].values())]
            t[gi], p[gi] = _t_test(xa, xb)
            diff[gi] = xa.mean(axis=0) - xb.mean(axis=0)
            info.update(design="unpaired", n_on_both=len(both))
        else:
            info["reason"] = (f"{n[0]} vs {n[1]} '{dd.key}' values with {min_cells}+ cells "
                              f"(need {MIN_DONORS} each)")
    fdr = _bh(p)
    return {"key": dd.key, "tested": bool(np.isfinite(p).any()), "groups": groups, "t": _lists(t, 3),
            "p": _lists(p), "fdr": _lists(fdr), "difference": _lists(diff), "agree": agree,
            "alpha": DONOR_ALPHA, "min_cells": min_cells,
            "n_cells_without": int(sizes[dd.combos[:, 1] < 0].sum())}


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg over the finite values of ``p`` (any shape)."""
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    v = p[ok]
    if v.size:
        order = np.argsort(v)
        q = np.minimum.accumulate((v[order] * v.size / np.arange(1, v.size + 1))[::-1])[::-1]
        back = np.empty_like(q)
        back[order] = np.minimum(q, 1.0)
        out[ok] = back
    return out


def _lists(A: np.ndarray, decimals: int | None = None) -> list[list[float | None]]:
    """Rows as JSON numbers, None where not tested."""
    return [[None if not np.isfinite(v) else float(v) if decimals is None else round(float(v), decimals)
             for v in r] for r in A]


def profiles(design: Design, sums: np.ndarray, sizes: np.ndarray, reference: str = "rest",
             min_cells: int = MIN_CELLS) -> tuple[np.ndarray, list[int], list[dict], list[list[int]]]:
    """(genes x kept-groups profiles, kept group indices, skipped groups, cells per kept
    group: [n] or [n_a, n_b])."""
    kept, skipped, ns, cols = [], [], [], []
    if design.mode == "groups":
        total, n_all = sums.sum(axis=0), int(sizes.sum())
        for i, g in enumerate(design.groups):
            n = int(sizes[i])
            n_ref = n_all - n if reference == "rest" else n_all
            if n < min_cells or n_ref < min_cells:
                skipped.append({"group": g, "reason": f"fewer than {min_cells} cells on one side"})
                continue
            ref = (total - sums[i]) / n_ref if reference == "rest" else total / n_all
            cols.append(sums[i] / n - ref)
            kept.append(i)
            ns.append([n])
    else:
        for i, g in enumerate(design.groups):
            na, nb = int(sizes[2 * i]), int(sizes[2 * i + 1])
            if na < min_cells or nb < min_cells:
                skipped.append({"group": g, "reason": f"{na} vs {nb} cells (need {min_cells} each)"})
                continue
            cols.append(sums[2 * i] / na - sums[2 * i + 1] / nb)
            kept.append(i)
            ns.append([na, nb])
    Y = np.stack(cols, axis=1) if cols else np.zeros((sums.shape[1], 0))
    return Y, kept, skipped, ns


def score(sig_match: GeneMatch, design: Design, sums: np.ndarray, sizes: np.ndarray, *,
          reference: str = "rest", n_perm: int = N_PERMUTATIONS, min_cells: int | None = None,
          min_genes: int | None = None, donors: DonorDesign | None = None,
          repeated: str | None = None) -> dict[str, Any]:
    """The whole result for one design: z, p and coefficients per kept group x cytokine. With
    ``donors``, ``sums`` and ``sizes`` are per row of its ``combos`` and the result holds
    ``donors`` (``donor_test``) too; ``repeated``: why its replicates are not independent."""
    split = None
    if donors is not None:
        split = (sums, sizes)
        sums, sizes = pooled(donors, design, sums, sizes)
    min_cells = MIN_CELLS if min_cells is None else min_cells
    min_genes = MIN_SHARED_GENES if min_genes is None else min_genes
    expressed = sums.sum(axis=0) > 0  # a gene no profiled cell expresses carries nothing
    n_shared = int(expressed.sum())
    if n_shared < min_genes:
        raise ValueError(
            f"Only {n_shared} of the {len(sig_match.signature)} CytoSig genes matched and are "
            f"expressed here; at least {min_genes} are needed for a meaningful fit (the "
            "signature uses human gene symbols).")
    Y, kept, skipped, ns = profiles(design, sums[:, expressed], sizes, reference, min_cells)
    if not kept:
        raise ValueError("No group has enough cells on both sides to make a profile "
                         f"(at least {min_cells} each).")
    X = sig_match.signature.to_numpy()[expressed]
    fit = ridge_z(X, Y, n_perm=n_perm)
    cytokines = list(sig_match.signature.columns)
    groups = [design.groups[i] for i in kept]
    z = fit["z"].T  # groups x cytokines
    across = None
    if donors is not None and split is not None:
        across = donor_test(X, design, donors, split[0][:, expressed], split[1], kept, min_cells)
        if repeated:
            across["repeated"] = repeated
    top = []
    for gi, g in enumerate(groups):
        order = np.argsort(-z[gi])[:5]
        top.append({"group": g, "cytokines": [
            {"cytokine": cytokines[j], "z": round(float(z[gi, j]), 2), "p": float(fit["p"][j, gi]),
             **({"donor_fdr": across["fdr"][gi][j], "across": verdict(across, gi, j, z[gi, j]),
                 **({"agree": across["agree"][gi][j]} if across["agree"][gi] else {})} if across else {})}
            for j in order]})
    return {
        "cytokines": cytokines, "groups": groups, "group_cells": ns, "skipped": skipped,
        "n_shared_genes": n_shared, "n_signature_genes": int(len(sig_match.signature)),
        "z": np.round(z, 3).tolist(), "p": np.round(fit["p"].T, 5).tolist(),
        "coef": np.round(fit["beta"].T, 6).tolist(), "top": top,
        "lambda": LAMBDA, "n_permutations": int(n_perm), "seed": SEED,
        **({"donors": across} if across else {}),
    }


def verdict(across: dict[str, Any], gi: int, j: int, z: float) -> str | None:
    """What the donors say of a pooled z: "holds" (FDR under ``DONOR_ALPHA``, same direction), "opposite"
    (as sure, the other way: donors with very different cell numbers per condition can turn a pooled z round),
    "not shown", or None (not tested, or replicates that are not independent: ``repeated``)."""
    q, d = across["fdr"][gi][j], across["difference"][gi][j]
    if q is None or d is None or across.get("repeated"):
        return None
    if q >= DONOR_ALPHA:
        return "not shown"
    return "holds" if np.sign(d) == np.sign(z) else "opposite"


NO_DONORS = ("No donor or sample column with replicates was found, so nothing here says whether the response "
             "holds across donors: z and p compare all cells pooled with shuffled genes, and p is small for "
             "almost any large difference.")


OLD_RUN = ("Run before scView tested responses across donors: z and p compare all cells pooled with shuffled genes, "
           "not donors. Run it again for the test.")


def donor_note(r: dict[str, Any]) -> str | None:
    """What the test across donors rests on, or why there is none (None for a group-vs-rest run)."""
    if r.get("mode") != "conditions":
        return None
    d = r.get("donors")
    if not d:
        return r.get("donors_missing") or OLD_RUN
    done = [g for g in d["groups"] if g["design"]]
    if not done:
        why = d["groups"][0].get("reason", "") if d["groups"] else ""
        return (f"Not tested across donors: too few '{d['key']}' values ({why}). z and p compare all cells pooled "
                "with shuffled genes, not donors.")
    kinds = {g["design"] for g in done}
    how = ("paired t-test on each one's own change" if kinds == {"paired"} else
           "Welch t-test between the conditions" if kinds == {"unpaired"} else
           "paired t-test where enough are in both conditions, else Welch")
    text = f"Tested across '{d['key']}' values: {how}, FDR over every group and cytokine."
    left = max((g.get("left_out", 0) for g in done), default=0)
    if left:
        text += f" Up to {left} in one condition only are left out of the test."
    both = max((g.get("n_on_both", 0) for g in done), default=0)
    if both:
        text += f" Up to {both} are in both conditions, too few of them to pair, and count as independent."
    if d.get("n_cells_without"):
        text += f" {d['n_cells_without']:,} cells without a '{d['key']}' value are left out of the test."
    fewest = min(g["n_pairs"] if g["design"] == "paired" else min(g["n_a"], g["n_b"]) for g in done)
    if fewest < FEW_DONORS:
        text += f" With as few as {fewest}, only large and even responses can pass."
    n_not = len(d["groups"]) - len(done)
    if n_not:
        text += f" {n_not} group{'s' if n_not != 1 else ''} had too few for the test."
    if d.get("repeated"):
        text += f" No verdict is given: {d['repeated']}"
    return text


# ---------------------------------------------------------------------------
# Stored results (reuse + the co-pilot)

_results: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_results_lock = threading.Lock()


def recall(adaptor, key: tuple) -> dict | None:
    try:
        with _results_lock:
            entry = _results.get(adaptor) or {}
            r = entry.get("by_key", {}).get(key)
            if r is not None and results_store.was_deleted(entry.get("ids", {}).get(key)):
                del entry["by_key"][key]
                r = None
    except TypeError:
        return None
    if r is None:
        stored = results_store.latest(adaptor, KIND, repr(key))
        r = stored["result"] if stored else None
        if r is not None:
            with _results_lock:
                entry = _results.setdefault(adaptor, {"by_key": {}, "last": None})
                if entry["by_key"].setdefault(key, r) is r:
                    entry.setdefault("ids", {})[key] = results_store.copy_id(adaptor, stored)
    return r


def remember(adaptor, key: tuple, result: dict) -> None:
    """Keep a result as long as the loaded dataset is (a few per dataset; the last one
    is the co-pilot's fact)."""
    try:
        with _results_lock:
            entry = _results.setdefault(adaptor, {"by_key": {}, "last": None})
            new = entry["by_key"].get(key) is not result  # not a reused one shown again
            entry["by_key"][key] = result
            while len(entry["by_key"]) > 8:
                entry["by_key"].pop(next(iter(entry["by_key"])))
            entry["last"], entry["last_key"] = result, key
            ids = entry.setdefault("ids", {})  # key -> stored id, known before the write lands
            if new:
                ids[key] = uuid.uuid4().hex
            rid = ids.get(key)
    except TypeError:  # not weak-referenceable (a test double)
        return
    if new:
        results_store.keep(adaptor, KIND, {"key": key, "result": result}, key=repr(key),
                           label=f"Cytokine response: {describe(result)}", result_id=rid)


def describe(r: dict) -> str:
    if r["mode"] == "conditions":
        return f"{r['condition']} {r['a']} vs {r['b']}" + (f" within each '{r['groupby']}' group"
                                                          if r.get("groupby") else "")
    return f"each '{r['groupby']}' group vs {'the rest' if r['reference'] == 'rest' else 'all cells'}"


VERDICT_TEXT = {"holds": "holds", "opposite": "the opposite response", "not shown": "not shown"}


def _across(c: dict, key: str) -> str:
    """The donors' verdict on one cytokine, for the co-pilot: " (holds across 'donor_id' values, FDR 0.002)"."""
    if not c.get("across"):
        return ""
    return f" ({VERDICT_TEXT[c['across']]} across '{key}' values, FDR {c['donor_fdr']:.2g})"


def _fact(r: dict) -> tuple[str, list[str]]:
    """One run's head line (the ChatSource detail) and its per-group lines."""
    detail = (f"CytoSig cytokine response, {describe(r)}: ridge regression on {r['n_shared_genes']} "
              f"shared genes, {r['n_permutations']} permutations")
    lines = []
    for t in r["top"][:12]:
        sig = [c for c in t["cytokines"] if c["z"] >= 2][:3]
        if not sig:
            lines.append(f"- cytokine response (CytoSig): {t['group']}: no cytokine with z >= 2")
            continue
        what = ", ".join(f"{c['cytokine']} z={c['z']:.1f}{_across(c, (r.get('donors') or {}).get('key', ''))}" for c in sig)
        suffix = f" {r['a']} vs {r['b']}" if r["mode"] == "conditions" else ""
        lines.append(f"- cytokine response (CytoSig): {t['group']}{suffix} top {what}")
    note = donor_note(r)
    if note:
        lines.append(f"- Replicates: {note}")
    if r["species"] == "mouse":
        if (r.get("mapped_by") or "").startswith("human signature genes mapped"):
            lines.append(f"- Caveat: human signature; mouse genes mapped through HCOP orthologs "
                         f"({r['n_signature_genes']} signature genes mapped, {r['n_shared_genes']} expressed).")
        else:
            lines.append("- Caveat: human signature; mouse genes matched by upper-cased symbol.")
    return detail, lines


def _terms(r: dict) -> tuple[str, ...]:
    tops = [c["cytokine"] for t in r.get("top") or [] for c in t["cytokines"] if c["z"] >= 2]
    return tuple(str(x) for x in (r.get("condition"), r.get("a"), r.get("b"), r.get("groupby"),
                                  *(r.get("groups") or []), *tops) if x)


def _comparison(r: dict) -> tuple:
    return tuple(r.get(k) for k in ("mode", "groupby", "condition", "a", "b"))


def copilot_facts(adaptor) -> list:
    """Every cytokine-response run, newest first, as co-pilot facts (core/result_facts.py),
    each by its result id: the last one (in memory) first, then the stored ones; the stale
    ones last, without their numbers."""
    from scview.core.result_facts import Fact, read_entries, stale_fact, tag

    try:
        with _results_lock:
            entry = _results.get(adaptor) or {}
            mem, mem_key = entry.get("last"), entry.get("last_key")
            mem_id = (entry.get("ids") or {}).get(mem_key)
    except TypeError:
        return []
    did = results_store.dataset_id_of(adaptor)
    entries, offer = read_entries(adaptor, KIND, mem_id if mem else None)
    if not offer:
        mem = None  # its result was deleted
    stale = {e["id"] for e in entries if e.get("stale")}
    if mem_id in stale:
        mem = None  # still in memory, but the data changed since
    old = [stale_fact(TAG, e) for e in entries if e["id"] in stale and e.get("status") != "superseded"
           and not e["rerun"]]
    runs: list[tuple[dict, str | None, float | None]] = []
    if mem:  # the last run, stored or still being written (a reused one keeps the first's id)
        runs.append((mem, mem_id, None))
    if did:
        for e in entries:
            if e["id"] in stale or e.get("status") == "superseded" or len(runs) >= MAX_RUNS:
                continue
            if mem and (e["id"] == mem_id or (mem_id is None and e.get("key") == repr(mem_key))):
                runs[0], mem_id = (mem, e["id"], e.get("created_at")), e["id"]
                continue
            got = results_store.load(did, e["id"])
            r = (got[1] or {}).get("result") if got is not None and isinstance(got[1], dict) else None
            if r:
                runs.append((r, e["id"], e.get("created_at")))
    # A comparison run again since 1.10 replaces its older run without a test across donors (stored under another key).
    again = {_comparison(r) for r, _, _ in runs if r.get("donor_note")}
    runs = [x for x in runs if x[0]["mode"] != "conditions" or x[0].get("donor_note")
            or _comparison(x[0]) not in again]
    out = []
    for r, rid, when in runs:
        ref = tag(TAG, rid)
        detail, lines = _fact(r)
        out.append(Fact(ref=ref, title=f"cytokine response, {describe(r)}", detail=detail,
                        lines=lines, terms=_terms(r), when=when, result_id=rid))
    return out + old


def grounding_lines(adaptor, query: str = "", view_context: dict | None = None,
                    ) -> tuple[list[str], list[tuple[str, str, str, bool]]]:
    """For the co-pilot: every cytokine-response run (core/result_facts.py: an index line
    each, the top cytokines per group of the newest and those the question names, stale
    ones listed only)."""
    from scview.core.result_facts import block

    return block("Cytokine response (CytoSig; signalling response, not cytokine production)",
                 copilot_facts(adaptor), query, view_context)
