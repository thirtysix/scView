"""Diffusion pseudotime and the PAGA group graph, computed in-app (scanpy
``diffmap`` + ``dpt``, ``paga``).

The work runs on a scratch AnnData that holds only a copy of the neighbour
graph, so the dataset gains the pseudotime columns (``DPT_COLUMN``, the latest
run, and one per root, ``root_column_name``) plus params records, or one PAGA
record (``PAGA_KEY``): its own neighbour graph, any ``X_diffmap``,
``uns['paga']`` and any imported ``dpt_pseudotime`` column are left as they were.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from scview.core import provenance, results_store

logger = logging.getLogger(__name__)

DPT_COLUMN = "scview_dpt_pseudotime"  # the latest run
DPT_PREFIX = "scview_dpt_"  # + the root group: each root's run kept (root_column_name)
CELL_ROOT_PREFIX = "cell_"  # after DPT_PREFIX: a single-cell root's own column
RUNS_KEY = "scview_dpt_runs"  # uns: JSON {column: params} of each root's column
PARAMS_KEY = "scview_dpt_params"  # uns: JSON record of how DPT_COLUMN was made
PAGA_KEY = "scview_paga"  # uns: JSON record of the last PAGA graph (compute_paga)

N_NEIGHBORS = 15  # only when a graph has to be built (the pipeline's default)
DIFFMAP_COMPS = 15  # scanpy's default
N_DCS = 10  # diffusion components DPT uses (scanpy's default)
MIN_CELLS = 30
MAX_PAGA_GROUPS = 100  # as many as a root-group picker lists
DETACH_MAX_SHARE = 0.05  # a weakly linked tail left out of DPT holds at most this share of the cells
DETACH_ROUNDS = 2  # recomputations after leaving one out (a second island can show then)
REVERSED_RHO = -0.5  # a pseudotime this much against another one: a root warning
# Root checks (``root_checks``), measured on Bastidas-Ponce's pancreas, Pijuan-Sala's erythroid
# cells and paul15 with their authors' labels (true root and every other group as a root):
BRANCH_SHARE = 0.05  # a branch out of the root group holding at least this share of PAGA's cells ...
BRANCH_POINT = 3  # ... this many of them: a branch point between lineages (paul15's 7MEP: 41/40/8%)
TOP_GENES = 20  # "specialised": the share of a cell's counts in its 20 most-counted genes
LESS_SPECIALISED_GENES = 1.1  # another tree end detects at least this many times the genes ...
LESS_SPECIALISED_TOP = 0.02  # ... or its top-20 share is this much lower (both must point its way)
POTENCY_SAMPLE = 2000  # cells per group read for those numbers (seeded)
ROOT_CHOICE = ("Give either root_column and root_value (a start group: its most central cell is the root) "
               "or root_cell (one cell's name), not both.")


class TrajectoryError(ValueError):
    """A pseudotime request that cannot be served (no PCA, bad root group): a 400."""


def graph_source(adata) -> str:
    """Where the neighbour graph will come from; raises when there is none to use."""
    if "neighbors" in adata.uns and {"connectivities", "distances"} <= set(adata.obsp.keys()):
        return "neighbors"
    for rep in REPRESENTATIONS:
        if rep in adata.obsm:
            return rep
    raise TrajectoryError(NO_GRAPH)


NO_GRAPH = ("Pseudotime needs a neighbour graph or a PCA, and this dataset has neither. "
            "Run the processing pipeline (through PCA) first.")
REPRESENTATIONS = ("X_pca_harmony", "X_scanorama", "X_pca")  # a graph is built on the first one there


def _scratch_with_graph(adata, source: str) -> ad.AnnData:
    """A cells-only AnnData carrying the dataset's neighbour graph, or one built
    from ``source`` (an obsm representation) with the pipeline's settings."""
    import scanpy as sc

    work = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names.copy()))
    if source == "neighbors":
        nb = dict(adata.uns["neighbors"])
        work.obsp["connectivities"] = adata.obsp["connectivities"].copy()
        work.obsp["distances"] = adata.obsp["distances"].copy()
        nb["connectivities_key"] = "connectivities"
        nb["distances_key"] = "distances"
        work.uns["neighbors"] = nb
    else:
        work.obsm[source] = np.asarray(adata.obsm[source])
        sc.pp.neighbors(work, n_neighbors=N_NEIGHBORS, use_rep=source)
    return work


# ---------------------------------------------------------------------------
# Memory a PAGA or pseudotime request adds (the routes reserve it; v0.99)
# ---------------------------------------------------------------------------
#
# QA round 13 (Stephenson 2021, 647,366 cells opened from disk at 16 GB): a pseudotime ran
# for over 100 s with nothing reserved. Neither PAGA nor pseudotime reads X: both work on the
# neighbour graph (obsp: in memory also when the dataset is opened from disk) and on obs, so
# the need follows the cells and the graph's stored links.
#
# Pseudotime: the scratch copy of both graphs and the copy cut to the cells the root
# reaches, then scanpy's diffmap: the transition matrix from the connectivities in float64
# (the density-normalised one, the symmetrised one, eigsh's) and ARPACK's vectors.
# PAGA: scanpy hands the kNN graph to igraph as a Python list of (cell, cell) tuples, one
# per stored distance, and igraph builds its own graph from it: about 200 B per distance.
#
# Fitted on Roihu (2 CPUs, anon of the job's cgroup, dataset loaded first; 2026-12-11), rise
# of the work in MiB, in memory and opened from disk, first request of a process and later:
#   Kang 13,836 cells (333k / 221k links): PAGA 25-33, pseudotime 5-16
#   PSC liver 89,637 cells (1.99M / 1.43M links): PAGA 279-333, pseudotime 102-119
#   a made-up 650,000-cell path (15.1M / 10.4M links): PAGA 2,413-2,458, pseudotime 835-996
# Nothing is compiled, so a first request costs about what a later one does (650k: +100 MiB).

LINK_BYTES = 12  # a stored link as scipy holds it in float64: its value and its column
DPT_GRAPH_COPIES = 2.0  # of both graphs as stored: the scratch copy, the reached cells' copy
DPT_TRANSITION_COPIES = 4.0  # of the connectivities in float64, at diffmap's peak (2.6-3.5 measured)
DPT_BYTES_PER_CELL = 300  # ARPACK's vectors beyond that, DPT's own, the checks' labels
DPT_FIXED_BYTES = 48 * 1024**2
PAGA_GRAPH_COPIES = 2.0  # the scratch copy, the labelled cells' copy
PAGA_BYTES_PER_DISTANCE = 250  # the tuple list and igraph's graph, per stored distance (190-215 measured)
PAGA_BYTES_PER_CELL = 400
PAGA_FIXED_BYTES = 48 * 1024**2
SCANPY_IMPORT_BYTES = 150 * 1024**2  # scanpy and what it imports, once per process
# The root checks' read of count rows (``potency_read_bytes``): the rows read, with room for
# cells holding more genes than the dataset's mean (PSC liver: 2,000 cells, 19 MiB read, 60
# counted); a dense block as float64, its partition's copy and the detected mask.
POTENCY_ROW_COPIES = 2.0
POTENCY_DENSE_BYTES = 17
# A graph that has to be built first (no stored one): links per cell of the result.
BUILT_CONNECTIVITY_LINKS = 2 * N_NEIGHBORS  # at most: each cell's k links, both ways (22-24 measured)
BUILT_DISTANCE_LINKS = N_NEIGHBORS + 1  # 16.0 measured, built and stored alike (was k - 1: under)
# Building it (v1.00, research/v100/graph: Roihu, 50k-650k cells on a 50-PC path, 2 and 4 CPUs
# alike; RssAnon rise after gc + malloc_trim, first request of a process and a later one).
# The search peaks at 1.9-2.2 KB per cell, the resulting graph included (650k: 1.34-1.37 GB
# warm), plus its import and compile once (360-520 MiB, within ``numba_warm.library_bytes``).
# v0.99 charged ``preflight.NEIGHBORS_PER_CELL`` (12,000 B, the pipeline's whole neighbours
# step) on top of everything: 4.5-5x over (QA round 13's atlas: 9.2 GB reserved, 2.0 rose).
BUILD_PEAK_PER_CELL = 2_600
# What of the build's freed heap the diffusion does not reuse, beside the pseudotime's own terms
# (warm 650k: 1.66 GB rose, the terms without it said 1.77). PAGA's terms hold it already.
DPT_BUILT_BYTES_PER_CELL = 800


@dataclass(frozen=True)
class GraphSize:
    """What a PAGA or pseudotime request works on: the cells, the stored links of the
    neighbour graph's two matrices and their bytes as stored (in memory, or once read),
    and whether the graph has to be built first (``graph_source`` is a representation)."""

    n_cells: int
    conn_links: int
    dist_links: int
    stored_bytes: int
    built: bool = False


def _sparse_bytes(m) -> int:
    return int(sum(getattr(getattr(m, k, None), "nbytes", 0) for k in ("data", "indices", "indptr")))


def _built_size(n: int) -> GraphSize:
    conn, dist = n * BUILT_CONNECTIVITY_LINKS, n * BUILT_DISTANCE_LINKS
    return GraphSize(n, conn, dist, (conn + dist) * LINK_BYTES, built=True)


def graph_size(adata) -> GraphSize:
    """``GraphSize`` of a dataset in hand (in memory, or opened from disk: its obsp is in
    memory then too); raises ``TrajectoryError`` when it has neither a graph nor a PCA."""
    n = int(adata.n_obs)
    if graph_source(adata) != "neighbors":
        return _built_size(n)
    conn, dist = adata.obsp["connectivities"], adata.obsp["distances"]
    return GraphSize(n, int(conn.nnz), int(dist.nnz), _sparse_bytes(conn) + _sparse_bytes(dist))


def graph_size_of_file(path) -> GraphSize:
    """``GraphSize`` from an h5ad's header alone: a dataset in large-dataset layout, whose
    work reads the file itself (``large_run.read_light``) while nothing of it is in hand."""
    import h5py

    from scview.core import preflight

    def nbytes(g) -> int:
        return int(sum(g[k].size * g[k].dtype.itemsize for k in ("data", "indices", "indptr") if k in g))

    n = int(preflight.read_header(path, "h5ad").n_cells or 0)
    with h5py.File(str(path), "r") as f:
        obsp = f.get("obsp")
        if "neighbors" in f.get("uns", {}) and obsp is not None and {"connectivities", "distances"} <= set(obsp):
            conn, dist = obsp["connectivities"], obsp["distances"]
            if isinstance(conn, h5py.Group) and isinstance(dist, h5py.Group) and "data" in conn and "data" in dist:
                return GraphSize(n, int(conn["data"].size), int(dist["data"].size), nbytes(conn) + nbytes(dist))
        if not any(rep in f.get("obsm", {}) for rep in REPRESENTATIONS):
            raise TrajectoryError(NO_GRAPH)
    return _built_size(n)


def _library_bytes(g: GraphSize) -> int:
    """Memory the process gains once, when this is its first such work: scanpy's import,
    and for a graph to build, the neighbour search's import and compile."""
    from scview.core import numba_warm

    once = 0 if "scanpy" in sys.modules else SCANPY_IMPORT_BYTES
    if g.built:
        once += numba_warm.library_bytes("euclidean")
    return once


def dpt_need(g: GraphSize, rows_read: int = 0) -> int:
    """Bytes a pseudotime adds at its peak, over a dataset that holds its graph already.
    ``rows_read``: the root checks' read of count rows (``potency_read_bytes``); it comes
    after the diffusion has given its matrices back, so the larger of the two counts."""
    diffusion = (DPT_GRAPH_COPIES - 1) * g.stored_bytes + DPT_TRANSITION_COPIES * g.conn_links * LINK_BYTES
    work = (g.stored_bytes + max(diffusion, rows_read) + g.n_cells * DPT_BYTES_PER_CELL
            + (g.n_cells * DPT_BUILT_BYTES_PER_CELL if g.built else 0))
    return int(max(work, _build_peak(g)) + DPT_FIXED_BYTES + _library_bytes(g))


def paga_need(g: GraphSize) -> int:
    """Bytes a PAGA graph adds at its peak, over a dataset that holds its graph already."""
    work = (PAGA_GRAPH_COPIES * g.stored_bytes + g.dist_links * PAGA_BYTES_PER_DISTANCE
            + g.n_cells * PAGA_BYTES_PER_CELL)
    return int(max(work, _build_peak(g)) + PAGA_FIXED_BYTES + _library_bytes(g))


def _build_peak(g: GraphSize) -> int:
    """The neighbour search's own peak, when the graph is built (it ends before the work)."""
    return g.n_cells * BUILD_PEAK_PER_CELL if g.built else 0


class _Cells:
    """An AnnData seen as an adaptor by ``results_store.fingerprint`` (the same hash of the
    cells on both sides of a comparison)."""

    def __init__(self, adata):
        self.adata = adata

    def cells_fingerprint(self) -> str:
        return results_store.cells_hash(self.adata)


def graph_fingerprint(adata) -> dict[str, Any] | None:
    """What a PAGA graph or a pseudotime was computed on: the cells and the recipe's steps."""
    return results_store.fingerprint(_Cells(adata))


def graph_stale(adata, record: dict[str, Any] | None) -> str | None:
    """Why a PAGA or pseudotime record no longer matches the dataset's graph, else None:
    a step that changed the cells, the data, the PCs or the graph since (as the results
    list words it), or, for a record from before fingerprints, another graph now."""
    if not record:
        return None
    if record.get("fingerprint"):
        why = results_store.graph_read_stale(_Cells(adata), record["fingerprint"])
        return f"{why[0].upper()}{why[1:]}." if why else None
    try:
        now = _graph_label(adata, graph_source(adata))
    except TrajectoryError:
        return "The neighbour graph it was computed on is gone."
    then = record.get("graph")
    return f"Computed on the {then}; the dataset now has the {now}." if then and then != now else None


def _graph_label(adata, source: str) -> str:
    """Which graph a result was computed on, for its params record."""
    if source != "neighbors":
        return f"kNN graph on {source} (k={N_NEIGHBORS})"
    nb_params = (adata.uns.get("neighbors") or {}).get("params", {})
    return (
        f"existing neighbour graph (use_rep={nb_params.get('use_rep', 'default')}, "
        f"k={nb_params.get('n_neighbors', '?')})"
    )


def root_cell(dcs: np.ndarray, evals: np.ndarray, in_group: np.ndarray) -> int:
    """Index of the root cell: the root group's most central cell in diffusion space.

    ``dcs`` are the non-trivial diffusion components (cells x k) and ``evals``
    their eigenvalues. Distances use DPT's own weighting of each component,
    lambda / (1 - lambda) (Haghverdi et al. 2016), and the root is the group cell
    nearest the group's median there, so the whole group sits at the start and
    pseudotime grows with diffusion distance from it.

    The outermost group cell on DC1 was tried first and rejected: a start state
    often sits at a branch point rather than a tip (paul15's MEP progenitors lie
    between the erythroid and myeloid branches), and there DC1's extreme is a
    cell already part-way down one branch, which put that branch's mature cells
    before the progenitors themselves.
    """
    lam = np.clip(evals, None, 1 - 1e-9)
    y = dcs * (lam / (1 - lam))
    idx = np.flatnonzero(in_group)
    g = y[idx]
    return int(idx[np.argmin(((g - np.median(g, axis=0)) ** 2).sum(axis=1))])


def detached_tail(pt: np.ndarray, max_share: float = DETACH_MAX_SHARE) -> np.ndarray | None:
    """The cells past an extreme gap at the far end of a pseudotime, or None.

    A few cells joined to the rest by weak links (a near-island of the neighbour graph)
    get a diffusion component of their own with an eigenvalue near 1, and DPT's weighting,
    lambda / (1 - lambda), makes their distance swamp everyone else's. scanpy's ``dpt``
    then scales by the maximum, as here before: on Pijuan-Sala's erythroid cells after
    Harmony, 18 cells took 0.92-1.0 and the other 9,797 were squeezed into 0-0.016.

    A tail counts when it holds at most ``max_share`` of the cells, and the gap before it
    is wider than the whole range of the cells below it and than a quarter of the full
    range. A long but continuous tail (paul15's dendritic cells) has no such gap."""
    pt = np.asarray(pt, dtype=np.float64)
    n = len(pt)
    if n < MIN_CELLS:
        return None
    order = np.argsort(pt, kind="stable")
    s = pt[order]
    span = s[-1] - s[0]
    if not np.isfinite(span) or span <= 0:
        return None
    lo = n - 1 - max(1, int(n * max_share))  # the gap after s[i]: i >= lo keeps >= 1 - share below
    gaps = np.diff(s)[lo:]
    i = lo + int(np.argmax(gaps))
    gap, below = s[i + 1] - s[i], s[i] - s[0]
    if gap <= below or gap <= 0.25 * span:
        return None
    tail = np.zeros(n, dtype=bool)
    tail[order[i + 1:]] = True
    return tail


def _diffuse(work: ad.AnnData, reach: np.ndarray, in_group: np.ndarray) -> tuple[np.ndarray, int]:
    """DPT over the ``reach`` cells from the root group's most central cell: (pseudotime
    of those cells, the root's index among them)."""
    import scanpy as sc

    sub = work[reach].copy()
    sc.tl.diffmap(sub, n_comps=DIFFMAP_COMPS)
    # Column 0 of X_diffmap is the trivial stationary component; DPT uses the
    # next ones, up to n_dcs, and so does the root choice.
    dcs = slice(1, N_DCS)
    sub_root = root_cell(
        np.asarray(sub.obsm["X_diffmap"][:, dcs]),
        np.asarray(sub.uns["diffmap_evals"][dcs]),
        in_group[reach],
    )
    sub.uns["iroot"] = sub_root
    sc.tl.dpt(sub, n_dcs=N_DCS)
    return sub.obs["dpt_pseudotime"].to_numpy(dtype=np.float64), sub_root


def _tree_neighbours(record: dict[str, Any], group: str) -> list[str]:
    groups = record.get("groups") or []
    if group not in groups:
        return []
    g = groups.index(group)
    return [groups[j if i == g else i] for i, j in record.get("tree") or [] if g in (i, j)]


PSEUDOTIME_WORDS = ("pseudotime", "dpt_", "latent_time", "monocle")  # = AnnDataAdaptor.available_pseudotime_columns


def pseudotime_columns(adata) -> list[str]:
    return [str(c) for c in adata.obs.columns
            if any(w in str(c).lower() for w in PSEUDOTIME_WORDS) and pd.api.types.is_numeric_dtype(adata.obs[c])]


def root_column_name(root_value: str | None = None, root_cell: str | None = None) -> str:
    """The obs column a run from this root also writes (one per root, kept beside the
    latest in ``DPT_COLUMN``): ``scview_dpt_<group>``, or ``scview_dpt_cell_<cell>`` for
    a single-cell root."""
    if root_cell is not None:
        slug = re.sub(r"[^0-9A-Za-z]+", "_", str(root_cell)).strip("_")[:40] or "root"
        return f"{DPT_PREFIX}{CELL_ROOT_PREFIX}{slug}"
    slug = re.sub(r"[^0-9A-Za-z]+", "_", str(root_value)).strip("_")[:40] or "root"
    if slug.startswith(CELL_ROOT_PREFIX):  # a group called "cell ...": never a cell root's column
        slug = f"group_{slug}"
    return f"{DPT_PREFIX}{slug}"


def against_other_pseudotimes(adata, pt: np.ndarray, skip: set[str]) -> tuple[str, float, int] | None:
    """The other pseudotime column this one runs most against: (column, Spearman rho, n
    cells), when rho <= ``REVERSED_RHO``; else None."""
    from scipy.stats import spearmanr

    worst = None
    for c in pseudotime_columns(adata):
        if c in skip:
            continue
        x = pd.to_numeric(adata.obs[c], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(pt) & np.isfinite(x)
        if ok.sum() < MIN_CELLS or np.ptp(x[ok]) == 0 or np.ptp(pt[ok]) == 0:
            continue
        rho = float(spearmanr(pt[ok], x[ok]).statistic)
        if rho <= REVERSED_RHO and (worst is None or rho < worst[1]):
            worst = (c, rho, int(ok.sum()))
    return worst


def root_group_in(adata, column: str, iroot: int) -> str | None:
    """The root cell's group in ``column`` (str), or None when it has none."""
    if column not in adata.obs.columns:
        return None
    v = adata.obs[column].iloc[iroot]
    return None if pd.isna(v) else str(v)


def paga_stale(adata, record: dict[str, Any] | None) -> str | None:
    """Why a saved PAGA record no longer fits the dataset (its column gone or changed, or
    its graph replaced), else None."""
    if not record:
        return None
    groupby, groups = record["groupby"], record["groups"]
    if groupby not in adata.obs.columns:
        return f"The column '{groupby}' is gone; compute PAGA again."
    order, labels = _group_labels(adata, groupby)
    codes = pd.Index(groups).get_indexer(labels)  # -1: no label, or a new group
    sizes = np.bincount(codes[codes >= 0], minlength=len(groups)).tolist()
    if order != groups or sizes != record["sizes"]:
        return f"'{groupby}' has changed since PAGA was computed; compute it again."
    why = graph_stale(adata, record)
    return f"{why} Compute PAGA again." if why else None


def _tree_adjacency(record: dict[str, Any]) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {i: set() for i in range(len(record.get("groups") or []))}
    for i, j in record.get("tree") or []:
        adj[int(i)].add(int(j))
        adj[int(j)].add(int(i))
    return adj


def root_position(record: dict[str, Any], group: str) -> dict[str, Any] | None:
    """Where a group sits in the PAGA tree: "end" (one tree edge), "inside" or "branch point"
    (at least ``BRANCH_POINT`` branches out of it each hold ``BRANCH_SHARE`` of the cells), with
    each branch's share of the cells, largest first; None for a group not in the tree."""
    groups = record.get("groups") or []
    if group not in groups:
        return None
    g = groups.index(group)
    adj = _tree_adjacency(record)
    sizes = [float(x) for x in record.get("sizes") or [1] * len(groups)]
    total = sum(sizes) or 1.0
    shares = []
    for nb in sorted(adj[g]):
        seen, stack = {g, nb}, [nb]
        while stack:
            for y in adj[stack.pop()]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        shares.append(round(sum(sizes[k] for k in seen - {g}) / total, 3))
    shares.sort(reverse=True)
    if len(shares) <= 1:
        position = "end" if shares else "alone"
    elif sum(x >= BRANCH_SHARE for x in shares) >= BRANCH_POINT:
        position = "branch point"
    else:
        position = "inside"
    return {"position": position, "branches": shares}


def tied_links(record: dict[str, Any], group: str) -> list[str]:
    """The close ties (``tree_ties``) that touch ``group``, "kept over instead_of" in words:
    empty when PAGA settles the tree around it."""
    groups = record.get("groups") or []
    if group not in groups:
        return []
    g = groups.index(group)

    def name(e) -> str:
        return f"{groups[e[0]]} - {groups[e[1]]}"

    return [f"{name(t['kept'])} over {name(t['instead_of'])}" for t in record.get("ties") or []
            if t.get("close") and g in (*t["kept"], *t["instead_of"])]


def tree_ends(record: dict[str, Any]) -> list[str]:
    adj = _tree_adjacency(record)
    return [g for i, g in enumerate(record.get("groups") or []) if len(adj[i]) == 1]


def _row_stats(M, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per cell: genes detected, and the share of its counts in its ``TOP_GENES`` genes."""
    block = M[np.sort(rows)]
    if sp.issparse(block):
        block = sp.csr_matrix(block)
        genes = np.diff(block.indptr)
        top = np.zeros(block.shape[0])
        for r in range(block.shape[0]):
            d = block.data[block.indptr[r]:block.indptr[r + 1]]
            total = d.sum()
            if total > 0:
                top[r] = (np.partition(d, -TOP_GENES)[-TOP_GENES:].sum() if d.size > TOP_GENES else total) / total
        return genes.astype(np.float64), top
    block = np.asarray(block, dtype=np.float64)
    genes = (block > 0).sum(axis=1).astype(np.float64)
    total = block.sum(axis=1)
    k = min(TOP_GENES, block.shape[1])
    top_sum = np.partition(block, -k, axis=1)[:, -k:].sum(axis=1)
    return genes, np.divide(top_sum, total, out=np.zeros_like(total), where=total > 0)


def specialisation(adata, column: str, groups: list[str]) -> dict[str, dict[str, Any]] | None:
    """Per group (at least ``MIN_CELLS`` cells): median genes detected per cell and median
    share of a cell's counts in its 20 most-counted genes, on raw counts (at most
    ``POTENCY_SAMPLE`` cells per group, seeded); None without counts."""
    M, _ = _counts_for_checks(adata)
    if M is None:  # no counts (a light large dataset has no matrix in hand), or not to be read
        return None
    labels = adata.obs[column]
    labels = labels.astype(str).where(labels.notna()).to_numpy()
    rng = np.random.default_rng(0)
    out: dict[str, dict[str, Any]] = {}
    for g in groups:
        idx = np.flatnonzero(labels == g)
        if len(idx) < MIN_CELLS:
            continue
        if len(idx) > POTENCY_SAMPLE:
            idx = rng.choice(idx, POTENCY_SAMPLE, replace=False)
        try:
            genes, top = _row_stats(M, idx)
        except Exception as e:  # a counts file that cannot be read this way: no check, never a failed run
            logger.warning("Root check: counts not read (%s)", e)
            return None
        out[g] = {"n_cells": int((labels == g).sum()), "genes": float(np.median(genes)),
                  "top_share": round(float(np.median(top)), 4)}
    return out


NO_COUNTS = "no raw counts to read"
COUNTS_BY_COLUMNS = ("the counts are stored by columns on disk: reading these cells would read the whole "
                     "matrix (store the dataset by rows to have this check)")
COUNTS_OTHER_GENES = ("the counts are in .raw on disk with other genes than the dataset's: reading these "
                      "cells would read the whole matrix")


def _counts_for_checks(adata) -> tuple[Any, str]:
    """(the counts the root checks read rows of, "") or (None, why not). A root check never
    reads a whole matrix from disk, which nothing was reserved for: not a CSC on disk (any
    rows of it read all of it), not an on-disk ``.raw`` that ``find_counts`` would cut to
    X's genes first."""
    from scview.core.normalization import find_counts
    from scview.core.pipeline import looks_like_counts
    from scview.core.sparse_sums import csc_on_disk

    try:
        raw = adata.raw
        layer = "counts" in adata.layers and looks_like_counts(adata.layers["counts"])
        if (not layer and getattr(adata, "isbacked", False) and raw is not None
                and not raw.var_names.equals(adata.var_names)
                and not len(adata.var_names.difference(raw.var_names)) and looks_like_counts(raw.X)):
            return None, COUNTS_OTHER_GENES
        M, _ = find_counts(adata, read_only=True)
    except Exception:
        return None, NO_COUNTS
    return (None, COUNTS_BY_COLUMNS) if csc_on_disk(M) else (M, "")


def why_no_specialisation(adata) -> str:
    """Why ``specialisation`` gave nothing: said in the root checks' record."""
    return _counts_for_checks(adata)[1] or NO_COUNTS


def potency_read_bytes(adata) -> int:
    """Bytes ``specialisation``'s read of one group's count rows holds (``POTENCY_SAMPLE``
    cells, one group after another): the rows as read and as ``_row_stats`` works on them.
    Only a pseudotime with a current PAGA graph reads them; 0 when there is nothing to read
    or the rows are not read (``_counts_for_checks``)."""
    if read_paga(adata) is None:
        return 0
    try:
        M, _ = _counts_for_checks(adata)
        if M is None:
            return 0
        n, n_genes = (int(v) for v in M.shape)
        rows = min(n, POTENCY_SAMPLE)
        if isinstance(M, np.ndarray):
            return rows * n_genes * POTENCY_DENSE_BYTES
        if sp.issparse(M):
            stored, per_value = int(M.nnz), M.data.itemsize + M.indices.itemsize
        else:  # a CSR on disk (a dataset opened from its file)
            g = M.group
            stored, per_value = int(g["data"].size), g["data"].dtype.itemsize + g["indices"].dtype.itemsize
        return int(POTENCY_ROW_COPIES * rows * stored / max(n, 1) * per_value)
    except Exception:  # an estimate's term, never a failed request
        return 0


def less_specialised_end(stats: dict[str, dict[str, Any]], root: str, ends: list[str]) -> str | None:
    """The other tree end that looks least specialised against the root: more genes detected
    AND a lower top-20 share, clearly so on at least one (``LESS_SPECIALISED_*``); else None."""
    r = stats.get(root)
    if r is None:
        return None
    best, best_key = None, None
    for e in ends:
        o = stats.get(e)
        if e == root or o is None or o["genes"] <= r["genes"] or o["top_share"] >= r["top_share"]:
            continue
        if o["genes"] >= LESS_SPECIALISED_GENES * r["genes"] or o["top_share"] <= r["top_share"] - LESS_SPECIALISED_TOP:
            key = (o["genes"] / max(r["genes"], 1.0), r["top_share"] - o["top_share"])
            if best_key is None or key > best_key:
                best, best_key = e, key
    return best


def velocity_against_root(direction: dict[str, Any] | None, root: str) -> dict[str, Any] | None:
    """The velocity check from the root along the PAGA tree, read as a root verdict: arrows run
    against the root when a transition out of the root itself is backward (the arrows flow into
    it) or backward transitions outnumber forward ones. None when unchecked."""
    if not direction or not direction.get("checked"):
        return None
    rows = direction.get("transitions") or []
    back = [r for r in rows if r.get("status") == "backward"]
    own = [r for r in back if r.get("from") == root]
    n_fwd, n_back = int(direction.get("n_forward") or 0), len(back)
    return {"n_forward": n_fwd, "n_backward": n_back, "root_edges_backward": [r["to"] for r in own],
            "against": bool(own) or n_back > n_fwd, "embedding": direction.get("embedding"),
            "backward": [{k: r.get(k) for k in ("from", "to", "mean_cos", "n_cells")} for r in back]}


def root_warnings(adata, pt: np.ndarray, iroot: int, own_column: str,
                  velocity_check=None, lineage_of=None, given: str | None = None) -> tuple[list[str], dict[str, Any]]:
    """Signs that the root is not where the process starts, and the checks behind them.

    ``given``: the root as the user gave it when that is not a group of PAGA's column ("bin =
    'OPC | GW15-19'", "cell 'AAAC-1'"). The checks read the group the root cell falls in; the
    warnings then name the user's root and give that group as a detail (QA round 12: "'2' sits
    inside the PAGA tree" for a root given by another column read as if cluster 2 were the root).

    With a current PAGA graph, the root cell's group in PAGA's column (a single-cell root is
    checked as its group is):
    - inside the tree, but not a branch point of ``BRANCH_POINT`` or more large branches:
      pseudotime then runs out both ways along one path. A progenitor between lineages opens
      three or more (paul15's 7MEP); a group part-way along one lineage does not.
    - at an end, while another end looks less specialised (more genes detected, a smaller share
      of the counts in its top 20 genes; CytoTRACE's and StemID's signals): the process may start
      there. Gene counts alone flagged paul15's right MEP root (323 median vs 1,175 in erythroid
      cells), which is inside the tree and not checked this way. Only ends on the root's own
      lineage are compared (``lineage_of(column, group)``: the group names, or None when it
      cannot be read): an end of another lineage is not a candidate start (Reck 2025 kidney
      from PT S1: medullary IC-A, off the PT lineage, detects more genes).
    - ``velocity_check(groupby, group)``: the saved velocity run's direction check from the
      root along the tree (``velocity_against_root``).
    Without PAGA, or always: this pseudotime runs against another one the dataset holds."""
    out: list[str] = []
    checks: dict[str, Any] = {}
    record = read_paga(adata)
    why = paga_stale(adata, record) if record else None
    group = root_group_in(adata, record["groupby"], iroot) if record and not why else None
    if record and why:
        checks["paga"] = {"skipped": why}
    if record and group is not None:
        col = record["groupby"]
        pos = root_position(record, group)
        checks["paga"] = {"column": col, "root_group": group, **(pos or {})}
        tied = tied_links(record, group)
        if tied:
            # PAGA cannot tell the tree around this group from another one: its position is not
            # settled, so it is not judged (paul15's 7MEP: a branch point in scanpy's tie order,
            # inside between the erythroid and myeloid sides when the ratio breaks the ties).
            checks["paga"]["close_ties"] = tied
        if pos and pos["position"] == "inside" and not tied:
            nbrs = _tree_neighbours(record, group)
            shown = ", ".join(f"'{n}'" for n in nbrs[:3]) + (" and more" if len(nbrs) > 3 else "")
            big = sum(x >= BRANCH_SHARE for x in pos["branches"])
            where = (f"'{group}' sits inside the PAGA tree of {col} (linked to {shown}), not at an end, so "
                     "pseudotime runs out from it both ways. It" if given is None else
                     f"The root ({given}) sits inside the PAGA tree of {col}, not at an end: the root cell is in "
                     f"'{group}' (linked to {shown}), so pseudotime runs out from it both ways. '{group}'")
            out.append(
                f"{where} opens {big} large branch{'es' if big != 1 else ''} "
                f"(at least {BRANCH_SHARE:.0%} of the cells each), not the {BRANCH_POINT} or more of a progenitor "
                "between lineages. The usual root is the start state at an end of the tree."
            )
        if pos and pos["position"] == "end":
            ends = tree_ends(record)
            same = lineage_of(col, group) if lineage_of is not None else None
            if same is not None:
                left_out = [e for e in ends if e not in same]
                if left_out:
                    checks["paga"]["ends_off_lineage"] = left_out
                ends = [e for e in ends if e in same]
            stats = specialisation(adata, col, ends)
            if stats is None:
                checks["specialisation"] = {"skipped": why_no_specialisation(adata)}
            else:
                checks["specialisation"] = stats
                other = less_specialised_end(stats, group, ends)
                if other is not None:
                    o, r = stats[other], stats[group]
                    than = f"'{group}'" if given is None else f"'{group}', the group the root ({given}) starts in"
                    pick = f"pick '{other}' as the root" if given is None else f"pick a root in '{other}'"
                    out.append(
                        f"'{other}', another end of the PAGA tree of {col}, looks less specialised than {than}: "
                        f"its cells detect more genes (median {o['genes']:,.0f} vs {r['genes']:,.0f}) and their "
                        f"{TOP_GENES} most-counted genes take less of the counts ({o['top_share']:.0%} vs "
                        f"{r['top_share']:.0%}). Less specialised cells usually come first. If the process starts "
                        f"there, {pick}."
                    )
        if velocity_check is not None:
            try:
                verdict = velocity_against_root(velocity_check(col, group), group)
            except Exception as e:  # the velocity check must never block the pseudotime
                logger.warning("Velocity root check failed: %s", e)
                verdict = None
            if verdict is not None:
                checks["velocity"] = verdict
                if verdict["against"]:
                    steps = "; ".join(f"{r['from']} -> {r['to']} ({r['mean_cos']:+.2f})"
                                      for r in verdict["backward"][:4])
                    its = "" if given is None else " (the root cell's group)"
                    into = (f" The arrows flow into '{group}'{its} from "
                            f"{', '.join(repr(t) for t in verdict['root_edges_backward'])}."
                            if verdict["root_edges_backward"] else "")
                    out.append(
                        f"The RNA velocity arrows run against this root along the PAGA tree of {col}: "
                        f"{verdict['n_backward']} transition{'s' if verdict['n_backward'] != 1 else ''} backward "
                        f"({steps}), {verdict['n_forward']} forward.{into} The root may be an end state. Velocity "
                        "can be wrong too (genes whose transcription steps up, MURK genes): read its own warnings."
                    )
    other = against_other_pseudotimes(adata, pt, {DPT_COLUMN, own_column})
    if other is not None:
        c, rho, n = other
        out.append(
            f"This pseudotime runs against '{c}' (Spearman rho {rho:.2f}, n = {n:,} cells): one of the two "
            "starts at the wrong end. Check which group the process begins in."
        )
    return out, checks


# Lineage check (``lineage_check``): a group whose best route from the root crosses a link
# where under this share of the smaller group's kNN edges reach the other group is not on a path
# from the root. A group smaller than both its neighbours on the route is a pipe (v0.81.0): its
# two links count as the fewer of their edges against the smaller of the two neighbours, so a
# small group in between cannot join two lineages. QA-7's whole-myeloid subset (Garrido-Trigo
# 2023 colon) put mast cells (734) and basophils (57) after macrophages with no warning: 33
# cycling cells bridged them (1.5% of their edges reach mast cells, 0.3% of the mast cells'
# edges reach back). Measured against the group reached instead, a small root group was cut from
# the large group it feeds (a 1-D path test: 75% of cells off). Widest route from the true root,
# lowest group (pipe / before): paul15 (7MEP) 0.022 / 0.022 (19Lymph), Bastidas-Ponce pancreas
# (Ductal) 0.022 / 0.038, Pijuan-Sala erythroid (Blood progenitors 1) 0.059 / 0.126: no warning.
# Reck 2025 kidney (half the nuclei) from PT S1: the same 37 groups (49%) off, 0.0009-0.0053;
# closest kept PEC 0.010. QA-7 myeloid from M0: mast cells and basophils 0.004 (0.015 before),
# neutrophils 0.023, macrophage, monocyte and DC groups 0.049 and up.
LINEAGE_MIN_SHARE = 0.01
LINEAGE_MIN_CELLS = 0.05  # warn when the groups off the root's lineage hold this share of the cells
LINEAGE_NAMED = 6


def group_edges(distances, codes: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """(kNN edges between each pair of groups, both ways; each group's own edges), ``codes`` -1
    for a cell in no group (left out)."""
    keep = codes >= 0
    D = sp.csr_matrix(distances)[keep][:, keep]
    c = codes[keep]
    both, _ = group_links(D, c, n_groups)
    return both, np.bincount(c, weights=np.diff(D.indptr), minlength=n_groups)


def widest_routes(both: np.ndarray, out_edges: np.ndarray, root: int) -> tuple[np.ndarray, np.ndarray]:
    """(widest, previous) per group: the largest weakest link over routes from ``root`` (0 when
    unreachable, inf at the root) and the group before it on that route. A link is its edges as a
    share of the smaller group's edges; a group smaller than both its neighbours on the route is a
    pipe: min(edges in, edges out) as a share of the smaller neighbour's edges."""
    import heapq

    n = len(out_edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(both > 0, both / (2 * np.minimum.outer(out_edges, out_edges)), 0.0)
    share[~np.isfinite(share)] = 0.0
    np.fill_diagonal(share, 0)
    best = np.zeros(n)
    prev = np.full(n, -1)
    best[root] = np.inf
    state: dict[tuple[int, int], float] = {}  # (from, to): widest weakest link arriving this way
    heap = []
    for j in np.flatnonzero(share[root] > 0):
        state[(root, int(j))] = float(share[root, j])
        heapq.heappush(heap, (-float(share[root, j]), root, int(j)))
    done = set()
    while heap:
        b, i, j = heapq.heappop(heap)
        if (i, j) in done:
            continue
        done.add((i, j))
        if -b > best[j]:
            best[j], prev[j] = -b, i
        for k in np.flatnonzero(share[j] > 0):
            k = int(k)
            if k in (i, root):
                continue
            if out_edges[j] < min(out_edges[i], out_edges[k]):
                w = min(both[i, j], both[j, k]) / (2 * min(out_edges[i], out_edges[k]))
            else:
                w = share[j, k]
            v = min(-b, float(w))
            if v > state.get((j, k), 0.0):
                state[(j, k)] = v
                heapq.heappush(heap, (-v, j, k))
    return best, prev


def lineage_check(adata, work: ad.AnnData, pt: np.ndarray, column: str,
                  root: str | None, given: str | None = None) -> dict[str, Any] | None:
    """The groups of ``column`` that DPT orders (finite pseudotime) but that sit off the root's
    lineage: the widest route to them from the root group (most shared kNN edges at its weakest
    link, ``widest_routes``) falls under ``LINEAGE_MIN_SHARE``. Their pseudotime is distance from
    the root through a weak link, not progress along a process. The block also names the weakest
    link of the groups kept on the lineage (``weakest_on``): how close the check came. None when
    it cannot be read.

    With enough cells off the lineage the block carries a ``warning`` and, apart from it, the
    ``advice`` (read within the lineage, or make its dataset, which is said to leave the other
    groups out: QA round 12's suggested subset dropped the cells the user followed the process
    to, with no word of it). ``given``: the root as the user gave it, when ``root`` is only the
    group its cell falls in (a cell root)."""
    if root is None or column not in adata.obs.columns or "distances" not in work.obsp:
        return None
    order, labels = _group_labels(adata, column)
    if root not in order or len(order) < 2:
        return None
    finite = np.isfinite(pt)
    codes = np.where(finite, pd.Index(order).get_indexer(labels), -1)
    both, out_edges = group_edges(work.obsp["distances"], codes, len(order))
    r = order.index(root)
    best, prev = widest_routes(both, out_edges, r)
    n = np.bincount(codes[codes >= 0], minlength=len(order))
    widest = {j: float(best[j]) for j in range(len(order)) if n[j] and j != r}
    off = [j for j, w in widest.items() if w < LINEAGE_MIN_SHARE]
    on = [order[j] for j in sorted((j for j, w in widest.items() if w >= LINEAGE_MIN_SHARE),
                                   key=lambda j: -widest[j])]  # closest first

    def via(j: int) -> str | None:
        return order[int(prev[j])] if prev[j] >= 0 and prev[j] != r else None

    rows = [{"group": order[j], "n_cells": int(n[j]), "widest_share": round(widest[j], 4),
             "median_pseudotime": round(float(np.median(pt[codes == j])), 4)}
            | ({"via": via(j)} if via(j) else {}) for j in off]
    rows.sort(key=lambda x: -x["median_pseudotime"])  # the ones DPT puts latest first
    out: dict[str, Any] = {"column": column, "root_group": root, "min_share": LINEAGE_MIN_SHARE,
                           "lineage": [root, *on], "off_lineage": rows}
    kept = [j for j, w in widest.items() if w >= LINEAGE_MIN_SHARE]
    if kept:
        j = min(kept, key=lambda j: widest[j])
        out["weakest_on"] = {"group": order[j], "widest_share": round(widest[j], 4)}
    n_off, n_all = int(n[off].sum()) if off else 0, int(n.sum())
    if off and n_off >= LINEAGE_MIN_CELLS * n_all:
        named = ", ".join(f"'{x['group']}' ({x['median_pseudotime']:.2g})" for x in rows[:LINEAGE_NAMED])
        more = f" and {len(rows) - LINEAGE_NAMED} more" if len(rows) > LINEAGE_NAMED else ""
        lineage = ", ".join(f"'{g}'" for g in out["lineage"][:LINEAGE_NAMED + 2]) + (
            " and more" if len(out["lineage"]) > LINEAGE_NAMED + 2 else "")
        start = f"'{root}'" if given is None else f"the root ({given}, in '{root}')"
        out["warning"] = (
            f"{len(rows)} groups of {column} ({n_off:,} of {n_all:,} cells, {n_off / n_all:.0%}) are not on a path "
            f"from {start}: every route to them crosses a link where under {LINEAGE_MIN_SHARE:.0%} of the smaller "
            f"group's neighbours are in the other (a small group in between counts as narrow as its fewer links). "
            f"DPT still gives them a pseudotime, latest first (median "
            f"shown): {named}{more}. "
            "That value is distance from the root, not progress along a process.")
        out["advice"] = (
            f"Read the pseudotime within the root's lineage ({lineage}), or make a dataset of the lineage's cells "
            "and compute it there (Unified View: select the groups, then New dataset…; MCP: subset_dataset). "
            "That dataset leaves out the groups above: a process that ends in one of them is not linked to the "
            "root on this graph, and neither this pseudotime nor the lineage's dataset shows that step.")
    return out


# A target (``target_check``) is on a path from the root when at least TARGET_ON of its cells sit
# in groups on the root's lineage, not on one when at most TARGET_OFF do, partly in between.
TARGET_ON, TARGET_OFF = 0.9, 0.1
TARGET_CHOICE = ("Give target_value (the state the process is followed to) with target_column, the obs column "
                 "that holds it; target_column alone can be left out when the root is given by a column (the "
                 "target is then a value of that column).")


def target_cells(adata, column: str | None, value: str | None, root_column: str | None) -> tuple[str, np.ndarray]:
    """(the target's column, its cells); refuses a column or value the dataset does not have,
    the value with its closest ones (core/column_values.py)."""
    from scview.core import column_values

    column = column or root_column
    if value is None or column is None:
        raise TrajectoryError(TARGET_CHOICE)
    if column not in adata.obs.columns:
        raise TrajectoryError(f"Column '{column}' not found.")
    col = adata.obs[column]
    cells = (col.astype(str).where(col.notna()) == value).to_numpy()
    if not cells.any():
        raise TrajectoryError(column_values.missing_value(value, column, column_values.present(col)))
    return column, cells


def target_check(adata, pt: np.ndarray, lineage: dict[str, Any] | None, column: str, value: str,
                 cells: np.ndarray) -> dict[str, Any]:
    """Whether the root reaches a target the user names (``column`` = ``value``: the state the
    process is followed to), read from the lineage check: the target's cells in groups on the
    root's lineage, in groups off it, and with no pseudotime at all (unreachable or left out).

    QA round 12 followed OPC -> oligodendrocyte: every mature oligodendrocyte sat off the root's
    lineage, and the reply advised a dataset of the lineage, without the cells the question was
    about. ``reachable`` "no" or "partly" comes with a ``warning``; on "no" the caller advises
    no subset. ``skipped`` when there is no lineage to read (a cell root without a PAGA graph)."""
    n = int(cells.sum())
    out: dict[str, Any] = {"column": column, "value": value, "n_cells": n}
    if lineage is None:
        return out | {"skipped": "no groups to read the root's lineage in: give the root as a group, or run "
                                 "PAGA first"}
    _, labels = _group_labels(adata, lineage["column"])
    labels = labels.to_numpy(dtype=object)[cells]
    ordered = np.isfinite(pt[cells])
    on = ordered & np.isin(labels, lineage["lineage"])
    n_on, n_unordered = int(on.sum()), int((~ordered).sum())
    n_off = n - n_on - n_unordered

    def groups(mask: np.ndarray) -> list[dict[str, Any]]:
        counts = pd.Series(labels[mask]).value_counts()
        return [{"group": str(g), "n_cells": int(c)} for g, c in counts.items()]

    share = n_on / n
    reach = "yes" if share >= TARGET_ON else "no" if share <= TARGET_OFF else "partly"
    out |= {"lineage_column": lineage["column"], "reachable": reach, "on_share": round(share, 4),
            "n_on_lineage": n_on, "n_off_lineage": n_off, "n_unordered": n_unordered,
            "on_groups": groups(on), "off_groups": groups(ordered & ~on)}
    if reach == "yes":
        return out

    def named(rows: list[dict[str, Any]], counts: bool) -> str:
        shown = ", ".join(f"'{r['group']}'" + (f" {r['n_cells']:,}" if counts else "") for r in rows[:LINEAGE_NAMED])
        return shown + (f" and {len(rows) - LINEAGE_NAMED} more" if len(rows) > LINEAGE_NAMED else "")

    parts, first = [], " of its cells"
    if n_off:
        parts.append(f"{n_off:,}{first} ({n_off / n:.0%}) are in groups of {lineage['column']} the root reaches only "
                     f"through a narrow link ({named(out['off_groups'], True)})")
        first = ""
    if n_unordered:
        parts.append(f"{n_unordered:,}{first} ({n_unordered / n:.0%}) have no pseudotime (no route from the root "
                     "through the neighbour graph, or left out as weakly linked)")
    parts.append(f"{n_on:,} ({share:.0%}) are on the root's lineage (in {named(out['on_groups'], False)})" if n_on
                 else "none is on the root's lineage")
    head = f"The target ({column} = '{value}', {n:,} cells) is "
    if reach == "no":
        out["warning"] = (
            f"{head}not on a path from the root: {'; '.join(parts)}. DPT cannot follow the step from the root to "
            "this target on this graph" + (": where the target has a pseudotime, it is distance from the root, not "
                                           "progress" if n_off else "")
            + ". A dataset of the root's lineage would leave the target out, so none is suggested.")
    else:
        out["warning"] = (
            f"{head}only partly on a path from the root: {'; '.join(parts)}. Read the target's pseudotime as "
            "progress only in its groups on the lineage; in the others it is distance from the root.")
    return out


def _fmt(v: float) -> str:
    return f"{v:.2g}" if v < 0.1 else f"{v:.2f}"


def compute_dpt(adata, root_column: str | None = None, root_value: str | None = None, *,
                root_cell: str | None = None, velocity_check=None,
                target_column: str | None = None, target_value: str | None = None) -> dict[str, Any]:
    """Diffusion pseudotime from a root group (``root_column`` = ``root_value``: the group's
    most central cell, ``root_cell``) or from one cell named by ``root_cell``; writes
    ``DPT_COLUMN`` into ``adata``.

    Cells the root cannot reach through the graph get ``inf``. Cells past an extreme gap
    (``detached_tail``: a weakly linked island) are left out with NaN and the pseudotime
    is computed again without them, so they do not set its scale. Returns the parameters
    (also recorded in ``uns`` and the provenance history), with ``warnings`` and the
    ``root_checks`` behind them (``root_warnings``; ``velocity_check(column, group)`` gives
    the saved velocity run's direction check from that group, or None).

    ``target_value`` (in ``target_column``, else in ``root_column``): the state the process is
    followed to. It changes no value: the run then says whether the root reaches it
    (``target_check``, ``root_checks["target"]``), and advises no dataset of the root's lineage
    when that would be without the target.
    """
    by_cell = root_cell is not None
    if by_cell == (root_column is not None or root_value is not None) or (
            not by_cell and (root_column is None or root_value is None)):
        raise TrajectoryError(ROOT_CHOICE)
    if adata.n_obs < MIN_CELLS:
        raise TrajectoryError(f"Pseudotime needs at least {MIN_CELLS} cells.")
    if by_cell:
        in_group = np.asarray(adata.obs_names == str(root_cell))
        if not in_group.any():
            raise TrajectoryError(f"No cell is named '{root_cell}'.")
        in_group[np.flatnonzero(in_group)[1:]] = False  # a repeated name: its first cell
        what = f"cell '{root_cell}'"
    else:
        if root_column not in adata.obs.columns:
            raise TrajectoryError(f"Column '{root_column}' not found.")
        col = adata.obs[root_column]
        in_group = (col.astype(str).where(col.notna()) == root_value).to_numpy()
        if not in_group.any():
            raise TrajectoryError(f"No cells have {root_column} = '{root_value}'.")
        what = f"'{root_value}' cells"
    target = None
    if target_column is not None or target_value is not None:  # refused before anything is computed
        target = target_cells(adata, target_column, target_value, None if by_cell else root_column)

    source = graph_source(adata)
    work = _scratch_with_graph(adata, source)

    # Diffuse only within the connected part of the graph that holds the root
    # group. Elsewhere no path from the root exists (pseudotime inf, as DPT
    # itself reports), and each extra component would add an indicator
    # component with eigenvalue 1 that swamps the distances used to pick the root.
    _, comp = connected_components(work.obsp["connectivities"], directed=False)
    reach = comp == np.bincount(comp[in_group]).argmax()
    if reach.sum() < MIN_CELLS:
        raise TrajectoryError(
            f"The {what} sit in a disconnected part of the neighbour graph "
            f"with only {int(reach.sum())} cells; pick a root in the main data."
        )
    n_reach = int(reach.sum())
    detached = np.zeros(adata.n_obs, dtype=bool)
    first_gap: tuple[float, float, float] | None = None  # (main max, tail min, tail max), first round
    for round_ in range(DETACH_ROUNDS + 1):
        sub_pt, sub_root = _diffuse(work, reach, in_group)
        tail = None if round_ == DETACH_ROUNDS else detached_tail(sub_pt)
        if tail is None or int(reach.sum() - tail.sum()) < MIN_CELLS or not in_group[reach][~tail].any():
            break
        if first_gap is None:
            first_gap = (float(sub_pt[~tail].max()), float(sub_pt[tail].min()), float(sub_pt[tail].max()))
        idx = np.flatnonzero(reach)[tail]
        detached[idx] = True
        reach[idx] = False
    pt = np.full(adata.n_obs, np.inf)
    pt[detached] = np.nan
    pt[reach] = sub_pt
    iroot = int(np.flatnonzero(reach)[sub_root])

    warnings: list[str] = []
    n_detached = int(detached.sum())
    if n_detached and first_gap is not None:
        main_max, tail_lo, tail_hi = first_gap
        warnings.append(
            f"{n_detached:,} cells hang on the rest of the graph by weak links: from this root they came out at "
            f"{_fmt(tail_lo)}-{_fmt(tail_hi)} while the other {n_reach - n_detached:,} took 0-{_fmt(main_max)}. "
            "They are left out (grey), and the pseudotime was computed again on the main part."
        )
    named = root_column_name(root_value, root_cell if by_cell else None)
    lineages: dict[str, dict[str, Any] | None] = {}

    def _lineage(col: str) -> dict[str, Any] | None:
        if col not in lineages:
            lineages[col] = lineage_check(adata, work, pt, col, root_group_in(adata, col, iroot),
                                          f"cell '{root_cell}'" if by_cell else None)
        return lineages[col]

    def lineage_of(col: str, group: str) -> set[str] | None:
        found = _lineage(col)
        return set(found["lineage"]) if found is not None else None

    # The root as the user gave it, where PAGA's own group is not it (another column, one cell).
    paga = read_paga(adata)
    given = (f"cell '{root_cell}'" if by_cell
             else None if paga and paga.get("groupby") == root_column else f"{root_column} = '{root_value}'")
    found, checks = root_warnings(adata, pt, iroot, named, velocity_check, lineage_of, given)
    warnings.extend(found)
    lineage_col = root_column if not by_cell else (checks.get("paga") or {}).get("column")
    lineage = _lineage(lineage_col) if lineage_col else None
    aimed = target_check(adata, pt, lineage, target[0], target_value, target[1]) if target else None
    if lineage is not None:
        checks["lineage"] = lineage
        advice = lineage.pop("advice", "")
        if lineage.get("warning"):
            # no dataset of the lineage is advised when it would be without the target
            keep = aimed is None or aimed.get("reachable") != "no"
            warnings.append(lineage.pop("warning") + (f" {advice}" if keep else ""))
    if aimed is not None:
        checks["target"] = aimed
        if aimed.get("warning"):
            warnings.append(aimed.pop("warning"))

    params: dict[str, Any] = {
        "column": DPT_COLUMN,
        "root_named_column": named,  # the same values, kept when another root runs
        "root_kind": "cell" if by_cell else "group",
        "root_column": root_column,
        "root_value": root_value,
        "root_cell": str(adata.obs_names[iroot]),
        "root_rule": ("the cell given" if by_cell
                      else "most central root-group cell in DPT-weighted diffusion space"),
        "graph": _graph_label(adata, source),
        "diffmap_n_comps": DIFFMAP_COMPS,
        "n_dcs": N_DCS,
        "n_unreachable": int(np.isinf(pt).sum()),
        "n_detached": n_detached,
        "warnings": warnings,
        "root_checks": checks,
    }
    adata.obs[DPT_COLUMN] = pt
    adata.obs[named] = pt
    recorded = {k: v for k, v in params.items() if k != "root_checks"}  # the recipe keeps the warnings
    params["fingerprint"] = graph_fingerprint(adata)  # for graph_stale; not in the recipe
    adata.uns[PARAMS_KEY] = json.dumps(params)
    runs = {c: p for c, p in (read_runs(adata) or {}).items() if c in adata.obs.columns}
    runs[named] = params
    adata.uns[RUNS_KEY] = json.dumps(runs)
    try:
        provenance.record_step(adata, step="pseudotime", tool="scanpy.tl.dpt", params=recorded)
    except Exception as e:  # provenance must never block the result
        logger.warning("Could not record pseudotime provenance: %s", e)
    return params


def root_label(params: dict[str, Any]) -> str:
    """Where a pseudotime run started, in words: "celltype = Ductal" or "cell 'AAAC-1'"."""
    if params.get("root_kind") == "cell":
        return f"cell '{params.get('root_cell')}'"
    return f"{params.get('root_column')} = {params.get('root_value')}"


def _read_json(adata, key: str) -> dict[str, Any] | None:
    raw = getattr(adata, "uns", {}).get(key)
    try:
        return json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return None


def read_params(adata) -> dict[str, Any] | None:
    """The params record for ``DPT_COLUMN``, or None (absent or malformed)."""
    return _read_json(adata, PARAMS_KEY)


def public_params(adata, params: dict[str, Any] | None) -> dict[str, Any] | None:
    """A pseudotime's params as the API gives them: ``stale`` (``graph_stale``) instead of
    the fingerprint it is worked out from."""
    if params is None:
        return None
    out = {k: v for k, v in params.items() if k != "fingerprint"}
    out["stale"] = graph_stale(adata, params)
    return out


def read_runs(adata) -> dict[str, Any] | None:
    """Each root's column (``root_column_name``) with its params, or None."""
    return _read_json(adata, RUNS_KEY)


def read_paga(adata) -> dict[str, Any] | None:
    """The saved PAGA record (``compute_paga``), or None (absent or malformed)."""
    return _read_json(adata, PAGA_KEY)


def _group_labels(adata, column: str) -> tuple[list[str], pd.Series]:
    """The groups of ``column`` (in its own order when categorical) and each
    cell's label as a string (NaN when it has none)."""
    col = adata.obs[column]
    labels = col.astype(str).where(col.notna())
    present = set(labels.dropna())
    if isinstance(col.dtype, pd.CategoricalDtype):
        order = [str(c) for c in col.cat.categories if str(c) in present]
    else:
        order = sorted(present)
    return order, labels


def compute_paga(adata, groupby: str) -> dict[str, Any]:
    """PAGA connectivity between the groups of ``groupby`` (Wolf et al. 2019,
    scanpy's model v1.2), on a copy of the neighbour graph; saved as ``uns[PAGA_KEY]``.

    A connectivity compares the edges between two groups with what random
    wiring of the same cells would give, capped at 1. Cells without a label are
    left out. Returns the record: the groups in order, their sizes, every edge
    with a non-zero connectivity (``[i, j, w]``, i < j) and the edges of PAGA's
    maximum spanning tree (``[i, j]``). Connectivities saturate at 1, so several can tie:
    the tree breaks a tie by the uncapped ratio (``spanning_tree``); ``ties`` lists each tie
    the tree depends on (``tree_ties``), and ``warnings`` names the close ones.
    """
    import scanpy as sc

    if groupby not in adata.obs.columns:
        raise TrajectoryError(f"Column '{groupby}' not found.")
    if pd.api.types.is_float_dtype(adata.obs[groupby]):
        raise TrajectoryError(f"'{groupby}' holds continuous values, not groups.")
    order, labels = _group_labels(adata, groupby)
    if len(order) < 2:
        raise TrajectoryError(f"PAGA needs at least two groups; '{groupby}' has {len(order)}.")
    if len(order) > MAX_PAGA_GROUPS:
        raise TrajectoryError(
            f"'{groupby}' has {len(order)} groups; PAGA here takes at most {MAX_PAGA_GROUPS}."
        )
    labelled = labels.notna().to_numpy()
    if labelled.sum() < MIN_CELLS:
        raise TrajectoryError(f"PAGA needs at least {MIN_CELLS} labelled cells.")

    source = graph_source(adata)
    # A copy: the stored graph, and any imported uns['paga'] (scanpy writes it), stay put.
    work = _scratch_with_graph(adata, source)
    if not labelled.all():
        work = work[labelled].copy()
    work.obs["group"] = pd.Categorical(labels[labelled].to_numpy(), categories=order)
    sc.tl.paga(work, groups="group")

    conn = sp.triu(sp.csr_matrix(work.uns["paga"]["connectivities"]), k=1).tocoo()
    edges = sorted(
        [int(i), int(j), round(float(w), 4)] for i, j, w in zip(conn.row, conn.col, conn.data)
    )
    capped = sp.csr_matrix(work.uns["paga"]["connectivities"]).toarray()
    _, ratio = group_links(work.obsp["distances"], work.obs["group"].cat.codes.to_numpy(), len(order))
    ties: list[dict[str, Any]] = []
    if np.allclose(np.minimum(ratio, 1.0), capped, rtol=0, atol=1e-6):
        tree_edges = spanning_tree(len(order), capped, ratio)
        ties = tree_ties(tree_edges, capped, ratio)
        tie_break = "uncapped ratio"
    else:  # another PAGA than the one group_links mirrors: scanpy's own tree, ties unread
        logger.warning("PAGA connectivities differ from group_links; scanpy's tree kept")
        tree = sp.coo_matrix(work.uns["paga"]["connectivities_tree"])
        tree_edges = sorted({(min(int(i), int(j)), max(int(i), int(j))) for i, j in zip(tree.row, tree.col)})
        tie_break = "scanpy"
    warning = ties_warning(order, ties)
    record: dict[str, Any] = {
        "groupby": groupby,
        "groups": order,
        "sizes": np.bincount(work.obs["group"].cat.codes, minlength=len(order)).tolist(),
        "edges": [e for e in edges if e[2] > 0],
        "tree": tree_edges,
        "tie_break": tie_break,
        "ties": ties,
        "warnings": [warning] if warning else [],
        "graph": _graph_label(adata, source),
        "model": "v1.2",
        "n_cells": int(labelled.sum()),
        "fingerprint": graph_fingerprint(adata),  # for graph_stale
    }
    adata.uns[PAGA_KEY] = json.dumps(record)
    record = json.loads(adata.uns[PAGA_KEY])  # tuples -> lists, as read back later
    try:
        provenance.record_step(
            adata, step="paga", tool="scanpy.tl.paga",
            params={"groupby": groupby, "n_groups": len(order), "graph": record["graph"]},
        )
    except Exception as e:  # provenance must never block the result
        logger.warning("Could not record PAGA provenance: %s", e)
    return record


def group_links(distances, codes: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """PAGA's group links (scanpy 1.11 ``PAGA._compute_connectivities_v1_2``) as numbers:
    (kNN edges between each pair of groups both ways, ratio to random wiring of the same
    cells), both n_groups x n_groups with zeros on the diagonal. PAGA's connectivity is the
    ratio capped at 1; uncapped, it still tells two saturated links apart. ``distances``:
    the cells' kNN distances (every stored entry is an edge), ``codes``: each cell's group."""
    D = sp.csr_matrix(distances, copy=True)
    D.data = np.ones_like(D.data, dtype=np.float64)
    n = len(codes)
    M = sp.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, n_groups))
    C = (M.T @ D @ M).toarray()
    inner = np.diag(C).copy()
    np.fill_diagonal(C, 0)
    sizes = np.bincount(codes, minlength=n_groups).astype(np.float64)
    out_edges = inner + C.sum(axis=1)  # a group's edges: within it, and out of it
    both = C + C.T
    expected = (out_edges[:, None] * sizes[None, :] + out_edges[None, :] * sizes[:, None]) / max(1, n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(both > 0, np.where(expected > 0, both / expected, 1.0), 0.0)
    np.fill_diagonal(ratio, 0)
    return both, ratio


TIE = 1e-9  # two capped connectivities this close are a tie (in practice both saturate at 1)
# A tie the uncapped ratio breaks by less than this factor is still close: worth a warning.
# Reck 2025's kidney nuclei (59 author groups): 78 tied pairs, 10 under 1.5x, among them
# DTL - PT Injured (1.35) over DTL - PT Inflammatory (1.07); most others 2-20x apart.
CLOSE_TIE = 1.5


def spanning_tree(n_groups: int, capped: np.ndarray, ratio: np.ndarray) -> list[tuple[int, int]]:
    """PAGA's maximum spanning tree (forest for a split graph) on the capped connectivity,
    ties broken by the uncapped ratio (then by group order: the same tree every time).
    scanpy's tree breaks a tie by scipy's edge order instead."""
    edges = sorted(((i, j) for i in range(n_groups) for j in range(i + 1, n_groups) if capped[i, j] > 0),
                   key=lambda e: (-capped[e], -ratio[e], e))
    parent = list(range(n_groups))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for i, j in edges:
        a, b = root(i), root(j)
        if a != b:
            parent[a] = b
            tree.append((i, j))
    return sorted(tree)


def _tree_path(tree: list[tuple[int, int]], a: int, b: int) -> list[tuple[int, int]]:
    """The tree edges from group a to group b (empty when they are not linked)."""
    adj: dict[int, list[int]] = {}
    for i, j in tree:
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    back = {a: a}
    stack = [a]
    while stack:
        x = stack.pop()
        for y in adj.get(x, []):
            if y not in back:
                back[y] = x
                stack.append(y)
    if b not in back:
        return []
    path = []
    while b != a:
        path.append((min(b, back[b]), max(b, back[b])))
        b = back[b]
    return path


def tree_ties(tree: list[tuple[int, int]], capped: np.ndarray, ratio: np.ndarray) -> list[dict[str, Any]]:
    """The tree edges that tie with an edge left out of the tree: swapping them gives another
    maximum spanning tree on PAGA's capped connectivity. Each: the tree edge kept, the edge it
    beat, their shared connectivity and both uncapped ratios; largest connectivity first."""
    in_tree = set(tree)
    out = []
    n = capped.shape[0]
    for u in range(n):
        for v in range(u + 1, n):
            w = capped[u, v]
            if w <= 0 or (u, v) in in_tree:
                continue
            for e in _tree_path(tree, u, v):
                if abs(capped[e] - w) <= TIE:
                    r_in, r_out = float(ratio[e]), float(ratio[u, v])
                    out.append({"kept": list(e), "instead_of": [u, v], "connectivity": round(float(w), 4),
                                "ratio_kept": round(r_in, 3), "ratio_instead_of": round(r_out, 3),
                                "close": r_in < CLOSE_TIE * r_out})
    out.sort(key=lambda t: (t["ratio_kept"] / max(t["ratio_instead_of"], 1e-12), t["kept"], t["instead_of"]))
    return out


TIES_NAMED = 3  # close ties a warning names


def ties_warning(groups: list[str], ties: list[dict[str, Any]]) -> str | None:
    """Says where the tree depends on a close tie (``CLOSE_TIE``): which edges were kept over
    which, closest first; None when every tie was broken by a clear margin, or there is none."""
    close = [t for t in ties if t["close"]]
    if not close:
        return None
    shown = "; ".join(
        f"'{groups[t['kept'][0]]} - {groups[t['kept'][1]]}' over '{groups[t['instead_of'][0]]} - "
        f"{groups[t['instead_of'][1]]}' ({t['ratio_kept']:.2f} vs {t['ratio_instead_of']:.2f} times "
        f"random wiring)" for t in close[:TIES_NAMED])
    more = f", and {len(close) - TIES_NAMED} more" if len(close) > TIES_NAMED else ""
    return (f"The tree depends on {len(close)} close tie{'s' if len(close) != 1 else ''}: each tied pair "
            "has the same connectivity (PAGA caps it at 1), so another tree fits PAGA as well. "
            f"The edge with more links against random wiring was kept, by under {CLOSE_TIE:g} times: "
            f"{shown}{more}. Read those steps of the tree as uncertain.")


def paga_view(adata, embedding: str | None = None) -> dict[str, Any]:
    """The saved PAGA record, with what the panel draws it with.

    ``positions``: each group's median position on ``embedding`` (x, y, plus z
    for a 3-D embedding, as the scatter draws it; None for a group with no
    cells). ``stale``: why the record no longer matches its grouping (groups or
    sizes changed since) or the graph it was computed on (``graph_stale``), else None. ``root_group``: the group holding the
    pseudotime root cell, where a branch starts. Raises ``KeyError`` for an
    unknown embedding.
    """
    record = read_paga(adata)
    out: dict[str, Any] = {"paga": record, "positions": None, "stale": None, "root_group": None}
    if record is None:
        return out
    groupby, groups = record["groupby"], record["groups"]
    if groupby not in adata.obs.columns:
        out["stale"] = f"The column '{groupby}' is gone; compute PAGA again."
        return out
    _, labels = _group_labels(adata, groupby)
    codes = pd.Index(groups).get_indexer(labels)  # -1: no label, or a new group
    out["stale"] = paga_stale(adata, record)
    if embedding:
        if embedding not in adata.obsm:
            raise KeyError(f"Embedding '{embedding}' not found.")
        X = np.asarray(adata.obsm[embedding], dtype=np.float64)
        X = X[:, :3] if X.shape[1] == 3 else X[:, :2]
        positions: list[list[float] | None] = []
        for g in range(len(groups)):
            pts = X[codes == g]
            pts = pts[np.isfinite(pts).all(axis=1)]
            positions.append(np.round(np.median(pts, axis=0), 4).tolist() if len(pts) else None)
        out["positions"] = positions
    root = (read_params(adata) or {}).get("root_cell")
    hit = np.flatnonzero(adata.obs_names == root) if root else []
    if len(hit) and codes[hit[0]] >= 0:
        out["root_group"] = groups[codes[hit[0]]]
    return out
