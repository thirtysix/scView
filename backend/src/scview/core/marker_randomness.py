"""Marker lists that do not beat 9 of 10 random gene lists of their size (no LLM).

The annotation benchmark's T4 controls (2026-11-08) gave the annotator 25 random genes as a
"cluster": the default model named a cell type every time (0 of 54). This check finds such lists. From
v0.71.0 the annotator labelled them "Unidentified" itself; since v0.75.0 (user decision 2026-11-12) it
sends them to the AI with ``NOTE`` beside their markers (``pipeline._annotation_decided``), because
disease and injury states missing from the databases (kidney PT_VCAM1) look random to this check. A
note in the prompt moved other clusters' calls in the benchmark (arms rm, ua): the price of not hiding
those states.

Each list (the annotator's own markers, ``core/marker_selection.py``) is scored by its best
hypergeometric match in the marker databases (``core/marker_db.py``, the annotate view), counting
only genes some database type lists. lncRNAs, pseudogenes and bare Ensembl ids are in no database;
counted, they made real lists look random (Tabula Sapiens liver hepatocytes: 4 of 25 named). The
null is the best match of ``N_NULL`` random lists with the same number of named genes, drawn from the
named genes detected in >= 10% of cells. A list that does not beat ``NULL_QUANTILE`` of them is
flagged; a list with fewer than ``MIN_NAMED`` named genes is not judged. Every list with a named
gene also gets its best database type (``best``), judged or not.

Lists of ``MIN_NAMED_WEAK`` to ``MIN_NAMED`` - 1 named genes get the same bar (``short_cut``) for the weak
match only (v1.01, ``weak_match``), never for ``flagged`` (the AI's note and the benchmarks keep 10). QA
round 13 (B cells of a COVID PBMC atlas, PanglaoDB alone): the marker-score annotator called a B-cell clone
"T memory cells" on LEF1 + TRAC, 9 named genes, best p 1e-2.25 against a 1e-3.25 bar for random lists of 9,
with no qualifier because 9 was too few to judge. Of the 17 labels of that run 5 rested on fewer than 10
named genes; the bar marks 2 of them (that one, and "B cells memory" on 70% naive B cells) and none of
Kang's (research/v101/honesty).

Sweep (research/batch42/random-markers/, 2026-11-10): T4 shuffled lists 15/15 flagged; 0 of ~270
clean groups (T4 backgrounds, author and Leiden clusters of 6 datasets, doublets, low quality).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.stats import hypergeom

logger = logging.getLogger(__name__)

N_NULL = 500
NULL_QUANTILE = 0.90
MIN_NAMED = 10
MIN_NAMED_WEAK = 2  # the weak match judges lists down to this many named genes (``short_cut``)
POOL_MIN_DETECTED = 0.10
SEED = 0
NOTE = "markers do not beat 9 of 10 random gene lists of the same size against the marker databases"
# A judged list whose best p is not at least this many log10 units (10-fold) below the p that 1 in 10
# random lists reach is a weak match (v0.97, ``weak_match``). QA round 12 (fetal cortex, PanglaoDB
# alone): immature excitatory neurons were labelled Oligodendrocytes at 1e-3.3 against a 1e-2.5 bar and
# GE progenitors Erythroid precursors at 1e-2.7 against 1e-2.7. A margin on the stored bar, not a second
# quantile: the 99th percentile of 500 draws moved 0.1-0.5 between draw sets, the 90th by <= 0.16; the
# bar + 1 sat at about the 97th-99th percentile of random lists (research/v097/annotation-honesty).
CLEAR_MARGIN = 1.0


@dataclass
class RandomCheck:
    flagged: dict[str, dict] = field(default_factory=dict)  # group -> evidence
    checked: int = 0
    too_few_named: list[str] = field(default_factory=list)
    skipped: str | None = None  # why nothing was checked
    best: dict[str, str] = field(default_factory=dict)  # group -> best database type (any named gene)
    # group -> {named, best_type, best_log10p, null_cut (judged lists only), short_cut (lists of
    # MIN_NAMED_WEAK to MIN_NAMED - 1 named genes)}: every list with a named gene, flagged or not
    # (core/cluster_evidence.py says it in words)
    scores: dict[str, dict] = field(default_factory=dict)
    # the dataset's tissue when it restricted the types ({organs, from}); None: every type
    tissue: dict | None = None
    # the databases the lists were scored against ("PanglaoDB", ...); empty: not recorded
    sources: list[str] = field(default_factory=list)

    def record(self) -> dict:
        return {"flagged": sorted(self.flagged), "checked": self.checked,
                "too_few_named": self.too_few_named, "skipped": self.skipped}


def _detected_share(adata, names) -> np.ndarray | None:
    """Per-gene share of cells with a count, from qc_metrics' ``n_cells_by_counts`` (no matrix read)."""
    for var in ((adata.raw.var if adata.raw is not None else None), adata.var):
        if var is not None and "n_cells_by_counts" in var and len(var) == len(names) and adata.n_obs:
            return np.asarray(var["n_cells_by_counts"], dtype=float) / adata.n_obs
    return None


class _Index:
    """The database's type sets over the named measured genes, as a sparse type x gene matrix."""

    def __init__(self, sdb, measured, keep=None):
        """``keep``: the types that may compete (the dataset's tissue: ``marker_db.tissue_types``).
        The named genes (the test's universe and the random lists' pool) stay every type's, so a
        kept type's p is the one it had before; only the best is taken over the kept types."""
        upper = {}
        for g in measured:
            upper.setdefault(str(g).upper(), str(g))
        sets = {t: {g.upper() for g in sdb.types[t]["genes"]} & upper.keys() for t in sdb.names}
        from scview.core.marker_db import MIN_DB_GENES

        every = [t for t in sdb.names if len(sets[t]) >= MIN_DB_GENES]
        named = sorted(set().union(*(sets[t] for t in every))) if every else []
        self.types = [t for t in every if keep is None or t in keep]
        self.col = {g: i for i, g in enumerate(named)}
        rows, cols = [], []
        for i, t in enumerate(self.types):
            for g in sets[t]:
                rows.append(i)
                cols.append(self.col[g])
        self.M = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                               shape=(len(self.types), len(named)))
        self.size = np.asarray(self.M.sum(axis=1)).ravel()
        self.U = len(named)
        self.measured = upper

    def query(self, genes) -> list[int]:
        return sorted({self.col[u] for u in (str(g).upper() for g in genes) if u in self.col})

    def best(self, Q: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
        """(-log10 p of the best type, its row) for each query row of ``Q`` (lists x genes, 0/1)."""
        K = (Q @ self.M.T).toarray()
        n_q = np.asarray(Q.sum(axis=1)).ravel()[:, None]
        p = hypergeom.sf(K - 1, self.U, self.size[None, :], n_q)
        s = -np.log10(np.clip(p, 1e-300, 1.0))
        s[K == 0] = 0.0
        i = np.argmax(s, axis=1)
        return s[np.arange(len(i)), i], i


def _rows(idx_lists: list[list[int]], n_cols: int) -> sp.csr_matrix:
    rows = [r for r, cols in enumerate(idx_lists) for _ in cols]
    cols = [c for cols in idx_lists for c in cols]
    return sp.csr_matrix((np.ones(len(cols), dtype=np.int32), (rows, cols)), shape=(len(idx_lists), n_cols))


def check(adata, marker_map: dict[str, list[str]], db=None, tissue: str = "") -> RandomCheck:
    """Which lists in ``marker_map`` look random. Best effort: never fetches the databases
    (``skipped`` says why nothing was checked). When the dataset's tissue is known (``tissue``, the
    user's hint, else the data's own) only the types that may compete there are scored, for the
    lists and for the random ones alike, as the marker-score annotator and the database check's
    suggestions do: kidney clusters were said to match Paneth cells and retinal bipolar cells."""
    from scview.core import marker_db as mdb

    if db is None:
        try:
            db = mdb.load(mdb.marker_db_dir())
        except Exception as exc:  # unreadable tables: the annotation goes on without the check
            logger.info("Random-marker check skipped: %s", exc)
            return RandomCheck(skipped="marker databases unreadable")
    if db is None:
        return RandomCheck(skipped="marker databases not downloaded")
    species, _ = mdb._species(adata, None)
    names = mdb.measured_genes(adata)
    view = db.view("annotate", species)
    sdb = db.species(species, view)
    keep, tissue_info = mdb.tissue_types(db, sdb, adata, tissue)
    idx = _Index(sdb, names, keep)
    if not idx.types:
        return RandomCheck(skipped="no database types for these genes")

    det = _detected_share(adata, names)
    if det is not None:
        pool_up = {str(g).upper() for g, d in zip(names, det) if d >= POOL_MIN_DETECTED}
        pool = [c for g, c in idx.col.items() if g in pool_up]
    else:
        pool = list(idx.col.values())

    out = RandomCheck(tissue=tissue_info if keep is not None else None, sources=mdb.used_labels(view))
    queries = {g: idx.query(genes) for g, genes in marker_map.items()}
    judged = {g: q for g, q in queries.items() if len(q) >= MIN_NAMED}
    out.too_few_named = sorted(g for g in queries if g not in judged)
    named = [g for g, q in queries.items() if q]
    if named:
        s_all, b_all = idx.best(_rows([queries[g] for g in named], idx.U))
        out.best = {g: idx.types[b] for g, b in zip(named, b_all)}
        out.scores = {g: {"named": len(queries[g]), "best_type": idx.types[b], "best_log10p": round(float(sc), 2)}
                      for g, sc, b in zip(named, s_all, b_all)}
    rng = np.random.default_rng(SEED)
    cut: dict[int, float] = {}

    def bar(n: int) -> float:
        if n not in cut:
            draws = [list(rng.choice(pool, n, replace=False)) for _ in range(N_NULL)]
            cut[n] = float(np.quantile(idx.best(_rows(draws, idx.U))[0], NULL_QUANTILE))
        return cut[n]

    if judged:
        groups = list(judged)
        s, best = idx.best(_rows([judged[g] for g in groups], idx.U))
        for g, score, b in zip(groups, s, best):
            n = len(judged[g])
            if n > len(pool):
                continue
            out.checked += 1
            out.scores[g]["null_cut"] = round(bar(n), 2)
            if score <= cut[n]:
                out.flagged[g] = {"named": n, "best_type": idx.types[b], "best_log10p": round(float(score), 2),
                                  "null_cut": round(cut[n], 2)}
    # Short lists after the judged ones, so the judged lists' random draws are the ones they always had
    for g in out.too_few_named:
        n = len(queries[g])
        if MIN_NAMED_WEAK <= n <= len(pool):
            out.scores[g]["short_cut"] = round(bar(n), 2)
    return out


def weak_match(check: RandomCheck | None, group: str) -> dict | None:
    """The evidence when ``group``'s best match is weak: it does not beat 9 of 10 random lists
    (``random`` True), or beats them by less than ``CLEAR_MARGIN``. Lists of ``MIN_NAMED_WEAK`` named
    genes up are judged here (``short`` True below ``MIN_NAMED``; ``null_cut`` is then their
    ``short_cut``). None otherwise, and for lists with fewer named genes."""
    sc = (check.scores.get(str(group)) if check is not None else None) or {}
    short = sc.get("null_cut") is None
    cut = sc.get("short_cut") if short else sc["null_cut"]
    if cut is None:
        return None
    below = str(group) in check.flagged or (short and sc["best_log10p"] <= cut)
    if not below and sc["best_log10p"] - cut >= CLEAR_MARGIN:
        return None
    return {**sc, "null_cut": cut, "random": below, "short": short}
