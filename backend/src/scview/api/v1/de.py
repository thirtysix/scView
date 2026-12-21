"""Differential expression for an arbitrary cell selection (lasso/cluster) vs the rest.

Powers the volcano plot: the user lassoes (or clicks) a set of cells, and we run a
one-vs-rest cell-level test (Wilcoxon by default; Welch t-test or logistic
regression, ``core/de_methods.py``) over the genes detected in enough cells
(``core/de_prefilter.py``), returning log fold-change and adjusted p-values per
gene. Unlike the marker endpoint (which groups by an obs column), the
group here is an ad-hoc list of cell indices. Between-groups comparisons can
instead run donor-aware pseudobulk limma-voom, edgeR QL or DESeq2 (``core/pseudobulk.py``). The
``/methods`` endpoints run one comparison under every cell-level test and say
how far they agree. A between-groups comparison also reports the two sides'
composition (``core/de_composition.py``), before (``GET /de/composition``)
and with the result. ``GET /de/results`` lists the results the backend still
keeps, and ``POST /de/overlap`` compares their significant genes in an UpSet
plot (``core/de_overlap.py``). ``POST /de/audit`` checks a between-groups
cell-level result against donor-label shuffles and pseudobulk (``core/de_audit.py``).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator, model_validator

from scview.dependencies import get_dataset_manager
from scview.core import activity_registry
from scview.core import de_composition, de_methods, de_prefilter, de_results, transcriptome_size
from scview.core import large_mode, memory_budget, preflight, selection_facts, working_copy
from scview.core.confounding import for_comparison, recorded_batch_key, technology_warnings
from scview.core.replicates import (
    donor_candidates, few_cell_donors, few_donors, on_both_sides, paired_subset, partly_paired, pick_donor,
    repeated_donors,
)
from scview.core.dataset_manager import DatasetManager, DatasetMemoryError

logger = logging.getLogger(__name__)

router = APIRouter()

# Below this many cells on either side, a cell-level test isn't meaningful.
_MIN_GROUP = 3


# Test only genes detected in at least this fraction of the cells of either
# group (core/de_prefilter.py); 0 tests every gene.
_MinPct = Field(default=de_prefilter.DEFAULT_MIN_PCT, ge=0.0, le=1.0)
# The cell-level tests (core/de_methods.py): "t-test" is Welch's.
CellMethod = Literal["wilcoxon", "t-test", "logreg"]
_TopN = Field(default=de_methods.TOP_N, ge=5, le=de_methods.MAX_TOP_N)


# A cell-level test of the CITE-seq antibodies instead of the genes (core/protein.py):
# their CLR values, or their counts log-normalised like genes. None: the genes.
ProteinLayer = Literal["protein", "protein_counts"]


class _Selection(BaseModel):
    """The selected cells: ``indices``, or ``n_cells`` + ``bitmask`` (base64, cell i at bit i % 8
    of byte i // 8: ``selection_facts.decode_cells``), as ``POST /labels`` takes them. A list of
    indices over ~65,000 cells passed the 512 KB JSON cap (v1.01 atlas check: a 121,261-cell
    group refused); its bitmask over 647,366 cells is 108 KB."""

    indices: list[int] | None = None  # cell indices forming the "selection" group
    n_cells: int | None = None
    bitmask: str | None = None

    @model_validator(mode="after")
    def _one_selection(self):
        if (self.indices is None) == (self.bitmask is None):
            raise ValueError("Give the cells as indices, or as n_cells and bitmask (one of them).")
        return self

    def cells(self, n_obs: int) -> list[int]:
        """The selected cells' indices; 400 when the bitmask was made on another dataset."""
        if self.indices is not None:
            return self.indices
        try:
            return selection_facts.decode_cells({"n_cells": self.n_cells, "bitmask": self.bitmask}, n_obs).tolist()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None


class DERequest(_Selection):
    label: str = "selection"  # display label for the selection group
    min_pct: float = _MinPct
    method: CellMethod = "wilcoxon"
    layer: ProteinLayer | None = None


class DEMethodsRequest(_Selection):
    """Selection vs rest under every cell-level test (``/de/methods``)."""

    label: str = "selection"
    min_pct: float = _MinPct
    top_n: int = _TopN


class _CompareScope(BaseModel):
    """Group A vs group B of one obs column, optionally within one subgroup —
    e.g. dataset=STIM vs dataset=CTRL within cell_type=CD14 Mono."""

    split_by: str
    group_a: str
    group_b: str
    within_column: str | None = None
    # One value, or several (a list, as the composition test takes it): their cells pooled.
    within_value: str | list[str] | None = None
    replicate_key: str | None = None  # donor/sample obs column; overrides detection

    _within = field_validator("within_value", mode="before")(lambda v: _within_input(v))

    def within_values(self) -> list[str] | None:
        v = self.within_value
        return None if v is None else [v] if isinstance(v, str) else list(v)

    def within_text(self) -> str | None:
        """The subgroup for labels: the value, or the values joined by ", "."""
        vals = self.within_values()
        return None if vals is None else ", ".join(vals)


def _within_input(v):
    """``within_value`` as one value or a list: a one-item list reads as its value, an
    empty one as none (every route takes both, as the composition test always did)."""
    if isinstance(v, (list, tuple)):
        vals = [str(x) for x in v]
        return None if not vals else vals[0] if len(vals) == 1 else vals
    return v


class DECompareRequest(_CompareScope):
    # "pseudobulk": per-donor count sums tested with limma-voom (needs replicate_key
    # or a detectable donor column, and raw counts); the others are cell-level.
    method: Literal["wilcoxon", "t-test", "logreg", "pseudobulk"] = "wilcoxon"
    # Pseudobulk only (core/pseudobulk.py): the model, and RUVg unwanted factors
    # in the design (0 = none). The defaults are limma-voom without RUV.
    pb_method: Literal["deseq2", "voom", "voombygroup", "edger_ql"] = "voom"
    ruv_k: int = Field(default=0, ge=0, le=3)
    # Pseudobulk only: per-sample obs columns in the design (sex, batch, age), and the
    # person column the replicates nest in, for the repeated-donor warning (None: detected).
    covariates: list[str] | None = Field(default=None, max_length=4)
    # Of those (or added to them): read as numbers, one slope each ("54-year-old stage" -> 54).
    numeric_covariates: list[str] | None = Field(default=None, max_length=4)
    donor_key: str | None = None
    # The cell-level test only: pseudobulk filters genes on their summed counts.
    min_pct: float = _MinPct
    # The label column the composition check uses (core/de_composition.py);
    # None: the active clustering. Never changes the test.
    composition_by: str | None = None
    # Cell-level only: test the proteins (CITE-seq) instead of the genes.
    layer: ProteinLayer | None = None
    # Pseudobulk: genes the caller asks about; ``asked_genes`` says of each whether it
    # was tested and, if not, which filter left it out (core/pseudobulk.py gene_fates).
    genes: list[str] | None = Field(default=None, max_length=50)


class DETrendRequest(BaseModel):
    """A gene's linear trend over ordered values of one column (healthy < mild < severe),
    pseudobulk with the donors as replicates (``/de/trend``)."""

    split_by: str
    # The values in order, the first the start; at least three.
    levels: list[str] = Field(min_length=3, max_length=12)
    # One increasing number per level placing it (default 1..k, equal steps).
    scores: list[float] | None = Field(default=None, max_length=12)
    within_column: str | None = None
    within_value: str | list[str] | None = None
    replicate_key: str | None = None
    # voom or edger_ql; deseq2 and voombygroup are refused with a sentence (core/pseudobulk.py).
    pb_method: Literal["deseq2", "voom", "voombygroup", "edger_ql"] = "voom"
    covariates: list[str] | None = Field(default=None, max_length=4)
    numeric_covariates: list[str] | None = Field(default=None, max_length=4)
    donor_key: str | None = None
    genes: list[str] | None = Field(default=None, max_length=50)
    # "linear+quadratic": test a bend too (the quadratic term, same fit); the linear results
    # do not change. As composition's ``trend``.
    trend: Literal["linear", "linear+quadratic"] = "linear"

    _within = field_validator("within_value", mode="before")(lambda v: _within_input(v))

    def within_values(self) -> list[str] | None:
        v = self.within_value
        return None if v is None else [v] if isinstance(v, str) else list(v)

    def within_text(self) -> str | None:
        vals = self.within_values()
        return None if vals is None else ", ".join(vals)


class DECompareMethodsRequest(_CompareScope):
    """A vs B under every cell-level test (``/de/compare/methods``)."""

    min_pct: float = _MinPct
    top_n: int = _TopN


class DEGene(BaseModel):
    gene: str
    logfoldchange: float
    # None for logistic regression, which gives no p-value (core/de_methods.py).
    pval: float | None
    pval_adj: float | None
    # The test statistic: Wilcoxon z-score, Welch t, the logistic regression
    # coefficient, or DESeq2's Wald statistic for pseudobulk. TF and pathway
    # activity is scored on it, GSEA ranks a cell-level result by it (p-values
    # saturate at 0 for strong genes).
    stat: float | None = None


class DEBendGene(BaseModel):
    """A gene's bend over ordered levels (``/de/trend`` with trend="linear+quadratic"): how far
    the quadratic part of the fit puts the middle of the range above the straight line joining
    the end levels, in log2 (+ = a peak, - = a dip; core/trend.py ``bend_unit``), its statistic
    (same sign: moderated t, or signed sqrt F for edgeR QL), p and BH FDR over the bend tests."""

    gene: str
    bend: float
    stat: float | None = None
    pval: float
    pval_adj: float


class TranscriptomeSize(BaseModel):
    """Median raw total counts per cell of the two sides (core/transcriptome_size.py):
    ``caution`` when one is ``threshold``-fold the other or more, since
    library-size normalisation then shifts fold changes of broadly expressed genes."""

    source: str  # the obs column, or where the counts were summed from
    median_a: float
    median_b: float
    ratio: float | None  # larger over smaller; None when a median is 0
    caution: bool
    threshold: float
    # A seeded sample of each side's per-cell totals, for a violin.
    values_a: list[float]
    values_b: list[float]


class DECompositionGroup(BaseModel):
    group: str
    n_a: int
    n_b: int
    share_a: float  # of side A's labelled compared cells
    share_b: float
    diff_points: float  # (share_a - share_b) x 100
    p: float | None = None  # Fisher's exact test; computed only past the points rule
    flagged: bool  # past threshold_points with min_cells on a side
    one_sided: bool  # nearly absent from one side: maybe a state the comparison creates


class DEComposition(BaseModel):
    """Each side's share of every group of ``column`` among the compared cells
    (core/de_composition.py): ``warn`` when a group's shares differ by more than
    ``threshold_points``, since the DE then partly measures composition."""

    column: str | None  # None: not checked (``note`` says why)
    label_a: str
    label_b: str
    auto: bool  # the column was chosen automatically (active clustering)
    n_a: int
    n_b: int
    groups: list[DECompositionGroup]  # largest difference first, at most MAX_GROUPS
    n_groups: int
    warn: bool
    message: str | None
    note: str | None
    threshold_points: float
    min_cells: int
    max_p: float = 0.05
    n_missing: int = 0
    nested: bool = False  # the sides are different groups of ``column``


class NumericReadingRow(BaseModel):
    value: str  # the text ("54-year-old stage")
    number: float  # the number fitted (54)
    n_samples: int  # pseudobulk samples holding it


class NumericReading(BaseModel):
    unit: str | None = None  # year, month, week post-fertilization ...; None = no unit word
    n_values: int
    rows: list[NumericReadingRow]


class DEResponse(BaseModel):
    n_selected: int
    n_rest: int
    label: str
    genes: list[DEGene]
    # Replicate guard (only set by /de/compare); additive, all optional.
    replicate_key: str | None = None
    n_donors_a: int | None = None
    n_donors_b: int | None = None
    # The column whose values n_donors_* count: the replicate column (which may be a
    # sample column), or the person column its samples nest in (pseudobulk).
    n_donors_column: str | None = None
    top_donor_share_a: float | None = None
    top_donor_share_b: float | None = None
    underreplicated: bool = False
    # The test: wilcoxon | t-test | logreg (cell-level) | pseudobulk.
    method: str = "wilcoxon"
    # Pseudobulk only (method="pseudobulk"); additive, all optional.
    n_samples_a: int | None = None
    n_samples_b: int | None = None
    n_genes_tested: int | None = None
    design: str | None = None
    counts_source: str | None = None
    dropped_samples: list[str] = []
    # deseq2 | voom | voombygroup | edger_ql, the RUV factors used, each group's voom trend
    # and variance (flag: suggest voomByGroup), and the RUV factors against the
    # samples' covariates (core/pseudobulk.py).
    pb_method: str | None = None
    ruv_k: int | None = None
    heteroscedasticity: dict | None = None
    ruv: dict | None = None
    # Pseudobulk: the covariates in the design, those left out (and why), and design
    # cautions: replicates nested in donors, a side with under 3 donors (core/replicates.py).
    covariates: list[str] = []
    covariate_notes: list[str] = []
    # Pseudobulk: each numeric covariate read from text, with its unit and the number each
    # text value was read as (first pseudobulk.READING_ROWS by number, of n_values).
    numeric_readings: dict[str, NumericReading] = {}
    replicate_warnings: list[str] = []
    # /de/compare: the two sides are also different batches (core/confounding.py).
    confounding: dict | None = None
    # Cell-level: genes whose |log2FC| comes from scanpy's 1e-9 pseudocount (absent on a side).
    fold_change_note: str | None = None
    # Pseudobulk: genes at adjusted p < 0.05, the smallest adjusted p, nominal hits vs
    # chance, and a note when none is significant (core/pseudobulk.py significance).
    significance: dict | None = None
    # /de/compare, cell-level: a technology or batch value on one side only, holding a
    # fair share of its cells (core/confounding.py one_sided_levels).
    technology_warnings: list[str] = []
    # /de/compare: the two sides' samples differ in sex (core/sex_check.py compare_sides).
    sex: dict | None = None
    # /de/compare: the two sides' cluster/state composition (core/de_composition.py).
    composition: DEComposition | None = None
    # Names this result for a follow-up such as GSEA (core/de_results.py), which
    # could not take every gene back within the request size cap.
    result_id: str | None = None
    # Wilcoxon: the detection cut-off applied (None when there is none: scaled
    # expression, or pseudobulk), the genes it left out (n_genes_tested above
    # counts the rest), and every gene's larger detection fraction of the two
    # sides as a histogram (core/de_prefilter.py HIST_BINS).
    min_pct: float | None = None
    n_genes_skipped: int | None = None
    detection: list[int] | None = None
    # The two sides' RNA content; None when the dataset holds no raw counts.
    transcriptome_size: TranscriptomeSize | None = None
    # Genes of ``genes`` that follow sex itself (XIST, Y-chromosome genes;
    # core/sex_check.py SEX_LINKED_GENES), filled from ``genes`` on every response.
    sex_linked: list[str] = []
    # The proteins were tested, not the genes (``protein`` CLR, or ``protein_counts``).
    layer: str | None = None
    # Pseudobulk: the genes each filter left out (low counts, gene cap, no fit) and the
    # rule, and for the request's ``genes`` whether each was tested and why not.
    gene_filter: dict | None = None
    asked_genes: list[dict] | None = None
    # ``/de/trend``: a linear trend over ordered levels (core/pseudobulk.py pseudobulk_trend):
    # {"levels", "scores", "n_samples", "n_cells" (per level, in order), "paired", "effect"}.
    # The genes' logfoldchange is then the log2 change per level step. With a bend tested,
    # also "test" ("linear+quadratic"), "bend_effect" and "n_bend_peak" / "n_bend_dip" (bend
    # FDR < 0.05), and ``bend`` holds each tested gene's bend, in the order of ``genes``.
    trend: dict | None = None
    bend: list[DEBendGene] | None = None

    @model_validator(mode="after")
    def _flag_sex_linked(self):
        if not self.sex_linked:
            from scview.core.sex_check import sex_linked

            self.sex_linked = sex_linked(g.gene for g in self.genes)
        return self


def _sex_linked(adata, genes) -> list[str]:
    """``DEResponse.sex_linked`` when the gene names may not be symbols (Ensembl ids
    with symbols in var): the response's own check reads names only."""
    from scview.core import sex_check

    try:
        ids = sex_check.sex_linked_ids(adata)
    except Exception:  # pragma: no cover - a flag, never the reason DE fails
        return []
    return sex_check.sex_linked((g.gene for g in genes), ids) if ids else []


class DEMethodSummary(BaseModel):
    method: str
    label: str  # e.g. "Welch t-test"
    stat_label: str  # what its statistic is: z-score, t statistic, coefficient
    has_pvalues: bool
    n_significant: int | None  # adjusted p <= 0.05; None without p-values
    seconds: float


class DEMethodPair(BaseModel):
    """Two tests' agreement: Jaccard of their top-N genes higher in A (``up``)
    and higher in B (``down``), and the Spearman correlation of the statistics."""

    a: str
    b: str
    jaccard_up: float | None
    shared_up: int
    jaccard_down: float | None
    shared_down: int
    spearman: float | None


class DEMethodUnique(BaseModel):
    """A gene in one test's top N on a side and no other test's: each test's
    rank of it on that side (1 = top)."""

    gene: str
    method: str
    side: Literal["up", "down"]
    ranks: dict[str, int | None]


class DEMethodsResponse(BaseModel):
    n_selected: int
    n_rest: int
    label: str
    top_n: int
    methods: list[DEMethodSummary]
    pairs: list[DEMethodPair]
    unique: list[DEMethodUnique]
    # Tests asked about that cannot run here, with the reason (MAST: R only).
    unavailable: dict[str, str]
    # The prefilter every test ran behind (as in DEResponse).
    min_pct: float | None = None
    n_genes_tested: int
    n_genes_skipped: int | None = None


def _detect_replicate_key(obs, exclude: set[str], mask_a=None, mask_b=None) -> str | None:
    """The most donor-like obs column (not one used to split/scope); with the two
    groups' masks, one with at least 2 donors in each group (core/replicates.py)."""
    candidates = donor_candidates(obs, exclude)
    groups = [mask_a, mask_b] if mask_a is not None and mask_b is not None else []
    return pick_donor(obs, candidates, groups)


def _donor_stats(donors) -> tuple[int, float]:
    """(number of distinct donors, share of cells held by the largest donor)."""
    counts = donors.value_counts(dropna=True)
    total = int(counts.sum())
    if total == 0:
        return 0, 0.0
    return int((counts > 0).sum()), float(counts.max()) / total


def _sex_difference(obs, body: _CompareScope, mask_a, mask_b, dataset_id: str,
                    cell_level: bool = False) -> dict | None:
    """The sides' samples differ in sex (core/sex_check.py), judged on the replicate
    column: sex from the metadata column, else a sex check already run; no check
    otherwise (the expression call is never run here). ``cell_level``: when the
    samples balance, also the share of each side's CELLS from female samples (a
    cell-level test weighs donors by their cells). Never fails the DE."""
    from scview.core import sex_check

    try:
        key = body.replicate_key or _detect_replicate_key(
            obs, {c for c in (body.split_by, body.within_column) if c}, mask_a, mask_b)
        if not key or key not in obs.columns:
            return None
        if sex_check.compares_sex(obs, body.split_by, (body.group_a, body.group_b)):
            return None  # the comparison IS sex: "every difference is also a sex difference" says nothing
        known = sex_check.sample_sexes(obs, key, dataset_id)
        if known is None:
            return None
        sides = (key, mask_a, mask_b, str(body.group_a), str(body.group_b), *known)
        found = sex_check.compare_sides(obs, *sides)
        if cell_level and (found is None or found["kind"] == "unequal"):
            # a cell-level test weighs donors by their cells: the cells' sex mix says more
            found = sex_check.compare_cell_shares(obs, *sides) or found
        return found
    except Exception as e:  # noqa: BLE001 — a caution, never a reason for the DE to fail
        logger.warning("Sex check of a DE comparison failed: %s", e)
        return None


def _sex_adjusted(sex: dict, obs, body: _CompareScope) -> dict:
    """A pseudobulk design with the sex column as a covariate estimates sex apart from the
    condition: say so instead of warning that sex-linked genes will top the list."""
    from scview.core import sex_check

    meta = sex_check.sex_metadata_column(obs)
    if not meta or meta not in (getattr(body, "covariates", None) or []):
        return sex
    msg = str(sex.get("message", ""))
    cut = msg.find("): ")  # the sides' make-up and its source end at the first "): "
    head = msg[:cut + 1] if cut >= 0 else msg.rstrip(".")
    return {**sex, "adjusted": True, "message": (
        f"{head}; '{meta}' is a covariate in this design, so sex-linked genes are adjusted for. "
        "Where one side holds a single sex, the sex effect is estimated from the other side "
        "only: read XIST and Y-chromosome genes with care.")}


def _one_sided(obs, body: _CompareScope, mask_a, mask_b, key: str | None, extra,
               what: str = "de", covariates: Sequence[str] = ()) -> list[str]:
    """The test's technology / batch cautions (core/confounding.py technology_warnings): a
    technology that lines up with the sides, then values found on one side only; a
    confounded batch is already ``confounding``. ``what`` "pseudobulk" for the donor test."""
    try:
        return technology_warnings(
            obs, {str(body.group_a): mask_a, str(body.group_b): mask_b},
            skip=[c for c in (body.split_by, body.within_column) if c], sample_key=key, extra=extra,
            what=what, covariates=covariates)
    except Exception as e:  # noqa: BLE001 - a caution, never the reason DE fails
        logger.warning("Technology check of a DE comparison failed: %s", e)
        return []


def _replicate_guard(obs, mask_a, mask_b, key: str | None) -> dict:
    if not key:
        return {"replicate_key": None, "underreplicated": False}
    col = obs[key].astype(str).where(obs[key].notna())
    na, sa = _donor_stats(col[mask_a])
    nb, sb = _donor_stats(col[mask_b])
    under = na < 2 or nb < 2 or sa > 0.5 or sb > 0.5
    return {
        "replicate_key": key,
        "n_donors_a": na,
        "n_donors_b": nb,
        "n_donors_column": key,
        "top_donor_share_a": round(sa, 4),
        "top_donor_share_b": round(sb, 4),
        "underreplicated": bool(under),
    }


@dataclass
class _CellTest:
    genes: list[DEGene]
    prefilter: de_prefilter.Prefilter
    method: str = "wilcoxon"

    def fields(self) -> dict:
        """The response's prefilter fields."""
        pre = self.prefilter
        return {"min_pct": pre.min_pct, "n_genes_tested": pre.n_tested,
                "n_genes_skipped": pre.n_skipped, "detection": pre.histogram or None,
                "method": self.method,
                "fold_change_note": de_methods.one_sided_note(g.logfoldchange for g in self.genes)}


def _uses_raw(adata) -> bool:
    """Whether a cell-level test reads .raw. Log-normalised expression, never counts:
    an unprocessed upload can hold counts in .raw beside a log-normalised X, or counts
    alone, and the fold change is taken of whatever is tested (Kang: ISG15 log2FC 184
    on counts)."""
    from scview.core.pipeline import looks_like_counts

    return adata.raw is not None and not looks_like_counts(adata.raw.X)


def _protein_matrix(adata, layer: str):
    """The protein modality's matrix (cells x proteins, float32) and its names, for
    ``layer`` protein (CLR: log1p of each count over the cell's geometric mean, so the
    fold change is taken as of log1p values) or protein_counts; 422 without proteins."""
    import numpy as np
    import pandas as pd

    from scview.core import protein

    key = protein.CLR_KEY if layer == "protein" else protein.COUNTS_KEY
    frame = adata.obsm.get(key) if protein.has_protein(adata) else None
    if not isinstance(frame, pd.DataFrame) or frame.shape[1] == 0:
        raise HTTPException(status_code=422, detail=(
            f"This dataset has no {'protein' if layer == 'protein' else 'protein count'} values "
            "(CITE-seq antibodies): the protein layers test those."))
    return frame.to_numpy(dtype=np.float32), pd.Index([str(c) for c in frame.columns])


def _prepare(adata, mask_a, mask_b, min_pct: float = 0.0, layer: str | None = None):
    """The AnnData a cell-level test runs on: the ``mask_a`` cells (group
    "selection") and the ``mask_b`` cells ("rest") of ``adata``, log-normalised,
    over the genes detected in at least ``min_pct`` of either side's cells (every
    gene at 0); and that prefilter. ``layer`` (protein, protein_counts): the
    CITE-seq proteins instead of the genes (``_protein_matrix``).

    ``adata`` is read, never changed, and never copied whole: only the tested
    matrix's rows are taken (and normalised when they are counts), from the file
    for a backed dataset. A whole-object copy took +2.4 GB per request on Kang (X,
    layers, .raw, obsm, obsp), enough to get a backend with a few GB killed."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scanpy as sc

    from scview.core.pipeline import looks_like_counts

    keep = mask_a | mask_b
    if layer:
        use_raw = False
        M, names = _protein_matrix(adata, layer)
        log1p = None  # CLR is log1p (natural); counts are normalised below
    else:
        use_raw = _uses_raw(adata)
        # Every gene of the tested matrix: .raw can hold more genes than X (an HVG
        # subset), and testing only X's width kept the up-regulated genes alone.
        M = adata.raw.X if use_raw else adata.X
        names = adata.raw.var_names if use_raw else adata.var_names
        log1p = adata.uns["log1p"] if "log1p" in adata.uns else None
    if working_copy.on_disk(M):
        rows = working_copy.read_rows(M, keep)
    else:
        rows = M if keep.all() else M[np.flatnonzero(keep)]
    mask_a = mask_a[keep]
    if not use_raw and looks_like_counts(rows):
        tmp = ad.AnnData(X=rows.copy() if rows is M else rows)  # never normalise the dataset's own X
        sc.pp.normalize_total(tmp, target_sum=1e4)
        sc.pp.log1p(tmp)
        rows, log1p = tmp.X, tmp.uns["log1p"]
    pre = de_prefilter.prefilter(rows, mask_a, min_pct)
    if not pre.keep.any():
        raise HTTPException(
            status_code=400,
            detail=(f"No gene is detected in {min_pct * 100:g}% or more of the cells of "
                    "either group; lower the minimum detection."),
        )
    # Every gene's column as it is; the tests read the prefilter's genes through
    # de_methods.TESTED. Cutting them out copied the tested matrix (+1.4 GiB at 100k cells).
    test = ad.AnnData(
        X=rows,
        obs=pd.DataFrame(
            {"_de_group": pd.Categorical(np.where(mask_a, "selection", "rest"),
                                         categories=["rest", "selection"])},
            index=pd.RangeIndex(len(mask_a)).astype(str),
        ),
        var=pd.DataFrame({de_methods.TESTED: pre.keep}, index=names),
        # The log base scanpy undoes to take the fold change.
        uns={"log1p": log1p} if log1p is not None else {},
    )
    return test, pre


def _run_method(test, method: str, dataset_id: str) -> de_methods.MethodResult:
    try:
        return de_methods.run(test, method)
    except Exception as exc:
        logger.error("DE (%s) failed for %s: %s", method, dataset_id, exc)
        raise HTTPException(status_code=500, detail=f"DE computation failed: {exc!s}")


def _de_genes(res: de_methods.MethodResult) -> list[DEGene]:
    """The response rows, highest statistic first. A gene without a finite fold
    change (or p-value, for a test that gives one) is dropped: zero variance."""
    import numpy as np

    order = np.argsort(-np.nan_to_num(res.scores, nan=-np.inf), kind="stable")
    genes: list[DEGene] = []
    for i in order:
        lf = float(res.logfoldchanges[i])
        z = float(res.scores[i])
        if res.pvals is None:
            if not (np.isfinite(lf) and np.isfinite(z)):
                continue
            p = pa = None
        else:
            p, pa = float(res.pvals[i]), float(res.pvals_adj[i])
            if not (np.isfinite(lf) and np.isfinite(p) and np.isfinite(pa)):
                continue
        genes.append(DEGene(gene=str(res.genes[i]), logfoldchange=lf, pval=p, pval_adj=pa,
                            stat=z if np.isfinite(z) else None))
    return genes


def _cell_test(work, mask_a, mask_b, dataset_id: str, min_pct: float = 0.0,
               method: str = "wilcoxon", layer: str | None = None) -> _CellTest:
    """``method`` DE of the ``mask_a`` cells against the ``mask_b`` cells of
    ``work`` over the genes the prefilter keeps (``_prepare``)."""
    test, pre = _prepare(work, mask_a, mask_b, min_pct, layer)
    return _CellTest(_de_genes(_run_method(test, method, dataset_id)), pre, method)


def _methods(work, mask_a, mask_b, dataset_id: str, min_pct: float, top_n: int) -> dict:
    """Every cell-level test on the same prefiltered genes, and their agreement."""
    test, pre = _prepare(work, mask_a, mask_b, min_pct)
    results = [_run_method(test, m, dataset_id) for m in de_methods.METHODS]
    agree = de_methods.agreement(results, top_n)
    summaries = []
    for r in results:
        sig = None
        if r.pvals_adj is not None:
            sig = int((r.pvals_adj <= 0.05).sum())
        summaries.append(DEMethodSummary(
            method=r.method, label=de_methods.LABELS[r.method],
            stat_label=de_methods.STAT_LABELS[r.method],
            has_pvalues=de_methods.HAS_PVALUES[r.method], n_significant=sig,
            seconds=round(r.seconds, 2),
        ))
    return {
        "methods": summaries, "unavailable": de_methods.UNAVAILABLE,
        "min_pct": pre.min_pct, "n_genes_tested": pre.n_tested,
        "n_genes_skipped": pre.n_skipped, **agree,
    }


def _test_bytes(adaptor, keep, logreg: bool = False) -> int:
    """Memory a cell-level test needs: the tested matrix's ``keep`` rows and the test on
    them, from the file header of a backed dataset (``preflight.de_read_need``), from the
    matrix itself in memory (``preflight.de_memory_need``: an unguarded test on 38k of
    125k PBMCs got the backend killed); 0 when there is no estimate."""
    try:
        adata = adaptor.adata
        if not getattr(adata, "isbacked", False):
            if not memory_budget.read_budget().limited:
                return 0  # no container limit: nothing is checked (DatasetManager.reserve)
            from scview.core.pipeline import looks_like_counts

            use_raw = _uses_raw(adata)
            M = adata.raw.X if use_raw else adata.X
            return preflight.de_memory_need(M, keep, logreg,
                                            counts=not use_raw and looks_like_counts(M))
        h = preflight.read_header(adaptor.h5ad_path, "h5ad")
        return preflight.de_read_need(h.matrix("raw/X" if _uses_raw(adata) else "X"), int(keep.sum()), logreg)
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # noqa: BLE001 - never block a test on the estimate itself
        logger.warning("No DE estimate for %s: %s", adaptor.h5ad_path, e)
        return 0


def _counts_cells(adata, keep):
    """The ``keep`` cells of backed ``adata`` in memory, with only the matrix pseudobulk
    and the transcriptome-size check will sum: layers['counts'] are in memory already,
    .raw and X are read from the file, each only when an earlier place holds no counts
    for it (``pseudobulk.raw_counts``, ``normalization.counts_all_genes``). The same
    choice as on all three, and the file stays open for other readers."""
    import anndata as ad
    import numpy as np

    from scview.core.pipeline import looks_like_counts

    idx = np.flatnonzero(keep)
    layers = {"counts": adata.layers["counts"][idx]} if "counts" in adata.layers else {}
    in_layer = bool(layers) and looks_like_counts(layers["counts"])
    raw = adata.raw
    raw_x = None
    if raw is not None and (not in_layer or (raw.n_vars > adata.n_vars and looks_like_counts(raw.X))):
        raw_x = working_copy.read_rows(raw.X, keep)
    covered = (raw_x is not None and looks_like_counts(raw_x)
               and not len(adata.var_names.difference(raw.var_names)))
    X = working_copy.read_rows(adata.X, keep) if not (in_layer or covered) else None
    sub = ad.AnnData(X=X, obs=adata.obs.iloc[idx].copy(), var=adata.var, layers=layers)
    if raw_x is not None:
        sub.raw = ad.AnnData(X=raw_x, obs=sub.obs[[]], var=raw.var)
    return sub


# float64 samples x genes matrices pseudobulk's test holds at once (sums, CPM, logs,
# weights, fits): 10 fits 0.46-0.57 GiB measured on 212 x 17,631 with the rest of the estimate.
PB_STREAM_TEST_COPIES = 10
# Added to the streamed estimate: PSC liver opened backed, counts by rows (185.3M values),
# 71,397 cells rose 316-341 MiB for 300 said (0.88); 64 MiB more gives 364
# (research/v097/est-refit/notes.md section 4.3).
PB_STREAM_EXTRA = 64 * preflight.MiB


def _streamed_counts(adata):
    """The counts matrix pseudobulk sums (``pseudobulk.raw_counts``) when ``adata`` is backed
    and that matrix is on disk by rows: then it is summed in spans of rows
    (``pseudobulk.sum_rows``), never read in. Reading the compared cells first held them
    all: 537,452 of 709,372 cells rose 22.8 GB (killed at 16 GB) where summing in spans rose
    0.8 GB, same result. None otherwise (in memory, a layer read with the dataset, a CSC on
    disk, whose rows read all of it: ``_counts_cells``)."""
    from scview.core import sparse_sums
    from scview.core.pseudobulk import PseudobulkError, _in_memory, raw_counts

    if not getattr(adata, "isbacked", False):
        return None
    try:
        M, _, source = raw_counts(adata)
    except PseudobulkError:
        return None
    if _in_memory(M) or sparse_sums.csc_on_disk(M):
        return None
    return {".raw": "raw/X", "X": "X"}.get(source)


def _counts_bytes(adaptor, keep, key: str = "") -> int:
    """Memory pseudobulk takes: on a backed dataset, summing counts on disk by rows in spans,
    or ``_counts_cells``'s copy of a counts layer and reads from the file
    (``preflight.pseudobulk_read_need``; the choice judged on the first rows); in memory,
    pseudobulk's copy of the ``keep`` cells' counts and their sums
    (``preflight.pseudobulk_memory_need``); 0 when there is no estimate."""
    from scview.core.pipeline import looks_like_counts

    try:
        adata = adaptor.adata
        if getattr(adaptor, "is_large", False):
            # One span of the counts file as read and as CSR, and the sums twice while a
            # span is added (pseudobulk.sum_rows): (donor, side) samples x genes, float64.
            from scview.core.pseudobulk import MAX_SAMPLES

            donors = adata.obs[key].where(keep).nunique() if key in adata.obs else MAX_SAMPLES
            n_samples = min(MAX_SAMPLES, 2 * int(donors))
            return int(2 * large_mode.MAX_READ_BYTES + 2 * n_samples * adata.n_vars * 12)
        if not getattr(adata, "isbacked", False):
            if not memory_budget.read_budget().limited:
                return 0  # no container limit: nothing is checked (DatasetManager.reserve)
            from scview.core.pseudobulk import PseudobulkError, raw_counts

            try:
                M = raw_counts(adata)[0]
            except PseudobulkError:  # said by the test itself
                return 0
            return preflight.pseudobulk_memory_need(M, keep)
        where = _streamed_counts(adata)
        if where is not None:
            # One span of rows as read and as CSR; per (donor, side) sample and gene, the sums
            # twice while a span is added and the test's float64 matrices; per cell, the masks,
            # codes and donor labels; the first test's imports. Measured 2026-12-09 on 537,452
            # of 709,372 cells (212 samples x 17,631 genes): rise 0.57 GiB first call, 0.46 next;
            # this gives 0.62.
            from scview.core.pseudobulk import MAX_SAMPLES, SUM_ROW_BLOCK

            donors = adata.obs[key].where(keep).nunique() if key in adata.obs else MAX_SAMPLES
            n_samples = min(MAX_SAMPLES, 2 * int(donors))
            span = working_copy.rows_bytes(adaptor, [where], SUM_ROW_BLOCK)
            per_sample_gene = 2 * 12 + PB_STREAM_TEST_COPIES * 8
            return int(2 * span + n_samples * adata.n_vars * per_sample_gene + adata.n_obs * 24
                       + preflight.DE_FIXED + PB_STREAM_EXTRA)
        raw = adata.raw
        layer = adata.layers["counts"] if "counts" in adata.layers else None
        in_layer = layer is not None and looks_like_counts(layer)
        raw_counts = raw is not None and looks_like_counts(raw.X)
        wheres = []
        if raw is not None and (not in_layer or (raw.n_vars > adata.n_vars and raw_counts)):
            wheres.append("raw/X")
        if not in_layer and not (raw_counts and not len(adata.var_names.difference(raw.var_names))):
            wheres.append("X")
        h = preflight.read_header(adaptor.h5ad_path, "h5ad")
        # A layer is read with the dataset (in memory): its rows are copied out, as in memory.
        in_memory = in_layer and not working_copy.on_disk(layer)
        if in_layer and not in_memory:
            wheres.insert(0, "layers/counts")
        return preflight.pseudobulk_read_need([h.matrix(w) for w in wheres], keep,
                                              layer if in_memory else None)
    except preflight.HeaderBusy:  # the file is being saved: no estimate is not a 0 estimate
        raise
    except Exception as e:  # noqa: BLE001 - never block a test on the estimate itself
        logger.warning("No pseudobulk estimate for %s: %s", adaptor.h5ad_path, e)
        return 0


def _what(dm: DatasetManager, dataset_id: str, need: int, what: str = "Differential expression") -> str:
    """The refusal's subject, naming the dataset (read only when there is a read to refuse)."""
    return f"{what} on {dm.dataset_name(dataset_id)}" if need else what


def _remember(dataset_id: str, res: _CellTest, comparison: dict, adaptor=None) -> str:
    return de_results.remember(dataset_id, res.genes, method=res.method,
                               min_pct=res.prefilter.min_pct, n_skipped=res.prefilter.n_skipped,
                               comparison={**comparison, "min_pct": res.prefilter.min_pct}, adaptor=adaptor)


def _compared(body: _CompareScope, n_a: int, n_b: int, replicate_key: str | None) -> dict:
    """What a between-groups result compared, for its label (core/de_results.py)."""
    scoped = bool(body.within_column) and body.within_value is not None
    return {"mode": "groups", "column": body.split_by, "group_a": body.group_a,
            "group_b": body.group_b, "within_column": body.within_column if scoped else None,
            "within_value": body.within_value if scoped else None,
            "replicate_key": replicate_key, "n_a": n_a, "n_b": n_b}


def _selection_mask(adata, indices: list[int]):
    """The selected cells as a mask; 400 when either side is too small."""
    import numpy as np

    n = int(adata.n_obs)
    idx = sorted({int(i) for i in indices if 0 <= int(i) < n})
    if len(idx) < _MIN_GROUP:
        raise HTTPException(
            status_code=400,
            detail=f"Select at least {_MIN_GROUP} cells (got {len(idx)}).",
        )
    if n - len(idx) < _MIN_GROUP:
        raise HTTPException(
            status_code=400,
            detail="The selection covers (almost) all cells; nothing to compare against.",
        )
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return mask


# Why DE is not run on a large dataset yet (core/large_mode.py).
_DE_WHY = "it reads the compared cells' values for every gene into memory"


@router.post("/datasets/{dataset_id}/de", response_model=DEResponse)
async def differential_expression(
    dataset_id: str,
    body: DERequest,
    dm: DatasetManager = Depends(get_dataset_manager),
) -> DEResponse:
    """One-vs-rest cell-level DE (``method``, Wilcoxon by default) for the
    selected cells, over the genes detected in at least ``min_pct`` of either
    side's cells (for a volcano)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    large_mode.check(adaptor, "Differential expression", _DE_WHY)

    adata = adaptor.adata
    mask = _selection_mask(adata, body.cells(int(adata.n_obs)))
    n_sel = int(mask.sum())

    def _run() -> tuple[_CellTest, dict | None]:
        size = None if body.layer else transcriptome_size.check(adata, mask, ~mask)
        return _cell_test(adata, mask, ~mask, dataset_id, body.min_pct, body.method, body.layer), size

    # Seconds on a large dataset: in a worker thread, so the server keeps answering.
    need = 0 if body.layer else await asyncio.to_thread(_test_bytes, adaptor, mask | ~mask,
                                                        body.method == "logreg")
    async with working_copy.reading(dm, dataset_id, need, _what(dm, dataset_id, need)) as held:
        res, size = await held.run(_run)
    # "cells" names exactly which cells, so the co-pilot can cite this result for
    # the same selection (core/selection_facts.py).
    compared = {"mode": "selection", "label": body.label, "n_a": n_sel,
                "n_b": int(adata.n_obs) - n_sel,
                "cells": selection_facts.selection_hash(mask.nonzero()[0], int(adata.n_obs)),
                **({"layer": body.layer} if body.layer else {})}
    return DEResponse(n_selected=n_sel, n_rest=int(adata.n_obs) - n_sel, label=body.label,
                      genes=res.genes, result_id=_remember(dataset_id, res, compared, adaptor),
                      transcriptome_size=size,
                      sex_linked=[] if body.layer else _sex_linked(adata, res.genes),
                      layer=body.layer, **res.fields())


@router.post("/datasets/{dataset_id}/de/methods", response_model=DEMethodsResponse)
async def differential_expression_methods(
    dataset_id: str,
    body: DEMethodsRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
) -> DEMethodsResponse:
    """The selection vs the rest under every cell-level test (Wilcoxon, Welch
    t-test, logistic regression) on the same genes, and how far they agree."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    large_mode.check(adaptor, "Differential expression", _DE_WHY)
    adata = adaptor.adata
    mask = _selection_mask(adata, body.cells(int(adata.n_obs)))
    n_sel = int(mask.sum())

    def _run() -> dict:
        return _methods(adata, mask, ~mask, dataset_id, body.min_pct, body.top_n)

    need = await asyncio.to_thread(_test_bytes, adaptor, mask | ~mask, True)
    async with working_copy.reading(dm, dataset_id, need, _what(dm, dataset_id, need)) as held:
        out = await held.run(_run)
    return DEMethodsResponse(n_selected=n_sel, n_rest=int(adata.n_obs) - n_sel,
                             label=body.label, **out)


def _scope_masks(adata, body: _CompareScope, *extra: str | None):
    """Group A's and group B's cells (within the scope); 404 for an unknown
    column (``extra`` ones too), 400 when the groups are the same."""
    import numpy as np

    obs = adata.obs
    for col in (body.split_by, body.within_column, body.replicate_key, *extra):
        if col and col not in obs.columns:
            raise HTTPException(status_code=404, detail=f"Column '{col}' not found.")
    if body.group_a == body.group_b:
        raise HTTPException(status_code=400, detail="Pick two different groups to compare.")

    split = obs[body.split_by].astype(str).to_numpy()
    within = np.ones(adata.n_obs, dtype=bool)
    if body.within_column and body.within_value is not None:
        within = obs[body.within_column].astype(str).isin(body.within_values()).to_numpy()
    return within & (split == body.group_a), within & (split == body.group_b)


def _unknown_values(obs, body: _CompareScope) -> None:
    """400 for a group, or a subgroup value, that its column does not have: said as such, with
    the closest values. QA round 12: ``group_b "OPC"`` (the label is "oligodendrocyte
    precursor cell") answered "Each group needs at least 3 cells (astrocyte: 67750, OPC: 0)"."""
    from scview.core import column_values

    asked = [(body.split_by, [body.group_a, body.group_b])]
    if body.within_column and body.within_values():
        asked.append((body.within_column, body.within_values()))
    for column, wanted in asked:
        values = column_values.present(obs[column])
        have = set(values)
        missing = next((v for v in wanted if v not in have), None)
        if missing is not None:
            raise HTTPException(status_code=400, detail=column_values.missing_value(missing, column, values))


def _compare_masks(adata, body: _CompareScope, *extra: str | None):
    """``_scope_masks``, and 400 when a group is not a value of its column or is too small."""
    mask_a, mask_b = _scope_masks(adata, body, *extra)
    _unknown_values(adata.obs, body)
    n_a, n_b = int(mask_a.sum()), int(mask_b.sum())
    if min(n_a, n_b) < _MIN_GROUP:
        scope = f" within {body.within_text()}" if body.within_column else ""
        raise HTTPException(
            status_code=400,
            detail=(f"Each group needs at least {_MIN_GROUP} cells{scope} "
                    f"({body.group_a}: {n_a}, {body.group_b}: {n_b})."),
        )
    return mask_a, mask_b


def _compare_label(body: _CompareScope) -> str:
    return body.group_a + (f" ({body.within_text()})" if body.within_column else "")


def _composition(adata, body: _CompareScope, mask_a, mask_b, column: str | None) -> DEComposition:
    """The two sides' composition by ``column`` (the active clustering when None)."""
    res = de_composition.for_comparison(
        adata.obs, mask_a, mask_b, body.group_a, body.group_b, split_by=body.split_by,
        column=column, default=de_composition.default_column(adata),
        within_column=body.within_column if body.within_value is not None else None,
        within_value=body.within_text(),
    )
    return DEComposition(**res)


@router.get("/datasets/{dataset_id}/de/composition", response_model=DEComposition)
async def differential_expression_composition(
    dataset_id: str,
    split_by: str,
    group_a: str,
    group_b: str,
    within_column: str | None = None,
    within_value: list[str] | None = Query(default=None, description="One subgroup value, or several (repeat it)"),
    column: str | None = Query(default=None, description="Label column; default the active clustering"),
    dm: DatasetManager = Depends(get_dataset_manager),
) -> DEComposition:
    """Each side's share of every cluster/state among the cells a ``/de/compare``
    of these groups would test, before it is run. Obs only (milliseconds), so
    on the event loop; a group with no cells gets a note, not a 400."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    scope = _CompareScope(split_by=split_by, group_a=group_a, group_b=group_b,
                          within_column=within_column or None, within_value=within_value)
    mask_a, mask_b = _scope_masks(adaptor.adata, scope, column)
    return _composition(adaptor.adata, scope, mask_a, mask_b, column or None)


@router.post("/datasets/{dataset_id}/de/compare", response_model=DEResponse)
async def differential_expression_compare(
    dataset_id: str,
    body: DECompareRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
) -> DEResponse:
    """Cell-level DE (``method``, Wilcoxon by default) or pseudobulk between two
    groups of an obs column (A vs B), optionally restricted to one subgroup —
    the cross-dataset / cross-condition comparison for a joint dataset.
    ``n_selected``/``n_rest`` are the A/B cell counts."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if body.method != "pseudobulk":  # pseudobulk sums the counts file in blocks of cells
        large_mode.check(adaptor, "Cell-level differential expression", _DE_WHY)

    adata = adaptor.adata
    obs = adata.obs
    mask_a, mask_b = _compare_masks(adata, body, body.composition_by)
    n_a, n_b = int(mask_a.sum()), int(mask_b.sum())

    # The two sides being different batches (datasets, libraries, runs): the
    # result then mixes the batch effect with any biological one.
    # The batch-correction key counts unless it is the compared column itself:
    # Harmony changes the embedding, not the expression this test runs on.
    batch_key = recorded_batch_key(adata)
    extra = [batch_key] if batch_key and batch_key != body.split_by else []
    hit = for_comparison(obs, body.split_by, mask_a | mask_b, extra)
    confounding = hit.to_dict() if hit else None
    # The two sides' cluster mix: a shift makes the DE partly a composition test.
    composition = _composition(adata, body, mask_a, mask_b, body.composition_by)
    sex = _sex_difference(obs, body, mask_a, mask_b, dataset_id, cell_level=body.method != "pseudobulk")
    if sex and body.method == "pseudobulk":
        sex = _sex_adjusted(sex, obs, body)

    if body.method == "pseudobulk" and body.layer:
        raise HTTPException(status_code=422, detail=(
            "Pseudobulk sums each donor's gene counts: test the proteins cell-level (Wilcoxon, "
            "t-test or logreg), or per donor with the per-donor values."))
    if body.method == "pseudobulk":
        # Minutes on a large dataset: said in /activity, and by a close refused meanwhile
        # (QA round 12: "a request is reading it").
        with activity_registry.computing(dataset_id, "pseudobulk_de"):
            resp = await _pseudobulk_compare(adata, body, mask_a, mask_b, dataset_id, adaptor, dm)
        resp.confounding = confounding
        resp.technology_warnings = await asyncio.to_thread(  # reads obs columns: off the loop
            _one_sided, obs, body, mask_a, mask_b, resp.replicate_key, extra, "pseudobulk", resp.covariates)
        resp.composition = composition
        resp.sex = sex
        return resp

    def _run() -> tuple[_CellTest, dict | None]:
        size = None if body.layer else transcriptome_size.check(adata, mask_a, mask_b)
        res = _cell_test(adata, mask_a, mask_b, dataset_id, body.min_pct, body.method, body.layer)
        return res, size

    need = 0 if body.layer else await asyncio.to_thread(_test_bytes, adaptor, mask_a | mask_b,
                                                        body.method == "logreg")
    with activity_registry.computing(dataset_id, "de_compare"):
        async with working_copy.reading(dm, dataset_id, need, _what(dm, dataset_id, need)) as held:
            res, size = await held.run(_run)
    key = body.replicate_key or _detect_replicate_key(
        obs, {c for c in (body.split_by, body.within_column) if c}, mask_a, mask_b
    )
    guard = _replicate_guard(obs, mask_a, mask_b, key)
    tech = await asyncio.to_thread(_one_sided, obs, body, mask_a, mask_b, key, extra)
    compared = {**_compared(body, n_a, n_b, key), **({"layer": body.layer} if body.layer else {})}
    result_id = _remember(dataset_id, res, compared, adaptor)
    return DEResponse(n_selected=n_a, n_rest=n_b, label=_compare_label(body), genes=res.genes,
                      result_id=result_id, transcriptome_size=size, confounding=confounding,
                      composition=composition, sex=None if body.layer else sex,
                      sex_linked=[] if body.layer else _sex_linked(adata, res.genes),
                      technology_warnings=tech, layer=body.layer, **guard, **res.fields())


@router.post("/datasets/{dataset_id}/de/compare/methods", response_model=DEMethodsResponse)
async def differential_expression_compare_methods(
    dataset_id: str,
    body: DECompareMethodsRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
) -> DEMethodsResponse:
    """A vs B (as ``/de/compare``) under every cell-level test on the same
    genes, and how far they agree."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    large_mode.check(adaptor, "Differential expression", _DE_WHY)
    adata = adaptor.adata
    mask_a, mask_b = _compare_masks(adata, body)

    def _run() -> dict:
        return _methods(adata, mask_a, mask_b, dataset_id, body.min_pct, body.top_n)

    need = await asyncio.to_thread(_test_bytes, adaptor, mask_a | mask_b, True)
    async with working_copy.reading(dm, dataset_id, need, _what(dm, dataset_id, need)) as held:
        out = await held.run(_run)
    return DEMethodsResponse(n_selected=int(mask_a.sum()), n_rest=int(mask_b.sum()),
                             label=_compare_label(body), **out)


def _tested_sizes(donors, mask_a, mask_b) -> dict[str, int]:
    """Each donor's cells in the samples pseudobulk DE tested: its (donor, side) samples with
    at least ``pseudobulk.MIN_CELLS_PER_SAMPLE`` cells, the rest left out by the test itself.
    QA round 10: the few-cells caution named the donors the same call had left out."""
    import numpy as np
    import pandas as pd

    from scview.core import pseudobulk

    d = donors.astype(str).where(donors.notna())
    side = pd.Series(np.where(np.asarray(mask_a), "a", np.where(np.asarray(mask_b), "b", "")), index=d.index)
    on = (side != "") & d.notna()
    n = pd.DataFrame({"donor": d[on], "side": side[on]}).value_counts()
    n = n[n >= pseudobulk.MIN_CELLS_PER_SAMPLE]
    return {str(k): int(v) for k, v in n.groupby(level="donor").sum().items() if v > 0}


async def _pseudobulk_compare(adata, body: DECompareRequest, mask_a, mask_b, dataset_id: str, adaptor=None,
                              dm: DatasetManager | None = None):
    """Donor-aware A vs B: per-donor count sums, limma-voom / voomByGroup, edgeR QL
    or DESeq2, optionally with RUV factors (off the event loop)."""
    from scview.core import pseudobulk
    from scview.core.pseudobulk import PseudobulkError, pseudobulk_de

    key = body.replicate_key or _detect_replicate_key(
        adata.obs, {c for c in (body.split_by, body.within_column) if c}, mask_a, mask_b
    )
    if not key:
        raise HTTPException(
            status_code=400,
            detail="Pseudobulk DE needs a donor or sample column; none was found, so pick one.",
        )
    if key == body.split_by:
        raise HTTPException(
            status_code=400, detail="The donor column must differ from the column being compared."
        )
    covs = list(dict.fromkeys([*(body.covariates or []), *(body.numeric_covariates or [])]))
    if len(covs) > pseudobulk.MAX_COVARIATES:
        raise HTTPException(status_code=400, detail=f"At most {pseudobulk.MAX_COVARIATES} covariates.")
    for col in [*covs, body.donor_key]:
        if col and col not in adata.obs.columns:
            raise HTTPException(status_code=400, detail=f"Column '{col}' not found.")
    clash = [c for c in covs if c in (body.split_by, key, body.within_column)]
    if clash:
        raise HTTPException(status_code=400, detail=(
            f"'{clash[0]}' is the compared, donor or subset column, so it cannot also be a covariate."))

    keep = mask_a | mask_b

    large = bool(getattr(adaptor, "is_large", False))

    def _run_large():
        # The whole dataset, the other cells without a donor: only the counts file's rows
        # are read, in blocks (pseudobulk.sum_rows); nothing else touches the matrix. Also a
        # backed dataset whose counts are on disk by rows (``_streamed_counts``).
        donors = adata.obs[key].where(keep)
        res = pseudobulk_de(
            adata, mask_a, donors,
            label_a=body.group_a, label_b=body.group_b, donor_key=key,
            method=body.pb_method, ruv_k=body.ruv_k,
            covariates=adata.obs[covs] if covs else None, numeric_covariates=body.numeric_covariates,
            genes=body.genes,
        )
        try:  # obs total_counts (the QC step's); never a pass over the matrix here
            size = transcriptome_size.check(adata, mask_a, mask_b)
        except large_mode.LargeDatasetError:
            size = None
        return res, size

    def _run():
        if large or _streamed_counts(adata) is not None:
            return _run_large()
        sub = _counts_cells(adata, keep) if getattr(adata, "isbacked", False) else adata[keep]
        res = pseudobulk_de(
            sub, mask_a[keep], sub.obs[key],
            label_a=body.group_a, label_b=body.group_b, donor_key=key,
            method=body.pb_method, ruv_k=body.ruv_k,
            covariates=sub.obs[covs] if covs else None, numeric_covariates=body.numeric_covariates,
            genes=body.genes,
        )
        # DESeq2's size factors and voom's TMM factors normalise library size too.
        return res, transcriptome_size.check(sub, mask_a[keep], mask_b[keep])

    need = 0
    if adaptor is not None and dm is not None:
        need = await asyncio.to_thread(_counts_bytes, adaptor, keep, key)
    try:
        what = _what(dm, dataset_id, need, "Pseudobulk DE")
        async with working_copy.reading(dm, dataset_id, need, what) as held:
            res, size = await held.run(_run)
    except PseudobulkError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DatasetMemoryError:  # a 507
        raise
    except Exception as exc:
        logger.error("Pseudobulk DE failed for %s: %s", dataset_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pseudobulk DE failed: {exc!s}")

    label = _compare_label(body)
    genes = [DEGene(gene=g, logfoldchange=lf, pval=p, pval_adj=pa, stat=res.stats.get(g))
             for g, lf, p, pa in res.genes]
    # Replicates nested in people (a sample column, several samples per donor), and few people.
    obs = adata.obs
    rep = repeated_donors(obs, key, [mask_a, mask_b], body.donor_key,
                          exclude={c for c in (body.split_by, body.within_column) if c},
                          covariates=res.covariates)
    rep_warnings = [rep["message"]] if rep and rep["message"] else []
    people = {body.group_a: res.n_samples_a, body.group_b: res.n_samples_b}
    if rep:
        person = obs[rep["donor_key"]]
        people = {body.group_a: int(person[mask_a].nunique()), body.group_b: int(person[mask_b].nunique())}
    if not res.paired:  # some donors on both sides, not all: ~condition cannot block on them
        shared = on_both_sides(obs, key, mask_a, mask_b, pseudobulk.MIN_CELLS_PER_SAMPLE)
        if shared:
            subset = paired_subset(obs, key, shared, keep,
                                   {c for c in (body.split_by, body.within_column, body.donor_key) if c})
            rep_warnings.append(partly_paired(shared, key, res.design, subset))
    few = few_donors(people, f"'{rep['donor_key']}' values" if rep else "donors")
    if few:
        rep_warnings.append(few)
    small = few_cell_donors(_tested_sizes(obs[key], mask_a, mask_b), "donor")
    if small:
        rep_warnings.append(small)
    caution = pseudobulk.method_caution(res.method, res.n_samples_a, res.n_samples_b)
    if caution:
        rep_warnings.append(caution)
    comparison = _compared(body, res.n_cells_a, res.n_cells_b, key)
    if res.covariates:
        comparison["covariates"] = res.covariates
    comparison = {**comparison, **pseudobulk.summary_params(
        res, de_results.describe({**comparison, "method": "pseudobulk",
                                  "pb_method": res.method, "ruv_k": res.ruv_k}))}
    comparison["design"] = res.design
    result_id = de_results.remember(dataset_id, genes, method="pseudobulk", comparison=comparison,
                                    adaptor=adaptor)
    pseudobulk.remember(adaptor, {**comparison, "method": "pseudobulk", "result_id": result_id})
    return DEResponse(
        n_selected=res.n_cells_a,
        n_rest=res.n_cells_b,
        label=label,
        genes=genes,
        result_id=result_id,
        replicate_key=key,
        n_donors_a=people[body.group_a],
        n_donors_b=people[body.group_b],
        n_donors_column=rep["donor_key"] if rep else key,
        method="pseudobulk",
        n_samples_a=res.n_samples_a,
        n_samples_b=res.n_samples_b,
        n_genes_tested=res.n_genes_tested,
        design=res.design,
        counts_source=res.counts_source,
        dropped_samples=res.dropped_samples,
        transcriptome_size=size,
        sex_linked=_sex_linked(adata, genes),
        pb_method=res.method,
        ruv_k=res.ruv_k,
        heteroscedasticity=res.heteroscedasticity,
        ruv=res.ruv,
        covariates=res.covariates,
        covariate_notes=res.covariate_notes,
        numeric_readings=res.numeric_readings,
        replicate_warnings=rep_warnings,
        significance=pseudobulk.significance(res.genes),
        gene_filter=res.gene_filter,
        asked_genes=res.asked_genes if body.genes else None,
    )


def _trend_masks(adata, body: DETrendRequest) -> list:
    """Each level's cells within the scope, in order; 404 for an unknown column, 400 for a
    level that is not a value of the column, given twice, or with too few cells."""
    import numpy as np

    from scview.core import column_values

    obs = adata.obs
    for col in (body.split_by, body.within_column, body.replicate_key, body.donor_key,
                *(body.covariates or []), *(body.numeric_covariates or [])):
        if col and col not in obs.columns:
            raise HTTPException(status_code=404, detail=f"Column '{col}' not found.")
    if len(set(body.levels)) < len(body.levels):
        raise HTTPException(status_code=400, detail="Each level once: the order names every level one time.")
    asked = [(body.split_by, list(body.levels))]
    if body.within_column and body.within_values():
        asked.append((body.within_column, body.within_values()))
    for column, wanted in asked:
        values = column_values.present(obs[column])
        missing = next((v for v in wanted if v not in set(values)), None)
        if missing is not None:
            raise HTTPException(status_code=400, detail=column_values.missing_value(missing, column, values))
    split = obs[body.split_by].astype(str).to_numpy()
    within = np.ones(adata.n_obs, dtype=bool)
    if body.within_column and body.within_value is not None:
        within = obs[body.within_column].astype(str).isin(body.within_values()).to_numpy()
    masks = [within & (split == lv) for lv in body.levels]
    small = [f"{lv}: {int(m.sum())}" for lv, m in zip(body.levels, masks) if m.sum() < _MIN_GROUP]
    if small:
        scope = f" within {body.within_text()}" if body.within_column else ""
        raise HTTPException(status_code=400, detail=(
            f"Each level needs at least {_MIN_GROUP} cells{scope} ({', '.join(small)})."))
    return masks


@router.post("/datasets/{dataset_id}/de/trend", response_model=DEResponse)
async def differential_expression_trend(
    dataset_id: str,
    body: DETrendRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
) -> DEResponse:
    """A linear trend of each gene over ordered values of ``split_by`` (``levels`` in order),
    on per-donor pseudobulk sums (core/pseudobulk.py ``pseudobulk_trend``: R's contr.poly
    coding, the linear term tested by limma-voom or edgeR QL). ``logfoldchange`` is the log2
    change per level step; ``n_selected`` counts the compared cells (``n_rest`` 0)."""
    import numpy as np
    import pandas as pd

    from scview.core import pseudobulk
    from scview.core import trend as trend_coding
    from scview.core.pseudobulk import PseudobulkError, pseudobulk_trend

    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    adata = adaptor.adata
    obs = adata.obs
    masks = _trend_masks(adata, body)
    keep = np.logical_or.reduce(masks)
    level_of = np.full(adata.n_obs, -1, dtype=np.int64)
    for i, m in enumerate(masks):
        level_of[m] = i
    scoped = {c for c in (body.split_by, body.within_column) if c}
    key = body.replicate_key or pick_donor(obs, donor_candidates(obs, scoped), masks)
    if not key:
        raise HTTPException(status_code=400, detail=(
            "Pseudobulk DE needs a donor or sample column; none was found, so pick one."))
    if key == body.split_by:
        raise HTTPException(status_code=400, detail="The donor column must differ from the column being compared.")
    covs = list(dict.fromkeys([*(body.covariates or []), *(body.numeric_covariates or [])]))
    if len(covs) > pseudobulk.MAX_COVARIATES:
        raise HTTPException(status_code=400, detail=f"At most {pseudobulk.MAX_COVARIATES} covariates.")
    clash = [c for c in covs if c in (body.split_by, key, body.within_column)]
    if clash:
        raise HTTPException(status_code=400, detail=(
            f"'{clash[0]}' is the compared, donor or subset column, so it cannot also be a covariate."))
    try:  # said before any read
        pseudobulk.check_trend_method(body.pb_method)
        trend_coding.level_scores(len(body.levels), body.scores)
    except (PseudobulkError, trend_coding.TrendError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    large = bool(getattr(adaptor, "is_large", False))
    with_bend = body.trend == "linear+quadratic"
    args = dict(scores=body.scores, donor_key=key, method=body.pb_method,
                numeric_covariates=body.numeric_covariates, genes=body.genes, bend=with_bend)

    def _run():
        if large or _streamed_counts(adata) is not None:
            return pseudobulk_trend(adata, level_of, body.levels, obs[key].where(keep),
                                    covariates=obs[covs] if covs else None, **args)
        sub = _counts_cells(adata, keep) if getattr(adata, "isbacked", False) else adata[keep]
        return pseudobulk_trend(sub, level_of[keep], body.levels, sub.obs[key],
                                covariates=sub.obs[covs] if covs else None, **args)

    need = await asyncio.to_thread(_counts_bytes, adaptor, keep, key)
    try:
        with activity_registry.computing(dataset_id, "pseudobulk_de"):
            async with working_copy.reading(dm, dataset_id, need, _what(dm, dataset_id, need, "Pseudobulk DE")) as held:
                res = await held.run(_run)
    except PseudobulkError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except DatasetMemoryError:  # a 507
        raise
    except Exception as exc:
        logger.error("Pseudobulk trend failed for %s: %s", dataset_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pseudobulk DE failed: {exc!s}")

    genes = [DEGene(gene=g, logfoldchange=lf, pval=p, pval_adj=pa, stat=res.stats.get(g))
             for g, lf, p, pa in res.genes]
    bends = None
    if res.bend is not None:
        bends = [DEBendGene(gene=g.gene, bend=b[0], stat=b[1] if np.isfinite(b[1]) else None, pval=b[2],
                            pval_adj=b[3])
                 for g in genes if (b := res.bend.get(g.gene)) is not None]
    def _checks():  # every obs column read once more per check: off the loop (review of v1.05)
        sides = {lv: m for lv, m in zip(body.levels, masks)}
        warnings: list[str] = []
        rep = repeated_donors(obs, key, masks, body.donor_key, exclude=scoped, covariates=res.covariates,
                              unit="level")
        if rep and rep["message"]:
            warnings.append(rep["message"])
        person = obs[rep["donor_key"]] if rep else obs[key]
        people = {lv: int(person[m].nunique()) for lv, m in sides.items()}
        if not res.paired:
            d = obs[key].astype(str).where(obs[key].notna())
            levels_of = pd.Series(level_of[keep], index=d.index[keep]).groupby(d[keep].to_numpy()).nunique()
            several = sorted(str(x) for x in levels_of[levels_of > 1].index)
            if several:
                shown = ", ".join(several[:6]) + (f" and {len(several) - 6} more" if len(several) > 6 else "")
                warnings.append(
                    f"{len(several)} '{key}' value{'s are' if len(several) > 1 else ' is'} on more than one level "
                    f"but not on every one ({shown}): the design cannot block on them, so their samples are "
                    "treated as independent. Leave the extra samples out (one level per donor), or keep levels "
                    "every donor has.")
        few = few_donors(people, f"'{rep['donor_key']}' values" if rep else "donors")
        if few:
            warnings.append(few.replace("on a side", "on a level"))
        sizes = obs[key].where(keep).astype(str).where(obs[key].where(keep).notna()).value_counts()
        small = few_cell_donors({str(k): int(v) for k, v in sizes.items() if v > 0}, "donor")
        if small:
            warnings.append(small)
        batch_key = recorded_batch_key(adata)
        extra = [batch_key] if batch_key and batch_key != body.split_by else []
        hit = for_comparison(obs, body.split_by, keep, extra)
        try:
            tech = technology_warnings(obs, sides, skip=list(scoped), sample_key=key, extra=extra, what="trend",
                                       covariates=res.covariates)
        except Exception as e:  # noqa: BLE001 - a caution, never the reason DE fails
            logger.warning("Technology check of a DE trend failed: %s", e)
            tech = []
        return warnings, rep, people, hit, tech

    warnings, rep, people, hit, tech = await asyncio.to_thread(_checks)
    scope = body.within_values() if body.within_column and body.within_value is not None else None
    comparison = {
        "mode": "trend", "column": body.split_by, "levels": list(body.levels), "scores": res.scores,
        "within_column": body.within_column if scope else None,
        "within_value": body.within_value if scope else None, "replicate_key": key,
        "n_a": int(keep.sum()), "n_b": 0, "pb_method": res.method, "ruv_k": 0, "design": res.design,
        **({"covariates": res.covariates} if res.covariates else {}),
        **({"trend": body.trend} if with_bend else {}),
    }
    bend_counts = {}
    if bends is not None:
        sig = [b for b in bends if b.pval_adj < 0.05]
        bend_counts = {"n_bend_peak": sum(b.bend > 0 for b in sig), "n_bend_dip": sum(b.bend < 0 for b in sig)}
    label = de_results.describe({**comparison, "method": "pseudobulk"})
    params = {**comparison, "method": "pseudobulk", "pb_label": label,
              "n_sig": int(sum(1 for g in res.genes if g[3] < 0.05)), "n_tested": res.n_genes_tested,
              "n_samples": res.n_samples, **bend_counts}
    result_id = de_results.remember(dataset_id, genes, method="pseudobulk",
                                    comparison={**comparison, "n_sig": params["n_sig"],
                                                "n_tested": res.n_genes_tested, "pb_label": label,
                                                "n_samples": res.n_samples, **bend_counts},
                                    adaptor=adaptor, bend=bends)
    pseudobulk.remember(adaptor, {**params, "result_id": result_id})
    within = f" ({body.within_text()})" if body.within_column else ""
    return DEResponse(
        n_selected=int(keep.sum()), n_rest=0,
        label=f"{trend_coding.order_text(body.levels, body.scores)}{within}",
        genes=genes, result_id=result_id, replicate_key=key,
        n_donors_column=rep["donor_key"] if rep else key,
        method="pseudobulk", n_genes_tested=res.n_genes_tested, design=res.design,
        counts_source=res.counts_source, dropped_samples=res.dropped_samples,
        sex_linked=_sex_linked(adata, genes), pb_method=res.method, ruv_k=0,
        covariates=res.covariates, covariate_notes=res.covariate_notes,
        numeric_readings=res.numeric_readings, replicate_warnings=warnings,
        confounding=hit.to_dict() if hit else None, technology_warnings=tech,
        significance=pseudobulk.significance(res.genes), gene_filter=res.gene_filter,
        asked_genes=res.asked_genes if body.genes else None,
        trend={"levels": res.levels, "scores": res.scores, "n_samples": res.n_samples,
               "n_cells": res.n_cells, "n_donors": people, "paired": res.paired,
               # the person as a covariate, its samples on several levels: blocked on it, the
               # model pairing by that column would fit (QA round 14 read "paired: false" here)
               "blocked_on": (rep["donor_key"] if rep and rep["blocked"] and rep["within"] and not res.paired
                              and rep["donor_key"] in res.covariates else None),
               "effect": "log2 change per level step" if res.scores is None else "log2 change per unit of score",
               **({"test": body.trend, "bend_effect": BEND_EFFECT, **bend_counts} if with_bend else {})},
        bend=bends,
    )


BEND_EFFECT = ("log2 height of the middle of the range over the straight line joining the first and last "
               "levels (+ = a peak, or a rise that levels off; - = a dip, or a fall that levels off)")


# --- Overlap of several kept DE results (an UpSet plot; core/de_overlap.py) ---

_GONE = (f"That DE result is no longer kept; the backend keeps the last {de_results.KEEP} "
         "since it started. Run the DE again.")
_MAX_OVERLAP = de_results.KEEP


class DEResultSummary(BaseModel):
    result_id: str
    label: str  # "CD14 Mono: STIM vs CTRL (Wilcoxon)"
    method: str
    created_at: str  # ISO 8601, UTC
    n_tested: int  # genes with a result (after the detection prefilter)
    has_pvalues: bool  # False: logistic regression (n_sig_* follow the top-N rule)
    rule: str  # padj | padj_bh_here | top_n (core/de_overlap.py)
    n_sig_up: int  # at the listing's padj_max / lfc_min
    n_sig_down: int
    min_pct: float | None = None
    comparison: dict = {}


class DEResultsList(BaseModel):
    results: list[DEResultSummary]  # this dataset's, newest first
    keep: int  # results kept over all datasets
    padj_max: float
    lfc_min: float
    logreg_top_n: int


class DEOverlapExtraSet(BaseModel):
    """A gene list compared beside the DE results (no direction)."""

    name: str = Field(default="Gene list", max_length=200)
    genes: list[str] = Field(default=[], max_length=5000)


class DEOverlapRequest(BaseModel):
    result_ids: list[str]  # 2 to KEEP, from GET /de/results
    direction: Literal["up", "down", "both"] = "both"
    padj_max: float = Field(default=0.05, gt=0.0, le=1.0)
    lfc_min: float = Field(default=0.25, ge=0.0, le=20.0)
    restrict_to_common_tested: bool = False
    extra_sets: list[DEOverlapExtraSet] = Field(default=[], max_length=4)


class DEOverlapSet(BaseModel):
    index: int
    name: str
    kind: Literal["de", "extra"]
    result_id: str | None
    method: str | None
    rule: str | None  # DE sets: padj | padj_bh_here | top_n
    n: int
    n_up: int
    n_down: int
    n_tested: int | None  # DE sets: genes the result tested
    n_not_tested: int | None  # extra sets: genes no result tested


class DEOverlapGene(BaseModel):
    gene: str
    lfc: list[float | None]  # log2FC in each DE result (request order); None: not tested
    sets: list[int] | None = None  # discordant genes: the sets the gene is in


class DEOverlapIntersection(BaseModel):
    """Genes in exactly these sets (indices into ``sets``) and no other."""

    sets: list[int]
    degree: int
    n: int
    n_up: int  # higher in A in every DE result of the combination
    n_down: int
    genes: list[DEOverlapGene]  # largest mean |log2FC| first, at most max_listed


class DEOverlapCombination(BaseModel):
    sets: list[int]
    n: int


class DEOverlapDiscordant(BaseModel):
    """"both": genes significant in several results with opposite signs."""

    n: int
    combinations: list[DEOverlapCombination]
    genes: list[DEOverlapGene]


class DEOverlapPair(BaseModel):
    a: int
    b: int
    shared: int  # same sign when both are DE sets
    discordant: int
    union: int
    jaccard: float | None


class DEOverlapResponse(BaseModel):
    direction: str
    padj_max: float
    lfc_min: float
    restrict_to_common_tested: bool
    logreg_top_n: int
    max_listed: int
    sets: list[DEOverlapSet]
    result_ids: list[str]
    n_common_tested: int
    n_union: int  # = sum of the intersections' n (all, hidden too) + discordant n
    intersections: list[DEOverlapIntersection]  # largest first
    n_intersections: int
    hidden_intersections: int
    hidden_genes: int
    discordant: DEOverlapDiscordant
    pairs: list[DEOverlapPair]
    notes: list[str]


@router.get("/datasets/{dataset_id}/de/results", response_model=DEResultsList)
async def differential_expression_results(
    dataset_id: str,
    padj_max: float = Query(default=0.05, gt=0.0, le=1.0),
    lfc_min: float = Query(default=0.25, ge=0.0, le=20.0),
) -> DEResultsList:
    """The DE results the backend still keeps for this dataset (process memory,
    core/de_results.py), newest first, each with its significant genes up and
    down at ``padj_max`` / ``lfc_min``. Milliseconds, so on the event loop."""
    from datetime import datetime, timezone

    from scview.core import de_overlap

    out = []
    for rid, r in de_results.list_results(dataset_id):
        signs, rule = de_overlap.significant(r, direction="both", padj_max=padj_max, lfc_min=lfc_min)
        up = sum(1 for v in signs.values() if v > 0)
        out.append(DEResultSummary(
            result_id=rid, label=r.label, method=r.method,
            created_at=datetime.fromtimestamp(r.created_at, tz=timezone.utc).isoformat(),
            n_tested=len(r.genes), has_pvalues=rule != "top_n", rule=rule,
            n_sig_up=up, n_sig_down=len(signs) - up, min_pct=r.min_pct, comparison=r.comparison,
        ))
    return DEResultsList(results=out, keep=de_results.KEEP, padj_max=padj_max, lfc_min=lfc_min,
                         logreg_top_n=de_overlap.LOGREG_TOP_N)


@router.post("/datasets/{dataset_id}/de/overlap", response_model=DEOverlapResponse)
async def differential_expression_overlap(dataset_id: str, body: DEOverlapRequest) -> DEOverlapResponse:
    """The overlap of 2 to KEEP kept DE results' significant genes (and any
    gene lists): set sizes, exclusive intersections, discordant genes and
    pairwise Jaccard (core/de_overlap.py). 404 when a result is no longer kept."""
    from scview.core import de_overlap

    ids = list(dict.fromkeys(body.result_ids))
    if len(ids) != len(body.result_ids):
        raise HTTPException(status_code=400, detail="Each DE result can be picked once.")
    if not 2 <= len(ids) <= _MAX_OVERLAP:
        raise HTTPException(status_code=400,
                            detail=f"Pick 2 to {_MAX_OVERLAP} DE results to compare (got {len(ids)}).")
    picked = []
    for rid in ids:
        stored = de_results.recall(dataset_id, rid)
        if stored is None:
            raise HTTPException(status_code=404, detail=_GONE)
        picked.append((rid, stored))

    def _run() -> dict:
        return de_overlap.overlap(
            picked, direction=body.direction, padj_max=body.padj_max, lfc_min=body.lfc_min,
            restrict_to_common_tested=body.restrict_to_common_tested,
            extra_sets=[e.model_dump() for e in body.extra_sets],
        )

    # Up to 8 x 14k genes into sets: tens of ms, so off the event loop.
    return DEOverlapResponse(**(await asyncio.to_thread(_run)))


# --- DE audit: shuffles of the donors' labels and pseudobulk (core/de_audit.py) ---

_audit_running: set[str] = set()  # datasets with an audit streaming: one at a time each
_AUDIT_DONE = object()
# The audit's cell-level test (T) and its pseudobulk (P) overlap only in part: the test's
# rows stay held while pseudobulk runs, but two whole-matrix reads of a CSC do not coexist.
# Fitted, not derived (research/v097/est-refit/notes.md section 4.4), on PSC liver opened
# backed: by columns 71,397 cells rose 3,188-3,394 MiB (with the prefilter's copies, gone
# since) where the parts' sum would say 2,536 + 2,639 = 5,175 (this gives 3,400); by rows
# 1,870-1,959 = test 1,617 + streamed pseudobulk 341 (this gives 2,098 + 0.3 x 364 = 2,207).
AUDIT_OVERLAP = 0.3


def _audit_need(test: int, counts: int, backed: bool = True) -> int:
    """Memory the DE audit reserves for its test needing ``test`` and its pseudobulk
    ``counts``: on a dataset opened from disk the larger and ``AUDIT_OVERLAP`` of the smaller;
    in memory their sum, as before v0.96 (the overlap was fitted on backed datasets only)."""
    if not backed:
        return int(test + counts)
    return int(max(test, counts) + AUDIT_OVERLAP * min(test, counts))


class DEAuditRequest(BaseModel):
    """A between-groups comparison to audit: a kept DE result (``result_id``)
    or the scope a ``/de/compare`` request takes."""

    result_id: str | None = None
    split_by: str | None = None
    group_a: str | None = None
    group_b: str | None = None
    within_column: str | None = None
    within_value: str | list[str] | None = None  # one value or several, as /de/compare takes it
    replicate_key: str | None = None
    method: Literal["wilcoxon", "t-test"] = "wilcoxon"
    min_pct: float = _MinPct
    n_permutations: int = Field(default=20, ge=1, le=100)
    max_seconds: float = Field(default=300.0, ge=5.0, le=1800.0)
    pb_method: Literal["deseq2", "voom", "voombygroup", "edger_ql"] = "voom"
    seed: int = 0


def _audit_scope(dataset_id: str, body: DEAuditRequest) -> tuple[_CompareScope, str, float, str]:
    """(scope, cell-level test, detection cut-off, pseudobulk model) to audit;
    400/404 when the request names no between-groups comparison."""
    method, min_pct, pb_method = body.method, body.min_pct, body.pb_method
    if body.result_id:
        stored = de_results.recall(dataset_id, body.result_id)
        if stored is None:
            raise HTTPException(status_code=404, detail=_GONE)
        comp = stored.comparison
        if comp.get("mode") == "trend":
            raise HTTPException(status_code=400, detail=(
                "The audit shuffles two groups' labels across donors; this result is a trend over "
                "ordered levels, which it does not take. Audit a two-level comparison instead."))
        if comp.get("mode") != "groups":
            raise HTTPException(status_code=400, detail=(
                "The audit shuffles condition labels across donors, so it needs a between-groups "
                "result; this one is a selection against the rest."))
        if stored.method == "logreg":
            raise HTTPException(status_code=400, detail=(
                "The audit counts genes at adjusted p < 0.05, and logistic regression gives no "
                "p-values: audit the Wilcoxon or Welch t-test result instead."))
        if stored.method in ("wilcoxon", "t-test"):
            method = stored.method
            if comp.get("min_pct") is not None:
                min_pct = float(comp["min_pct"])
        elif comp.get("pb_method"):
            pb_method = comp["pb_method"]
        scope = _CompareScope(split_by=comp["column"], group_a=comp["group_a"], group_b=comp["group_b"],
                              within_column=comp.get("within_column"), within_value=comp.get("within_value"),
                              replicate_key=body.replicate_key or comp.get("replicate_key"))
        return scope, method, min_pct, pb_method
    if not (body.split_by and body.group_a is not None and body.group_b is not None):
        raise HTTPException(status_code=400, detail="Name a DE result, or the column and the two groups to audit.")
    scope = _CompareScope(split_by=body.split_by, group_a=body.group_a, group_b=body.group_b,
                          within_column=body.within_column, within_value=body.within_value,
                          replicate_key=body.replicate_key)
    return scope, method, min_pct, pb_method


@router.post("/datasets/{dataset_id}/de/audit")
async def differential_expression_audit(
    dataset_id: str,
    body: DEAuditRequest,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Audit a cell-level comparison of two groups (core/de_audit.py): the same
    test after shuffling the condition across donors, and pseudobulk on the
    same cells. Streams ``start``, ``progress`` (one per step and shuffle),
    ``result`` and ``complete``, or ``error``; closing the stream stops it
    between shuffles. The dataset is not changed."""
    import json

    from fastapi.responses import StreamingResponse

    from scview.core import de_audit, pseudobulk
    from scview.core.sse import keepalive

    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    large_mode.check(adaptor, "The DE audit",
                     "it reruns the cell-level test on every compared cell's values many times")
    scope, method, min_pct, pb_method = _audit_scope(dataset_id, body)
    adata = adaptor.adata
    mask_a, mask_b = _compare_masks(adata, scope)
    key = scope.replicate_key or _detect_replicate_key(
        adata.obs, {c for c in (scope.split_by, scope.within_column) if c}, mask_a, mask_b)
    if not key:
        raise HTTPException(status_code=400, detail=(
            "The audit needs a donor or sample column (the shuffles move whole donors); none was "
            "found, so pick one."))
    if key == scope.split_by:
        raise HTTPException(status_code=400, detail="The donor column must differ from the column being compared.")
    if dataset_id in _audit_running:
        raise HTTPException(status_code=409, detail="A DE audit is already running on this dataset.")

    donor_col = adata.obs[key]
    has_donor = donor_col.notna().to_numpy()
    ma, mb = mask_a & has_donor, mask_b & has_donor
    if min(int(ma.sum()), int(mb.sum())) < _MIN_GROUP:
        raise HTTPException(status_code=400,
                            detail=f"Each group needs at least {_MIN_GROUP} cells with a donor in '{key}'.")
    comparison = {**_compared(scope, int(mask_a.sum()), int(mask_b.sum()), key), "method": method}
    label = de_results.describe(comparison)
    pb_name = pseudobulk.METHOD_NAMES.get(pb_method, pb_method)
    keep = ma | mb
    in_a = ma[keep]
    donors = donor_col.astype(str).to_numpy()[keep]

    both = mask_a | mask_b

    def run_pseudobulk():
        if _streamed_counts(adata) is not None:  # summed in spans of rows, never read in
            return pseudobulk.pseudobulk_de(adata, mask_a, adata.obs[key].where(both),
                                            label_a=scope.group_a, label_b=scope.group_b,
                                            donor_key=key, method=pb_method)
        sub = _counts_cells(adata, both) if getattr(adata, "isbacked", False) else adata[both]
        return pseudobulk.pseudobulk_de(sub, mask_a[both], sub.obs[key], label_a=scope.group_a,
                                        label_b=scope.group_b, donor_key=key, method=pb_method)

    def prepare():
        return _prepare(adata, ma, mb, min_pct)[0]

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    # The test's rows are held while pseudobulk runs. Refused here (a 507 before the stream
    # starts); held once the stream starts, so a client gone before that leaves nothing reserved.
    need = _audit_need(await asyncio.to_thread(_test_bytes, adaptor, keep),
                       await asyncio.to_thread(_counts_bytes, adaptor, both),
                       bool(getattr(adata, "isbacked", False)))
    what = _what(dm, dataset_id, need, "The DE audit")
    if need:
        await dm.reserve(dataset_id, need, what=what)

    async def events():
        if dataset_id in _audit_running:
            yield sse("error", {"error": "A DE audit is already running on this dataset."})
            return
        _audit_running.add(dataset_id)
        # ``hold``: the memory is given back when the audit ends (0.88 GiB stayed held after one).
        release = working_copy.hold(dm, dataset_id, need, what)
        stop = threading.Event()
        gen = None
        pending: asyncio.Future | None = None

        def finish(fut: asyncio.Future | None = None) -> None:
            if fut is not None and not fut.cancelled():
                fut.exception()  # retrieved: a stopped run is not an error
            if gen is not None:
                gen.close()
            release()
            _audit_running.discard(dataset_id)

        try:
            d = de_audit.design(donors, in_a)
            n_perm = 0 if not d.enough else min(body.n_permutations, d.n_possible())
            yield sse("start", {"label": label, "donor_key": key, "method": method, "scheme": d.scheme,
                                "n_donors_a": d.n_donors_a, "n_donors_b": d.n_donors_b,
                                "n_permutations": n_perm, "n_possible": d.n_possible(),
                                "n_cells_a": int(ma.sum()), "n_cells_b": int(mb.sum())})
            # Each step in a worker thread; shielded, so a client going away cancels
            # this wait, not the thread's future, whose callback releases the dataset.
            pending = asyncio.ensure_future(asyncio.to_thread(prepare))
            test = await asyncio.shield(pending)
            pending = None
            gen = de_audit.iter_audit(
                test, in_a, donors, method=method, n_permutations=body.n_permutations,
                max_seconds=body.max_seconds, seed=body.seed, pseudobulk=run_pseudobulk,
                pb_name=pb_name, label=label, comparison=comparison, donor_key=key, stop=stop.is_set)
            while True:
                pending = asyncio.ensure_future(asyncio.to_thread(next, gen, _AUDIT_DONE))
                item = await asyncio.shield(pending)
                pending = None
                if item is _AUDIT_DONE:
                    break
                if "result" in item:
                    result = item["result"]
                    de_audit.remember(adaptor, result)
                    yield sse("result", result.to_dict())
                else:
                    yield sse("progress", item)
            yield sse("complete", {})
        except HTTPException as e:
            yield sse("error", {"error": str(e.detail)})
        except Exception as e:  # noqa: BLE001 — surface to the client, keep the server up
            logger.error("DE audit failed for %s: %s", dataset_id, e, exc_info=True)
            yield sse("error", {"error": str(e)})
        finally:
            stop.set()  # a thread mid-step stops at its next check
            if pending is not None and not pending.done():
                pending.add_done_callback(finish)
            else:
                finish()

    return StreamingResponse(
        keepalive(activity_registry.tracked(dataset_id, "de_audit", events())),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
