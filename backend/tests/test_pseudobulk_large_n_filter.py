"""The pseudobulk gene filter takes edgeR filterByExpr's sample-count rule for large cohorts.

QA round 13 (a COVID-19 PBMC atlas, CD14 monocytes, 22 severe/critical vs 23 healthy donors):
IFI27, the strongest interferon gene of the contrast, had 10+ counts in 21 donor samples (15 of
22 and 6 of 23) and went untested, because the filter asked for as many samples as the smaller
side has (22). filterByExpr asks for 10 + 0.7 x (n - 10) above 10 samples: 18.4, so 19.

The left-out genes that are on in one side and off in the other are named with the reason,
asked about or not.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import pseudobulk


def _filter_by_expr(y: np.ndarray, group: np.ndarray, min_count: float = 10, min_total_count: float = 15,
                    large_n: int = 10, min_prop: float = 0.7) -> np.ndarray:
    """edgeR 4 ``filterByExpr.default`` called with ``group`` (``y``: genes x samples, as in R),
    line for line: MinSampleSize, the CPM cut-off of ``min_count`` in a library of median size,
    and the total count."""
    lib = y.sum(axis=0)
    n = np.bincount(group)
    min_sample_size = float(n[n > 0].min())
    if min_sample_size > large_n:
        min_sample_size = large_n + (min_sample_size - large_n) * min_prop
    cutoff = min_count / np.median(lib) * 1e6
    cpm = y / (lib * 1e-6)
    tol = 1e-14
    keep_cpm = (cpm >= cutoff).sum(axis=1) >= min_sample_size - tol
    keep_total = y.sum(axis=1) >= min_total_count - tol
    return keep_cpm & keep_total


@pytest.mark.parametrize("n,size,need", [
    (2, 2, 2), (3, 3, 3), (5, 5, 5), (10, 10, 10),  # up to large.n: the smaller side's number
    (11, 10.7, 11), (12, 11.4, 12), (13, 12.1, 13),  # rounds up to the old number
    (14, 12.8, 13), (20, 17.0, 17), (22, 18.4, 19), (23, 19.1, 20), (30, 24.0, 24), (50, 38.0, 38),
    (100, 73.0, 73),
])
def test_samples_needed_is_filter_by_exprs_min_sample_size(n, size, need):
    assert pseudobulk.min_sample_size(n) == pytest.approx(size, abs=1e-12)
    assert pseudobulk.samples_needed(n) == need
    # As edgeR compares: a whole number of samples >= MinSampleSize - 1e-14.
    large = 10 + (n - 10) * 0.7 if n > 10 else n
    assert pseudobulk.samples_needed(n) == min(k for k in range(n + 1) if k >= large - 1e-14)


def _equal_library_counts(n_a: int, n_b: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(genes x samples counts, group): each gene "on" (12-60 counts) in a chosen number of
    samples, from none to all, and 0-8 counts elsewhere; a last gene tops every sample up to
    one library size. No count sits at the cut-off itself, so a count of 10 and the CPM of 10
    counts in a median library pass the same samples."""
    rng = np.random.default_rng(seed)
    n = n_a + n_b
    rows = []
    for k in list(range(n + 1)) * 3:
        on = np.zeros(n, bool)
        on[rng.choice(n, size=k, replace=False)] = True
        rows.append(np.where(on, rng.integers(12, 61, n), rng.integers(0, 9, n)))
    y = np.array(rows, dtype=np.int64)
    top_up = y.sum(axis=0).max() + 100 - y.sum(axis=0)
    y = np.vstack([y, top_up])
    assert len(set(y.sum(axis=0))) == 1
    return y, np.array([0] * n_a + [1] * n_b)


@pytest.mark.parametrize("n_a,n_b", [(22, 23), (23, 22), (14, 14), (20, 20), (11, 30), (40, 16)])
def test_large_cohorts_keep_the_genes_filter_by_expr_keeps(n_a, n_b):
    y, group = _equal_library_counts(n_a, n_b, seed=n_a * 100 + n_b)
    want = np.flatnonzero(_filter_by_expr(y.astype(float), group))
    got = pseudobulk._filter_genes(sp.csr_matrix(y.T), min(n_a, n_b))
    assert list(got) == list(want)
    # The old rule (as many samples as the smaller side has) kept fewer.
    old = np.flatnonzero((y >= pseudobulk.MIN_GENE_COUNT).sum(axis=1) >= min(n_a, n_b))
    assert set(old) <= set(got)
    assert (len(old) < len(got)) == (min(n_a, n_b) >= 14)


@pytest.mark.parametrize("n_a,n_b", [(2, 2), (3, 5), (4, 4), (5, 5), (8, 20), (10, 10), (10, 40), (12, 12), (13, 13)])
def test_small_cohorts_are_filtered_as_before(n_a, n_b):
    """Up to 13 samples on the smaller side nothing moves: the rule is the smaller side's
    number through 10, and 11.4 and 12.1 round up to 12 and 13."""
    y, group = _equal_library_counts(n_a, n_b, seed=7 + n_a * 100 + n_b)
    got = pseudobulk._filter_genes(sp.csr_matrix(y.T), min(n_a, n_b))
    old = np.flatnonzero((y >= pseudobulk.MIN_GENE_COUNT).sum(axis=1) >= min(n_a, n_b))
    assert list(got) == list(old)
    assert list(got) == list(np.flatnonzero(_filter_by_expr(y.astype(float), group)))


def _cohort(on: dict[str, int], n_a: int = 22, n_b: int = 23, cells: int = 12, g: int = 60) -> ad.AnnData:
    """``n_a`` A donors and ``n_b`` B donors of ``cells`` cells, every gene well expressed
    (about 60 counts a donor, a donor effect on each), except the genes of ``on``: silent
    but for 3 counts per cell (36 a donor) in their first ``on[gene]`` A donors."""
    rng = np.random.default_rng(0)
    donors = [f"a{i:02d}" for i in range(n_a)] + [f"b{i:02d}" for i in range(n_b)]
    rows = [rng.poisson(5.0 * rng.lognormal(0, 0.25, size=g), size=(cells, g)) for _ in donors]
    X = np.vstack(rows).astype("float32")
    donor = np.repeat(donors, cells)
    names = [f"G{i}" for i in range(g)]
    for gene, k in on.items():
        j = names.index(gene)
        X[:, j] = 0
        X[np.isin(donor, donors[:k]), j] = 3
    a = ad.AnnData(sp.csr_matrix(X))
    a.var_names = names
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.obs["cond"] = pd.Categorical(np.where(np.char.startswith(donor, "a"), "A", "B"))
    a.obs["donor"] = pd.Categorical(donor)
    return a


def _run(a, genes=None):
    in_a = (a.obs["cond"] == "A").to_numpy()
    return pseudobulk.pseudobulk_de(a, in_a, a.obs["donor"], label_a="severe", label_b="healthy",
                                    donor_key="donor", genes=genes)


def test_a_gene_on_in_19_of_22_donors_and_off_in_the_other_side_is_tested():
    res = _run(_cohort({"G57": 19, "G58": 18, "G59": 1}), genes=["G57", "G58", "G59"])
    assert (res.n_samples_a, res.n_samples_b) == (22, 23)
    rule = res.gene_filter["rule"]
    assert "at least 10 counts in at least 19 of the 45 donor samples" in rule
    assert "the smaller side has 22" in rule and "= 18.4" in rule and "filterByExpr" in rule
    by = {g["gene"]: g for g in res.asked_genes}
    assert by["G57"]["status"] == "tested" and by["G57"]["needs"] == 19
    assert by["G57"]["log2fc"] > 3 and by["G57"]["pval_adj"] < 1e-3
    # One donor short: left out, and the reason gives each side's samples.
    assert by["G58"]["status"] == "low_counts"
    assert by["G58"]["reason"] == ("10+ counts in 18 donor samples (severe 18 of 22, healthy 0 of 23); the "
                                   "filter needs 19: too few counts to test at donor level")
    assert by["G59"]["status"] == "low_counts" and "(severe 1 of 22, healthy 0 of 23)" in by["G59"]["reason"]


def test_left_out_genes_that_are_on_in_one_side_are_named_unasked():
    res = _run(_cohort({"G55": 12, "G56": 17, "G57": 19, "G58": 18, "G59": 1}))
    f = res.gene_filter
    assert res.asked_genes == []
    # 18 and 17 of 22 against 0 of 23: named, the larger difference first; 12 of 22 (55%) too.
    assert [g["gene"] for g in f["notable"]] == ["G58", "G56", "G55"] and f["n_notable"] == 3
    first = f["notable"][0]
    assert first["higher_in"] == "severe"
    assert first["samples_with_counts"] == {"severe": [18, 22], "healthy": [0, 23]}
    assert first["reason"].startswith("10+ counts in 18 donor samples (severe 18 of 22, healthy 0 of 23); the "
                                      "filter needs 19")
    assert "3 genes left out for too few counts are detected in one side far more" in f["notable_note"]
    # The tested gene and the one seen in a single donor are not in the list.
    assert not {"G57", "G59"} & {g["gene"] for g in f["notable"]}
    assert f["dropped"]["low_counts"] >= 4


def test_a_quiet_gene_or_two_donors_are_not_notable():
    # 5 vs 5: the gene is in 2 of 5 A donors only (40 points apart, and 2 donors): counted, not named.
    res = _run(_cohort({"G58": 2, "G59": 1}, n_a=5, n_b=5))
    f = res.gene_filter
    assert f["notable"] == [] and f["n_notable"] == 0 and "notable_note" not in f
    assert "at least 5 of the 10 donor samples (the smaller side's number)" in f["rule"]
    # 4 vs 4, on in 3 of 4 and 0 of 4: one donor short of the filter, and named.
    res = _run(_cohort({"G58": 3}, n_a=4, n_b=4))
    assert [g["gene"] for g in res.gene_filter["notable"]] == ["G58"]


def test_the_cap_lists_the_largest_differences_and_counts_all(monkeypatch):
    monkeypatch.setattr(pseudobulk, "MAX_NOTABLE", 2)
    f = _run(_cohort({"G55": 12, "G56": 17, "G58": 18})).gene_filter
    assert [g["gene"] for g in f["notable"]] == ["G58", "G56"] and f["n_notable"] == 3
    assert "the 2 with the largest difference are listed" in f["notable_note"]


def test_planner_and_de_share_the_rule():
    """The study planner filters its simulated studies with the same function."""
    P = sp.csr_matrix(np.vstack([np.full((19, 3), 20), np.zeros((26, 3))]) * np.array([1, 1, 0]))
    assert list(pseudobulk._filter_genes(P, 22)) == [0, 1]
    assert list(pseudobulk._filter_genes(P, 23)) == []  # 23 a side needs 20

