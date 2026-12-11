"""What a score_genes request reserves, against what it was measured to take (v0.99).

Measured 2026-12-11 as the anonymous-memory rise of ``POST /genesets/score`` inside the job's
cgroup, one fresh server per sequence, n >= 2, after a give-back (a request right after a load
reuses heap the load freed and rises by less). Two published datasets (13,836 x 14,053 with
9.7M values; 89,637 x 32,596 with 178M log values and 185M counts) and two made from the
second (its cells three times; its genes twice), each stored by rows and by genes, log values
and counts only, opened backed and in memory. 0.98 reserved 110 MiB for 137-201 backed by rows,
339 for 32-43 in memory by rows, 2,651 for 3,542 in memory on counts by genes.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scview.api.v1 import genesets
from scview.core import activity
from scview.core import score_genes as sg

MIB = 1024 ** 2
SMALL, DEEP = (13_836, 14_053), (89_637, 32_596)
TALL, WIDE = (268_911, 32_596), (89_637, 65_192)


class _Ptr:
    """A row-stored matrix's indptr on file, as far as the estimate reads it: one entry."""

    def __init__(self, per_row: float) -> None:
        self.per_row = per_row

    def __getitem__(self, row: int) -> int:
        return int(row * self.per_row)


def _matrix(shape, values: int | None, layout: str = "csr", dtype: str = "float32"):
    """A matrix as the estimates see it (shape, layout, types, stored values), holding nothing:
    on file when ``values`` is given by a sparse layout, else a dense one on file."""
    if layout == "dense":
        return SimpleNamespace(shape=shape, dtype=np.dtype(dtype))
    part = lambda kind: SimpleNamespace(shape=(values,), dtype=np.dtype(kind))  # noqa: E731
    group = {"data": part(dtype), "indices": part("int32"), "indptr": _Ptr(values / shape[0])}
    return SimpleNamespace(shape=shape, format=layout, dtype=np.dtype(dtype), group=group)


def _dataset(shape, x, raw=None):
    """(adata, the matrix scored) of a dataset whose X is ``x`` = (values, layout, dtype,
    holds counts) and .raw's X ``raw`` (counts), as ``activity.lognorm_source`` picks it."""
    values, layout, dtype, counts = x
    X = _matrix(shape, values, layout, dtype)
    R = None if raw is None else _matrix(shape, raw[0], raw[1], raw[2])
    adata = SimpleNamespace(X=X, raw=None if R is None else SimpleNamespace(X=R), layers={}, isbacked=False)
    source = "shifted log of the counts in X" if counts else "log-normalised X"
    return adata, activity.Lognorm(X, pd.RangeIndex(shape[1]), source, counts, "X")


LOG_S, RAW_S = (9_655_137, "float32", False), (9_655_137, "float64")
LOG_D, RAW_D = (177_833_228, "float32", False), (185_315_872, "float32")

# shape, X, .raw, the larger of the set's / its controls' stored values (counts by genes), the
# largest rise in MiB (sets of 20 and 500 genes, the ribosomal genes, 20 hardly expressed
# genes; every state; 72-78 requests a row, the by-genes counts rows 12-30), a large point
BACKED = [
    ("small log by rows", SMALL, (LOG_S[0], "csr", *LOG_S[1:]), (RAW_S[0], "csr", RAW_S[1]), 0, 93, False),
    ("small log by genes", SMALL, (LOG_S[0], "csc", *LOG_S[1:]), (RAW_S[0], "csc", RAW_S[1]), 0, 56, False),
    ("small log dense", SMALL, (None, "dense", "float32", False), (RAW_S[0], "csr", RAW_S[1]), 0, 170, False),
    ("small counts by rows", SMALL, (RAW_S[0], "csr", RAW_S[1], True), None, 0, 108, False),
    ("deep log by rows", DEEP, (LOG_D[0], "csr", *LOG_D[1:]), (RAW_D[0], "csr", RAW_D[1]), 0, 132, True),
    ("deep log by genes", DEEP, (LOG_D[0], "csc", *LOG_D[1:]), (RAW_D[0], "csc", RAW_D[1]), 0, 94, True),
    ("deep counts by rows", DEEP, (RAW_D[0], "csr", RAW_D[1], True), None, 0, 142, True),
    ("deep counts by genes, 20 genes", DEEP, (RAW_D[0], "csc", RAW_D[1], True), None, 6_400_527, 267, True),
    ("deep counts by genes, 500 genes", DEEP, (RAW_D[0], "csc", RAW_D[1], True), None, 11_317_868, 391, True),
    ("deep counts by genes, ribosomal", DEEP, (RAW_D[0], "csc", RAW_D[1], True), None, 6_109_433, 257, True),
    ("tall log by rows", TALL, (3 * LOG_D[0], "csr", *LOG_D[1:]), (3 * RAW_D[0], "csr", RAW_D[1]), 0, 132, True),
    ("tall log by genes", TALL, (3 * LOG_D[0], "csc", *LOG_D[1:]), (3 * RAW_D[0], "csc", RAW_D[1]), 0, 117, True),
    ("tall counts by rows", TALL, (3 * RAW_D[0], "csr", RAW_D[1], True), None, 0, 146, True),
    ("wide log by rows", WIDE, (2 * LOG_D[0], "csr", *LOG_D[1:]), (2 * RAW_D[0], "csr", RAW_D[1]), 0, 268, True),
]


@pytest.mark.parametrize("name, shape, x, raw, columns, rise, large", BACKED, ids=[b[0] for b in BACKED])
def test_scoring_from_the_file_reserves_what_it_was_measured_to_take(monkeypatch, name, shape, x, raw,
                                                                    columns, rise, large):
    adata, choice = _dataset(shape, x, raw)
    if columns:  # the genes' means are kept: the set's and its controls' columns are known
        monkeypatch.setattr(sg, "kept_means", lambda *_a: np.zeros(shape[1]))
        monkeypatch.setattr(sg, "_column_values", lambda *_a: columns)
    said = genesets._disk_need(adata, choice, ["G1"]) / MIB
    assert said >= rise * 1.04, (said, rise)  # never under
    if large:
        assert said <= rise * 1.5, (said, rise)
    else:  # a small dataset: its fixed terms
        assert said <= rise + 96, (said, rise)


IN_MEMORY = [  # shape, X, the largest rise in MiB (72-78 requests a row), a large point
    ("small log by rows", SMALL, (LOG_S[0], "csr", *LOG_S[1:]), 33, False),
    ("small log by genes", SMALL, (LOG_S[0], "csc", *LOG_S[1:]), 13, False),
    ("small log dense", SMALL, (None, "dense", "float32", False), 21, False),
    ("small counts by rows", SMALL, (RAW_S[0], "csr", RAW_S[1], True), 145, False),
    ("small counts by genes", SMALL, (RAW_S[0], "csc", RAW_S[1], True), 158, False),
    ("deep log by rows", DEEP, (LOG_D[0], "csr", *LOG_D[1:]), 54, True),
    ("deep log by genes", DEEP, (LOG_D[0], "csc", *LOG_D[1:]), 26, False),
    ("deep counts by rows", DEEP, (RAW_D[0], "csr", RAW_D[1], True), 2_190, True),
    ("deep counts by genes", DEEP, (RAW_D[0], "csc", RAW_D[1], True), 3_542, True),
    ("tall log by rows", TALL, (3 * LOG_D[0], "csr", *LOG_D[1:]), 75, True),
]


@pytest.mark.parametrize("name, shape, x, rise, large", IN_MEMORY, ids=[m[0] for m in IN_MEMORY])
def test_scoring_in_memory_reserves_what_it_was_measured_to_take(monkeypatch, name, shape, x, rise, large):
    """0.98 said 2 B per stored value: 339 MiB for 32-43 on 178M log values, and with the
    shifted log's 13 B per value 2,651 for 3,542 on 185M counts stored by genes."""
    adata, choice = _dataset(shape, x)
    monkeypatch.setattr(activity, "lognorm_source", lambda _adata: choice)
    said = genesets._scoring_need(SimpleNamespace(is_large=False, adata=adata), "score_genes") / MIB
    assert said >= rise * 1.04, (said, rise)
    if large:
        assert said <= rise * 1.5, (said, rise)
    else:
        assert said <= rise + 64, (said, rise)


def test_the_judged_reads_follow_the_search():
    """``lognorm_source`` reads 2,000 cells of a matrix to tell counts from log values and 1,000
    more of the one that holds log values; .raw first, X only when .raw is not log values."""
    x, raw = (LOG_D[0], "csr", *LOG_D[1:]), (RAW_D[0], "csr", RAW_D[1])
    adata, choice = _dataset(DEEP, x, raw)
    per_x, per_raw = LOG_D[0] / DEEP[0], RAW_D[0] / DEEP[0]
    both = sg.SPARSE_READ_FACTOR * 8 * (3_000 * per_x + 2_000 * per_raw)
    assert sg.judging_bytes(adata, choice) == pytest.approx(both, rel=1e-3)
    raw_log = activity.Lognorm(adata.raw.X, choice.names, "log-normalised .raw", False, "raw/X")
    assert sg.judging_bytes(adata, raw_log) == pytest.approx(sg.SPARSE_READ_FACTOR * 8 * 3_000 * per_raw, rel=1e-3)
    by_genes, picked = _dataset(DEEP, (LOG_D[0], "csc", *LOG_D[1:]), (RAW_D[0], "csc", RAW_D[1]))
    assert sg.judging_bytes(by_genes, picked) < 16 * MIB  # its first columns only
    dense, picked = _dataset(SMALL, (None, "dense", "float32", False))
    assert sg.judging_bytes(dense, picked) == 3_000 * SMALL[1] * 4  # a dense read: what it returns


def test_the_estimate_from_a_file_does_not_grow_with_the_file():
    """Blocks of ``DISK_BLOCK_VALUES``, whatever the matrix holds: three times the cells add
    their per-cell arrays only."""
    deep = _dataset(DEEP, (LOG_D[0], "csc", *LOG_D[1:]))
    tall = _dataset(TALL, (3 * LOG_D[0], "csc", *LOG_D[1:]))
    more = sg.on_disk_bytes(*tall, ["G1"]) - sg.on_disk_bytes(*deep, ["G1"])
    assert more == pytest.approx(sg.MARGIN * sg.BYTES_PER_CELL * (TALL[0] - DEEP[0]), abs=2)
