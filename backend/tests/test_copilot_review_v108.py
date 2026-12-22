"""v1.08 review: a logistic regression has no significance counts, two groupings' ligand-receptor
comparisons are told apart, a one-digit cluster can be named, and the id of a result that is not
listed never stands for another result of its kind."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from scview.core import ccc_compare, de_results, offtarget, result_facts, results_store, selection_facts
from scview.core.claims import check_answer, resolve_tag
from tests import test_milo
from tests.test_copilot_all_results import _StoredAdaptor
from tests.test_copilot_every_kind import VOCAB, _ask, _change_data, _compare, _de


@pytest.fixture
def adaptor(tmp_path):
    a = test_milo.synthetic()
    a.obs["fine"] = a.obs["type"].astype(str)
    a.obs["leiden"] = [str(i % 14) for i in range(a.n_obs)]
    return _StoredAdaptor(tmp_path, "k", a)


# --- logistic regression ------------------------------------------------------------------------


def test_a_logistic_regression_gives_its_top_coefficients_and_no_counts(adaptor):
    rows = [SimpleNamespace(gene=g, logfoldchange=lfc, pval=None, pval_adj=None, stat=s)
            for g, lfc, s in (("MID", 5.0, 0.5), ("TOP", 3.0, 2.0), ("LOW", -3.0, -1.5), ("ZERO", 1.0, 0.0))]
    rid = de_results.remember("k", rows, method="logreg", adaptor=adaptor, comparison={
        "mode": "groups", "column": "cond", "group_a": "A", "group_b": "B", "n_a": 10, "n_b": 12})
    results_store.flush()
    context, sources = _ask(adaptor, view_context={"on_screen": {"kind": "de", "id": rid}})
    for ref in (f"result:cellde:{rid[:8]}", "result:screen"):
        fact, = [s for s in sources if s.ref == ref]
        assert "Highest in A by coefficient: TOP (+2), MID (+0.5)" in fact.evidence
        assert "higher in B, by coefficient: LOW (-1.5)" in fact.evidence and "no p values" in fact.evidence
        assert "genes up" not in fact.evidence and "adjusted p <" not in fact.evidence
        assert "0 up" not in fact.detail
        claim, = check_answer(f"A vs B gave 0 genes up in A and 0 down [{ref}].", sources, context, VOCAB)
        assert claim.verdict != "supported"


def test_a_logistic_regression_of_the_selected_cells_has_no_count(adaptor):
    n = adaptor.adata.n_obs
    sel = selection_facts.selection_hash(np.arange(50), n)
    row = SimpleNamespace(gene="G0", logfoldchange=1.0, pval=None, pval_adj=None, stat=2.0)
    de_results.remember("k", [row], method="logreg", adaptor=adaptor, comparison={
        "mode": "selection", "label": "selection", "n_a": 50, "n_b": n - 50, "cells": sel})
    results_store.flush()
    assert selection_facts.stored_de("k", sel)["n_sig"] is None


# --- ligand-receptor comparisons of two groupings -------------------------------------------------


def _compare_by(adaptor, groupby, monkeypatch) -> None:
    real = ccc_compare.remember
    with monkeypatch.context() as mp:
        mp.setattr(ccc_compare, "remember", lambda ad_, r: (setattr(r, "groupby", groupby), real(ad_, r)))
        _compare(adaptor, 0)


def test_two_groupings_are_told_apart_also_while_the_newer_is_being_written(adaptor, monkeypatch):
    _compare_by(adaptor, "type", monkeypatch)
    results_store.flush()
    gate = threading.Event()
    results_store._writer.submit(gate.wait)
    try:
        _compare_by(adaptor, "fine", monkeypatch)
        pending = ccc_compare.grounding_lines(adaptor, adaptor.adata.obs)
    finally:
        gate.set()
    results_store.flush()
    for lines, cites in (pending, ccc_compare.grounding_lines(adaptor, adaptor.adata.obs)):
        assert len(cites) == 2
        assert "between 'fine' groups" in lines[1] and "between 'type' groups" in lines[2]


def test_a_comparison_stored_with_the_old_label_names_its_grouping(adaptor, monkeypatch):
    _compare_by(adaptor, "type", monkeypatch)
    _compare_by(adaptor, "fine", monkeypatch)
    results_store.flush()
    index = results_store._read_index("k")
    for e in index:
        e["label"] = "Ligand-receptor change: cond B vs A"
    results_store._write_index("k", index)
    for _ in range(2):  # current, then stale
        lines, _cites = ccc_compare.grounding_lines(adaptor, adaptor.adata.obs)
        text = "\n".join(ln for ln in lines if ln.startswith("- [result:"))
        assert "cond B vs A, between 'fine' groups" in text and "cond B vs A, between 'type' groups" in text
        _change_data(adaptor.adata)


# --- one-character groups -------------------------------------------------------------------------


@pytest.mark.parametrize("question, named", [
    ("Are the markers of cluster 3 off-target?", True), ("clusters 1, 3 and 5?", True), ("clusters 5 and 3?", True),
    ("Is leiden 3 broad?", True), ("cluster_3", True), ("group 5 vs 3", True), ("Compare cluster 1 and cluster 3.", True),
    ("Do the 3 donors agree?", False), ("cluster 13", False), ("cluster 3.5", False), ("cluster 1 and 3 donors", False),
    ("the top 3 genes of cluster 1", False), ("resolution 3", False),
])
def test_a_one_digit_group_is_named_only_as_a_group(question, named):
    fact = result_facts.Fact(ref="r", title="t", detail="d", terms=("3",), columns=("leiden",))
    assert bool(result_facts.score(fact, question)) is named


def test_a_letter_group_is_named_in_its_own_case():
    fact = result_facts.Fact(ref="r", title="t", detail="d", terms=("A",))
    assert result_facts.score(fact, "group A vs B") and not result_facts.score(fact, "is this cluster a doublet?")


def test_a_named_or_highlighted_one_digit_cluster_gets_its_off_target_numbers(adaptor):
    for i in range(12):
        offtarget.remember(adaptor, {
            "group_col": "leiden", "group": str(i), "genes": [{"gene": f"BROAD{i}", "verdict": "broad"}],
            "summary": {"n_genes": 9, "n_flagged": 2,
                        "counts": {"broad": 1, "restricted": 4, "enhanced": 3, "not_in_hpa": 1}}})
    results_store.flush()

    def text(query="", view=None) -> str:
        return "\n".join(offtarget.grounding_lines(adaptor, adaptor.adata.obs, query, view)[0])

    assert "BROAD3)" not in text("off-target?") and "BROAD3)" not in text("off-target in the 3 donors?")
    assert "BROAD3)" in text("Are the markers of cluster 3 off-target?")
    assert "BROAD3)" in text("off-target?", {"highlighted": {"column": "leiden", "value": "3"}})
    assert "BROAD3)" not in text("off-target?", {"highlighted": {"column": "type", "value": "3"}})


# --- the id of a result that is not listed --------------------------------------------------------


def test_an_unlisted_id_is_an_unknown_citation(adaptor):
    _de(adaptor, 0)
    results_store.flush()
    old, = results_store.entries("k", "de")
    results_store.delete("k", old["id"])
    _de(adaptor, 1)
    results_store.flush()
    context, sources = _ask(adaptor)
    refs = [s.ref for s in sources]
    now, = [r for r in refs if r.startswith("result:cellde")]
    text = "The run had 1 gene up, 10 vs 12 cells"
    gone = f"result:cellde:{old['id'][:8]}"
    assert resolve_tag(gone, refs) == [] and resolve_tag(gone.removeprefix("result:"), refs) == []
    claim, = check_answer(f"{text} [{gone}].", sources, context, VOCAB)
    assert claim.refs == [] and claim.verdict == "uncertain" and "isn't one of the facts given" in claim.reason
    for tag in ("result:cellde", "cellde", now, now + "00112233"):  # bare, by id, by a longer id
        assert resolve_tag(tag, refs) == [now]
    assert check_answer(f"{text} [result:cellde].", sources, context, VOCAB)[0].verdict == "supported"
