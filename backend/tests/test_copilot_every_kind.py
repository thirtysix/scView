"""v1.08: the kinds the co-pilot still got newest-only (or not at all) follow the rules of
core/result_facts.py: ligand-receptor comparisons, merge checks, count-split checks, TF motif
runs, motifs in differential peaks, off-target lookups and cell-level DE. Every current run has
its own tag, a stale one (chromVAR too) is listed without its numbers, a deleted one is gone,
and the claims ledger confirms nothing from a stale one."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scview.core import (
    atac_chromvar,
    atac_motifs,
    ccc_compare,
    de_results,
    merge_check,
    modality_store,
    offtarget,
    provenance,
    result_facts,
    results_store,
    split_markers,
    tf_motifs,
)
from scview.core.assistant import _assemble
from scview.core.claims import Vocab, check_answer, resolve_tag
from scview.core.rag.router import named_result_facets
from tests import test_milo
from tests.test_copilot_all_results import _StoredAdaptor

VOCAB = Vocab(genes=frozenset(), groups=[], numeric_groups=frozenset())


def _change_data(adata) -> None:
    provenance.record_step(adata, step="normalization", tool="scanpy")


def _ask(adaptor, query: str = "", view_context: dict | None = None):
    return _assemble(adaptor, extra_context="", extra_sources=None, app_context="", app_sources=None,
                     view_context=view_context, include_data_grounding=True, data_facets=["groups", "markers"],
                     query=query)


# --- two runs of each kind, of different comparisons ------------------------------------------


def _compare(adaptor, i: int) -> None:
    a, b = ("A", "B") if i == 0 else ("B", "A")
    table = pd.DataFrame({
        "call": ["gained"], "source": ["t0"], "target": ["t1"], "ligand_complex": [f"LIG{i}"],
        "receptor_complex": ["REC"], "lr_means_a": [0.5], "lr_means_b": [2.5], "p_adj": [0.01]})
    ccc_compare.remember(adaptor, ccc_compare.CompareResult(
        id=uuid.uuid4().hex, dataset_id="k", groupby="type", condition="cond", a=a, b=b, resource="consensus",
        species="human", matrix_source="X", groups=["t0", "t1"], sizes_a=[10, 10], sizes_b=[10, 10],
        dropped_groups={}, expr_prop=0.1, n_perms=50, min_cells=5, n_interactions=1, table=table,
        counts_a=np.zeros((2, 2)), counts_b=np.eye(2), strength_a=np.zeros((2, 2)), strength_b=np.eye(2),
        replicates={}, composition=[]))


def _merge(adaptor, i: int) -> None:
    merge_check.remember(adaptor, {
        "reference": ["type", "cond"][i], "reference_exists": True, "method": "leiden", "resolution": 1.0,
        "train_resolution": 1.2, "train": {"n_clusters": 6, "ari": 0.8},
        "thresholds": {"merge_max_genes": 10, "padj": 0.05},
        "pairs": [{"a": f"m{i}", "b": "x", "adjacency": 0.3, "evidence": "held_out", "n_genes": 3, "up": [],
                   "down": [], "candidate": True}]})


def _split(adaptor, i: int) -> None:
    split_markers.remember(adaptor, {
        "reference": ["type", "cond"][i], "reference_exists": True, "n_keep_enough": 1, "n_kept": 40,
        "n_ordinary": 90, "train": {"ari": 0.8}, "thresholds": {"keeps_enough": 10},
        "groups": [{"tested": True, "lost": [f"LOST{i}"], "kept": [], "group": "g", "n_kept": 38, "n_ordinary": 50}]})


def _tf(adaptor, i: int) -> None:
    column, groups = [("type", ["t0", "t1"]), ("cond", ["A", "B"])][i]
    rows = [{"motif": f"TF{i}{j}", "motif_id": f"MA{j}", "k": 5, "n": 20, "padj": 0.001} for j in range(5)]
    tf_motifs.remember(adaptor, {
        "result_id": uuid.uuid4().hex, "column": column, "assembly": "hg38", "N": 9000,
        "groups": [{"group": g, "rows": rows} for g in groups]})


def _atac(adaptor, i: int) -> None:
    column, group = [("type", "t0"), ("cond", "A")][i]
    table = pd.DataFrame({"group": [group], "motif_id": ["MA1"], "motif": [f"PEAKTF{i}"], "pval": [1e-9],
                          "pval_adj": [1e-7], "fold_enrichment": [2.5]})
    atac_motifs.remember(adaptor, "k", atac_motifs.MotifEnrichment(
        uuid.uuid4().hex, "da", column, [group], table, {group: {"n_query": 321}},
        {"scan_format": atac_motifs.FORMAT, "p_max": 0.005}, "m", "GRCh38", {}, "now"))


def _offtarget(adaptor, i: int) -> None:
    offtarget.remember(adaptor, {
        "group_col": "type", "group": f"t{i}", "genes": [{"gene": f"BROAD{i}", "verdict": "broad"}],
        "summary": {"n_genes": 9, "n_flagged": 2,
                    "counts": {"broad": 1, "restricted": 4, "enhanced": 3, "not_in_hpa": 1}}})


def _de(adaptor, i: int) -> None:
    rows = [SimpleNamespace(gene=f"UP{i}", logfoldchange=3.0, pval=1e-9, pval_adj=1e-7, stat=9.0),
            SimpleNamespace(gene="FLAT", logfoldchange=0.0, pval=0.9, pval_adj=0.9, stat=0.1)]
    a, b = ("A", "B") if i == 0 else ("B", "A")
    de_results.remember("k", rows, method=["wilcoxon", "t-test"][i], adaptor=adaptor, comparison={
        "mode": "groups", "column": "cond", "group_a": a, "group_b": b, "n_a": 10, "n_b": 12})


KINDS = {  # one run, the base tag, text only the first / second run's numbers have, the first run's title
    "ccc_compare": (_compare, "result:communication_compare", "LIG{}", "Ligand-receptor change: cond B vs A"),
    "merge_check": (_merge, "result:merge_check", "merge candidate: m{}", "Merge check of 'type'"),
    "count_split": (_split, "result:count_split", "LOST{}", "Count-split marker check of 'type'"),
    "tf_motifs": (_tf, "result:tfmotifs", "TF{}0", "Upstream TF candidates (promoter motifs): 'type'"),
    "atac_motif_enrichment": (_atac, "result:atacmotifs", "PEAKTF{}", "Motifs in differential peaks by type"),
    "de": (_de, "result:cellde", "UP{}", "All cells: A vs B (Wilcoxon)"),
    "offtarget": (_offtarget, "result:offtarget", "BROAD{}", "Off-target (HPA): type t0 markers"),
}


def _mine(sources, base):
    return [s for s in sources if s.ref == base or s.ref.startswith(f"{base}:")]


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_run_of_a_kind_has_its_own_tag_then_is_listed_as_stale(kind, tmp_path, monkeypatch):
    run, base, marker, title = KINDS[kind]
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    run(adaptor, 0)
    results_store.flush()
    run(adaptor, 1)
    pending = _mine(_ask(adaptor)[1], base)[0].ref
    results_store.flush()
    ids = [e["id"] for e in results_store.entries("k", kind)]
    assert len(ids) == 2

    context, sources = _ask(adaptor)
    mine = _mine(sources, base)
    assert [s.ref for s in mine] == [f"{base}:{i[:8]}" for i in ids] and pending == mine[0].ref
    assert marker.format(1) in context
    if kind == "offtarget":  # one line each: both have their numbers
        assert marker.format(0) in context
    else:
        assert f"- [{mine[1].ref}] {title}" in context and marker.format(0) not in context
        asked, _ = _ask(adaptor, view_context={"on_screen": {"kind": "x", "id": ids[1]}})
        assert marker.format(0) in asked and marker.format(1) in asked
        for q in ("What did each of them find?", "List every result I have.", "What did the runs find?",
                  "Which were lost, per clustering?"):
            asked, _ = _ask(adaptor, q)
            assert marker.format(0) in asked and marker.format(1) in asked, q
    # A bare or an id tag finds this kind's results and no other's.
    refs = [s.ref for s in sources]
    assert resolve_tag(base, refs) == [s.ref for s in mine]
    assert resolve_tag(mine[1].ref, refs) == [mine[1].ref]
    assert resolve_tag(mine[1].ref.removeprefix("result:"), refs) == [mine[1].ref]

    monkeypatch.setattr(results_store, "load", lambda *a: pytest.fail("a stored result was read again"))
    if kind != "atac_motif_enrichment":  # its named-TF facts read the newest run
        assert _ask(adaptor)[0] == context
    monkeypatch.undo()

    numbers = mine[0].evidence
    _change_data(adaptor.adata)
    context, sources = _ask(adaptor)
    now = _mine(sources, base)
    assert [s.ref for s in now] == [s.ref for s in mine] and all(s.stale for s in now)
    assert "normalisation rerun after this result" in context and "must be re-run" in context and title in context
    assert marker.format(0) not in context and marker.format(1) not in context
    for tag in (base, mine[0].ref):
        for claim in check_answer(f"{numbers.splitlines()[0].lstrip('- ')} [{tag}].", sources, context, VOCAB):
            assert claim.verdict != "supported"

    run(adaptor, 1)  # run again: current, and the earlier one of that comparison is not listed
    for _ in range(2):
        context, sources = _ask(adaptor)
        assert marker.format(1) in context
        assert sorted(s.stale for s in _mine(sources, base)) == [False, True]
        results_store.flush()


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_deleted_run_is_not_offered(kind, tmp_path):
    run, base, marker, _ = KINDS[kind]
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    run(adaptor, 0)
    results_store.flush()
    assert marker.format(0) in _ask(adaptor)[0]
    entry, = results_store.entries("k", kind)
    results_store.delete("k", entry["id"])
    context, sources = _ask(adaptor)
    assert marker.format(0) not in context and _mine(sources, base) == []


def test_off_target_lines_beyond_the_limit_are_listed_and_a_named_one_gets_its_numbers(tmp_path):
    facts = [result_facts.Fact(ref=f"result:offtarget:{i:08d}", title=f"t{i} markers", detail=f"t{i}: 77{i} broad",
                               terms=(f"t{i}",)) for i in range(8)]
    lines, cites = result_facts.line_block("Off", facts, "is t7 broad?", None, ["- note"], limit=3)
    assert [i for i in range(8) if f"77{i} broad" in "\n".join(lines)] == [0, 1, 7]
    assert "- t5 markers: listed only, its numbers are not in this context [result:offtarget:00000005]" in lines
    assert len(cites) == 8 and lines[-1] == "- note"
    assert result_facts.line_block("Off", []) == ([], [])


def test_the_highlighted_group_gets_its_own_tf_candidates(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    _tf(adaptor, 0)
    results_store.flush()
    whole = "\n".join(tf_motifs.grounding_lines(adaptor)[0])
    assert "candidates, t0" in whole and "candidates, t1" in whole and "TF03" not in whole
    one = "\n".join(tf_motifs.grounding_lines(
        adaptor, view_context={"highlighted": {"column": "type", "value": "t1"}})[0])
    assert "candidates, t0" not in one and "TF04" in one  # up to 5 for the one group


# --- cell-level DE ----------------------------------------------------------------------------


def test_pseudobulk_runs_are_not_cell_level_and_an_unrecorded_run_is_not_vouched_for(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    row = SimpleNamespace(gene="UP9", logfoldchange=3.0, pval=1e-9, pval_adj=1e-7, stat=9.0)
    groups = {"mode": "groups", "column": "cond", "group_a": "A", "group_b": "B"}
    de_results.remember("k", [row], method="pseudobulk", comparison=groups, adaptor=adaptor)
    results_store.flush()
    assert de_results.grounding_lines(adaptor, adaptor.adata.obs) == ([], [])
    # Stored without the data's fingerprint: nobody can say whether it is current.
    de_results.remember("k", [row], comparison=groups)
    results_store.flush()
    lines, cites = de_results.grounding_lines(adaptor, adaptor.adata.obs)
    assert len(cites) == 1 and cites[0][3] and "UP9" not in "\n".join(lines)
    assert "without a record of the data" in cites[0][2]


def test_a_cell_level_claim_is_checked_against_its_run(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    _de(adaptor, 0)
    results_store.flush()
    context, sources = _ask(adaptor)
    ref = _mine(sources, "result:cellde")[0].ref
    assert "1 genes up and 0 down in A" in context and "every cell as a replicate" in context
    assert check_answer(f"10 vs 12 cells were compared [{ref}].", sources, context, VOCAB)[0].verdict != "refuted"
    assert check_answer(f"There is 1 gene up in A [{ref}].", sources, context, VOCAB)[0].verdict == "supported"


def test_de_tags_do_not_collide():
    refs = ["result:deaudit:aaaa0000", "result:deconvolution", "result:cellde:bbbb0000", "result:pseudobulk:cccc0000",
            "result:celltypes:cell_type"]
    assert resolve_tag("result:cellde", refs) == ["result:cellde:bbbb0000"]
    assert resolve_tag("result:cellde", [r for r in refs if "cellde" not in r]) == []
    assert resolve_tag("deaudit", refs) == ["result:deaudit:aaaa0000"]
    assert resolve_tag("celltypes", refs) == ["result:celltypes:cell_type"]
    assert resolve_tag("merge_check", ["result:merge_check:dddd0000", *refs]) == ["result:merge_check:dddd0000"]
    assert resolve_tag("count_split", ["result:count_split:dddd0000", *refs]) == ["result:count_split:dddd0000"]
    # [result:communication] stays the runs, not their comparison
    pair = ["result:communication:aaaa0000", "result:communication_compare:bbbb0000"]
    assert resolve_tag("result:communication", pair) == pair[:1]
    assert resolve_tag("result:communication_compare", pair) == pair[1:]


# --- chromVAR: one run per dataset ------------------------------------------------------------


def _chromvar(adaptor, root, scan_format: int = atac_motifs.FORMAT, cells: str | None = None) -> dict:
    summary = {"run_id": uuid.uuid4().hex[:12], "n_cells": 600, "n_peaks_used": 5000, "iterations": 50,
               "scan_format": scan_format, "cells_fingerprint": cells or adaptor.cells_fingerprint(),
               "motif_ids": ["MA1"], "motif_names": ["CVTF"], "variability": [4.56], "p": [0.001], "padj": [0.001],
               "n_hits": [10], "n_nan": [0]}
    folder = modality_store.store_dir(root, "k")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / atac_chromvar.SUMMARY).write_text(json.dumps(summary))
    atac_chromvar.keep(adaptor, summary)
    results_store.flush()
    return summary


@pytest.mark.parametrize("why", ["data", "cells", "scan"])
def test_a_stale_chromvar_run_is_listed_and_the_current_one_keeps_the_bare_tag(why, tmp_path, monkeypatch):
    from scview.config import get_settings

    monkeypatch.setattr(get_settings(), "DATA_DIR", tmp_path)
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    _chromvar(adaptor, tmp_path)
    context, sources = _ask(adaptor)
    assert [(s.ref, s.stale) for s in _mine(sources, atac_chromvar.TAG)] == [(atac_chromvar.TAG, False)]
    assert "CVTF (MA1) 4.56" in context

    old = _chromvar(adaptor, tmp_path, **{"scan": {"scan_format": 1}, "cells": {"cells": "other"}, "data": {}}[why])
    if why == "data":
        _change_data(adaptor.adata)
    context, sources = _ask(adaptor)
    assert [(s.ref, s.stale) for s in _mine(sources, atac_chromvar.TAG)] == [
        (f"{atac_chromvar.TAG}:{old['run_id'][:8]}", True)]
    assert "CVTF" not in context and "must be re-run" in context
    assert {"data": "normalisation rerun", "cells": "cells changed", "scan": "before scView 1.7"}[why] in context
    claim, = check_answer("CVTF has a variability of 4.56 [result:chromvar].", sources, context, VOCAB)
    assert claim.verdict == "uncertain"

    results_store.delete("k", old["run_id"])
    assert _mine(_ask(adaptor)[1], atac_chromvar.TAG) == []


def test_a_stale_motif_enrichment_of_an_old_scan_is_listed(tmp_path):
    adaptor = _StoredAdaptor(tmp_path, "k", test_milo.synthetic())
    table = pd.DataFrame({"group": ["t0"], "motif_id": ["MA1"], "motif": ["OLDTF"], "pval": [1e-9],
                          "pval_adj": [1e-7], "fold_enrichment": [2.5]})
    res = atac_motifs.MotifEnrichment(uuid.uuid4().hex, "da", "type", ["t0"], table, {"t0": {"n_query": 321}}, {},
                                      "m", "GRCh38", {}, "now")
    atac_motifs.remember(adaptor, "k", res)
    for _ in range(2):  # before its write lands, and after
        context, sources = _ask(adaptor, "is OLDTF enriched in the peaks?")
        assert [s.stale for s in _mine(sources, atac_motifs.TAG)] == [True]
        assert "fold 2.50" not in context and "wrong sign" in context
        results_store.flush()


# --- routing ----------------------------------------------------------------------------------


@pytest.mark.parametrize("question, facet", [
    ("What did the Wilcoxon run find?", "groups"), ("Is the merge check out of date?", "groups"),
    ("Which clusters keep markers in the count split?", "markers"), ("Are they off-target?", "markers"),
    ("Which upstream TFs were proposed?", "groups"),
])
def test_a_question_naming_the_result_gets_its_facet(question, facet):
    assert facet in named_result_facets(question)


def test_only_a_question_about_several_results_fills_the_context():
    from scview.core.result_facts import _SEVERAL_RX

    for q in ("What did each of the two Milo runs find?", "List every analysis result I have", "lost, per clustering?",
              "Which did the merge checks suggest, for each clustering checked?", "Compare the two pseudobulk results"):
        assert _SEVERAL_RX.search(q), q
    for q in ("What is the difference between the two conditions?", "Are all my cells good quality?",
              "Is there a doublet problem in every cluster?", "Which TFs are active in all monocytes?"):
        assert not _SEVERAL_RX.search(q), q
