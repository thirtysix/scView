"""v1.07: the co-pilot never denies a stored result. One computed before the data changed is
listed as stale, by its tag and what it compared, without its numbers, and the claims
ledger never checks a number against it; ligand-receptor runs, Milo, neighbourhood DE and
DE audits reach the co-pilot like pseudobulk DE does: every stored one, not only the newest."""

from __future__ import annotations

import dataclasses
import re
import uuid
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.api.v1.de import differential_expression_trend
from scview.core import (
    ccc,
    cytokine_activity,
    de_audit,
    de_results,
    milo,
    milode,
    mixscape,
    provenance,
    pseudobulk,
    result_facts,
    results_store,
    selection_facts,
)
from scview.core import composition as comp
from scview.core.assistant import ChatSource, _assemble, build_grounding_context
from scview.core.claims import Vocab, check_answer, resolve_tag
from scview.core.composition import composition_test
from tests import test_milo, test_milode, test_mixscape
from tests.test_composition_design import _obs as _depot_obs
from tests.test_copilot_all_results import _DM, _register, _StoredAdaptor
from tests.test_de_trend_api import _req
from tests.test_pseudobulk_trend import _adata

VOCAB = Vocab(genes=frozenset(), groups=[], numeric_groups=frozenset())


def _change_data(adata) -> None:
    """A step that changes the values: every result stored before is stale."""
    provenance.record_step(adata, step="normalization", tool="scanpy")


def _fact(i: int, stale: str | None = None, terms=()) -> result_facts.Fact:
    return result_facts.Fact(ref=f"result:x:{i:08d}", title=f"run {i}", detail=f"run {i}: 777{i} genes",
                             lines=[f"- line of run {i}"], terms=tuple(terms), when=1.7e9 - i,
                             result_id=f"{i:08d}", stale=stale)


# --- the layout (core/result_facts.py) ------------------------------------------------


def test_a_stale_result_is_listed_without_numbers_and_never_chosen():
    facts = [_fact(0), _fact(1, stale="cells filtered after this result", terms=["L5"])]
    view = {"on_screen": {"kind": "de", "id": "00000001"}}  # named by the question and on screen
    lines, cites = result_facts.block("Things", facts, "what changed at L5?", view, ["- a note"])
    text = "\n".join(lines)
    assert lines[:4] == ["\n## Things", "- run 0: 7770 genes [result:x:00000000].", "- line of run 0", "- a note"]
    assert "- [result:x:00000001] run 1 (" in text and "STALE, cells filtered after this result" in text
    assert "must be re-run" in text and "never say there is no such result" in text
    assert "7771" not in text and "line of run 1" not in text
    assert [(c[0], c[3]) for c in cites] == [("result:x:00000000", False), ("result:x:00000001", True)]
    assert "7771" not in "".join(cites[1][1:3])


def test_only_stale_results_and_the_cap_on_them():
    n = result_facts.MAX_STALE + 2
    lines, cites = result_facts.block("Things", [_fact(i, stale="why") for i in range(n)])
    assert lines[0] == "\n## Things: no current result, only stale ones"
    assert len(cites) == result_facts.MAX_STALE and "- 2 older stale results of this kind are not listed." in lines
    assert result_facts.block("Things", []) == ([], [])


# --- the kinds that dropped their stale results ------------------------------------------


async def test_a_stale_de_run_is_not_denied_and_its_numbers_are_not_checked(tmp_path):
    a = _adata()
    adaptor = _StoredAdaptor(tmp_path, "x", a)
    run = await differential_expression_trend("x", _req(), _DM(adaptor))
    results_store.flush()
    _change_data(a)  # the run is still the one in memory

    ref = f"result:pseudobulk:{run.result_id[:8]}"
    context, sources = build_grounding_context(adaptor, {"groups"}, query="Which genes rise from L1 to L5?")
    assert "## Pseudobulk DE (donors as replicates): no current result, only stale ones" in context
    assert f"- [{ref}] All cells: trend over L1 < L2 < L3 < L4 < L5" in context
    assert "STALE, normalisation rerun after this result" in context
    assert "genes with a linear trend" not in context
    source, = [s for s in sources if s.ref == ref]
    assert source.stale and "stale" not in source.model_dump()

    n_sig = sum(g.pval_adj < 0.05 for g in run.genes)
    for tag in (ref, "result:pseudobulk"):
        claim, = check_answer(f"{n_sig} genes have a linear trend [{tag}].", sources, context, VOCAB)
        assert claim.verdict == "uncertain" and "computed before the data changed" in claim.reason

    # Run again: the new run answers for the comparison, the superseded one is not listed.
    again = await differential_expression_trend("x", _req(), _DM(adaptor))
    results_store.flush()
    assert [(f.ref, f.stale) for f in pseudobulk.copilot_facts(adaptor)] == [
        (f"result:pseudobulk:{again.result_id[:8]}", None)]


def test_stale_composition_and_cytokine_runs_are_listed(tmp_path):
    obs = _depot_obs()
    adata = ad.AnnData(np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
    adaptor = _StoredAdaptor(tmp_path, "z", adata)
    rid = comp.remember(adaptor, composition_test(adata.obs, "depot", "sample", "group"))
    cytokine_activity.remember(adaptor, ("k",), {
        "mode": "groups", "groupby": "group", "reference": "rest", "n_shared_genes": 600,
        "n_permutations": 200, "species": "human",
        "top": [{"group": "g0", "cytokines": [{"cytokine": "IFN1", "z": 42.5}]}]})
    results_store.flush()
    lines, _ = cytokine_activity.grounding_lines(adaptor)
    assert "IFN1 z=42.5" in "\n".join(lines)

    _change_data(adata)
    lines, cites = comp.grounding_lines(adaptor, adata.obs)
    assert [(c[0], c[3]) for c in cites] == [(f"result:composition:{rid[:8]}", True)]
    assert "Composition of" in lines[1] and "FDR" not in "\n".join(lines)
    lines, cites = cytokine_activity.grounding_lines(adaptor)
    assert len(cites) == 1 and cites[0][3] and "each 'group' group vs the rest" in lines[1]
    assert "42.5" not in "\n".join(lines)


# --- the kinds that gave only their newest result -----------------------------------------


def _ccc_run(subset: str) -> ccc.Result:
    table = pd.DataFrame({
        "source": ["t0"], "target": ["t1"], "ligand_complex": ["LIG1"], "receptor_complex": ["REC1"],
        "lr_means": [1.0], "magnitude_rank": [0.001], "specificity_rank": [0.001]})
    return ccc.Result(id=uuid.uuid4().hex, dataset_id="k", groupby="type", subset=("cond", subset),
                      resource="consensus", species="human", matrix_source="X", groups=["t0", "t1"],
                      group_sizes=[10, 10], dropped_groups={}, expr_prop=0.1, n_perms=50, n_resource=3,
                      table=table, elapsed_seconds=0.1)


def _audit(a: str, b: str) -> de_audit.AuditResult:
    return de_audit.AuditResult(
        label=f"All cells: {a} vs {b} (Wilcoxon)", comparison={"column": "cond", "group_a": a, "group_b": b},
        donor_key="donor", method="wilcoxon", scheme="paired", n_donors_a=4, n_donors_b=4, n_cells_a=10,
        n_cells_b=10, n_genes_tested=50, observed=20, null_counts=[1, 2], n_possible=8, exhaustive=False,
        empirical_p=0.33, stopped=None, permutation_note=None, qq={}, pseudobulk=None, pseudobulk_note=None,
        cell_only=[], n_cell_only=0, verdict="20 genes at cell level", seconds=0.1)


def _runs(kind: str):
    """The module, its AnnData and two runs of different comparisons, oldest first."""
    if kind == "ccc":
        return ccc, test_milo.synthetic(), [_ccc_run("A"), _ccc_run("B")]
    if kind == "de_audit":
        return de_audit, test_milo.synthetic(), [_audit("A", "B"), _audit("B", "A")]
    if kind == "milo":
        a = test_milo.synthetic()
        r = test_milo._run(a)
        return milo, a, [r, dataclasses.replace(r, conditions=["B", "A"], n_samples={"B": 4, "A": 4})]
    a = test_milode.synthetic()
    r = test_milode._run(a, k=15)
    # the same condition column: the store key does not tell the two pairs apart
    return milode, a, [r, dataclasses.replace(r, conditions=["B", "A"])]


NAMES = {  # what the older run's line says, and the base tag
    "ccc": ("within cond = A", "result:communication"),
    "milo": ("Milo neighbourhoods: B vs A", "result:milo"),
    "milode": ("Neighbourhood DE: B vs A", "result:milode"),
    "de_audit": ("DE audit: All cells: A vs B", "result:deaudit"),
}


@pytest.mark.parametrize("kind", list(NAMES))
def test_every_run_of_a_kind_reaches_the_copilot_then_is_listed_as_stale(kind, tmp_path, monkeypatch):
    module, adata, (first, second) = _runs(kind)
    adaptor = _StoredAdaptor(tmp_path, "k", adata)
    name, base = NAMES[kind]
    module.remember(adaptor, first)
    module.remember(adaptor, second)
    pending = [f.ref for f in _facts(module, kind, base, adaptor)][:1]
    results_store.flush()

    context, sources = build_grounding_context(adaptor, {"groups"})
    mine = [s for s in sources if s.ref.startswith(f"{base}:")]
    ids = [e["id"] for e in results_store.entries("k", module.KIND if hasattr(module, "KIND") else kind)]
    assert [s.ref for s in mine] == [f"{base}:{i[:8]}" for i in ids] and len(ids) == 2
    assert pending == [mine[0].ref]  # the same tag before the write landed
    assert name in context.split(f"- [{mine[1].ref}]")[1].split("\n")[0]
    # Numbers for the newest only, and for the older one when it is asked about (here: on screen).
    assert f"### [{mine[0].ref}]" in context and f"### [{mine[1].ref}]" not in context
    asked, _ = build_grounding_context(adaptor, {"groups"}, view_context={"on_screen": {"kind": "de", "id": ids[1]}})
    assert all(f"### [{s.ref}]" in asked for s in mine)

    # Described once: the next question reads no stored result again.
    monkeypatch.setattr(results_store, "recall", lambda *a: pytest.fail("read again"))
    assert build_grounding_context(adaptor, {"groups"})[0] == context

    _change_data(adata)
    context, sources = build_grounding_context(adaptor, {"groups"})
    mine_now = [s for s in sources if s.ref.startswith(f"{base}:")]
    assert [s.ref for s in mine_now] == [s.ref for s in mine] and all(s.stale for s in mine_now)
    assert f"### [{mine[0].ref}]" not in context and f"[{mine[0].ref}]." not in context


def _facts(module, kind, base, adaptor):
    return result_facts.collect(adaptor, kind, base, module._describe, adaptor.adata.obs, by_label=kind == "milode")


def test_the_same_comparison_again_is_listed_once(tmp_path):
    adata = test_milo.synthetic()
    adaptor = _StoredAdaptor(tmp_path, "k", adata)
    de_audit.remember(adaptor, _audit("A", "B"))
    results_store.flush()
    de_audit.remember(adaptor, _audit("A", "B"))  # its write may not have landed yet
    assert len(de_audit.grounding_lines(adaptor)[1]) == 1
    results_store.flush()
    assert len(de_audit.grounding_lines(adaptor)[1]) == 1


def test_a_result_whose_groups_are_gone_is_listed_as_stale(tmp_path):
    adata = test_milo.synthetic()
    adaptor = _StoredAdaptor(tmp_path, "k", adata)
    ccc.remember(adaptor, _ccc_run("A"))
    results_store.flush()
    adata.obs["type"] = adata.obs["type"].cat.rename_categories({"t0": "T cells"})
    lines, cites = ccc.grounding_lines(adaptor, adata.obs)
    assert len(cites) == 1 and cites[0][3] and "LIG1" not in "\n".join(lines)


def test_a_mixscape_run_with_other_labels_leaves_the_earlier_one_stale(tmp_path):
    a, _ = test_mixscape.planted()
    adaptor = _StoredAdaptor(tmp_path, "m", a)
    a.obs["target2"] = a.obs["perturbation"].cat.rename_categories({"B": "C"})
    for labels in ("perturbation", "target2"):
        res, cols = mixscape.run(a, mixscape.Params(labels=labels, control="NT", lda=False))
        mixscape.save(a, res, cols)
        mixscape.remember(adaptor, res)
    results_store.flush()
    context, sources = build_grounding_context(adaptor, {"groups"})
    refs = {s.ref: s for s in sources if s.ref.startswith(mixscape.TAG)}
    old, = [r for r in refs if r != mixscape.TAG]  # the current run keeps the kind's own tag
    assert not refs[mixscape.TAG].stale and refs[old].stale
    assert f"- [{old}] Mixscape on 'perturbation' vs 'NT' (" in context
    assert context.count("KO fraction per target") == 1

    _change_data(a)  # the last run, still in memory, is stale too
    context, _ = build_grounding_context(adaptor, {"groups"})
    assert "KO fraction per target" not in context and "Mixscape on 'target2' vs 'NT'" in context


# --- a run still in memory whose stored entry is gone, and pinned runs ------------------------


def _mixscape_run(adaptor) -> None:
    res, cols = mixscape.run(adaptor.adata, mixscape.Params(labels="perturbation", control="NT", lda=False))
    mixscape.save(adaptor.adata, res, cols)
    mixscape.remember(adaptor, res)


def _pseudobulk_run(adaptor) -> None:
    params = {"mode": "groups", "column": "cond", "group_a": "B", "group_b": "A", "method": "pseudobulk",
              "pb_label": "All cells: B vs A (pseudobulk DESeq2)", "n_sig": 777, "n_tested": 900}
    rid = de_results.remember("k", [], method="pseudobulk", comparison=params, adaptor=adaptor)
    pseudobulk.remember(adaptor, {**params, "result_id": rid})


def _cytokine_run(adaptor) -> None:
    cytokine_activity.remember(adaptor, ("k",), {
        "mode": "groups", "groupby": "type", "reference": "rest", "n_shared_genes": 600, "n_permutations": 200,
        "species": "human", "top": [{"group": "t0", "cytokines": [{"cytokine": "IFN1", "z": 42.5}]}]})


REMEMBER = {  # one run of each kind, and text only its numbers have
    "de_audit": (lambda ad_: de_audit.remember(ad_, _audit("A", "B")), "20 genes at cell level"),
    "ccc": (lambda ad_: ccc.remember(ad_, _ccc_run("A")), "LIG1"),
    "composition": (lambda ad_: comp.remember(ad_, composition_test(ad_.adata.obs, "cond", "donor", "type")),
                    "groups at FDR <"),
    "de": (_pseudobulk_run, "777 of 900"),
    "cytokine": (_cytokine_run, "z=42.5"),
    "mixscape": (_mixscape_run, "KO fraction per target"),
}


def _adaptor_for(kind: str, root):
    adata = test_mixscape.planted()[0] if kind == "mixscape" else test_milo.synthetic()
    return _StoredAdaptor(root, "k", adata)


@pytest.mark.parametrize("kind", list(REMEMBER))
async def test_a_deleted_result_is_not_offered_from_memory(kind, client, dataset_manager):
    """Through the real delete route: the last run was read as "not written yet", so deleting
    a stale result made it current again, with its numbers."""
    adaptor = _adaptor_for(kind, dataset_manager.data_dir)
    _register(dataset_manager, "k")
    run, numbers = REMEMBER[kind]
    run(adaptor)
    results_store.flush()
    assert numbers in build_grounding_context(adaptor, {"groups"})[0]
    entry, = results_store.entries("k", kind)
    _change_data(adaptor.adata)
    assert numbers not in build_grounding_context(adaptor, {"groups"})[0]
    r = await client.delete(f"/api/v1/datasets/k/results/{entry['id']}")
    assert r.status_code == 200, r.text
    context, sources = build_grounding_context(adaptor, {"groups"})
    assert numbers not in context and not any(entry["id"][:8] in s.ref for s in sources)


@pytest.mark.parametrize("kind", list(REMEMBER))
def test_a_run_without_a_stored_entry_is_offered_until_the_data_changes(kind, tmp_path, monkeypatch):
    """Not written yet, or dropped by the size cap: from memory while it is current, then
    listed as stale."""
    monkeypatch.setattr(results_store, "MAX_BYTES", 10)
    adaptor = _adaptor_for(kind, tmp_path)
    run, numbers = REMEMBER[kind]
    run(adaptor)
    results_store.flush()
    assert results_store.entries("k", kind) == []
    assert numbers in build_grounding_context(adaptor, {"groups"})[0]
    _change_data(adaptor.adata)
    context, sources = build_grounding_context(adaptor, {"groups"})
    assert numbers not in context and len([s for s in sources if s.stale]) == 1


@pytest.mark.parametrize("kind", list(REMEMBER))
def test_a_pinned_stale_run_gives_way_to_its_own_rerun(kind, tmp_path):
    adaptor = _adaptor_for(kind, tmp_path)
    run, numbers = REMEMBER[kind]
    run(adaptor)
    results_store.flush()
    entry, = results_store.entries("k", kind)
    results_store.set_pinned("k", entry["id"], True)
    _change_data(adaptor.adata)
    assert "must be re-run" in build_grounding_context(adaptor, {"groups"})[0]  # no re-run yet: listed
    if kind == "cytokine":
        cytokine_activity._results.clear()  # a result with the same key is a new run after a reload
    run(adaptor)
    for _ in range(2):  # before the write has landed (or not), and after
        context, sources = build_grounding_context(adaptor, {"groups"})
        assert numbers in context and "STALE" not in context and not any(s.stale for s in sources)
        results_store.flush()


# --- the result on screen -----------------------------------------------------------------------


async def test_a_stale_de_result_on_screen_gives_no_numbers(tmp_path):
    a = _adata()
    adaptor = _StoredAdaptor(tmp_path, "x", a)
    run = await differential_expression_trend("x", _req(), _DM(adaptor))
    results_store.flush()
    view = {"on_screen": {"kind": "de", "id": run.result_id, "label": "trend"}}

    def ask():
        context, sources = _assemble(
            adaptor, extra_context="", extra_sources=None, app_context="", app_sources=None, view_context=view,
            include_data_grounding=True, data_facets=["groups"], query="explain this result")
        return context, sources, [s for s in sources if s.ref == "result:screen"]

    context, sources, (screen,) = ask()
    n_up = int(re.search(r"(\d+) genes rise", context).group(1))
    text = f"The trend has {n_up} rising genes"
    now, = check_answer(f"{text} [result:screen].", sources, context, VOCAB)
    assert not screen.stale and now.verdict == "supported", now.reason

    _change_data(a)
    context, sources, (screen,) = ask()
    assert screen.stale and "genes rise" not in context and "genes tested" not in context
    assert "STALE, normalisation rerun after this result" in screen.evidence
    for cite in (" [result:screen]", ""):
        assert check_answer(f"{text}{cite}.", sources, context, VOCAB)[0].verdict == "uncertain"

    results_store.delete("x", run.result_id)
    assert ask()[2] == []


def test_a_stale_de_result_of_the_selected_cells_gives_no_numbers(tmp_path):
    a = test_milo.synthetic()
    adaptor = _StoredAdaptor(tmp_path, "s", a)
    selection = {"n_cells": 50, "cells": {"n_cells": a.n_obs, "indices": list(range(50))}}
    row = SimpleNamespace(gene="G0", logfoldchange=1.0, pval=0.001, pval_adj=0.001, stat=2.0)
    rid = de_results.remember("s", [row], adaptor=adaptor, comparison={
        "mode": "selection", "label": "selection", "n_a": 50, "n_b": 150,
        "cells": selection_facts.selection_hash(np.arange(50), a.n_obs)})
    results_store.flush()

    def text() -> str:
        return "\n".join(selection_facts.grounding_lines(adaptor, selection, dataset_id="s")[0])

    assert "1 of 1 genes at adj. p < 0.05" in text()
    _change_data(a)
    assert "it is stale (normalisation rerun after this result)" in text() and "1 of 1 genes" not in text()
    results_store.delete("s", rid)
    assert "No DE result is stored for exactly these cells" in text()


# --- the claims ledger ----------------------------------------------------------------------


def test_the_ledger_uses_current_results_only():
    new = ChatSource(kind="result", ref="result:milo:bbbb0000", detail="", evidence="- 90 neighbourhoods up")
    old = ChatSource(kind="result", ref="result:milo:aaaa0000", detail="", stale=True,
                     evidence="Milo (k=30) (2026-12-01 10:00): STALE")
    context = "- 90 neighbourhoods up [result:milo:bbbb0000].\n- [result:milo:aaaa0000] Milo (k=30): STALE"

    def verdict(text: str):
        claim, = check_answer(text, [new, old], context, VOCAB)
        return claim

    assert verdict("90 neighbourhoods are up [result:milo].").verdict == "supported"  # the kind: its current run
    assert verdict("90 neighbourhoods are up [result:milo].").refs == ["result:milo:bbbb0000"]
    assert verdict("90 neighbourhoods are up [result:milo:aaaa0000].").verdict == "uncertain"
    assert verdict("30 neighbours were used [result:milo:aaaa0000].").verdict == "uncertain"  # in its title
    assert verdict("The run used 30 neighbours.").verdict == "uncertain"  # no citation: not from a stale line
    mixed = verdict("142 are up now, 90 before [result:milo:bbbb0000][result:milo:aaaa0000].")
    assert mixed.verdict == "uncertain" and "[result:milo:aaaa0000], computed before" in mixed.reason


def test_a_kind_is_not_mistaken_for_a_longer_named_one():
    refs = ["result:communication:aaaa0000", "result:communication:bbbb0000", "result:communication_compare"]
    assert resolve_tag("result:communication", refs) == refs[:2]
    assert resolve_tag("communication", refs) == refs[:2]
    assert resolve_tag("communication_compare", refs) == refs[2:]
    assert resolve_tag("result:communication:bbbb0000", refs) == refs[1:2]
    assert resolve_tag("communication", refs[2:]) == refs[2:]  # only the comparison was run
