"""Marker lists that name no database type better than random genes (core/marker_randomness.py),
and the clusters the annotator decides without the AI (pipeline._annotation_decided)."""

from __future__ import annotations

import sys
import types

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.config import Settings
from scview.core import marker_randomness as MR
from scview.core import pipeline as P

N_TYPES, PER_TYPE, N_GENES = 60, 20, 3000


class _FakeDB:
    """MarkerDB stand-in: N_TYPES disjoint types of PER_TYPE genes in a G0..G2999 universe."""

    def __init__(self):
        self.types = {f"type{t}": {"genes": [f"G{t * PER_TYPE + i}" for i in range(PER_TYPE)], "cl": None}
                      for t in range(N_TYPES)}
        self.names = sorted(self.types)

    def species(self, species, parts=None):
        return self

    def view(self, job, species):
        return ["fake"]


def _adata(detected: float = 0.5) -> ad.AnnData:
    a = ad.AnnData(X=np.zeros((10, N_GENES), dtype=np.float32))
    a.var_names = [f"G{i}" for i in range(N_GENES)]
    a.var["n_cells_by_counts"] = int(detected * a.n_obs)
    return a


def _random_named(rng, n):
    named = N_TYPES * PER_TYPE  # genes G0..G1199 are in some type
    return [f"G{i}" for i in rng.choice(named, n, replace=False)]


def test_a_type_list_passes_a_random_list_is_flagged_and_unnamed_genes_do_not_count():
    rng = np.random.default_rng(1)
    mk = {
        "type": [f"G{i}" for i in range(15)] + _random_named(rng, 10),  # 15 of type0's genes
        "random": _random_named(rng, 25),
        # 25 genes in no database type (lncRNA/pseudogene-like): not judged, not flagged
        "unnamed": [f"G{i}" for i in range(2000, 2025)],
        "few": _random_named(rng, MR.MIN_NAMED - 1) + [f"G{i}" for i in range(2100, 2116)],
    }
    out = MR.check(_adata(), mk, _FakeDB())
    assert set(out.flagged) == {"random"}
    assert out.flagged["random"]["named"] == 25
    assert out.too_few_named == ["few", "unnamed"]
    assert out.checked == 2
    assert out.skipped is None
    assert out.best["type"] == "type0"  # every list with a named gene, judged or not
    assert "few" in out.best and "unnamed" not in out.best


def test_null_pool_is_the_detected_named_genes():
    # Nothing detected in >= 10% of cells: an empty pool, so no list is judged (never flagged).
    out = MR.check(_adata(detected=0.0), {"random": _random_named(np.random.default_rng(2), 25)}, _FakeDB())
    assert out.flagged == {} and out.checked == 0


def test_no_databases_on_disk_skips_without_fetching(monkeypatch, tmp_path):
    from scview.core import marker_db as mdb

    monkeypatch.setattr(mdb, "marker_db_dir", lambda: tmp_path)
    monkeypatch.setattr(mdb, "ensure", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    out = MR.check(_adata(), {"a": ["G1"]})
    assert out.skipped == "marker databases not downloaded" and not out.flagged


def _annotate(monkeypatch, markers, flags, check, reply):
    """Run _annotate_llm with stand-ins; (fit, prompts sent, adata)."""
    sent, a = _stub_llm(monkeypatch, markers, flags, check, reply)
    fit = P._annotate_llm(a, P.PipelineParams(), "cluster", "cell_type")
    return fit, sent, a


def _stub_llm(monkeypatch, markers, flags, check, reply):
    """Stand-ins for the AI annotator's inputs and model; (prompts sent, adata)."""
    rng = np.random.default_rng(0)
    groups = list(markers)
    a = ad.AnnData(X=rng.random((10 * len(groups), 2)).astype(np.float32))
    a.var_names = ["CD3D", "MS4A1"]
    a.obs["cluster"] = pd.Categorical([g for g in groups for _ in range(10)])
    monkeypatch.setattr(P, "_top_markers_per_group", lambda adata, g: markers)
    monkeypatch.setattr(P, "_annotation_qc_notes",
                        lambda adata, g: {k: "flagged " + ", ".join(v) for k, v in flags.items()})
    from scview.core import cluster_qc

    monkeypatch.setattr(cluster_qc, "cluster_qc", lambda adata, g: types.SimpleNamespace(clusters=[
        types.SimpleNamespace(group=k, flags=flags.get(k, [])) for k in groups]))
    monkeypatch.setattr(MR, "check", check)
    monkeypatch.setattr(P, "_marker_db_or_none", lambda: None)  # never fetched in a test
    monkeypatch.setattr(P, "_databases_unused", lambda adata, db: ({}, []))  # every source there
    sent: list[str] = []

    class _Client:
        def __init__(self, **_):
            self.chat = types.SimpleNamespace(completions=self)

        def create(self, messages, **_):
            sent.append(messages[0]["content"])
            msg = types.SimpleNamespace(content=reply)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    monkeypatch.setattr("scview.config.get_settings", lambda: Settings(DEEPINFRA_API_KEY="k", RAG_CHAT_MODEL="m"))
    monkeypatch.setattr(P, "_record_llm_cl_ids", lambda adata, target, ids: {"ids": ids})
    return sent, a


def test_scview_decides_damaged_clusters_and_notes_random_ones_for_the_ai(monkeypatch):
    markers = {"0": ["CD3D"], "1": ["MS4A1"], "2": ["G1"], "3": ["G2"], "4": ["MYH6"]}
    flags = {"2": ["high_mito"], "3": ["low_quality"], "4": ["high_mito"]}
    check = lambda adata, mk, **_: MR.RandomCheck(  # noqa: E731
        flagged={"1": {}, "3": {}}, checked=5, best={"0": "T cells", "1": "B cells", "4": "Cardiomyocytes"})
    fit, sent, a = _annotate(monkeypatch, markers, flags, check,
                             "tissue: heart\n0: T cells | CL:0000084\n4: Cardiomyocytes | CL:0000746")
    listing = sent[0].split("Clusters and marker genes:")[1].strip().splitlines()
    # 1 random: sent with a note (since v0.75.0, no longer "Unidentified"); 2 and 3 damaged (3 is also
    # random: damaged wins); 4 is high mito but best matches cardiomyocytes, so it goes to the AI
    # with its QC note.
    assert listing == ["0: CD3D", f"1: MS4A1 [QC: {MR.NOTE}]", "4: MYH6 [QC: flagged high_mito]"]
    assert MR.NOTE == "markers do not beat 9 of 10 random gene lists of the same size against the marker databases"
    m = a.uns["cell_type_llm_mapping"]
    assert m == {"0": "T cells", "1": "Unknown", "2": "Low-quality cells", "3": "Low-quality cells",
                 "4": "Cardiomyocytes"}  # the reply left 1 out
    assert fit["llm_decided_low_quality"] == ["2", "3"]
    assert fit[P.RANDOM_NOTED] == ["1"] and "llm_random_markers" not in fit
    assert fit["llm_high_mito_type_to_ai"] == ["4"]
    assert fit["ids"].get("Low-quality cells") is None
    assert "Unidentified" not in sent[0] and "Unidentified" not in m.values()


def test_every_cluster_decided_asks_no_model(monkeypatch):
    check = lambda adata, mk, **_: MR.RandomCheck(flagged={"0": {}}, checked=2)  # noqa: E731
    fit, sent, a = _annotate(monkeypatch, {"0": ["G1"], "1": ["G2"]},
                             {"0": ["low_quality"], "1": ["high_mito"]}, check, "")
    assert sent == []
    assert a.uns["cell_type_llm_mapping"] == {"0": "Low-quality cells", "1": "Low-quality cells"}


def test_a_random_like_cluster_alone_still_asks_the_model(monkeypatch):
    check = lambda adata, mk, **_: MR.RandomCheck(flagged={"0": {}}, checked=2)  # noqa: E731
    fit, sent, a = _annotate(monkeypatch, {"0": ["G1"], "1": ["G2"]}, {"1": ["high_mito"]}, check,
                             "tissue: kidney\n0: Injured proximal tubule cells | CL:none")
    assert len(sent) == 1 and f"0: G1 [QC: {MR.NOTE}]" in sent[0]
    assert a.uns["cell_type_llm_mapping"] == {"0": "Injured proximal tubule cells", "1": "Low-quality cells"}


def test_without_the_marker_databases_damaged_clusters_go_to_the_ai(monkeypatch):
    """QA-7 (A1): on a first run the databases were not downloaded, so no type was read and 5,608
    colonocytes and goblet cells were labelled Low-quality cells blind. The annotator now fetches
    them first; when it cannot, damaged clusters go to the AI with their QC note."""
    def check(adata, mk, db=None, **_):
        return MR.RandomCheck(skipped="marker databases not downloaded")

    fit, sent, a = _annotate(monkeypatch, {"0": ["CD3D"], "5": ["SLC26A3"], "7": ["MUC2"]},
                             {"5": ["high_mito"], "7": ["high_mito"]}, check,
                             "tissue: colon\n0: T cells | CL:0000084\n5: Colonocytes | CL:none\n7: Goblet cells | CL:none")
    assert "llm_decided_low_quality" not in fit and fit[P.UNCHECKED_TO_AI] == ["5", "7"]
    listing = sent[0].split("Clusters and marker genes:")[1].strip().splitlines()
    assert listing == ["0: CD3D", "5: SLC26A3 [QC: flagged high_mito]", "7: MUC2 [QC: flagged high_mito]"]
    assert a.uns["cell_type_llm_mapping"] == {"0": "T cells", "5": "Colonocytes", "7": "Goblet cells"}


def test_the_annotator_fetches_the_databases_and_passes_them_on(monkeypatch):
    db = object()
    monkeypatch.setattr(P, "_marker_db_or_none", lambda: db)
    seen = []
    monkeypatch.setattr(MR, "check", lambda adata, mk, db=None, **_: seen.append(db) or MR.RandomCheck(
        best={"5": "Enterocytes"}, checked=1))
    from scview.core import cluster_qc

    monkeypatch.setattr(cluster_qc, "cluster_qc", lambda adata, g: types.SimpleNamespace(clusters=[
        types.SimpleNamespace(group="5", flags=["high_mito"]), types.SimpleNamespace(group="6", flags=["high_mito"])]))
    decided, record = P._annotation_decided(_adata(), "cluster", {"5": ["SLC26A3"], "6": ["MT-CO1"]})
    assert seen == [db]
    assert decided == {"6": "Low-quality cells"} and record == {
        "llm_decided_low_quality": ["6"], "llm_high_mito_type_to_ai": ["5"]}


def test_failing_checks_decide_nothing(monkeypatch):
    from scview.core import cluster_qc

    monkeypatch.setattr(MR, "check", lambda adata, mk, **_: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(cluster_qc, "cluster_qc", lambda adata, g: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(P, "_marker_db_or_none", lambda: None)
    assert P._annotation_decided(_adata(), "cluster", {"1": ["G1"]}) == ({}, {})


@pytest.mark.parametrize("name,natural", [
    ("Cardiomyocytes", True), ("Ventricular cardiomyocyte", True), ("Hepatocytes", True),
    ("Proximal tubule cells", True), ("Distal convoluted tubular cell", True), ("Loop of Henle cells", True),
    ("Intercalated cells", True), ("Skeletal muscle cell", True), ("Brown adipocyte", True),
    ("Parietal cells", True), ("Oxyphil cells", True), ("Tubular cell", True),
    ("Peritubular myoid cells", False), ("Pretubular aggregate cell", False), ("Tubulointerstitial cell", False),
    ("Hepatic stellate cells", False), ("Smooth muscle cells", False), ("Parietal epithelial cell", False),
    ("Monocytes", False), ("", False),
    # gut epithelium (v0.81.0, QA-7 colon): the marker databases' names
    ("Enterocytes", True), ("Colonocytes", True), ("Goblet cells", True), ("Intestinal epithelial cells", True),
    ("Enteroendocrine cells", False), ("Enteric glial cells", False), ("Paneth cells", False),
])
def test_high_mito_types(name, natural):
    assert bool(P._HIGH_MITO_TYPE.search(name)) is natural


def test_unidentified_is_a_no_type_label():
    from scview.core import cell_ontology, label_qualifiers

    assert cell_ontology._no_type("Unidentified")
    assert "unidentified" in label_qualifiers._NO_TYPE


def _scores(best: float, cut: float | None, named: int = 14) -> dict:
    return {"named": named, "best_type": "Oligodendrocytes", "best_log10p": best,
            **({"null_cut": cut} if cut is not None else {})}


def test_a_match_less_than_10_fold_past_the_random_bar_is_weak():
    """QA round 12 (PanglaoDB alone): Oligodendrocytes on immature neurons at 1e-3.3 against a 1e-2.5 bar,
    Erythroid precursors at 1e-2.7 against 1e-2.7; Endothelial cells (1e-3.7 vs 1e-2.6) stay clear."""
    check = MR.RandomCheck(scores={"oligo": _scores(3.3, 2.5), "ery": _scores(2.7, 2.7),
                                   "endo": _scores(3.7, 2.6), "rand": _scores(2.0, 2.5),
                                   "opc": _scores(4.4, None, named=8)},
                           flagged={"rand": {}, "ery": {}})
    assert MR.weak_match(check, "oligo") == {**_scores(3.3, 2.5), "random": False, "short": False}
    assert MR.weak_match(check, "ery")["random"] is True and MR.weak_match(check, "rand")["random"] is True
    assert MR.weak_match(check, "endo") is None
    assert MR.weak_match(check, "opc") is None  # too few named genes to judge: nothing said
    assert MR.weak_match(check, "absent") is None and MR.weak_match(None, "oligo") is None
    assert MR.CLEAR_MARGIN == 1.0


def test_a_short_list_is_judged_for_the_weak_match_only():
    """QA round 13: "T memory cells" on LEF1 + TRAC (9 database genes, best p 1e-2.25 vs a 1e-3.25 bar for
    random lists of 9) was named with no doubt: under 10 named genes nothing was judged."""
    check = MR.RandomCheck(scores={
        "tmem": {"named": 9, "best_type": "T memory cells", "best_log10p": 2.25, "short_cut": 3.25},
        "bmem": {"named": 7, "best_type": "B cells memory", "best_log10p": 3.61, "short_cut": 3.31},
        "b": {"named": 2, "best_type": "B cells", "best_log10p": 3.23, "short_cut": 1.96},
        "one": {"named": 1, "best_type": "B cells", "best_log10p": 2.0}})
    assert MR.weak_match(check, "tmem") == {**check.scores["tmem"], "null_cut": 3.25, "random": True, "short": True}
    assert MR.weak_match(check, "bmem")["random"] is False and MR.weak_match(check, "bmem")["short"] is True
    assert MR.weak_match(check, "b") is None and MR.weak_match(check, "one") is None
    assert not check.flagged  # the AI's random-like note keeps its 10 named genes


def test_short_lists_get_a_bar_and_leave_the_judged_lists_draws_alone():
    rng = np.random.default_rng(3)
    judged = {"type": [f"G{i}" for i in range(12)], "random": _random_named(rng, 14)}
    short = {"short_type": [f"G{i}" for i in range(20, 26)], "short_random": _random_named(rng, 6),
             "one": _random_named(rng, 1)}
    alone = MR.check(_adata(), judged, _FakeDB())
    both = MR.check(_adata(), {**judged, **short}, _FakeDB())
    for g in judged:
        assert both.scores[g] == alone.scores[g]
    assert set(both.flagged) == set(alone.flagged) == {"random"}
    assert both.too_few_named == ["one", "short_random", "short_type"]
    assert both.scores["short_random"]["short_cut"] == both.scores["short_type"]["short_cut"] > 0
    assert "null_cut" not in both.scores["short_type"] and "short_cut" not in both.scores["one"]
    assert MR.weak_match(both, "short_type") is None  # 6 genes of one type: far past the bar
    assert MR.weak_match(both, "short_random")["random"] is True


@pytest.mark.parametrize("name,immature", [
    ("Radial glia cells", True), ("Radial glial cells", True), ("Outer radial glia", True),
    ("Intermediate progenitor cells", True), ("IPCs", True), ("Neuroblasts", True), ("OPC", True),
    ("Oligodendrocyte precursor cells", True), ("Neural stem/precursor cells", True), ("Glioblasts", True),
    ("Neuroepithelial cells", True), ("Hematopoietic stem cells", True), ("Erythroblasts", True),
    ("Erythroid-like and erythroid precursor cells", True), ("Immature neurons", True), ("Myoblasts", True),
    ("Astrocytes", False), ("Oligodendrocytes", False), ("Excitatory neurons", False), ("Fibroblasts", False),
    ("Plasmablasts", False), ("Brainstem neurons", False), ("Microglia", False), ("", False),
])
def test_progenitor_and_immature_types(name, immature):
    from scview.core import label_qualifiers as LQ

    assert LQ.is_immature(name) is immature


@pytest.mark.parametrize("name,words", [
    ("Radial glia cells", "radial glia"), ("Neuroblasts", "neuroblast"), ("OPCs", "OPC"),
    ("Oligodendrocyte progenitor cells", "oligodendrocyte progenitor"), ("IPC", "IPC"),
    ("Neural stem/precursor cells", "neural stem/precursor"), ("Glioblast", "glioblast"),
])
def test_type_words(name, words):
    from scview.core import label_qualifiers as LQ

    assert LQ.type_words(name) == words


def _sc(best_type, best, cut, named=16):
    return {"named": named, "best_type": best_type, "best_log10p": best, "null_cut": cut}


def test_an_ai_label_of_a_mature_type_on_progenitor_markers_is_found():
    """QA round 12: radial glia / IPC called "Astrocytes" by the AI; the databases matched Radial glia cells."""
    check = MR.RandomCheck(checked=6, flagged={"r": {}}, scores={
        "9": _sc("Radial glia cells", 2.7, 2.6),
        "11": _sc("Oligodendrocyte progenitor cells", 4.4, 2.5),   # the AI said OPC: agrees
        "8": _sc("Neuroblasts", 3.0, 2.5),                          # the AI said Interneurons
        "r": _sc("Radial glia cells", 1.0, 2.5),                    # random-like list: not trusted
        "few": {"named": 6, "best_type": "Radial glia cells", "best_log10p": 4.0},  # not judged
        "lq": _sc("Radial glia cells", 5.0, 2.5),                   # decided by scView
        "u": _sc("Radial glia cells", 5.0, 2.5)})
    mapping = {"9": "Astrocytes", "11": "Oligodendrocyte precursor cells", "8": "Interneurons",
               "r": "Astrocytes", "few": "Astrocytes", "lq": "Low-quality cells", "u": "Unknown"}
    found = P.immature_markers(check, mapping, {"lq": "Low-quality cells"})
    assert found == {
        "9": {"label": "Astrocytes", "best_type": "Radial glia cells",
              "evidence": "best p 1e-2.7 (Radial glia cells); 1 in 10 random lists of 16 database genes reach 1e-2.6"},
        "8": {"label": "Interneurons", "best_type": "Neuroblasts",
              "evidence": "best p 1e-3.0 (Neuroblasts); 1 in 10 random lists of 16 database genes reach 1e-2.5"}}
    # Only labels the databases hold a type for (live check on Kang PBMC: PanglaoDB has no mature red cell,
    # so "Erythrocytes" on erythroid-precursor markers is no evidence of immature cells)
    found = P.immature_markers(check, mapping, {"lq": "Low-quality cells"}, has_type=lambda lab: lab != "Interneurons")
    assert set(found) == {"9"}
    assert P.immature_markers(MR.RandomCheck(skipped="marker databases not downloaded"), mapping) == {}
    assert P.immature_markers(None, mapping) == {}


def test_the_ai_annotation_qualifies_a_mature_label_on_progenitor_markers(monkeypatch):
    """The label stays the AI's; <target>_qualified says whose markers they are, the step records it,
    the run's result says it, and the prompt is unchanged (a prompt change needs the benchmark)."""
    markers = {"0": ["NEUROD2"], "9": ["PAX6"], "11": ["PDGFRA"]}
    check = lambda adata, mk, **_: MR.RandomCheck(checked=3, scores={  # noqa: E731
        "0": _sc("Neurons", 6.0, 2.5), "9": _sc("Radial glia cells", 2.7, 2.6),
        "11": _sc("Oligodendrocyte progenitor cells", 4.4, 2.5)})
    sent, a = _stub_llm(monkeypatch, markers, {}, check,
                        "tissue: cortex\n0: Excitatory neurons | CL:none\n9: Astrocytes | CL:0000127\n"
                        "11: Oligodendrocyte precursor cells | CL:none")
    monkeypatch.setattr(P, "_markers_for_column", lambda adata, col: None)
    res = P.run_pipeline(a, ["cell_type_annotation"], P.PipelineParams(
        annotation_groupby="cluster", annotation_target="ai_label"))[1]
    assert res.errors == {}
    step = next(h for h in reversed(P.provenance.read_provenance(a)["history"])
                if h["step"] == "cell_type_annotation")["params"]
    assert step[P.IMMATURE_MARKERS] == {"9": {
        "label": "Astrocytes", "best_type": "Radial glia cells",
        "evidence": "best p 1e-2.7 (Radial glia cells); 1 in 10 random lists of 16 database genes reach 1e-2.6"}}
    shown = a.obs.groupby("cluster", observed=True)["ai_label_qualified"].first().astype(str).to_dict()
    assert shown == {"0": "Excitatory neurons", "9": "Astrocytes (radial glia markers)",
                     "11": "Oligodendrocyte precursor cells"}
    assert set(a.obs["ai_label"].astype(str)) == {"Excitatory neurons", "Astrocytes",
                                                  "Oligodendrocyte precursor cells"}
    assert "Radial glia" not in sent[0] and "progenitor" not in sent[0].lower()
    assert res.cautions["cell_type_annotation"] == (
        "The AI gave a mature type to cluster 9 Astrocytes (Radial glia cells), whose markers best match the "
        "progenitor or immature type in brackets: ai_label_qualified adds that type's markers to the label. "
        "Check whether these cells are immature before using the label.")
    # cluster evidence reads the record
    from scview.core import cluster_evidence as CE

    rec = CE.recorded_annotation(a, "cluster")
    line, label, recorded = CE.decision_line("9", rec, {}, None)
    assert recorded and label is None and line.fired and line.text == (
        "The AI named it Astrocytes in 'ai_label', but its markers best match Radial glia cells, a progenitor "
        "or immature type, so 'ai_label_qualified' says so.")
    assert CE.decision_line("0", rec, {}, None)[0].text == "The AI named it Excitatory neurons in 'ai_label'."


def test_the_ai_annotation_says_which_marker_databases_its_checks_lacked(monkeypatch):
    """QA round 12: CellMarker and ACT unreachable; the AI run's checks rested on PanglaoDB alone, unsaid."""
    markers = {"0": ["NEUROD2"], "9": ["PAX6"]}
    check = lambda adata, mk, **_: MR.RandomCheck(checked=2, scores={  # noqa: E731
        "0": _sc("Neurons", 6.0, 2.5), "9": _sc("Neurons", 6.0, 2.5)})
    _, a = _stub_llm(monkeypatch, markers, {}, check,
                     "tissue: cortex\n0: Excitatory neurons | CL:none\n9: Inhibitory neurons | CL:none")
    monkeypatch.setattr(P, "_markers_for_column", lambda adata, col: None)
    monkeypatch.setattr(P, "_databases_unused", lambda adata, db: ({"ACT": "timed out"}, ["PanglaoDB"]))
    res = P.run_pipeline(a, ["cell_type_annotation"], P.PipelineParams(
        annotation_groupby="cluster", annotation_target="ai_label"))[1]
    assert res.errors == {}
    step = next(h for h in reversed(P.provenance.read_provenance(a)["history"])
                if h["step"] == "cell_type_annotation")["params"]
    assert step[P.LLM_DB_UNUSED] == {"unused": {"ACT": "timed out"}, "used": ["PanglaoDB"]}
    assert res.cautions["cell_type_annotation"] == (
        "Marker databases not used: ACT (timed out). So scView's checks of the AI labels (random-like markers, "
        "progenitor markers) used PanglaoDB alone.")
