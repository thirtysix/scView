"""Marker qualifiers for shared and mixture labels (core/label_qualifiers.py), and the
annotator's low-quality answer with per-cluster QC notes (pipeline._annotate_llm)."""

from __future__ import annotations

import json
import sys
import types

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.config import Settings
from scview.core import label_qualifiers as LQ
from scview.core import pipeline as P
from scview.core.uns_keys import markers_key

GENES = ["CD14", "LYZ", "ISG15", "IFIT3", "CD4", "RPS3", "GZMK", "CD3D", "MS4A1", "LINC00861", "ACTB"]
N = 40  # cells per cluster


def _expr(on: dict[str, float], rng) -> np.ndarray:
    """One cluster's log-like values: each gene in ``on`` detected in that share of cells
    at about 2.5, everything else at 0; ACTB everywhere."""
    x = np.zeros((N, len(GENES)), dtype=np.float32)
    for g, share in {**on, "ACTB": 1.0}.items():
        hit = rng.random(N) < share
        x[hit, GENES.index(g)] = 2.5 + rng.random(hit.sum()).astype(np.float32) * 0.2
    return x


def _data(labels: dict[str, str]) -> ad.AnnData:
    rng = np.random.default_rng(0)
    mono = {"CD14": 0.9, "LYZ": 0.95, "CD4": 0.7}
    blocks = {
        "0": mono,
        # Stimulated monocytes: interferon genes, ribosomal and lncRNA too, and CD4 gone
        "1": {**{k: v for k, v in mono.items() if k != "CD4"}, "ISG15": 0.9, "IFIT3": 0.8,
              "RPS3": 1.0, "LINC00861": 1.0},
        "2": {"CD3D": 0.9, "GZMK": 0.8},
        "3": {"MS4A1": 0.9},
    }
    a = ad.AnnData(X=np.vstack([_expr(blocks[g], rng) for g in blocks]))
    a.var_names = GENES
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.obs["cluster"] = pd.Categorical(np.repeat(list(blocks), N), categories=list(blocks))
    a.obs["cell_type"] = a.obs["cluster"].astype(str).map(labels).astype("category")
    P._wilcoxon(a, "cluster", key_added=markers_key("cluster"))
    return a


LABELS = {"0": "CD14+ monocytes", "1": "CD14+ monocytes", "2": "T cells / NK cells", "3": "B cells"}


def test_shared_and_mixture_labels_get_the_genes_that_set_them_apart():
    a = _data(LABELS)
    out = LQ.apply(a, "cluster", "cell_type")

    shown = a.obs.groupby("cluster", observed=True)["cell_type_qualified"].first().astype(str).to_dict()
    # Against its sibling: interferon genes up (not the ribosomal or lncRNA gene); a gene
    # down only in a slot left free (two genes at most).
    assert shown["1"] == "CD14+ monocytes (ISG15+ IFIT3+)"
    assert shown["0"] == "CD14+ monocytes (CD4+ ISG15-)"
    # A mixture, against everything else: higher genes only.
    assert shown["2"] == "T cells / NK cells (CD3D+ GZMK+)"
    assert shown["3"] == "B cells"  # one cluster, a clear label: left alone
    assert out == {"qualifiers": 3, "qualifiers_considered": 3, "qualifier_column": "cell_type_qualified"}
    assert set(a.obs["cell_type"].astype(str)) == set(LABELS.values())  # labels untouched

    rec = json.loads(a.uns["cell_type_qualifiers"])
    assert rec["groupby"] == "cluster" and rec["cutoffs"]["max_plus"] == LQ.MAX_PLUS
    assert rec["clusters"]["1"]["versus"] == "same_label" and rec["clusters"]["1"]["reference"] == ["0"]
    assert rec["clusters"]["2"]["versus"] == "all" and rec["clusters"]["2"]["minus"] == []


def test_nothing_standing_out_keeps_the_plain_label():
    a = _data({"0": "Monocytes", "1": "Monocytes", "2": "T cells", "3": "B cells"})
    a.X[:N] = a.X[N:2 * N]  # cluster 0 = cluster 1's cells: nothing tells them apart
    assert LQ.apply(a, "cluster", "cell_type") == {"qualifiers": 0, "qualifiers_considered": 2}
    assert "cell_type_qualified" not in a.obs and "cell_type_qualifiers" not in a.uns


def test_per_cell_labels_and_a_new_run_drop_the_old_column():
    a = _data(LABELS)
    LQ.apply(a, "cluster", "cell_type")
    a.obs["cell_type"] = pd.Categorical(np.where(np.arange(a.n_obs) % 2, "x", "y"))  # per cell
    assert LQ.apply(a, "cluster", "cell_type") == {}
    assert "cell_type_qualified" not in a.obs and "cell_type_qualifiers" not in a.uns


def test_a_merge_by_rename_works_the_qualifiers_out_again():
    a = _data(LABELS)
    LQ.apply(a, "cluster", "cell_type")
    a.obs["cell_type"] = a.obs["cell_type"].astype(str).replace("B cells", "T cells / NK cells").astype("category")
    LQ.follow_rename(a, "cell_type")
    rec = json.loads(a.uns["cell_type_qualifiers"])
    assert rec["clusters"]["3"]["versus"] == "same_label" and rec["clusters"]["3"]["reference"] == ["2"]
    LQ.follow_rename(a, "cell_type", large=True)
    assert "cell_type_qualified" not in a.obs


def test_annotation_step_writes_the_qualified_column(monkeypatch):
    a = _data(LABELS)
    a.uns["scview_active_clustering"] = "cluster"

    def fake_llm(adata, params, groupby, target):
        adata.obs[target] = adata.obs[groupby].astype(str).map(LABELS).astype("category")
        return {"cl_ids": 0}

    monkeypatch.setattr(P, "_annotate_llm", fake_llm)
    monkeypatch.setattr("scview.config.get_settings", lambda: Settings(
        DEEPINFRA_API_KEY="k", RAG_CHAT_MODEL="m"))
    rec = P._run_cell_type_annotation(a, P.PipelineParams(annotation_groupby="cluster"))
    assert rec["qualifiers"] == 3 and rec["cl_ids"] == 0
    assert "cluster_celltypeAnno_qualified" in a.obs  # scView's own column by default


@pytest.mark.parametrize("gene,ok", [("ISG15", True), ("RPS3", False), ("MT-CO1", False),
                                     ("LINC00861", False), ("AC012345.1", False), ("ENSG00000141510", False),
                                     ("Gm12345", False), ("1700001C19Rik", False), ("HLA-DRA", True),
                                     ("MALAT1-AS1", False)])
def test_uninformative_names_are_never_qualifiers(gene, ok):
    assert LQ.informative(gene) is ok


# --- low-quality answer ---------------------------------------------------------


def _qc_data() -> ad.AnnData:
    """5 clusters with stored QC; cluster 4 has few genes and high mito."""
    a = _data({"0": "a", "1": "b", "2": "c", "3": "d"})
    extra = a[:N].copy()
    extra.obs_names = [f"q{i}" for i in range(N)]
    a = ad.concat([a, extra])
    a.obs["cluster"] = pd.Categorical(np.repeat(["0", "1", "2", "3", "4"], N), categories=list("01234"))
    rng = np.random.default_rng(1)
    genes = np.r_[rng.normal(2000, 50, 4 * N), rng.normal(400, 20, N)]
    a.obs["n_genes_by_counts"] = genes
    a.obs["total_counts"] = genes * 3
    a.obs["pct_counts_mt"] = np.r_[rng.normal(3, 0.3, 4 * N), rng.normal(25, 1, N)]
    P._wilcoxon(a, "cluster", key_added=markers_key("cluster"))
    return a


def test_qc_notes_name_damaged_clusters_with_their_numbers():
    notes = P._annotation_qc_notes(_qc_data(), "cluster")
    assert set(notes) == {"4"}
    assert "genes/cell vs" in notes["4"] and "mitochondrial vs" in notes["4"] and "flagged low quality" in notes["4"]


def test_qc_notes_leave_out_mito_when_both_medians_are_zero():
    # Single-nucleus data (median % mito 0): every note read "0.0% mitochondrial vs 0.0%" (v0.94).
    a = _qc_data()
    a.obs["pct_counts_mt"] = np.where(np.arange(a.n_obs) % 10 == 0, 0.4, 0.0)  # mito reads in 1 nucleus of 10
    notes = P._annotation_qc_notes(a, "cluster")
    assert set(notes) == {"4"} and "mitochondrial" not in notes["4"]
    assert notes["4"].startswith("median ") and "flagged low genes" in notes["4"]
    a.obs["pct_counts_mt"] = np.r_[np.zeros(4 * N), np.full(N, 0.1)]  # not both zero: kept
    assert "0.1% mitochondrial vs 0.0%" in P._annotation_qc_notes(a, "cluster")["4"]


def test_annotator_sees_qc_notes_and_a_low_quality_answer_is_kept_without_an_id(monkeypatch):
    a = _qc_data()
    sent: list[str] = []

    class _Client:
        def __init__(self, **_):
            self.chat = types.SimpleNamespace(completions=self)

        def create(self, messages, **_):
            sent.append(messages[0]["content"])
            reply = ("tissue: blood\n0: Monocytes | CL:0000576\n1: Monocytes | CL:0000576\n"
                     "2: T cells | CL:0000084\n3: B cells | CL:0000236\n4: Low quality cells | CL:0000000")
            msg = types.SimpleNamespace(content=reply)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    monkeypatch.setattr("scview.config.get_settings", lambda: Settings(
        DEEPINFRA_API_KEY="k", RAG_CHAT_MODEL="m"))
    monkeypatch.setattr(P, "_record_llm_cl_ids", lambda adata, target, ids: {"ids": ids})
    fit = P._annotate_llm(a, P.PipelineParams(), "cluster", "cell_type")

    listing = sent[0].split("Clusters and marker genes:")[1].strip().splitlines()
    assert [ln for ln in listing if "[QC:" in ln] == [ln for ln in listing if ln.startswith("4:")]
    assert "'Low-quality cells | CL:none'" in sent[0]
    assert a.uns["cell_type_llm_mapping"]["4"] == "Low-quality cells"
    assert fit["ids"]["Low-quality cells"] is None  # the model's CL:0000000 is not kept
    assert fit["llm_qc_notes"] == 1


@pytest.mark.parametrize("label", ["Low quality cells", "low-quality cells", "Low-quality", "Likely low quality cells"])
def test_low_quality_spellings(label):
    assert P._LOW_QUALITY.match(label)


def test_low_quality_is_not_a_cell_type_for_the_ontology():
    from scview.core import cell_ontology

    assert cell_ontology._no_type("Low-quality cells")


def test_replay_writes_the_qualified_column_from_the_record():
    from scview.core import replay_script as R

    a = _data(LABELS)
    a.uns["cell_type_llm_mapping"] = dict(LABELS)
    LQ.apply(a, "cluster", "cell_type")
    snip = R._cell_type_annotation({"annotation_method": "llm", "annotation_groupby": "cluster"}, R._Ctx(a))
    code = "\n".join(snip.code)
    assert "cell_type_qualified" in code and "CD14+ monocytes (ISG15+ IFIT3+)" in code
    del a.uns["cell_type_qualifiers"]
    assert "cell_type_qualified" not in "\n".join(R._cell_type_annotation(
        {"annotation_method": "llm", "annotation_groupby": "cluster"}, R._Ctx(a)).code)


def test_the_mixture_rule_is_the_last_naming_rule():
    """Placed before the low-quality text (v0.66.0), the default model named one parent of a
    two-lineage cluster more often (annotation benchmark T4 after-arm)."""
    p = P._annotation_prompt("0: CD3D")
    mixture, low, out = p.index("name the mixture"), p.index("'Low-quality cells | CL:none'"), p.index("Output one line")
    assert low < mixture < out
    assert "name the cell type it is in" not in p


def test_annotator_asks_again_when_the_model_is_busy(monkeypatch):
    """DeepInfra's 429 "Model busy" failed the step; now it waits and asks again."""
    from scview.core import llm

    calls = {"n": 0}

    class _Busy(Exception):
        status_code = 429

    class _Client:
        def __init__(self, **_):
            self.chat = types.SimpleNamespace(completions=self)

        def create(self, messages, **_):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _Busy("Model busy, retry later")
            reply = "tissue: blood\n0: Monocytes\n1: Monocytes\n2: T cells\n3: B cells\n4: NK cells"
            msg = types.SimpleNamespace(content=reply)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_Client))
    monkeypatch.setattr("scview.config.get_settings", lambda: Settings(
        DEEPINFRA_API_KEY="k", RAG_CHAT_MODEL="m"))
    monkeypatch.setattr(P, "_record_llm_cl_ids", lambda adata, target, ids: {})
    monkeypatch.setattr(llm, "BUSY_WAITS", (0.0,))
    a = _qc_data()
    fit = P._annotate_llm(a, P.PipelineParams(), "cluster", "cell_type")
    assert calls["n"] == 2 and fit["llm_busy_retries"] == 1
    assert a.obs["cell_type"].astype(str).iloc[0] == "Monocytes"


@pytest.mark.parametrize("label,ig,tr", [
    ("LummHR-SCGB", False, False), ("Mature luminal cells", False, False), ("CD4-Treg", False, True),
    ("CD8+ T cells", False, True), ("NK cells", False, True), ("Plasma cells", True, False),
    ("B cells naive", True, False), ("Low-quality cells", False, False),
])
def test_immune_receptor_genes_qualify_only_their_own_lineage(label, ig, tr):
    names = np.array(["IGKV3-20", "IGHG1", "IGKC", "JCHAIN", "TRBV7-2", "TRAC", "SCGB2A2"])
    ok = dict(zip(names, LQ.lineage_gene_ok(names, label)))
    assert [ok["IGKV3-20"], ok["IGHG1"], ok["IGKC"], ok["JCHAIN"]] == [ig] * 4
    assert ok["TRBV7-2"] == tr and ok["TRAC"] == tr and ok["SCGB2A2"]


def test_ambient_immunoglobulin_never_qualifies_an_epithelial_label():
    """QA round 10 (breast tumours): 'LummHR-SCGB (IGKV3-20+ IGKV3-15+)', ambient plasma RNA."""
    names = np.array(["IGKV3-20", "SCGB2A2", "ACTB"])
    # two clusters of one label; cluster a detects IGKV3-20 and SCGB2A2 far more than b
    sums = np.array([[90.0, 60.0, 100.0], [5.0, 5.0, 100.0]])
    detected = np.array([[40.0, 30.0, 40.0], [2.0, 2.0, 40.0]])
    sizes = np.array([40.0, 40.0])
    todo = {"a": ("same_label", ["b"])}
    lum = LQ.qualifiers(sums, detected, sizes, names, ["a", "b"], todo, {"a": "LummHR-SCGB", "b": "LummHR-SCGB"})
    assert lum["a"]["plus"] == ["SCGB2A2"]
    plasma = LQ.qualifiers(sums, detected, sizes, names, ["a", "b"], todo, {"a": "Plasma cells", "b": "Plasma cells"})
    assert plasma["a"]["plus"] == ["IGKV3-20", "SCGB2A2"]
    # without labels (a caller of the old signature): as before
    assert LQ.qualifiers(sums, detected, sizes, names, ["a", "b"], todo)["a"]["plus"] == ["IGKV3-20", "SCGB2A2"]


NOTES = {"3": {"note": "weak marker match", "kind": "weak_marker_match", "evidence": "best p 1e-2.7"},
         "2": {"note": "radial glia markers", "kind": "immature_markers"}}


def test_evidence_notes_come_before_the_genes_and_alone_on_a_clear_label():
    """v0.97: the annotator's evidence notes go in the same column, first; a clear one-cluster label
    with a note gets the note alone."""
    a = _data(LABELS)
    out = LQ.apply(a, "cluster", "cell_type", notes=NOTES)
    shown = a.obs.groupby("cluster", observed=True)["cell_type_qualified"].first().astype(str).to_dict()
    assert shown["3"] == "B cells (weak marker match)"
    assert shown["2"] == "T cells / NK cells (radial glia markers; CD3D+ GZMK+)"
    assert shown["1"] == "CD14+ monocytes (ISG15+ IFIT3+)"
    assert out["qualifiers"] == 3 and out["qualifier_notes"] == 2
    rec = json.loads(a.uns["cell_type_qualifiers"])
    assert rec["clusters"]["3"] == {"label": "B cells", "plus": [], "minus": [], "note": "weak marker match",
                                    "note_kind": "weak_marker_match", "evidence": "best p 1e-2.7"}
    # The replay script writes the same qualified labels
    from scview.core import replay_script as R

    a.uns["cell_type_llm_mapping"] = dict(LABELS)
    code = "\n".join(R._cell_type_annotation({"annotation_method": "llm", "annotation_groupby": "cluster"},
                                             R._Ctx(a)).code)
    assert "B cells (weak marker match)" in code


def test_notes_alone_write_the_column_and_stay_only_on_unchanged_labels():
    a = _data({"0": "Monocytes", "1": "Neutrophils", "2": "T cells", "3": "B cells"})  # nothing to compare
    assert LQ.apply(a, "cluster", "cell_type") == {}
    out = LQ.apply(a, "cluster", "cell_type", notes={**NOTES, "9": {"note": "x"},  # not a cluster
                                                     "1": {"note": "y", "label": "Macrophages"}})  # other label
    assert out == {"qualifiers": 0, "qualifiers_considered": 0, "qualifier_column": "cell_type_qualified",
                   "qualifier_notes": 2}
    assert set(a.obs["cell_type_qualified"].astype(str)) == {
        "Monocytes", "Neutrophils", "T cells (radial glia markers)", "B cells (weak marker match)"}
    # A rename of another label keeps the notes; renaming a noted label drops its note
    a.obs["cell_type"] = a.obs["cell_type"].astype(str).replace("Monocytes", "Classical monocytes").astype("category")
    LQ.follow_rename(a, "cell_type")
    assert "B cells (weak marker match)" in set(a.obs["cell_type_qualified"].astype(str))
    a.obs["cell_type"] = a.obs["cell_type"].astype(str).replace("B cells", "Plasma cells").astype("category")
    LQ.follow_rename(a, "cell_type")
    assert set(a.obs["cell_type_qualified"].astype(str)) == {
        "Classical monocytes", "Neutrophils", "T cells (radial glia markers)", "Plasma cells"}


# -- a new name follows the record without the matrix (v1.04) ---------------------------------

R_GENES = ["CD14", "LYZ", "ISG15", "IFIT3", "CD4", "GZMK", "CD3D", "MS4A1", "IGKC", "TRAC", "EPCAM", "ACTB"]
R_BLOCKS = {
    "0": {"CD14": 0.9, "LYZ": 0.95, "CD4": 0.7},
    "1": {"CD14": 0.9, "LYZ": 0.95, "ISG15": 0.9, "IFIT3": 0.8},
    "2": {"TRAC": 0.9, "GZMK": 0.8, "EPCAM": 0.7},
    "3": {"MS4A1": 0.9, "IGKC": 0.95},
    "4": {"CD3D": 0.9, "TRAC": 0.9, "CD4": 0.6},
    "5": {"MS4A1": 0.9},
}
R_LABELS = {"0": "Monocytes", "1": "Monocytes", "2": "Unknown", "3": "B cells", "4": "T cells", "5": "B cells"}


def _renamable() -> ad.AnnData:
    """Six clusters: two pairs sharing a label (one pair told apart by an immunoglobulin gene), a
    no-type label (a T-cell receptor gene among its genes), and an annotator note on three clusters,
    one with an absent-marker entry."""
    rng = np.random.default_rng(1)
    blocks = []
    for on in R_BLOCKS.values():
        x = np.zeros((N, len(R_GENES)), dtype=np.float32)
        for g, share in {**on, "ACTB": 1.0}.items():
            hit = rng.random(N) < share
            x[hit, R_GENES.index(g)] = 2.5 + rng.random(hit.sum()).astype(np.float32) * 0.2
        blocks.append(x)
    a = ad.AnnData(X=np.vstack(blocks))
    a.var_names = R_GENES
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.obs["cluster"] = pd.Categorical(np.repeat(list(R_BLOCKS), N), categories=list(R_BLOCKS))
    a.obs["cell_type"] = a.obs["cluster"].astype(str).map(R_LABELS).astype("category")
    P._wilcoxon(a, "cluster", key_added=markers_key("cluster"))
    notes = {"4": {"note": "weak marker match", "kind": "weak_marker_match", "label": "T cells", "evidence": "p"},
             "0": {"note": "radial glia markers", "kind": "immature_markers", "label": "Monocytes"},
             "3": {"note": "absent marker CD3D detected", "kind": "absent_marker", "label": "B cells",
                   "absent": {"genes": ["CD3D"]}}}
    LQ.apply(a, "cluster", "cell_type", notes=notes)
    return a


def _renamed(a: ad.AnnData, old: str, new: str) -> None:
    a.obs["cell_type"] = a.obs["cell_type"].cat.rename_categories({old: new})


def _no_matrix(*_a, **_k):
    raise AssertionError("the record path read the matrix")


@pytest.mark.parametrize("old,new,from_record", [
    ("Monocytes", "Classical monocytes", True),  # siblings keep their comparison
    ("Monocytes", "Unassigned", True),  # a no-type name on clusters that share it: compared as before
    ("Unknown", "NK cells", True),  # leaves the plan: its genes go
    ("Unknown", "Doublets", True),  # still a one-cluster mixture, same lineage
    ("Unknown", "T/NK doublets", False),  # now a T label: TRAC may qualify it
    ("T cells", "Unassigned", False),  # joins the plan: genes never worked out
    ("T cells", "CD8 T cells", True),  # not planned; its note goes with the old label
    ("T cells", "Plasma cells", True),  # not planned, so its lineage does not matter
    ("B cells", "Plasma cells", True),  # both B labels
    ("B cells", "Epithelial cells", False),  # IGKC+ would be kept out: the pick changes
])
def test_a_new_name_follows_the_record_exactly_as_the_matrix_would(monkeypatch, old, new, from_record):
    base = _renamable()
    assert set(json.loads(base.uns["cell_type_qualifiers"])["clusters"]["3"]["plus"]) >= {"IGKC"}
    stored = LQ.stored_for_rename(base, "cell_type", old, new)
    assert (stored is not None) == from_record
    by_matrix, by_record = base.copy(), base.copy()
    _renamed(by_matrix, old, new)
    LQ.follow_rename(by_matrix, "cell_type")
    if stored is None:
        # not caution alone: the matrix gives other genes than the record holds
        def genes(rec):
            return {g: (e.get("plus"), e.get("minus")) for g, e in json.loads(rec)["clusters"].items()}
        was, now = genes(base.uns["cell_type_qualifiers"]), genes(by_matrix.uns["cell_type_qualifiers"])
        assert any(was.get(g, ([], [])) != v for g, v in now.items())
        return
    _renamed(by_record, old, new)
    monkeypatch.setattr(LQ, "_gene_qualifiers", _no_matrix)
    ids = {k: id(v) for k, v in by_record.uns.items()}  # as obs_writes.uns_snapshot
    LQ.follow_rename(by_record, "cell_type", stored=stored)
    assert by_record.uns.get("cell_type_qualifiers") == by_matrix.uns.get("cell_type_qualifiers")
    # a labels-only save writes the uns entries whose id changed: the new record must not
    # take the freed old one's address
    assert "cell_type_qualifiers" not in by_record.uns or id(by_record.uns["cell_type_qualifiers"]) != ids[
        "cell_type_qualifiers"]
    col = "cell_type_qualified"
    assert (col in by_record.obs) == (col in by_matrix.obs)
    if col in by_matrix.obs:
        assert list(by_record.obs[col].cat.categories) == list(by_matrix.obs[col].cat.categories)
        assert (by_record.obs[col].astype(str) == by_matrix.obs[col].astype(str)).all()


def test_the_record_path_matches_without_markers_and_after_a_drop_to_per_cell_labels(monkeypatch):
    a = _renamable()
    del a.uns[markers_key("cluster")]  # markers gone since: only the notes stay
    stored = LQ.stored_for_rename(a, "cell_type", "Monocytes", "Mono")
    assert stored is not None and stored.found is None
    b = a.copy()
    _renamed(a, "Monocytes", "Mono")
    LQ.follow_rename(a, "cell_type")
    monkeypatch.setattr(LQ, "_gene_qualifiers", _no_matrix)
    _renamed(b, "Monocytes", "Mono")
    LQ.follow_rename(b, "cell_type", stored=stored)
    assert a.uns["cell_type_qualifiers"] == b.uns["cell_type_qualifiers"]
    assert (a.obs["cell_type_qualified"].astype(str) == b.obs["cell_type_qualified"].astype(str)).all()


def test_a_record_that_no_longer_fits_the_clusters_needs_the_matrix():
    a = _renamable()
    rec = json.loads(a.uns["cell_type_qualifiers"])
    rec["clusters"]["0"]["n_cells"] += 1  # made on other cells
    a.uns["cell_type_qualifiers"] = json.dumps(rec)
    assert LQ.stored_for_rename(a, "cell_type", "B cells", "Plasma cells") is None
    a = _renamable()
    rec = json.loads(a.uns["cell_type_qualifiers"])
    rec["clusters"]["2"]["label"] = "Other"  # labels edited since
    a.uns["cell_type_qualifiers"] = json.dumps(rec)
    assert LQ.stored_for_rename(a, "cell_type", "B cells", "Plasma cells") is None
    # a merge, a missing label and a column without a record: not this path
    a = _renamable()
    assert LQ.stored_for_rename(a, "cell_type", "B cells", "T cells") is None
    assert LQ.stored_for_rename(a, "cell_type", "Nothing", "X") is None
    assert LQ.stored_for_rename(a, "cluster", "0", "zero") is None


# Review of v1.04: a record made on other cells, or by other picking rules, needs the matrix

def _block(on: dict[str, float], rng, n: int = N, genes=("A", "B", "IGKC", "MS4A1", "ACTB")) -> np.ndarray:
    x = np.zeros((n, len(genes)), dtype=np.float32)
    for g, share in {**on, "ACTB": 1.0}.items():
        hit = rng.random(n) < share
        x[hit, genes.index(g)] = 2.5 + rng.random(hit.sum()).astype(np.float32) * 0.2
    return x


def _small(spec: list[tuple[str, int, dict[str, float]]], labels: dict[str, str], seed: int) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    a = ad.AnnData(X=np.vstack([_block(on, rng, n) for _, n, on in spec]))
    a.var_names = ["A", "B", "IGKC", "MS4A1", "ACTB"]
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.obs["cluster"] = pd.Categorical(np.concatenate([[c] * n for c, n, _ in spec]), categories=[c for c, _, _ in spec])
    a.obs["cell_type"] = a.obs["cluster"].astype(str).map(labels).astype("category")
    P._wilcoxon(a, "cluster", key_added=markers_key("cluster"))
    LQ.apply(a, "cluster", "cell_type")
    return a


def _both_paths(a: ad.AnnData, old: str, new: str, monkeypatch) -> tuple[list[str], list[str], LQ.Stored | None]:
    """The qualified labels the matrix gives after the rename, and the route's (the record when
    ``stored_for_rename`` allows it)."""
    stored = LQ.stored_for_rename(a, "cell_type", old, new)
    by_matrix, by_route = a.copy(), a.copy()
    _renamed(by_matrix, old, new)
    LQ.follow_rename(by_matrix, "cell_type")
    _renamed(by_route, old, new)
    if stored is not None:
        with monkeypatch.context() as m:
            m.setattr(LQ, "_gene_qualifiers", _no_matrix)
            LQ.follow_rename(by_route, "cell_type", stored=stored)
    else:
        LQ.follow_rename(by_route, "cell_type")
    return (sorted(set(by_matrix.obs["cell_type_qualified"].astype(str))),
            sorted(set(by_route.obs["cell_type_qualified"].astype(str))), stored)


def test_a_reference_cluster_that_lost_cells_since_needs_the_matrix(monkeypatch):
    """A filtering re-run on annotated data keeps obs + uns: the record's 'all' comparison pooled
    other reference cells than today's."""
    a = _small([("0", N, {"A": 0.95, "B": 0.95}), ("1", N, {}), ("2", 6 * N, {"A": 0.9}), ("3", N, {"MS4A1": 0.9})],
               {"0": "Unknown", "1": "Monocytes", "2": "T cells", "3": "B cells"}, seed=3)
    rec = json.loads(a.uns["cell_type_qualifiers"])
    keep = ~((a.obs["cluster"] == "2").to_numpy() & (np.arange(a.n_obs) % 6 != 0))
    a = a[keep].copy()  # most of cluster 2 gone, none of cluster 0
    by_matrix, by_route, stored = _both_paths(a, "B cells", "Plasma cells", monkeypatch)
    assert stored is None and by_route == by_matrix
    assert "Unknown (B+ A+)" in by_matrix
    assert rec["clusters"]["0"]["n_reference"] == 8 * N and rec["rules"] == LQ.RULES_VERSION


def test_a_record_from_other_picking_rules_needs_the_matrix(monkeypatch):
    """A record from before v0.92 (no lineage rule) put IGKC on luminal cells; every record from before
    v1.04 lacks the rules version and is worked out again once."""
    a = _small([("0", N, {"IGKC": 0.95, "A": 0.9, "B": 0.9}), ("1", N, {"A": 0.9}), ("2", N, {"MS4A1": 0.9}),
                ("3", N, {})], {"0": "Luminal cells", "1": "Luminal cells", "2": "B cells", "3": "Fibroblasts"},
               seed=5)
    rec = json.loads(a.uns["cell_type_qualifiers"])
    rec["clusters"]["0"]["plus"] = ["IGKC", "B"]  # as 0.66-0.91 wrote it
    rec.pop("rules", None)
    for e in rec["clusters"].values():
        e.pop("n_reference", None)
    a.uns["cell_type_qualifiers"] = json.dumps(rec)
    a.obs["cell_type_qualified"] = a.obs["cluster"].astype(str).map(
        {"0": "Luminal cells (IGKC+ B+)", "1": "Luminal cells", "2": "B cells", "3": "Fibroblasts"}).astype("category")
    by_matrix, by_route, stored = _both_paths(a, "Fibroblasts", "CAFs", monkeypatch)
    assert stored is None and by_route == by_matrix
    assert "Luminal cells (B+)" in by_matrix
    # the rewritten record is today's: the next rename follows it
    LQ.follow_rename(a, "cell_type")
    assert LQ.stored_for_rename(a, "cell_type", "Fibroblasts", "CAFs") is not None
    a.uns["cell_type_qualifiers"] = json.dumps({**json.loads(a.uns["cell_type_qualifiers"]), "rules": 0})
    assert LQ.stored_for_rename(a, "cell_type", "Fibroblasts", "CAFs") is None
