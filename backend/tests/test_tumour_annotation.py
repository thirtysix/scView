"""Tumour-aware annotation (v0.92, QA round 10): a cluster that the copy-number result calls
CNV-high is never labelled "Low-quality cells" by scView nor prompted toward it; random-like
markers on cells with many genes are called unusual, not damaged; a cancer dataset without a
copy-number result is told to run it first; CellTypist's healthy models get a caution.

Synthetic data with generic names: four normal types from three donors, and one tumour-like
cluster from a fourth donor only, with more genes per cell, more mito and private marker genes."""

from __future__ import annotations

import json
import sys
import types

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scview.config import Settings
from scview.core import cluster_evidence as CE
from scview.core import cluster_qc, cnv
from scview.core import marker_randomness as MR
from scview.core import pipeline as P
from scview.core.disease_context import dataset_disease, model_condition

TYPES = ("T", "B", "Mono", "Fib")
N_PER = 60
N_GENES = 600
N_MT = 10


def _tumour_like(disease: str | None = "breast carcinoma") -> ad.AnnData:
    """Counts: 4 normal types (each 20 cells from each of donors D1-D3) and a 'tumour' cluster of
    60 cells all from D4, detecting more genes and with ~8% mito against ~4.5%."""
    rng = np.random.default_rng(0)
    names = [f"MT-G{i}" for i in range(N_MT)] + [f"GENE{i}" for i in range(N_GENES - N_MT)]
    groups = [t for t in TYPES for _ in range(N_PER)] + ["tumour"] * N_PER
    donors = [f"D{i % 3 + 1}" for t in TYPES for i in range(N_PER)] + ["D4"] * N_PER
    rows = []
    for g in groups:
        rate = np.full(N_GENES, 0.08)
        k = TYPES.index(g) if g in TYPES else 4
        rate[N_MT + 40 * k: N_MT + 40 * k + 40] = 3.0  # each group's own genes
        if g == "tumour":
            rate[N_MT + 200:] = 0.6  # many more genes detected
            rate[:N_MT] = 3.2
        else:
            rate[:N_MT] = 0.8
        rows.append(rng.poisson(rate))
    X = np.asarray(rows, dtype=np.float32)
    obs = pd.DataFrame({"cluster": pd.Categorical(groups, categories=[*TYPES, "tumour"]),
                        "donor_id": pd.Categorical(donors)}, index=[f"c{i}" for i in range(len(groups))])
    if disease is not None:
        obs["disease"] = pd.Categorical(["normal" if g != "tumour" else disease for g in groups])
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=names))


def _with_cnv(a: ad.AnnData, called: bool = True) -> ad.AnnData:
    """A saved copy-number result as core/cnv.py stores it: the tumour cells form CNV cluster
    '1' (called CNV-high when ``called``), everything else cluster '0' (the reference)."""
    tumour = (a.obs["cluster"] == "tumour").to_numpy()
    n_windows = 4
    info = {"version": 1, "reference_column": "cluster", "reference_groups": ["T", "B"], "n_windows": n_windows,
            "reference_score": 0.01, "chromosomes": [{"chromosome": "chr1", "start": 0, "end": n_windows}],
            "call": {"version": 1, "floor": 1.3, "min_floor": 1.2, "high_ratio": 2.0,
                     "clusters": ["1"] if called else [], "n_cells": int(tumour.sum()) if called else 0}}
    a.obsm[cnv.OBSM_KEY] = np.zeros((a.n_obs, n_windows), dtype=np.float32)
    a.obs[cnv.SCORE_COL] = np.where(tumour, 0.03, 0.01).astype(np.float32)
    a.obs[cnv.CLUSTER_COL] = pd.Categorical(np.where(tumour, "1", "0"))
    a.uns[cnv.UNS_KEY] = {"info": json.dumps(info)}
    return a


MARKERS = {**{t: [f"GENE{40 * i + j}" for j in range(5)] for i, t in enumerate(TYPES)},
           "tumour": [f"GENE{160 + j}" for j in range(5)]}


def _random_tumour(adata, mk, **_):
    """The random-marker check: the tumour's private program matches no database type."""
    return MR.RandomCheck(flagged={"tumour": {}}, checked=5,
                          best={"T": "T cells", "B": "B cells", "Mono": "Monocytes", "Fib": "Fibroblasts"})


def _annotate(monkeypatch, a: ad.AnnData, reply: str):
    """_annotate_llm with the real cluster QC and stand-ins for the markers, the random-marker
    check and the model; (fit, prompts sent)."""
    monkeypatch.setattr(P, "_top_markers_per_group", lambda adata, g: MARKERS)
    monkeypatch.setattr(MR, "check", _random_tumour)
    monkeypatch.setattr(P, "_marker_db_or_none", lambda: None)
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
    monkeypatch.setattr(P, "_record_llm_cl_ids", lambda adata, target, ids: {})
    return P._annotate_llm(a, P.PipelineParams(), "cluster", "cell_type"), sent


def _listing(prompt: str) -> dict[str, str]:
    lines = prompt.split("Clusters and marker genes:")[1].strip().splitlines()
    return {ln.split(":", 1)[0]: ln for ln in lines}


def test_the_fixture_is_tumour_like():
    """What cluster QC reads on the fixture: more genes than typical, more mito, one donor, and (as on
    the breast atlas, 11.7% vs 5.5% mito) not damaged by the cluster QC rules."""
    rep = cluster_qc.cluster_qc(_tumour_like(), "cluster")
    row = next(r for r in rep.clusters if r.group == "tumour")
    assert row.median_genes > 1.5 * rep.typical["median_genes"]
    assert row.median_pct_mt > 1.5 * rep.typical["median_pct_mt"]
    assert "one_donor" in row.flags and row.top_donor == "D4"
    assert not set(row.flags) & {"low_quality", "high_mito", "low_genes"}


def test_without_cnv_random_markers_on_rich_cells_say_unusual_not_damaged(monkeypatch):
    fit, sent = _annotate(monkeypatch, _tumour_like(), "tissue: breast\ntumour: Luminal epithelial cells | CL:none")
    tumour = _listing(sent[0])["tumour"]
    assert P.RANDOM_RICH_NOTE in tumour and MR.NOTE not in tumour
    assert "not damaged cells" in tumour
    # no copy-number result: no CNV routing sentence (the tumour naming rule only)
    assert "A cluster whose QC note says CNV-high is not low quality" not in sent[0] and P.TUMOUR_RULE in sent[0]
    assert fit[P.RANDOM_NOTED] == ["tumour"] and fit[P.RANDOM_RICH] == ["tumour"]
    assert "llm_decided_low_quality" not in fit
    # The dataset says carcinoma and has no copy-number result: run it first (the run's caution too)
    assert "breast carcinoma" in fit[P.CNV_SUGGEST] and "run Copy number" in fit[P.CNV_SUGGEST]
    result = P.PipelineResult()
    P._note_caution(result, "cell_type_annotation", fit)
    assert "run Copy number" in result.cautions["cell_type_annotation"]


def test_with_cnv_the_tumour_cluster_is_sent_as_likely_malignant(monkeypatch):
    a = _with_cnv(_tumour_like())
    fit, sent = _annotate(monkeypatch, a, "tissue: breast\ntumour: Malignant epithelial cells (inferred) | CL:none")
    tumour = _listing(sent[0])["tumour"]
    assert "CNV-high in scView's copy-number result (100% of its cells" in tumour
    assert "100% of its cells from one sample" in tumour
    assert MR.NOTE not in tumour and P.RANDOM_RICH_NOTE not in tumour
    assert "A cluster whose QC note says CNV-high is not low quality" in sent[0]
    assert fit[P.CNV_NOTED] == ["tumour"] and P.RANDOM_NOTED not in fit and P.CNV_SUGGEST not in fit
    assert fit[P.CNV_ONE_SAMPLE] == {"tumour": 1.0}
    assert a.uns["cell_type_llm_mapping"]["tumour"] == "Malignant epithelial cells (inferred)"
    # The prompt of every other cluster is as before
    assert _listing(sent[0])["T"] == "T: " + ", ".join(MARKERS["T"])


def test_a_damaged_cnv_high_cluster_goes_to_the_ai_not_low_quality():
    report = types.SimpleNamespace(typical={"median_genes": 1000}, clusters=[
        types.SimpleNamespace(group="t", flags=["high_mito", "one_donor"], median_genes=900, top_donor_share=0.97),
        types.SimpleNamespace(group="d", flags=["low_quality"], median_genes=300, top_donor_share=None),
        types.SimpleNamespace(group="r", flags=[], median_genes=1500, top_donor_share=None)])
    check = MR.RandomCheck(flagged={"t": {}, "r": {}}, checked=3)
    markers = {"t": ["A"], "d": ["B"], "r": ["C"]}
    decided, record = P.decide_clusters(check, report, markers, {"t": {"n": 10, "n_high": 9, "share": 0.9}})
    assert decided == {"d": "Low-quality cells"}
    assert record == {"llm_decided_low_quality": ["d"], P.RANDOM_NOTED: ["r"], P.RANDOM_RICH: ["r"],
                      P.CNV_NOTED: ["t"], P.CNV_ONE_SAMPLE: {"t": 0.97}}
    # Without a copy-number result the same clusters are decided as before v0.92
    decided, record = P.decide_clusters(check, report, markers)
    assert decided == {"d": "Low-quality cells", "t": "Low-quality cells"}
    assert P.CNV_NOTED not in record


def test_a_normal_dataset_keeps_its_prompt(monkeypatch):
    fit, sent = _annotate(monkeypatch, _tumour_like(disease=None), "tissue: blood")
    assert "CNV-high" not in sent[0] and P.CNV_SUGGEST not in fit
    assert P._annotation_prompt("x: A") == P._annotation_prompt("x: A", cnv=False)
    assert "CNV-high" in P._annotation_prompt("x: A", cnv=True)


def test_cluster_evidence_names_the_cnv_call():
    a = _with_cnv(_tumour_like())
    report = cluster_qc.cluster_qc(a, "cluster")
    rep = CE.build(a, "cluster", report, db=None)
    by = {c.group: c for c in rep.clusters}
    lines = {ln.kind: ln for ln in by["tumour"].lines}
    assert lines["cnv"].fired and "100% of its cells (60 of 60) are in CNV-high clusters" in lines["cnv"].text
    assert "tumour cells are private to each patient: expected, not a batch effect" in lines["makeup"].text
    assert "cnv" not in {ln.kind for ln in by["T"].lines}
    assert any("Copy number: from the saved copy-number result" in n for n in rep.notes)
    # Without a result: no copy-number line, and the one-donor line as before
    rep0 = CE.build(_tumour_like(), "cluster", cluster_qc.cluster_qc(_tumour_like(), "cluster"), db=None)
    t0 = {ln.kind: ln.text for ln in {c.group: c for c in rep0.clusters}["tumour"].lines}
    assert "cnv" not in t0 and "donor's own state" in t0["makeup"]


@pytest.mark.parametrize("obs,uns,kind,text", [
    ({"disease": ["normal", "breast carcinoma", "breast carcinoma"]}, {}, "cancer", "breast carcinoma"),
    ({"Disease": ["COVID-19", "normal", "normal"]}, {}, "disease", "COVID-19"),
    ({"disease": ["normal"] * 3}, {"about_title": "An atlas of breast cancers"}, None, None),
    ({}, {"about_title": "A single-cell atlas of human breast cancers"}, "cancer", "cancer"),
    ({}, {"title": "PBMC from healthy donors"}, None, None),
])
def test_dataset_disease(obs, uns, kind, text):
    a = ad.AnnData(X=np.zeros((3, 2)), obs=pd.DataFrame(obs, index=list("abc")) if obs else None)
    a.uns.update(uns)
    got = dataset_disease(a)
    assert (got["kind"], got["text"]) == (kind, text) if kind else got is None


def test_model_condition():
    assert model_condition("Cells_Adult_Breast.pkl", "cell types from the adult human breast") == "healthy"
    assert model_condition("Human_Colorectal_Cancer.pkl") == "cancer"
    assert model_condition("Adult_COVID19_PBMC.pkl", "from COVID-19 patients and healthy controls") == "disease"
    assert model_condition("Immune_All_Low.pkl", "immune sub-populations combined from 20 tissues") == "healthy"


def _celltypist_on(a: ad.AnnData, model: str = "Cells_Adult_Breast.pkl", condition: str | None = "healthy"):
    from scview.core import celltypist_fit as fit

    labels = np.where(a.obs["cluster"].astype(str) == "tumour", "LumHR", a.obs["cluster"].astype(str))
    a.obs["ct"] = pd.Categorical(labels)
    a.obs["ct_confidence"] = np.float32(0.9)
    entry = {"model": model, "model_species": "human", "dataset_species": "human", "gene_overlap": 0.98}
    if condition:
        entry["model_condition"] = condition
    fit.record_run(a, "ct", entry)
    return fit.summarize(a, "ct")["cautions"]


def test_celltypist_healthy_model_on_a_tumour_dataset_is_cautioned():
    # QA round 10: a normal-breast model named most cancer cells a normal luminal type, no caution.
    cautions = _celltypist_on(_with_cnv(_tumour_like()))
    assert len(cautions) == 1
    c = cautions[0]
    assert c.startswith("This dataset is from breast carcinoma (obs 'disease')")
    assert "trained on healthy tissue: it has no class for malignant cells" in c
    assert "60 of 300 cells are CNV-high in the copy-number result; all of them got a normal label of this " \
           "model, most often LumHR (60)" in c
    # Only labels with 5% or more of the CNV-high cells are named
    a = _with_cnv(_tumour_like())
    _celltypist_on(a)
    a.obs["ct"] = a.obs["ct"].cat.add_categories(["Stray"])
    a.obs.loc[a.obs_names[(a.obs["cluster"] == "tumour").to_numpy()][:2], "ct"] = "Stray"
    from scview.core import celltypist_fit as fit
    c = fit.summarize(a, "ct")["cautions"][0]
    assert "most often LumHR (58)." in c and "Stray" not in c
    # Without a copy-number result: run it
    c = _celltypist_on(_tumour_like())[0]
    assert "Run Copy number" in c and "CNV-high" not in c
    # CNV-high cells and no disease metadata: called because the user said tumour (v0.94)
    c = _celltypist_on(_with_call(_tumour_like(disease=None), tumour=True, said=True))[0]
    assert c.startswith("The copy-number result calls some cells CNV-high")
    # ... a call saved before v0.94 without it in the metadata calls nothing: no caution
    assert _celltypist_on(_with_cnv(_tumour_like(disease=None))) == []
    # An older run (no recorded condition) reads it from the model's name
    assert _celltypist_on(_with_cnv(_tumour_like()), condition=None)
    # A tumour model, a normal dataset, or a copy-number result with nothing called: no caution
    assert _celltypist_on(_with_cnv(_tumour_like()), "Human_Colorectal_Cancer.pkl", "cancer") == []
    assert _celltypist_on(_tumour_like(disease=None)) == []
    assert _celltypist_on(_with_cnv(_tumour_like(disease=None), called=False)) == []


def test_celltypist_healthy_model_on_another_disease_is_cautioned_gently():
    a = _tumour_like(disease="COVID-19")
    c = _celltypist_on(a, "Immune_All_Low.pkl")[0]
    assert "from COVID-19" in c and "disease states it has not seen" in c and "malignant" not in c
    # a model trained on that kind of disease: no caution
    assert _celltypist_on(_tumour_like(disease="COVID-19"), "Adult_COVID19_PBMC.pkl", "disease") == []


def test_one_sample_note_calls_cnv_high_clusters_tumour_cells_not_batch():
    from scview.core import confounding

    a = _tumour_like()
    base = confounding.single_sample_for(a, "cluster")
    assert [r["cluster"] for r in base["clusters"]] == ["tumour"]
    assert "correct for donor_id (Harmony)" in base["text"]
    got = confounding.single_sample_for(_with_cnv(a), "cluster")
    assert got["clusters"][0]["cnv_high"] is True
    assert "Harmony" not in got["text"] and "batch effect." in got["text"]
    assert got["text"].startswith("1 cluster cluster almost all one donor_id (tumour) is CNV-high")
    assert "private to each patient, so one sample is expected there, not a batch effect" in got["text"]
    # A one-sample cluster that is not CNV-high keeps the batch advice beside it
    found = [{"cluster": "x", "n_cells": 50, "sample": "D1", "share": 0.95, "sample_share_of_data": 0.2},
             {"cluster": "t", "n_cells": 60, "sample": "D4", "share": 1.0, "sample_share_of_data": 0.2}]
    text = confounding.single_sample_note(found, "leiden", "donor", 4, cnv_high={"t"})
    assert text.startswith("1 leiden cluster is almost all one donor") and "(Harmony)" in text
    assert text.endswith("not a batch effect.") and "(t) is CNV-high" in text


def test_high_mito_with_typical_genes_goes_to_the_ai_not_low_quality():
    # User decision 2026-12-04: damaged cells lose genes. QA round 10 (6-tumour subset, no copy-number
    # result): two tumour clusters with 2,084-2,734 genes against 1,812 typical and 11-13% mito were
    # labelled Low-quality cells by the high-mito rule.
    report = types.SimpleNamespace(typical={"median_genes": 1000}, clusters=[
        types.SimpleNamespace(group="m", flags=["high_mito"], median_genes=1200, top_donor_share=None),
        types.SimpleNamespace(group="e", flags=["high_mito"], median_genes=1000, top_donor_share=None),
        types.SimpleNamespace(group="h", flags=["high_mito"], median_genes=600, top_donor_share=None),
        types.SimpleNamespace(group="d", flags=["low_quality", "high_mito"], median_genes=1500,
                              top_donor_share=None),
        types.SimpleNamespace(group="g", flags=["high_mito", "low_genes"], median_genes=1500,
                              top_donor_share=None)])
    check = MR.RandomCheck(checked=5)
    markers = {g: ["A"] for g in "mehdg"}
    decided, record = P.decide_clusters(check, report, markers)
    assert decided == {g: "Low-quality cells" for g in ("d", "g", "h")}
    assert record[P.HIGH_MITO_RICH] == ["e", "m"]
    assert record["llm_decided_low_quality"] == ["d", "g", "h"]

    line, label, recorded = CE.decision_line("m", None, record, check)
    assert label is None and not recorded
    assert "ask the AI" in line.text and "at least the typical number of genes" in line.text
    rec = {"record": record, "target": "cell_type", "mapping": {"m": "Hepatocytes"}}
    line, label, _ = CE.decision_line("m", rec, {}, check)
    assert label is None and "named it Hepatocytes" in line.text


def test_the_ai_is_told_a_gene_rich_high_mito_cluster_may_not_be_damaged(monkeypatch):
    a = _tumour_like()
    real = P._annotation_cluster_qc

    def high_mito_tumour(adata, groupby):  # the tumour cluster flagged high_mito, as on the 6-tumour subset
        rep = real(adata, groupby)
        for r in rep.clusters:
            if r.group == "tumour":
                r.flags = [*r.flags, "high_mito"]
        return rep

    monkeypatch.setattr(P, "_annotation_cluster_qc", high_mito_tumour)
    fit, sent = _annotate(monkeypatch, a, "tissue: breast\ntumour: Luminal epithelial cells | CL:none")
    assert P.HIGH_MITO_RICH_NOTE in _listing(sent[0])["tumour"]
    assert fit[P.HIGH_MITO_RICH] == ["tumour"] and "llm_decided_low_quality" not in fit
    assert a.uns["cell_type_llm_mapping"]["tumour"] == "Luminal epithelial cells"


def test_a_tumour_dataset_names_malignant_only_from_its_own_cnv_note(monkeypatch):
    # Annotation benchmark wu6 (6 breast tumours): without this rule a normal luminal cluster was named
    # "Breast cancer cells" 3 of 3 (no copy-number result) and a cycling T-cell cluster "Proliferating
    # tumour cells" 2 of 3 (with one).
    fit, sent = _annotate(monkeypatch, _tumour_like(), "tissue: breast")  # disease says carcinoma, no CNV
    assert P.TUMOUR_RULE in sent[0]
    fit, sent = _annotate(monkeypatch, _with_cnv(_tumour_like()), "tissue: breast")
    assert P.TUMOUR_RULE in sent[0]
    fit, sent = _annotate(monkeypatch, _tumour_like(disease=None), "tissue: blood")
    assert P.TUMOUR_RULE not in sent[0]  # normal tissue: the prompt as in 0.91.0


def _with_call(a: ad.AnnData, tumour: bool, said: bool | None = None, why: str = "") -> ad.AnnData:
    """``_with_cnv`` with a v0.94 call: decided with its tumour context (clusters empty without it)."""
    a = _with_cnv(a, called=tumour)
    entry = dict(a.uns[cnv.UNS_KEY])
    info = json.loads(entry["info"])
    info["call"].update(tumour=tumour, said=said, why=why, candidates=["1"], n_candidate_cells=N_PER)
    entry["info"] = json.dumps(info)
    a.uns[cnv.UNS_KEY] = entry
    return a


@pytest.mark.parametrize("disease", [None, "primary sclerosing cholangitis"])
def test_a_cnv_result_on_a_dataset_without_tumour_sends_nothing_cnv_to_the_ai(monkeypatch, disease):
    """QA round 11 (normal and PSC livers): 0.92-0.93 called hepatocyte clusters CNV-high and the
    annotator sent them to the AI as likely tumour cells under the tumour rule. Without tumour
    context the prompt is byte-identical to the prompt without a copy-number result, for a result
    saved by v0.94 (nothing called) and one saved before (its call ignored)."""
    _fit, base = _annotate(monkeypatch, _tumour_like(disease=disease), "tissue: liver")
    for a in (_with_call(_tumour_like(disease=disease), tumour=False, why="no tumour"),
              _with_cnv(_tumour_like(disease=disease))):  # the second: a 0.92-0.93 call
        fit, sent = _annotate(monkeypatch, a, "tissue: liver")
        assert sent[0] == base[0]
        assert "CNV" not in sent[0] and P.TUMOUR_RULE not in sent[0]
        assert P.CNV_NOTED not in fit and P.CNV_SUGGEST not in fit
        assert cnv.high_groups(a, "cluster") == {}
        rep = CE.build(a, "cluster", cluster_qc.cluster_qc(a, "cluster"), db=None)
        tumour = {ln.kind: ln for ln in {c.group: c for c in rep.clusters}["tumour"].lines}
        assert "cnv" not in tumour or not tumour["cnv"].fired
        assert any(n.startswith("Copy number: no cell is called CNV-high (") for n in rep.notes)


def test_the_users_word_makes_a_dataset_a_tumour(monkeypatch):
    a = _with_call(_tumour_like(disease=None), tumour=True, said=True, why="you said these cells come from a tumour")
    fit, sent = _annotate(monkeypatch, a, "tissue: breast")
    assert P.TUMOUR_RULE in sent[0] and fit[P.CNV_NOTED] == ["tumour"]
    # ... and the other way: a carcinoma the user says is not a tumour sample gets no tumour rule
    b = _with_call(_tumour_like(), tumour=False, said=False, why="you said these cells do not come from a tumour")
    fit, sent = _annotate(monkeypatch, b, "tissue: breast")
    assert P.TUMOUR_RULE not in sent[0] and P.CNV_NOTED not in fit

