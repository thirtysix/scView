"""Absent markers (v1.02): the curated table, label matching, the rule, and where it shows."""

from __future__ import annotations

import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import absent_markers as am
from scview.core import cluster_evidence, label_qualifiers, pipeline
from scview.core.marker_names import Ontology, parse_obo

CL_FIX = Path(__file__).parent / "fixtures" / "cell_ontology" / "cl_pbmc.obo"


@pytest.fixture(scope="module")
def onto() -> Ontology:
    return Ontology(parse_obo(CL_FIX.read_text()))


# --- the table ---------------------------------------------------------------------


def test_every_row_has_a_source_with_a_doi_and_genes_for_both_species():
    t = am.table()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", t["version"])
    used = set()
    for row in t["types"]:
        assert re.fullmatch(r"CL:\d{7}", row["cl"]), row
        assert row["human"] and len(row["human"]) == len(row["mouse"]), row
        assert all(h.upper() == m.upper() for h, m in zip(row["human"], row["mouse"])), row  # same genes
        assert all(m[:1].isupper() and m[1:] == m[1:].lower() for m in row["mouse"]), row  # mouse symbols
        assert row["sources"] and row.get("why"), row
        for k in row["sources"]:
            assert k in t["sources"]
            used.add(k)
    for k, src in t["sources"].items():
        assert k in used, f"source {k} is cited by no row"
        assert re.fullmatch(r"10\.\d{4,}/\S+", src["doi"]) and src["citation"]
    assert 15 <= len(t["types"]) <= 30
    assert len({r["cl"] for r in t["types"]}) == len(t["types"])  # one row per type


def test_every_type_name_and_alias_resolves_to_its_own_row(onto):
    for row in am.table()["types"]:
        for name in [row["type"], *row.get("aliases", [])]:
            for o in (None, onto):
                rows, how = am.match(name, o)
                assert [r["type"] for r in rows] == [row["type"]] and how == "exact", (name, rows, how)


def test_the_cl_ids_name_the_types_in_the_ontology(onto):
    """Each row's CL id, where the PBMC fixture holds it, has the row's name."""
    seen = 0
    for row in am.table()["types"]:
        if row["cl"] in onto.terms:
            assert onto.name(row["cl"]).lower() == row["type"].lower(), row
            seen += 1
    assert seen >= 6


def test_ambient_prone_genes_and_anucleate_types_are_not_in_the_table():
    """Haemoglobin, immunoglobulins, LYZ / S100A8: ambient everywhere; red cells and platelets carry a
    leukocyte's RNA in PBMC droplets (PTPRC 30-85% in a PBMC atlas's author groups)."""
    t = am.table()
    genes = {g for r in t["types"] for g in r["human"]}
    assert not {g for g in genes if re.match(r"^(HB[ABDGEMQZ]|IG[HKL]|JCHAIN|LYZ|S100A)", g)}
    assert not {r["type"] for r in t["types"]} & {"Erythrocyte", "Platelet"}
    nk = next(r for r in t["types"] if r["type"] == "Natural killer cell")
    assert "CD3E" not in nk["human"]  # NK cells carry cytoplasmic CD3E (CD56-bright: 66% detect it)


# --- matching ----------------------------------------------------------------------


@pytest.mark.parametrize("label, types", [
    ("Plasma cells", ["Plasma cell"]), ("PC", ["Plasma cell"]), ("Plasma_cell_IgG", ["Plasma cell"]),
    ("Plasmablasts", ["Plasmablast"]), ("B cells memory", ["B cell"]), ("B_naive", ["B cell"]),
    ("T memory cells", ["T cell"]), ("CD8 T", ["T cell"]), ("Treg", ["T cell"]), ("CD14 Mono", ["Monocyte"]),
    ("14Mo", ["Monocyte"]), ("NK_56hi", ["Natural killer cell"]), ("pDC", ["Plasmacytoid dendritic cell"]),
    ("Oligodendrocyte precursor cells", []), ("9GMP", []), ("Erythroid progenitor", []),
    ("Unknown", []), ("Low-quality cells", []), ("T cells / NK cells", []), ("B-T doublets", []),
    ("non-B cells", []), ("Mk", []), ("Platelets", []), ("ILC1_3", []), ("Myeloid cells", []),
])
def test_labels_match_by_name_and_words(label, types):
    rows, _how = am.match(label)
    assert sorted(r["type"] for r in rows) == sorted(types)


def test_a_label_naming_two_types_is_held_to_what_both_lack():
    """NKT cells carry CD3 (T) and NK genes: the NK row's CD3D must not judge them."""
    rows, how = am.match("NKT")
    assert {r["type"] for r in rows} == {"Natural killer cell", "T cell"} and how == "words"
    assert am.absent_genes(rows, "human") == ["CD19", "MS4A1", "CD14"]
    assert am.absent_genes(*am.match("Plasma B cells")[:1], "human") == []  # nothing both lack: no check


def test_the_ontology_matches_descendants_and_every_ancestor_row(onto):
    rows, how = am.match("classical monocyte", onto)
    assert [r["type"] for r in rows] == ["Monocyte"] and how == "cl-ancestor"
    # "non-" stops a word match; the ontology knows a non-classical monocyte is a monocyte
    assert am.match("non-classical monocyte", None) == ([], "none")
    rows, how = am.match("non-classical monocyte", onto)
    assert [r["type"] for r in rows] == ["Monocyte"] and how == "cl-ancestor"
    rows, how = am.match("CD4-positive, alpha-beta memory T cell", None)  # no ontology: the words
    assert [r["type"] for r in rows] == ["T cell"] and how == "words"


def test_mouse_genes_come_from_the_mouse_column():
    rows, _ = am.match("Plasma cells")
    assert am.absent_genes(rows, "mouse") == ["Ms4a1", "Pax5"]
    assert am.measured(["ms4a1", "Cd19"], ["MS4A1", "PAX5"]) == {"MS4A1": "ms4a1"}


# --- the rule ----------------------------------------------------------------------


def _shares_data(groups: dict[str, tuple[int, dict[str, float]]], genes: list[str], seed: int = 0):
    """Cells x genes counts where each group detects each gene in the given share of its cells."""
    rng = np.random.default_rng(seed)
    blocks, cell_groups = [], []
    for g, (n, share) in groups.items():
        b = np.zeros((n, len(genes)), dtype=np.float32)
        for j, gene in enumerate(genes):
            k = int(round(share.get(gene, 0.0) * n))
            b[rng.permutation(n)[:k], j] = rng.integers(1, 5, size=k)
        blocks.append(b)
        cell_groups += [g] * n
    return np.vstack(blocks), np.array(cell_groups)


def test_a_gene_the_type_lacks_in_half_the_cells_contradicts_the_label():
    """QA round 13: 'Plasma cells' on B cells, MS4A1 in 97% of the cluster (every other cluster ~95%:
    the rule compares with no other group, which is why it fires on a one-lineage subset)."""
    genes = ["MS4A1", "PAX5", "CD3E", "CD3D", "CD14"]
    X, cells = _shares_data({
        "0": (200, {"MS4A1": 0.95, "PAX5": 0.3}), "1": (200, {"MS4A1": 0.97, "PAX5": 0.25}),
        "2": (100, {"MS4A1": 0.49}), "3": (10, {"MS4A1": 1.0}),
    }, genes)
    labels = {"0": "B cells naive", "1": "Plasma cells", "2": "Plasmablasts", "3": "Plasma cells"}
    found = am.check(labels, cells, lambda gs: X[:, [genes.index(g) for g in gs]], genes, "human")
    assert found["1"]["contradicted"] and am.detected_genes(found["1"]) == ["MS4A1"]
    ms = found["1"]["genes"][0]
    assert ms["share"] == pytest.approx(0.97) and ms["others_max"] == pytest.approx(0.95)
    assert not found["0"]["contradicted"] and [x["gene"] for x in found["0"]["genes"]] == ["CD3E", "CD3D", "CD14"]
    assert not found["2"]["contradicted"]  # 49%: under MIN_SHARE, and said so
    assert am.summary(found["2"]) == "MS4A1 in 49% of cells, under the 50% bar (plasmablasts lack it)"
    assert not found["3"]["contradicted"] and "fewer than 20" in found["3"]["skipped"]  # too small to judge
    assert found["1"]["sources"][0]["doi"] == "10.1038/nri3795"
    assert am.note(found["1"]) == "absent marker MS4A1 detected"
    assert am.evidence(found["1"]).startswith("MS4A1 in 97% of its cells; plasma cells lack it (Nutt 2015")
    assert am.summary(found["1"]).startswith("MS4A1 in 97% of cells (plasma cells lack it)")
    assert am.summary(found["0"]) == "CD3E, CD3D, CD14 absent as expected (at most 0% of cells)"


def test_unmeasured_genes_are_named_not_judged():
    X, cells = _shares_data({"0": (50, {}), "1": (50, {})}, ["GAPDH"])
    found = am.check({"0": "Plasma cells", "1": "Zorblax"}, cells, lambda gs: X[:, :0], ["GAPDH"], "human")
    assert set(found) == {"0"}  # a label no type matches is not in the result
    assert found["0"]["not_measured"] == ["MS4A1", "PAX5"] and not found["0"]["contradicted"]
    assert found["0"]["skipped"] == "none of its absent genes is measured"


def test_detection_is_read_from_counts_or_log_values_never_scaled_ones():
    rng = np.random.default_rng(1)
    counts = sp.csr_matrix(rng.poisson(1.0, size=(40, 3)).astype(np.float32))
    a = ad.AnnData(counts.copy())
    a.var_names = ["MS4A1", "CD3E", "GAPDH"]
    a.raw = a.copy()
    a.X = (a.X.toarray() - 1.0)  # scaled X, log values in .raw
    M, names, where = am.matrix_source(a)
    assert where == ".raw"
    got = am.read_columns(M, names, ["CD3E", "MS4A1"])
    assert np.array_equal(got, counts[:, [1, 0]].toarray())
    b = ad.AnnData(np.asarray(a.X))  # scaled only
    b.var_names = a.var_names
    assert am.matrix_source(b) is None


# --- where it shows ----------------------------------------------------------------


def _annotated(plasma_share: float = 0.97) -> ad.AnnData:
    genes = ["MS4A1", "PAX5", "CD3E", "CD3D", "CD14", "CD79A"]
    X, cells = _shares_data({"0": (120, {"MS4A1": 0.95, "CD79A": 0.9}), "1": (120, {"MS4A1": plasma_share}),
                             "2": (80, {"CD3E": 0.9, "CD3D": 0.9})}, genes)
    a = ad.AnnData(sp.csr_matrix(np.log1p(X)))
    a.var_names = genes
    a.obs_names = [f"c{i}" for i in range(a.n_obs)]
    a.obs["leiden"] = pd.Categorical(cells)
    a.obs["ann"] = pd.Categorical(a.obs["leiden"].map({"0": "B cells", "1": "Plasma cells", "2": "T cells"}))
    return a


def test_the_annotation_step_records_and_qualifies_a_contradicted_label(monkeypatch):
    monkeypatch.setattr(am, "ontology_on_disk", lambda: None)
    a = _annotated()
    found = pipeline._absent_markers(a, "leiden", "ann")
    assert set(found) == {"1"} and found["1"]["genes"] == ["MS4A1"] and found["1"]["label"] == "Plasma cells"
    assert found["1"]["table_version"] == am.version()
    fit = {pipeline.WEAK_MATCH: {"1": {"label": "Plasma cells", "evidence": "best p 1e-3.0"}},
           pipeline.ABSENT_MARKER: found}
    notes = pipeline._label_notes(fit)
    assert notes["1"]["note"] == "weak marker match; absent marker MS4A1 detected"
    assert notes["1"]["evidence"] == "best p 1e-3.0" and notes["1"]["absent"]["genes"] == ["MS4A1"]
    label_qualifiers.apply(a, "leiden", "ann", notes=notes)
    shown = dict(zip(a.obs["leiden"].astype(str), a.obs["ann_qualified"].astype(str)))
    assert shown["1"] == "Plasma cells (weak marker match; absent marker MS4A1 detected)"
    assert shown["0"] == "B cells" and shown["2"] == "T cells"
    # the caution of the run's result
    text = pipeline.absent_marker_text(found, "ann")
    assert text.startswith("Absent marker detected for cluster 1 (Plasma cells: MS4A1 in 97% of its cells")
    assert "ann_qualified marks it '(absent marker ... detected)'" in text
    # cluster evidence reads it from the qualifier record, for this grouping only
    lines = cluster_evidence.absent_lines(a, "leiden")
    assert list(lines) == ["1"] and lines["1"][0].fired and lines["1"][0].kind == "absent"
    assert lines["1"][0].text.startswith("Labelled Plasma cells in 'ann', but MS4A1 in 97% of its cells")
    assert cluster_evidence.absent_lines(a, "other") == {}


def test_a_right_label_changes_nothing(monkeypatch):
    monkeypatch.setattr(am, "ontology_on_disk", lambda: None)
    a = _annotated(plasma_share=0.1)
    assert pipeline._absent_markers(a, "leiden", "ann") == {}
    assert pipeline._label_notes({}) == {}


def test_a_failed_check_is_named_and_qualifies_nothing(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(am, "check", boom)
    skipped: dict[str, str] = {}
    token = pipeline._CHECKS_SKIPPED.set(skipped)
    try:
        assert pipeline._absent_markers(_annotated(), "leiden", "ann") == {}
    finally:
        pipeline._CHECKS_SKIPPED.reset(token)
    assert pipeline.CHECK_ABSENT in skipped


def test_a_rename_keeps_the_absent_record(monkeypatch):
    monkeypatch.setattr(am, "ontology_on_disk", lambda: None)
    a = _annotated()
    found = pipeline._absent_markers(a, "leiden", "ann")
    label_qualifiers.apply(a, "leiden", "ann", notes=pipeline._label_notes({pipeline.ABSENT_MARKER: found}))
    a.obs["ann"] = a.obs["ann"].cat.rename_categories({"T cells": "T lymphocytes"})
    label_qualifiers.follow_rename(a, "ann")
    rec = json.loads(a.uns["ann_qualifiers"])
    assert rec["clusters"]["1"]["absent"]["genes"] == ["MS4A1"]


def test_a_large_run_reads_the_genes_from_its_gene_store(monkeypatch):
    """A large dataset's X is on disk by rows: the check asks the run's gene store for its few genes."""
    monkeypatch.setattr(am, "ontology_on_disk", lambda: None)
    a = _annotated()
    X = a.X.tocsc()
    asked = []

    class _Backend:
        def gene_columns(self, genes):
            asked.append(list(genes))
            return X[:, [list(a.var_names).index(g) for g in genes]]

    a.X = None  # nothing to read in memory: only the gene store answers
    a.raw = None
    token = pipeline._LARGE.set(_Backend())
    try:
        found = pipeline._absent_markers(a, "leiden", "ann")
    finally:
        pipeline._LARGE.reset(token)
    assert asked and set(asked[0]) <= set(a.var_names)
    assert set(found) == {"1"} and found["1"]["genes"] == ["MS4A1"]


def test_a_backed_csc_matrix_is_sampled_by_columns_not_read_whole(tmp_path, monkeypatch):
    # cutting the first rows of a CSC on disk reads every column (sparse_sums.csc_on_disk)
    from scview.core import sparse_sums

    rng = np.random.default_rng(0)
    X = sp.random(300, 40, density=0.3, format="csc", dtype=np.float32, random_state=rng)
    a = ad.AnnData(X=X, var=pd.DataFrame(index=[f"g{i}" for i in range(40)]))
    path = tmp_path / "csc.h5ad"
    a.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    seen = []
    real = sparse_sums.first_columns

    def spy(M, n):
        seen.append(n)
        return real(M, n)

    monkeypatch.setattr(sparse_sums, "first_columns", spy)
    try:
        assert am._non_negative(backed.X) is True
    finally:
        backed.file.close()
    assert seen, "a backed CSC was sampled by its rows"


def test_evidence_drops_an_absent_line_once_the_group_holds_other_cells():
    n = 200
    a = ad.AnnData(X=sp.csr_matrix(np.ones((n, 3), dtype=np.float32)))
    a.obs["leiden"] = pd.Categorical(np.repeat(["0", "1"], n // 2))
    a.obs["cell_type"] = pd.Categorical(np.repeat(["Plasma cells", "T cells"], n // 2))
    notes = {"0": {"note": "absent marker MS4A1 detected", "kind": "absent_marker", "label": "Plasma cells",
                   "evidence": "x", "absent": {"evidence": "MS4A1 in 97% of its cells; plasma cells lack it"}}}
    label_qualifiers.apply(a, "leiden", "cell_type", notes=notes)
    assert "0" in cluster_evidence.absent_lines(a, "leiden")
    a.obs["leiden"] = pd.Categorical(np.repeat(["1", "0"], n // 2))  # cluster 0 is now the T cells
    assert "0" not in cluster_evidence.absent_lines(a, "leiden")


def test_a_wrong_cluster_pooled_under_a_right_label_is_named():
    """QA round 14: CD8 T cells called NK cells beside four times as many real NK cells: the label as a whole
    stays under the bar, its wrong cluster does not."""
    import anndata as ad

    genes = ["CD3D", "CD3E", "NKG7", "MS4A1"]
    X, cells = _shares_data({"3": (400, {"CD3D": 0.03, "NKG7": 0.9}), "7": (100, {"CD3D": 0.8, "NKG7": 0.9}),
                             "0": (200, {"MS4A1": 0.9})}, genes)
    a = ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame({
        "leiden": pd.Categorical(cells), "label": pd.Categorical(np.where(cells == "0", "B cells", "NK cells")),
        "sample": np.resize(["s1", "s2", "s3", "s4"], len(cells))}, index=[f"c{i}" for i in range(len(cells))]))
    a.var_names = genes
    assert am.cluster_column(a, "label") == "leiden"  # 'sample' has several labels per value
    assert am.cluster_column(a, "leiden") is None
    found, why = am.for_column(a, "label", ["B cells", "NK cells"], "human")
    nk = found["NK cells"]
    assert why is None and not nk["contradicted"] and nk["cluster_column"] == "leiden"
    assert [(c["cluster"], c["n_cells"]) for c in nk["clusters"]] == [("7", 100)]
    assert nk["clusters"][0]["genes"] == [{"gene": "CD3D", "share": 0.8}]
    assert am.summary(nk).startswith("not absent in every group it covers: leiden 7 (100 of the 500 cells): CD3D in 80%")
    assert "clusters" not in found["B cells"]
    # One cell without a cluster or a label does not switch the check off.
    for col in ("leiden", "label"):
        b = a.copy()
        b.obs.loc["c0", col] = np.nan
        assert am.cluster_column(b, "label") == "leiden"
        got = am.for_column(b, "label", ["B cells", "NK cells"], "human")[0]["NK cells"]
        assert [c["cluster"] for c in got["clusters"]] == ["7"]
    # A sample column that nests by chance is not taken for clusters.
    b = a.copy()
    b.obs["sample_id"] = b.obs.pop("leiden").astype(str)
    b.obs = b.obs.drop(columns=["sample"])
    assert am.cluster_column(b, "label") is None
    # Per-cell labels: no column nests, and nothing changes.
    a.obs["label"] = np.where(np.arange(a.n_obs) % 3 == 0, "NK cells", "B cells")
    assert am.cluster_column(a, "label") is None
    assert not any("clusters" in e for e in am.for_column(a, "label", ["B cells", "NK cells"], "human")[0].values())
