"""The marker-score annotator (pipeline._annotate_marker_score) on the marker
databases, its fallback to the built-in sets, and the replay script's record of
database labels. Fixtures: tests/test_marker_db.py."""

from __future__ import annotations

import pytest

from scview.core import marker_db as mdb
from tests.test_marker_db import _cells, installed, installed_cm3, raw, small_sources  # noqa: F401 (fixtures)


@pytest.fixture()
def annotator_db(monkeypatch, installed):  # noqa: F811 (the imported fixture)
    monkeypatch.setattr(mdb, "marker_db_dir", lambda: installed)
    monkeypatch.setattr(mdb, "auto_download_enabled", lambda: False)


def test_annotator_names_clusters_from_the_databases(annotator_db):
    from scview.core.pipeline import PipelineParams, _run_cell_type_annotation

    a = _cells()
    a.obs["leiden"] = a.obs["lab"].cat.rename_categories(["0", "1", "2", "3"])
    out = _run_cell_type_annotation(a, PipelineParams(annotation_method="marker_score", annotation_target="ms"))
    m = a.uns["ms_markerscore_mapping"]
    # Cluster 3's markers (XYZ1, XYZ2, TRDC) are in no type with 5 measured genes
    assert m == {"0": "B cells", "1": "NK cells", "2": "T cells", "3": "Unknown"}
    assert list(a.obs["ms"].iloc[[0, 30, 60]]) == ["B cells", "NK cells", "T cells"]
    assert a.uns["ms_markerscore_source"]["marker_source"] == "database"
    assert out["marker_source"] == "database" and out["databases"] == ["PanglaoDB", "CellMarker 2.0", "ACT"]


def test_annotator_falls_back_to_the_built_in_sets(monkeypatch, tmp_path):
    from scview.core.pipeline import PipelineParams, _annotate_marker_score

    monkeypatch.setattr(mdb, "marker_db_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(mdb, "auto_download_enabled", lambda: False)
    a = _cells()
    info = _annotate_marker_score(a, PipelineParams(), "lab", "ms")
    assert info["marker_source"] == "built-in" and info["annotation_marker_db_unused"]  # said in the result
    assert a.uns["ms_markerscore_source"] == {k: v for k, v in info.items() if k != "annotation_marker_db_unused"}
    assert a.uns["ms_markerscore_mapping"]["B"] == "B cell"
    assert not [c for c in a.obs.columns if c.startswith("_ms__")]


def test_built_in_sets_when_chosen_even_with_the_databases_installed(annotator_db):
    from scview.core.pipeline import PipelineParams, _annotate_marker_score

    a = _cells()
    info = _annotate_marker_score(a, PipelineParams(annotation_marker_sets="builtin"), "lab", "ms")
    assert info["marker_source"] == "built-in" and info["chosen"] is True
    assert a.uns["ms_markerscore_mapping"]["B"] == "B cell"


def test_replay_writes_database_labels_from_the_record():
    from scview.core.replay_script import RECORDED, _Ctx, _cell_type_annotation

    a = _cells()
    a.uns["ms_markerscore_mapping"] = {"B": "B cells"}
    a.uns["ms_markerscore_source"] = {"marker_source": "database"}
    snip = _cell_type_annotation({"annotation_method": "marker_score", "annotation_target": "ms",
                                  "annotation_groupby": "lab"}, _Ctx(adata=a))
    assert snip.status == RECORDED and any("'B cells'" in line or '"B cells"' in line for line in snip.code)
    assert not any("MARKER_SETS" in line for line in snip.code)


def test_annotator_uses_panglao_and_curated_cellmarker3(monkeypatch, installed_cm3):  # noqa: F811
    from scview.core.pipeline import PipelineParams, _run_cell_type_annotation

    monkeypatch.setattr(mdb, "marker_db_dir", lambda: installed_cm3)
    monkeypatch.setattr(mdb, "auto_download_enabled", lambda: False)
    a = _cells()
    a.obs["leiden"] = a.obs["lab"].cat.rename_categories(["0", "1", "2", "3"])
    out = _run_cell_type_annotation(a, PipelineParams(annotation_method="marker_score", annotation_target="ms"))
    assert a.uns["ms_markerscore_mapping"] == {"0": "B cells", "1": "NK cells", "2": "T cells", "3": "Unknown"}
    assert out["databases"] == ["PanglaoDB", "CellMarker 3.0 (curated)"] and out["cellmarker"] == "CellMarker 3.0"
    assert a.uns["ms_markerscore_source"]["cellmarker"] == "CellMarker 3.0"


def _immune_cells():
    """Four clusters shaped like Kang's pDC, plasma, CD16 and CD14 monocytes: each
    expresses its own markers, and pDC also JCHAIN / MZB1 (as on Kang)."""
    import anndata as ad
    import numpy as np
    import pandas as pd

    genes = ["LILRA4", "CLEC4C", "IL3RA", "LAMP5", "JCHAIN", "MZB1", "IGHG1", "TNFRSF17", "SDC1",
             "FCGR3A", "MS4A7", "LST1", "CDKN1C", "C1QA", "C1QB", "CD68", "CD14", "LYZ", "S100A8",
             "S100A9", "FCN1"] + [f"G{i}" for i in range(60)]
    own = {"pDC": ["LILRA4", "CLEC4C", "IL3RA", "LAMP5", "JCHAIN", "MZB1"],
           "plasma": ["MZB1", "IGHG1", "TNFRSF17", "SDC1", "JCHAIN"],
           "cd16": ["FCGR3A", "MS4A7", "LST1", "CDKN1C", "C1QA", "C1QB", "CD68", "LYZ"],
           "cd14": ["CD14", "LYZ", "S100A8", "S100A9", "FCN1", "CD68"]}
    rng = np.random.default_rng(0)
    rows, labels = [], []
    for lab, markers in own.items():
        block = rng.poisson(0.2, size=(40, len(genes))).astype(float)
        for g in markers:
            block[:, genes.index(g)] += rng.poisson(6, size=40)
        rows.append(block)
        labels += [lab] * 40
    a = ad.AnnData(np.log1p(np.vstack(rows)), var=pd.DataFrame(index=genes))
    a.obs["lab"] = pd.Categorical(labels)
    return a


def test_built_in_sets_name_pdc_and_cd16_monocytes():
    from scview.core.pipeline import MARKER_SETS_VERSION, PipelineParams, _annotate_marker_score

    a = _immune_cells()
    info = _annotate_marker_score(a, PipelineParams(annotation_marker_sets="builtin"), "lab", "ms")
    assert a.uns["ms_markerscore_mapping"] == {
        "cd14": "Monocyte", "cd16": "CD16+ monocyte", "pDC": "Plasmacytoid dendritic cell",
        "plasma": "Plasma cell"}
    assert info["marker_sets_version"] == MARKER_SETS_VERSION == 2


def test_replay_uses_the_marker_sets_the_run_recorded():
    from scview.core.replay_script import _builtin_marker_sets, _Ctx

    a = _cells()
    old = _builtin_marker_sets({}, _Ctx(adata=a), "ms")
    assert "Plasmacytoid dendritic cell" not in old and "JCHAIN" in old["Plasma cell"]
    a.uns["ms_markerscore_source"] = {"marker_source": "built-in", "marker_sets_version": 2}
    assert "Plasmacytoid dendritic cell" in _builtin_marker_sets({}, _Ctx(adata=a), "ms")
    assert "CD16+ monocyte" in _builtin_marker_sets({"marker_sets_version": 2}, _Ctx(adata=None), "ms")


def test_app_annotation_columns_name_how_each_column_was_made():
    import pandas as pd

    from scview.core.anndata_adaptor import AnnDataAdaptor
    from scview.core.celltypist_fit import record_run

    a = _cells()
    for col in ("ms", "llm_type", "ct"):
        a.obs[col] = pd.Categorical(["x"] * a.n_obs)
    a.uns["ms_markerscore_mapping"] = {"0": "B cell"}
    a.uns["llm_type_llm_mapping"] = {"0": "B cell"}
    a.uns["gone_markerscore_mapping"] = {"0": "B cell"}  # its column was deleted
    record_run(a, "ct", {"model": "Immune_All_Low.pkl"})
    adaptor = AnnDataAdaptor.__new__(AnnDataAdaptor)
    adaptor._adata = a
    assert adaptor.app_annotation_columns() == {"ct": "celltypist", "llm_type": "llm", "ms": "marker_score"}


def _panglao_only(tmp_path, raw):  # noqa: F811 (the imported fixture)
    """A database directory where CellMarker (3.0 and 2.0) and ACT could not be fetched."""
    from tests.test_marker_db import ACT_URLS, CM3_URLS, URLS, _serve

    dest = tmp_path / "marker_db"
    st = mdb.ensure(dest, auto_download=True,
                    client=_serve(raw, fail={*URLS["cellmarker2"], *CM3_URLS, *ACT_URLS}))
    assert st["state"] == "partial", st
    return dest


def _annotation_run(a, **kw):
    from scview.core import pipeline as P

    a.obs["leiden"] = a.obs["lab"].cat.rename_categories([str(i) for i in range(len(a.obs["lab"].cat.categories))])
    params = P.PipelineParams(annotation_method="marker_score", annotation_target="ms", annotation_groupby="leiden",
                              **kw)
    res = P.run_pipeline(a, ["cell_type_annotation"], params)[1]
    assert res.errors == {}
    step = next(h for h in reversed(P.provenance.read_provenance(a)["history"])
                if h["step"] == "cell_type_annotation")["params"]
    return res, step


def test_a_run_on_part_of_the_databases_says_which_were_not_used(monkeypatch, tmp_path, raw):  # noqa: F811
    """QA round 12: CellMarker 3.0 / 2.0 and ACT timed out, the labels rested on PanglaoDB alone and
    the run's result had no caution."""
    from scview.core import pipeline as P

    dest = _panglao_only(tmp_path, raw)
    monkeypatch.setattr(mdb, "marker_db_dir", lambda: dest)
    monkeypatch.setattr(mdb, "auto_download_enabled", lambda: False)
    res, step = _annotation_run(_cells())
    text = res.cautions["cell_type_annotation"]
    assert text.startswith("Marker databases not used: CellMarker 3.0 (")
    assert "CellMarker 2.0 (" in text and "ACT (" in text and "504" in text
    assert text.endswith("So the labels rest on PanglaoDB alone.")
    assert set(step[P.MARKER_DB_UNUSED]) == {"CellMarker 3.0", "CellMarker 2.0", "ACT"}
    assert step["databases"] == ["PanglaoDB"]


def test_no_caution_when_every_source_the_labels_use_is_there(annotator_db):
    from scview.core import pipeline as P

    res, step = _annotation_run(_cells())
    # CellMarker 3.0 is missing here, but 2.0 is its documented fallback: not a loss
    assert "cell_type_annotation" not in res.cautions, res.cautions
    assert P.MARKER_DB_UNUSED not in step


def test_a_weak_marker_match_is_qualified_not_stated_plainly(annotator_db, monkeypatch):
    """QA round 12: immature neurons labelled "Oligodendrocytes" on markers that beat 1 in 10 random lists
    by less than 10-fold, stated plainly. The label stays; <target>_qualified says it is weak."""
    from scview.core import marker_randomness as MR
    from scview.core import pipeline as P

    seen = {}

    def check(adata, markers, db=None, tissue=""):
        seen["groups"] = sorted(markers)
        return MR.RandomCheck(checked=4, flagged={"3": {}}, scores={
            "0": {"named": 12, "best_type": "B cells", "best_log10p": 9.0, "null_cut": 2.5},
            "1": {"named": 14, "best_type": "NK cells", "best_log10p": 3.3, "null_cut": 2.5},
            "2": {"named": 13, "best_type": "T cells", "best_log10p": 2.7, "null_cut": 2.7},
            "3": {"named": 10, "best_type": "B cells", "best_log10p": 1.0, "null_cut": 2.4}})

    monkeypatch.setattr(MR, "check", check)
    a = _cells()
    res, step = _annotation_run(a)
    assert a.uns["ms_markerscore_mapping"] == {"0": "B cells", "1": "NK cells", "2": "T cells", "3": "Unknown"}
    assert seen["groups"] == ["0", "1", "2", "3"]  # every cluster's list, as cluster_evidence checks them
    # 1 and 2 weak; 0 clear; 3 random-like but "Unknown" already
    assert step[P.WEAK_MATCH] == {
        "1": {"label": "NK cells", "evidence": "best p 1e-3.3 (NK cells); 1 in 10 random lists of 14 database "
                                               "genes reach 1e-2.5"},
        "2": {"label": "T cells", "evidence": "best p 1e-2.7 (T cells); 1 in 10 random lists of 13 database "
                                              "genes reach 1e-2.7"}}
    shown = a.obs.groupby("leiden", observed=True)["ms_qualified"].first().astype(str).to_dict()
    assert shown["1"] == "NK cells (weak marker match)" and shown["2"] == "T cells (weak marker match)"
    assert shown["0"] == "B cells" and shown["3"].startswith("Unknown")
    assert list(a.obs["ms"].cat.categories) == ["B cells", "NK cells", "T cells", "Unknown"]  # labels as they were
    assert step["qualifier_notes"] == 2
    assert res.cautions["cell_type_annotation"] == (
        "Weak marker match for clusters 1 (NK cells), 2 (T cells): the markers match the marker databases less "
        "than 10-fold better than 1 in 10 random gene lists of the same size do, so take these labels as a "
        "guess; ms_qualified marks them '(weak marker match)'.")


def test_a_label_on_few_database_genes_is_held_to_the_random_bar(annotator_db, monkeypatch):
    """QA round 13: a B-cell clone labelled "T memory cells" on 9 database genes that do not beat random
    lists of 9, with no qualifier: under 10 named genes the list was not judged."""
    from scview.core import marker_randomness as MR
    from scview.core import pipeline as P

    monkeypatch.setattr(MR, "check", lambda adata, markers, db=None, tissue="": MR.RandomCheck(checked=1, scores={
        "0": {"named": 12, "best_type": "B cells", "best_log10p": 9.0, "null_cut": 2.5},
        "1": {"named": 9, "best_type": "NK cells", "best_log10p": 2.2, "short_cut": 3.2},
        "2": {"named": 3, "best_type": "T cells", "best_log10p": 6.0, "short_cut": 2.2}},
        too_few_named=["1", "2"]))
    a = _cells()
    res, step = _annotation_run(a)
    assert step[P.WEAK_MATCH] == {"1": {"label": "NK cells", "evidence": (
        "best p 1e-2.2 (NK cells); 1 in 10 random lists of 9 database genes reach 1e-3.2")}}
    shown = a.obs.groupby("leiden", observed=True)["ms_qualified"].first().astype(str).to_dict()
    assert shown["1"] == "NK cells (weak marker match)" and shown["2"] == "T cells"
    assert "Weak marker match for cluster 1 (NK cells)" in res.cautions["cell_type_annotation"]


def test_a_failed_weak_match_check_is_named_and_qualifies_nothing(annotator_db, monkeypatch):
    from scview.core import marker_randomness as MR
    from scview.core import pipeline as P

    monkeypatch.setattr(MR, "check", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    a = _cells()
    res, step = _annotation_run(a)
    assert P.WEAK_MATCH not in step and step[P.CHECKS_SKIPPED] == {P.CHECK_RANDOM: "boom"}
    assert a.uns["ms_markerscore_mapping"]["1"] == "NK cells"


def test_the_built_in_fallback_says_why_and_what_the_labels_come_from(monkeypatch, tmp_path):
    from scview.core import pipeline as P

    monkeypatch.setattr(mdb, "marker_db_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(mdb, "auto_download_enabled", lambda: False)
    a = _cells()
    info = P._annotate_marker_score(a, P.PipelineParams(), "lab", "ms")
    assert set(info[P.MARKER_DB_UNUSED]) == {"PanglaoDB", "CellMarker 3.0", "CellMarker 2.0", "ACT"}
    assert info[P.MARKER_DB_UNUSED]["ACT"] == "not downloaded, download off"
    assert f"{len(P._MARKER_SETS)} built-in marker sets instead" in P.marker_db_unused_text(
        info[P.MARKER_DB_UNUSED], [])
    # Built-in chosen by the user: nothing was lost
    assert P.MARKER_DB_UNUSED not in P._annotate_marker_score(
        a, P.PipelineParams(annotation_marker_sets="builtin"), "lab", "ms2")


def test_the_ai_checks_name_the_databases_they_could_not_use(monkeypatch, tmp_path, raw):  # noqa: F811
    """The AI annotator's own checks (random-like and progenitor markers) read the same annotate view:
    on PanglaoDB alone, its run says so too (user 2026-12-09)."""
    from scview.core import pipeline as P

    dest = _panglao_only(tmp_path, raw)
    monkeypatch.setattr(mdb, "marker_db_dir", lambda: dest)
    unused, used = P._databases_unused(_cells(), mdb.load(dest))
    assert set(unused) == {"CellMarker 3.0", "CellMarker 2.0", "ACT"} and used == ["PanglaoDB"]
    text = P.llm_db_unused_text({"unused": unused, "used": used})
    assert text.startswith("Marker databases not used: CellMarker 3.0 (")
    assert text.endswith("So scView's checks of the AI labels (random-like markers, progenitor markers) "
                         "used PanglaoDB alone.")
    # nothing on disk: every source named, and the checks did not run
    unused, used = P._databases_unused(_cells(), None)
    assert {"PanglaoDB", "ACT"} <= set(unused) and used == []
    assert P.llm_db_unused_text({"unused": unused, "used": used}).endswith(
        "(random-like markers, progenitor markers) did not run.")


def test_the_ai_checks_with_every_source_name_nothing(annotator_db):
    from scview.core import pipeline as P

    assert P._databases_unused(_cells(), mdb.get_db())[0] == {}


def test_the_type_matcher_knows_the_database_types_only(annotator_db):
    """An AI label the databases have no type for is never called a mature type on progenitor markers."""
    from scview.core import pipeline as P

    has = P._db_type_matcher(_cells(), mdb.get_db())
    assert has("B cells") and has("CD4+ T cells") and not has("Erythrocytes")
    assert P._db_type_matcher(_cells(), None) is None
