"""A run keeps the other 2D / 3D layouts a file came with (49 of 592 public datasets lost one)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

import scview
from scview.core import replay_script
from scview.core.pipeline import (
    ORIGINAL_KEYS,
    SCVIEW_OBSM,
    PipelineParams,
    clear_processing,
    is_file_layout,
    run_pipeline,
)

STEPS = ["reset_to_counts", "normalization", "log_transform", "highly_variable_genes", "pca",
         "neighbors", "clustering", "embeddings"]
PARAMS = PipelineParams(n_top_genes=60, n_comps=10, umap_3d="off")
KEPT = {"X_tsne": 2, "X_umap_hm": 2, "X_umap.harmony": 2, "X_umap_MinDist_0.01_N_Neighbors_15": 2,
        "X_Compartment_tSNE": 3}
CLEARED = {"X_scVI": 10, "X_umap_3d": 3, "X_umap_uncorrected": 2, "X_umap_s0_k15": 2,
           "X_umap_ref_atlas": 2, "X_nmf_usage": 3}


def _file() -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = rng.poisson(0.3, size=(180, 150)).astype("float32")
    for i in range(3):
        X[i * 60:(i + 1) * 60, i * 40:(i + 1) * 40] += rng.poisson(5.0, size=(60, 40))
    a = ad.AnnData(X)
    a.var_names = [f"G{i}" for i in range(150)]
    a.obs_names = [f"C{i}" for i in range(180)]
    a.raw = a.copy()
    a.X = np.log1p(a.X)
    for key, k in {**KEPT, **CLEARED, "X_umap": 2}.items():
        a.obsm[key] = rng.normal(size=(180, k)).astype("float32")
    return a


def _same(out: ad.AnnData, inp: ad.AnnData) -> None:
    for key in KEPT:
        np.testing.assert_array_equal(out.obsm[key], inp.obsm[key])
    assert not set(CLEARED) & set(out.obsm)


def test_runs_keep_the_files_layouts_and_clear_scviews():
    inp = _file()
    out, res = run_pipeline(inp.copy(), STEPS, PARAMS)
    assert res.errors == {}
    _same(out, inp)
    assert {"X_umap", "X_pca", "X_umap_original"} <= set(out.obsm)
    again, res = run_pipeline(out, STEPS, PARAMS)  # a second run too
    assert res.errors == {}
    _same(again, inp)


def test_replay_keeps_them(tmp_path):
    inp = _file()
    out, res = run_pipeline(inp.copy(), STEPS, PARAMS)
    assert res.errors == {}
    src, script, dst = tmp_path / "in.h5ad", tmp_path / "replay.py", tmp_path / "out.h5ad"
    inp.write_h5ad(src)
    script.write_text(replay_script.build_script(out, dataset_id="t", dataset_name="test"))
    proc = subprocess.run([sys.executable, str(script), str(src), str(dst)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    rep = ad.read_h5ad(dst)
    _same(rep, inp)
    assert set(rep.obsm) == set(out.obsm)


@pytest.mark.parametrize("key", ["X_UMAP", "X_PCA", "X_spatial"])
def test_other_spellings_of_scviews_names_are_not_kept_twice(key):
    a = _file()
    a.obsm[key] = np.ones((a.n_obs, 2))
    clear_processing(a)
    assert key not in a.obsm


def test_every_layout_scview_writes_is_named():
    """A new X_* result must be in SCVIEW_OBSM, or a run would keep it as the file's own."""
    src = Path(scview.__file__).parent
    write = re.compile(r'(?:obsm\[|key_added=|^[A-Z_]+ *= *)"(X_\w+)"(?:\] *=(?!=)|[,)]| *(?:#.*)?$)', re.M)
    names = {n for f in src.rglob("*.py") for n in write.findall(f.read_text())}
    names -= {"X_rep", *ORIGINAL_KEYS}  # X_rep: temporary objects only
    assert {"X_umap_wnn", "X_umap_atac", "X_umap_uncorrected", "X_umap_3d", "X_cnv"} <= names
    assert [n for n in sorted(names) if not re.fullmatch(SCVIEW_OBSM, n)] == []
    assert not is_file_layout("X_umap_wnn", np.ones((4, 2)))
