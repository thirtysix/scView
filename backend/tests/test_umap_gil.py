"""UMAP's layout epochs run without the GIL and give the same layout (core/umap_gil.py, v0.92).

A 100,064-cell run's UMAP step held the GIL epoch after epoch: ``GET /system/memory`` took up to
3.5 s through it on a quiet laptop, 13-15 s in QA round 10.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc

import scview
from scview.core import umap_gil


def _graph(n: int = 400) -> ad.AnnData:
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 6, (4, 10))
    a = ad.AnnData(np.vstack([c + rng.normal(0, 1, (n // 4, 10)) for c in centres]).astype(np.float32))
    a.obsm["X_pca"] = a.X.copy()
    sc.pp.neighbors(a, n_neighbors=10, use_rep="X_pca")
    return a


def test_the_layout_is_the_same_bit_for_bit_without_the_gil(monkeypatch):
    import numba
    import umap.layouts as layouts

    fn = layouts._optimize_layout_euclidean_single_epoch
    for name, parallel in umap_gil._EPOCH.items():  # umap-learn's own dispatchers, GIL held
        monkeypatch.setattr(layouts, name, numba.njit(fn, fastmath=True, parallel=parallel))
    assert not layouts._nb_optimize_layout_euclidean_single_epoch.targetoptions.get("nogil")
    plain, ours = _graph(), _graph()
    sc.tl.umap(plain, min_dist=0.3, random_state=0)
    umap_gil.umap(ours, min_dist=0.3, random_state=0)
    for name in umap_gil._EPOCH:
        assert getattr(layouts, name).targetoptions["nogil"] is True
    np.testing.assert_array_equal(ours.obsm["X_umap"], plain.obsm["X_umap"])
    assert umap_gil.release_gil()  # once: a second call keeps the compiled dispatcher
    assert layouts._nb_optimize_layout_euclidean_single_epoch.signatures


def test_every_umap_in_the_server_goes_through_it():
    src = Path(scview.__file__).parent
    found = [p.relative_to(src).as_posix() for p in src.rglob("*.py") if "sc.tl.umap(" in p.read_text()
             and p.name not in ("replay_script.py", "umap_gil.py")]
    assert found == [], "use umap_gil.umap (the layout holds the GIL otherwise)"
