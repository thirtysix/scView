"""Helpers for tests that a save of obs, obsm and uns leaves a backed dataset on disk
(``obs_writes.edit_room(labels_only=True)``): the dataset opened backed, reading it into
memory forbidden, and the saved file checked against the original after the save."""

from __future__ import annotations

import anndata as ad
import numpy as np

from scview.core import anndata_adaptor


def open_backed(monkeypatch) -> None:
    """Every dataset opens backed, however small."""
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)


def forbid_read_in(monkeypatch) -> None:
    """Reading a backed dataset into memory (``AnnDataAdaptor.to_memory``) fails the test."""

    def no_read_in(self):
        raise AssertionError("the dataset was read into memory")

    monkeypatch.setattr(anndata_adaptor.AnnDataAdaptor, "to_memory", no_read_in)


def _dense(M):
    return np.asarray(M.toarray() if hasattr(M, "toarray") else M)


async def saved_backed(dm, did: str, original: ad.AnnData, obs=(), obsm=(), uns=()) -> ad.AnnData:
    """After the save: the dataset reopens backed with ``obs`` columns, ``obsm`` and ``uns``
    keys present, and the saved file holds the original's matrices unchanged. Returns the
    saved file read whole."""
    dm.evict(did)
    adaptor = await dm.get_or_load_dataset(did)
    assert adaptor.adata.isbacked
    for c in obs:
        assert c in adaptor.adata.obs.columns, c
    for k in obsm:
        assert k in adaptor.adata.obsm and adaptor.adata.obsm[k].shape[0] == original.n_obs, k
    for k in uns:
        assert k in adaptor.adata.uns, k
    saved = ad.read_h5ad(adaptor.h5ad_path)
    assert np.array_equal(_dense(saved.X), _dense(original.X))  # copied as it was
    if original.raw is not None:
        assert np.array_equal(_dense(saved.raw.X), _dense(original.raw.X))
    return saved
