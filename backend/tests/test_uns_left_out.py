"""Large ``uns`` entries scView has no use for are not read and not kept in its working copy
(``core/uns_left_out.py``). QA round 13 (Stephenson 2021, 647,366 cells): a dataset "opened
from disk" held 7.6 GB idle, 7.0 of it three uns entries scView never looks at (a neighbour
search forest and two antibody matrices), and every label edit copied them into a new 7.1 GB
file. The fixture holds the same kinds of entry in small; the tests lower the 100 MB threshold."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scview.core import (
    anndata_adaptor, h5_copy, h5_names, obs_writes, preflight, replay_script, uns_keys, uns_left_out,
)

API = "/api/v1"
N, G = 300, 40
LIMIT = 50_000  # bytes: "large" in these tests
# What scView does not read of the fixture, by name
UNREAD = {"neighbors/rp_forest", "antibody_X", "antibody_raw.X", "big_table", "odd/name"}
KEPT = {"neighbors", "antibody_features", "small_note", "pca", "scview_provenance", "scview_qc_removed",
        "rank_genes_groups__cluster", "cluster_colors", "paga", "leiden"}


@pytest.fixture(autouse=True)
def _small_threshold(monkeypatch):
    monkeypatch.setattr(uns_left_out, "MIN_BYTES", LIMIT)


def _adata() -> ad.AnnData:
    rng = np.random.default_rng(0)
    a = ad.AnnData(sp.random(N, G, density=0.2, format="csr", dtype=np.float32, random_state=rng))
    a.obs_names = [f"cell{i}" for i in range(N)]
    a.var_names = [f"G{i}" for i in range(G)]
    a.obs["cluster"] = pd.Categorical(np.where(np.arange(N) < 150, "a", "b"))
    a.obsm["X_umap"] = rng.normal(size=(N, 2)).astype(np.float32)
    graph = sp.random(N, N, density=0.06, format="csr", dtype=np.float64, random_state=rng)
    a.uns["neighbors"] = {
        "params": {"n_neighbors": 15, "method": "umap", "use_rep": "X_umap"},
        "connectivities_key": "connectivities",
        # a graph kept inside uns: the dataset's graph (anndata moves it to obsp on reading)
        "connectivities": graph, "distances": graph.copy(),
        "rp_forest": {"hyperplanes": rng.normal(size=(200, 60)), "offsets": rng.normal(size=20)},
    }
    a.uns["antibody_X"] = sp.random(N, 30, density=0.9, format="csr", dtype=np.float32, random_state=rng)
    a.uns["antibody_raw.X"] = sp.random(N, 30, density=0.9, format="csr", dtype=np.float32, random_state=rng)
    a.uns["antibody_features"] = pd.DataFrame({"name": [f"ab{i}" for i in range(30)]})
    a.uns["big_table"] = rng.normal(size=(100, 100))
    a.uns["odd/name"] = rng.normal(size=(100, 100))  # stored escaped (core/h5_names.py)
    a.uns["small_note"] = "kept"
    a.uns["pca"] = {"variance_ratio": rng.random(10)}
    a.uns["leiden"] = {"params": {"resolution": 1.0}}
    # scView's own records and the results it reads, large ones too
    a.uns["scview_provenance"] = json.dumps({"schema_version": 1, "source": {}, "history": [], "current": {}})
    a.uns["scview_qc_removed"] = {"table": rng.normal(size=(100, 100))}
    a.uns["rank_genes_groups__cluster"] = {"params": {"groupby": "cluster"},
                                           "scores": rng.normal(size=(100, 100))}
    a.uns["cluster_colors"] = np.array(["#111111", "#222222"], dtype=object)
    a.uns["paga"] = {"connectivities": rng.random((100, 100))}
    return a


def _same(a, b) -> None:
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            _same(a[k], b[k])
    elif sp.issparse(a):
        assert a.shape == b.shape and (a != b).nnz == 0
    elif isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    else:
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture()
def source(tmp_path) -> Path:
    p = tmp_path / "source.h5ad"
    _adata().write_h5ad(p)
    return p


def _register(dm, src: Path, did: str = "atlas") -> str:
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    (d / "data.h5ad").write_bytes(src.read_bytes())
    (d / "data.h5ad").chmod(0o444)  # as an upload is kept
    return did


def _uns_names(path) -> set[str]:
    """Every uns entry of a file, two levels deep, names as typed."""
    out = set()
    with h5py.File(path, "r") as f:
        for key in f["uns"]:
            name = h5_names.unescape(key)
            out.add(name)
            if name == "neighbors":
                out |= {f"{name}/{h5_names.unescape(k)}" for k in f["uns"][key]}
    return out


# --- the rule ---------------------------------------------------------------------------


def test_the_plan_names_the_large_entries_scview_does_not_read(source):
    found = {e["name"]: e for e in uns_left_out.plan(source)}
    assert set(found) == UNREAD
    with h5py.File(source, "r") as f:
        for e in found.values():
            assert e["memory_bytes"] == preflight._h5_bytes(f[e["h5"]]) >= LIMIT
            assert 0 < e["stored_bytes"]
    assert found["antibody_X"]["kind"] == "sparse matrix" and found["antibody_X"]["shape"] == [N, 30]
    assert found["antibody_X"]["rows_are_cells"] and not found["big_table"]["rows_are_cells"]
    assert found["neighbors/rp_forest"]["kind"] == "group of 2 entries"
    assert found["odd/name"]["path"] == ["odd/name"] and found["odd/name"]["h5"] == "/uns/odd%2fname"
    # a remote header read asks for no size on disk; 0 turns the rule off
    assert all(e["stored_bytes"] is None for e in uns_left_out.plan(source, stored=False))
    assert uns_left_out.plan(source, min_bytes=0) == []


def test_what_scview_reads_is_never_left_out_whatever_its_size():
    for name in ("scview_provenance", "scview_qc_removed", "rank_genes_groups", "rank_genes_groups__leiden",
                 "enrichment__leiden__0", "ora_meta__leiden__0", "about_title", "spatial", "leiden_colors",
                 "cell_type_llm_cl", "cell_type_llm_mapping", "cell_type_markerscore_source",
                 "cell_type_qualifiers", "paga", "moranI", "scrublet", "atac", "atac_chromvar", "wnn", "wnn_atac"):
        assert uns_left_out._reads(name), name
    for name in ("antibody_X", "neighbors", "X_name", "velocity_graph", "pca"):
        assert not uns_left_out._reads(name), name


def test_the_threshold_is_one_setting(monkeypatch):
    monkeypatch.delenv("SCVIEW_UNS_LEAVE_OUT_MB", raising=False)
    assert uns_left_out._min_bytes() == 100 * 1024**2
    monkeypatch.setenv("SCVIEW_UNS_LEAVE_OUT_MB", "250")
    assert uns_left_out._min_bytes() == 250 * 1024**2
    monkeypatch.setenv("SCVIEW_UNS_LEAVE_OUT_MB", "0")
    assert uns_left_out._min_bytes() == 0
    monkeypatch.setenv("SCVIEW_UNS_LEAVE_OUT_MB", "lots")
    assert uns_left_out._min_bytes() == 100 * 1024**2


# --- reading ----------------------------------------------------------------------------


@pytest.mark.parametrize("backed", [True, False])
def test_an_open_reads_none_of_them_and_all_of_the_rest(source, backed):
    before = _sha(source)
    whole = ad.read_h5ad(source)
    adaptor = anndata_adaptor.AnnDataAdaptor(str(source), backed=backed)
    a = adaptor.adata
    assert a.isbacked == backed
    assert set(a.uns) == KEPT | {uns_left_out.RECORD_KEY}
    assert set(a.uns["neighbors"]) == {"params", "connectivities_key"}
    assert a.uns["neighbors"]["params"]["n_neighbors"] == 15
    _same(dict(a.obsp), dict(whole.obsp))  # the graph inside uns/neighbors: read, in obsp as ever
    assert set(a.obsp) == {"connectivities", "distances"}
    # scView's records and results as anndata reads them
    for key in ("scview_qc_removed", "rank_genes_groups__cluster", "paga", "pca"):
        _same(a.uns[key], whole.uns[key])
    assert a.uns["scview_provenance"] == whole.uns["scview_provenance"]
    assert list(a.uns["cluster_colors"]) == list(whole.uns["cluster_colors"])
    # the record: what was not read, and how large
    left = adaptor.uns_left_out()
    assert {e["name"] for e in left["entries"]} == UNREAD
    assert left["memory_bytes"] == sum(e["memory_bytes"] for e in left["entries"]) > 5 * LIMIT
    assert "does not read 5 entries" in left["note"] and "antibody_X" in left["note"]
    assert "one row per cell" in left["note"] and "The original upload still holds them" in left["note"]
    # read into memory (a backed dataset's working copy): still without them, the record kept
    mem = adaptor.to_memory()
    assert set(mem.uns) == KEPT | {uns_left_out.RECORD_KEY}
    adaptor.close()
    assert _sha(source) == before  # the file is only ever read


def test_a_file_with_no_such_entry_reads_as_anndata_reads_it(tmp_path):
    a = _adata()
    for key in ("antibody_X", "antibody_raw.X", "big_table", "odd/name"):
        del a.uns[key]
    a.uns["neighbors"] = {"params": a.uns["neighbors"]["params"]}
    p = tmp_path / "plain.h5ad"
    a.write_h5ad(p)
    assert uns_left_out.plan(p) == []
    for backed in (None, "r"):
        got, want = uns_left_out.read_h5ad(p, backed=backed), ad.read_h5ad(p, backed=backed)
        assert set(got.uns) == set(want.uns) and uns_left_out.RECORD_KEY not in got.uns
        _same(dict(got.uns), dict(want.uns))
        assert uns_left_out.entries(got) == [] and uns_left_out.summary(got) is None


def test_a_read_without_the_matrices_reads_none_of_them_either(source):
    """``large_run.read_light``: a run that needs no matrix, and work on a large dataset."""
    from scview.core import large_run

    light = large_run.read_light(source)
    assert set(light.uns) == KEPT | {uns_left_out.RECORD_KEY}
    assert set(light.uns["neighbors"]) == {"params", "connectivities_key"} and "connectivities" in light.obsp
    assert {e["name"] for e in uns_left_out.entries(light)} == UNREAD
    with h5py.File(source, "r") as f:
        assert set(uns_left_out.read_uns(f)) == KEPT | {uns_left_out.RECORD_KEY}


def test_a_path_spelled_another_way_is_the_same_file(source, tmp_path, monkeypatch):
    """anndata opens the path its own way: "./x.h5ad" and a link must skip the same entries."""
    monkeypatch.chdir(source.parent)
    assert set(uns_left_out.read_h5ad(f"./{source.name}", backed="r").uns) == KEPT | {uns_left_out.RECORD_KEY}
    link = tmp_path / "link.h5ad"
    link.symlink_to(source)
    adata = uns_left_out.read_h5ad(link)
    assert set(adata.uns) == KEPT | {uns_left_out.RECORD_KEY}


def test_the_record_names_only_what_was_not_read(source, monkeypatch):
    """Were anndata to read an entry after all, the record (what the user is told, what a
    save drops) must not name it."""
    monkeypatch.setattr(uns_left_out, "_wrap", lambda func: func)
    monkeypatch.setattr(uns_left_out, "_installed", True)
    monkeypatch.setattr(uns_left_out, "_install", lambda: None)
    import anndata as ad
    from anndata._io.specs.registry import _REGISTRY

    plain = {k: getattr(f, "__wrapped__", f) for k, f in _REGISTRY.read.items()
             if getattr(f, "_scview_uns_left_out", False)}
    for key, func in plain.items():
        monkeypatch.setitem(_REGISTRY.read, key, func)
    adata = uns_left_out.read_h5ad(source)
    assert "antibody_X" in adata.uns and uns_left_out.RECORD_KEY not in adata.uns
    assert uns_left_out.summary(adata) is None and uns_left_out.dropped(source, adata) == []
    assert set(adata.uns) == set(ad.read_h5ad(source).uns)


def test_with_the_rule_off_everything_is_read(source, monkeypatch):
    monkeypatch.setattr(uns_left_out, "MIN_BYTES", 0)
    a = uns_left_out.read_h5ad(source, backed="r")
    assert "antibody_X" in a.uns and "rp_forest" in a.uns["neighbors"] and uns_left_out.RECORD_KEY not in a.uns


def _write_before_07(path: Path) -> None:
    """An h5ad as anndata < 0.7 wrote it: obs and var compound datasets, uns groups without
    encoding marks, the neighbour graph inside uns/neighbors, params as one-element arrays;
    and a search forest beside the graph."""
    rng = np.random.default_rng(1)
    graph = sp.random(N, N, density=0.3, format="csr", dtype=np.float64, random_state=rng)
    rec = lambda names: np.array([(s.encode(),) for s in names], dtype=[("index", "S16")])  # noqa: E731
    with h5py.File(path, "w") as f:
        f.create_dataset("X", data=rng.poisson(1.0, size=(N, G)).astype(np.float32))
        f.create_dataset("obs", data=rec([f"c{i}" for i in range(N)]))
        f.create_dataset("var", data=rec([f"g{j}" for j in range(G)]))
        nb = f.create_group("uns/neighbors")
        nb.create_dataset("params/n_neighbors", data=np.array([15]))
        nb.create_dataset("params/method", data=np.array([b"umap"]))
        nb.create_dataset("rp_forest/hyperplanes", data=rng.normal(size=(200, 60)))
        for name in ("connectivities", "distances"):
            g = nb.create_group(name)
            g.attrs["h5sparse_format"] = "csr"
            g.attrs["h5sparse_shape"] = np.array(graph.shape)
            g.create_dataset("data", data=graph.data)
            g.create_dataset("indices", data=graph.indices)
            g.create_dataset("indptr", data=graph.indptr)


@pytest.mark.parametrize("backed", [True, False])
def test_an_old_file_keeps_its_graph_and_params_and_loses_the_forest(tmp_path, backed):
    p = tmp_path / "old.h5ad"
    _write_before_07(p)
    whole = ad.read_h5ad(p)
    assert set(whole.uns["neighbors"]) == {"params", "rp_forest"} and set(whole.obsp) == {"connectivities", "distances"}
    assert [e["name"] for e in uns_left_out.plan(p)] == ["neighbors/rp_forest"]
    a = anndata_adaptor.AnnDataAdaptor(str(p), backed=backed).adata
    assert set(a.uns["neighbors"]) == {"params"}
    _same(dict(a.obsp), dict(whole.obsp))  # anndata moved the graph to obsp, as it does
    assert a.uns["neighbors"]["params"]["n_neighbors"] == 15  # uns_keys.plain_params unwrapped it
    assert uns_keys.plain_params(a.uns) == 0
    assert a.n_obs == N and a.obs_names[0] == "c0"


def test_anndata_still_has_the_dict_readers_this_module_wraps(source):
    """The registry is private: a new anndata that moves it must fail here, not read 7 GB."""
    from anndata._io.specs.registry import _REGISTRY

    uns_left_out.read_h5ad(source, backed="r").file.close()
    assert uns_left_out.installed()
    wrapped = [k for k, f in _REGISTRY.read.items() if getattr(f, "_scview_uns_left_out", False)]
    kinds = {(k[0].__name__, k[1].encoding_type) for k in wrapped}
    assert {("Group", "dict"), ("Group", "")} <= kinds
    # outside a read of this module the readers are anndata's own: everything is read
    assert "antibody_X" in ad.read_h5ad(source, backed="r").uns


def test_every_h5ad_read_in_the_server_goes_through_this_module():
    """A bare ``anndata.read_h5ad`` of a dataset file reads all of its uns. The replay
    script's helpers are copied into the user's script, where there is no scView."""
    src = Path(uns_left_out.__file__).parents[1]
    allowed = {"core/uns_left_out.py", "core/replay_script.py"}
    bare = []
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(src).as_posix()
        if rel in allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "read_h5ad" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id != "uns_left_out"):
                bare.append(f"{rel}:{node.lineno}")
    assert bare == [], f"use uns_left_out.read_h5ad: {bare}"


# --- estimates --------------------------------------------------------------------------


def test_the_load_estimate_does_not_count_them(source):
    h = preflight.read_header(source, "h5ad")
    with h5py.File(source, "r") as f:
        whole = preflight._h5_bytes(f["uns"])
    unread = sum(e["memory_bytes"] for e in uns_left_out.plan(source))
    assert h.uns_bytes == whole - unread and unread > 0.4 * whole


# --- saves ------------------------------------------------------------------------------


def test_compact_copy_leaves_out_a_path_at_any_depth(source, tmp_path):
    out = tmp_path / "copy.h5ad"
    h5_copy.compact_copy(source, out, [("uns", "neighbors", "rp_forest"), ("uns", "odd/name"), "uns/big_table"])
    assert _uns_names(source) - _uns_names(out) == {"neighbors/rp_forest", "odd/name", "big_table"}
    a, b = ad.read_h5ad(out), ad.read_h5ad(source)
    _same(a.uns["neighbors"], {k: v for k, v in b.uns["neighbors"].items() if k != "rp_forest"})
    _same(a.X, b.X)
    _same(dict(a.obsp), dict(b.obsp))


@pytest.mark.parametrize("backed", [True, False])
async def test_a_label_edit_saves_a_file_without_them(client, dataset_manager, source, monkeypatch, backed):
    if backed:
        monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    did = _register(dataset_manager, source)
    upload = Path(dataset_manager.data_dir) / "uploads" / did / "data.h5ad"
    before = _sha(upload)
    r = await client.post(f"{API}/datasets/{did}/labels", json={
        "column": "mine", "label": "picked", "indices": [0, 1, 2], "new_column": True})
    assert r.status_code == 200, r.text
    derived = Path(dataset_manager.data_dir) / "derived" / did / "data.h5ad"
    assert _sha(upload) == before  # the original upload is never written
    assert _uns_names(upload) - _uns_names(derived) == UNREAD
    added = _uns_names(derived) - _uns_names(upload)  # the record, and the labelling's own
    assert uns_left_out.RECORD_KEY in added and all(n.startswith("scview_") for n in added), added
    assert derived.stat().st_size < 0.6 * upload.stat().st_size
    # the file's own record says what it no longer holds; scView's records and matrices are as they were
    assert {e["name"] for e in uns_left_out.file_entries(derived)} == UNREAD
    saved, original = ad.read_h5ad(derived), ad.read_h5ad(upload)
    _same(saved.X, original.X)
    _same(dict(saved.obsp), dict(original.obsp))
    for key in ("scview_qc_removed", "rank_genes_groups__cluster", "paga", "pca", "antibody_features"):
        _same(saved.uns[key], original.uns[key])
    assert saved.uns["neighbors"]["params"]["n_neighbors"] == 15
    assert (saved.obs["mine"] == "picked").sum() == 3
    # reopened from the working copy, and edited again: the note is still told
    r = await client.post(f"{API}/datasets/{did}/labels", json={
        "column": "mine", "label": "more", "indices": [5, 6]})
    assert r.status_code == 200, r.text
    assert {e["name"] for e in uns_left_out.file_entries(derived)} == UNREAD
    info = (await client.get(f"{API}/datasets/{did}")).json()
    assert {e["name"] for e in info["uns_left_out"]["entries"]} == UNREAD
    assert info["uns_left_out"]["note"].startswith("scView does not read 5 entries of this file's uns")
    recipe = (await client.get(f"{API}/datasets/{did}/recipe")).json()
    assert recipe["left_out"]["note"] == info["uns_left_out"]["note"]
    assert [s["step"] for s in recipe["recipe"]] == ["label_cells", "label_cells"]


async def test_the_download_says_when_the_file_no_longer_holds_them(client, dataset_manager, source):
    did = _register(dataset_manager, source)
    info = (await client.get(f"{API}/datasets/{did}/export/h5ad/info")).json()
    assert info["source"] == "uploads" and info["left_out"] is None  # the upload itself: complete
    r = await client.post(f"{API}/datasets/{did}/labels", json={
        "column": "mine", "label": "picked", "indices": [0], "new_column": True})
    assert r.status_code == 200, r.text
    info = (await client.get(f"{API}/datasets/{did}/export/h5ad/info")).json()
    assert info["source"] == "derived"
    assert {e["name"] for e in info["left_out"]["entries"]} == UNREAD
    assert info["left_out"]["note"].startswith("This file does not hold 5 large uns entries of the original upload")


async def test_an_uns_save_on_an_older_working_copy_drops_them_too(dataset_manager, source):
    """A working copy an earlier version wrote still holds them: ``persist_uns`` copies it
    without (an in-memory dataset saving a cached result)."""
    did = _register(dataset_manager, source)
    derived = dataset_manager.derived_h5ad_path(did, "data.h5ad")
    derived.write_bytes(source.read_bytes())
    adaptor = await dataset_manager.get_or_load_dataset(did)
    assert Path(adaptor.h5ad_path) == derived and not adaptor.adata.isbacked
    adaptor.adata.uns["enrichment__cluster__a"] = json.dumps({"terms": []})
    assert dataset_manager.persist_uns(did, adaptor, ["enrichment__cluster__a"])
    assert _uns_names(source) - _uns_names(derived) == UNREAD
    assert _uns_names(derived) - _uns_names(source) == {uns_left_out.RECORD_KEY, "enrichment__cluster__a"}
    assert {e["name"] for e in uns_left_out.file_entries(derived)} == UNREAD


def test_kept_in_the_working_copy_when_the_drop_is_off(source, tmp_path, monkeypatch):
    """``DROP_FROM_WORKING_COPY`` False: skipped in memory only, the save copies them on."""
    monkeypatch.setattr(uns_left_out, "DROP_FROM_WORKING_COPY", False)
    a = uns_left_out.read_h5ad(source, backed="r")
    assert "antibody_X" not in a.uns and uns_left_out.dropped(source, a) == []
    before = obs_writes.uns_snapshot(a)
    a.obs["mine"] = "x"
    out = tmp_path / "derived.h5ad"
    obs_writes.write_derived(a, str(out), source_path=str(source), uns_before=before)
    assert _uns_names(out) == _uns_names(source)
    assert "scView's working copy keeps them on disk" in uns_left_out.summary(a)["note"]


def test_an_entry_held_in_memory_is_not_dropped_by_a_save(source):
    """What the save leaves out is what was not read: an entry in memory stays in the file."""
    a = uns_left_out.read_h5ad(source, backed="r")
    assert len(uns_left_out.dropped(source, a)) == len(UNREAD)
    whole = ad.read_h5ad(source, backed="r")
    assert uns_left_out.dropped(source, whole) == []


# --- the replay script ------------------------------------------------------------------


def test_the_replay_script_reads_the_input_without_them(source, tmp_path):
    a = uns_left_out.read_h5ad(source)
    script = replay_script.build_script(a, dataset_id="atlas", dataset_name="atlas")
    assert "adata.uns.get('neighbors', {}).pop('rp_forest', None)" in script
    assert "adata.uns.pop('odd%2fname', None)" in script  # as plain anndata reads the stored name
    path, out = tmp_path / "replay.py", tmp_path / "replayed.h5ad"
    path.write_text(script)
    proc = subprocess.run([sys.executable, str(path), str(source), str(out)], capture_output=True, text=True,
                          timeout=600, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    # (anndata wrote the graph it had moved to obsp there)
    assert _uns_names(source) - _uns_names(out) == UNREAD | {"neighbors/connectivities", "neighbors/distances"}
    with h5py.File(out, "r") as f:
        assert set(f["obsp"]) == {"connectivities", "distances"}
    # a dataset with nothing left out: the script is as it was
    plain = replay_script.build_script(ad.read_h5ad(source), dataset_id="atlas", dataset_name="atlas")
    assert "_read_whole" not in plain
