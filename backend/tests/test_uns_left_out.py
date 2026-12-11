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
                 "cell_type_qualifiers", "paga", "moranI", "scrublet", "atac", "atac_chromvar", "wnn", "wnn_atac",
                 # tables a file brings that GET /enrichment and the assessment read
                 "enrichment_results", "enrich_results", "pathway_enrichment", "gsea_results",
                 # squidpy's results under a column's name
                 "cell_type_nhood_enrichment", "cell_type_co_occurrence", "title", "iroot"):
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


# --- every uns name the source reads or writes is one the rule knows -------------------------

_COL = "COLUMN"  # stands for a column, group or target name in a made-up key


class _Unresolved(Exception):
    pass


def _is_uns(node) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "uns") or (isinstance(node, ast.Name) and node.id == "uns")


def _key_names(expr, ns: dict, func, loops: dict, depth: int = 0) -> list[str]:
    """The uns names a key expression stands for: a text, an f-string, a constant of the
    module (or of one it imports), a call of a key function (``markers_key(col)``), a
    variable set in its function, or the variable of the loop it is in (``loops``: name ->
    what is looped over) when that is a list of those."""
    if depth > 4:
        raise _Unresolved
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.JoinedStr):
        return ["".join(v.value if isinstance(v, ast.Constant) else _COL for v in expr.values)]
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        def part(e):
            try:
                return _key_names(e, ns, func, loops, depth + 1)[0]
            except _Unresolved:
                return _COL
        left, right = part(expr.left), part(expr.right)
        if left == right == _COL:
            raise _Unresolved
        return [left + right]
    if isinstance(expr, ast.Name) and expr.id in loops:
        it = loops[expr.id]
        if isinstance(it, (ast.Tuple, ast.List, ast.Set)):
            return [n for e in it.elts for n in _key_names(e, ns, func, loops, depth + 1)]
        try:
            value = eval(compile(ast.Expression(it), "<key>", "eval"), dict(ns))  # noqa: S307
        except Exception:
            raise _Unresolved from None
        if isinstance(value, (tuple, list, set, frozenset)) and value and all(isinstance(v, str) for v in value):
            return sorted(value)
        raise _Unresolved
    if isinstance(expr, ast.Name) and func is not None:
        sources = [n.value for n in ast.walk(func) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == expr.id for t in n.targets)]
        names: list[str] = []
        for value in sources:  # every value it is given that can be read off the source
            try:
                names += _key_names(value, ns, func, loops, depth + 1)
            except _Unresolved:
                pass
        if names:
            return names
        bound = {n.id for n in ast.walk(func) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if expr.id in bound or expr.id in {a.arg for a in ast.walk(func.args) if isinstance(a, ast.arg)}:
            raise _Unresolved
    if isinstance(expr, (ast.Name, ast.Attribute, ast.Call)):
        try:
            if isinstance(expr, ast.Call):
                fn = eval(compile(ast.Expression(expr.func), "<key>", "eval"), dict(ns))  # noqa: S307
                value = fn(*[_COL for _ in expr.args], **{k.arg: _COL for k in expr.keywords if k.arg})
            else:
                value = eval(compile(ast.Expression(expr), "<key>", "eval"), dict(ns))  # noqa: S307
        except Exception:
            raise _Unresolved from None
        if isinstance(value, str):
            return [value]
    raise _Unresolved


def _uns_names_in_source() -> tuple[dict[str, list[str]], int]:
    """({uns name: where}, accesses whose name only the running program knows) over every
    ``x.uns[key]``, ``x.uns.get/pop/setdefault(key)`` and ``key in x.uns`` of the server."""
    import importlib

    src = Path(uns_left_out.__file__).parents[2]
    found: dict[str, list[str]] = {}
    unresolved = 0
    for path in sorted((src / "scview").rglob("*.py")):
        tree = ast.parse(path.read_text())
        parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        ns = None
        for node in ast.walk(tree):
            key = None
            if isinstance(node, ast.Subscript) and _is_uns(node.value):
                key = node.slice
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and _is_uns(node.func.value)
                  and node.func.attr in ("get", "pop", "setdefault") and node.args):
                key = node.args[0]
            elif (isinstance(node, ast.Compare) and len(node.ops) == 1
                  and isinstance(node.ops[0], (ast.In, ast.NotIn)) and _is_uns(node.comparators[0])):
                key = node.left
            if key is None:
                continue
            if ns is None:  # the module's names, and those its functions import
                ns = dict(vars(importlib.import_module(".".join(path.relative_to(src).with_suffix("").parts))))
                for imp in ast.walk(tree):
                    if isinstance(imp, ast.ImportFrom) and imp.module and imp.level == 0:
                        try:
                            mod = importlib.import_module(imp.module)
                        except ImportError:
                            continue
                        for a in imp.names:
                            if (a.asname or a.name) not in ns:
                                try:
                                    ns[a.asname or a.name] = getattr(mod, a.name)
                                except AttributeError:
                                    ns[a.asname or a.name] = importlib.import_module(f"{imp.module}.{a.name}")
            func, loops = node, {}
            while func in parent and not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func = parent[func]  # the loops the access is in, innermost first
                gens = func.generators if hasattr(func, "generators") else [func] if isinstance(func, ast.For) else []
                for g in gens:
                    if isinstance(g.target, ast.Name):
                        loops.setdefault(g.target.id, g.iter)
            func = func if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) else None
            try:
                for name in _key_names(key, ns, func, loops):
                    found.setdefault(name, []).append(f"{path.relative_to(src)}:{node.lineno}")
            except _Unresolved:
                unresolved += 1
    return found, unresolved


# Names the scan finds that are no top-level uns entry of a dataset file, and why.
_NOT_TOP_LEVEL = {
    "params": "inside a settings group (a local named uns)",
    "variance": "inside uns['pca']",
    "variance_ratio": "inside uns['pca']",
    "threshold": "inside uns['scrublet']",
    "protein_counts": "the R export's own dict of what it hands the converter",
    "protein_clr": "the R export's own dict of what it hands the converter",
    "uncorrected": "a neighbours entry (params) made and removed within the step",
    "X_umap_uncorrected": "umap's own entry, removed within the step",
    _COL: "a key rewritten whatever its name (uns_keys)",
}


def test_every_uns_name_the_server_reads_or_writes_is_never_left_out():
    """The rule leaves out large entries scView has no use for: a name the source reads (or
    writes: it reads its own results back) must be one ``_reads`` knows, or a settings
    group judged child by child. A new uns read fails here until it is covered."""
    found, unresolved = _uns_names_in_source()
    # the scan sees what it should: constants, key functions, f-strings, loops of texts
    for name in ("scview_provenance", "neighbors", "rank_genes_groups__COLUMN", "enrichment__COLUMN__COLUMN",
                 "COLUMN_nhood_enrichment", "COLUMN_co_occurrence", "COLUMN_llm_cl", "COLUMN_qualifiers",
                 "COLUMN_colors", "enrichment_results", "gsea_results", "title", "genome_build", "spatial"):
        assert name in found, name
    assert len(found) >= 90 and unresolved < 2 * len(found)
    missing = {name: where[0] for name, where in sorted(found.items())
               if not (uns_left_out._reads(name) or name in uns_left_out.SETTINGS or name in _NOT_TOP_LEVEL)}
    assert missing == {}, ("uns names the source uses that core/uns_left_out.py would leave out when large: "
                           f"add them to its _READ_* lists: {missing}")


# --- groups that carry settings, under any name --------------------------------------------


def _custom_neighbours() -> ad.AnnData:
    """Neighbours under a key of the user's (``sc.pp.neighbors(key_added="neighbors_scvi")``,
    scanpy 1.5 to 1.8: with its search forest), the only graph of the dataset."""
    rng = np.random.default_rng(2)
    a = ad.AnnData(sp.random(N, G, density=0.2, format="csr", dtype=np.float32, random_state=rng))
    a.obs["cluster"] = pd.Categorical(np.where(np.arange(N) < 150, "a", "b"))
    a.obs["leiden_scvi"] = pd.Categorical(np.where(np.arange(N) < 100, "0", "1"))
    graph = sp.random(N, N, density=0.05, format="csr", dtype=np.float64, random_state=rng)
    a.obsp["neighbors_scvi_distances"] = graph
    a.obsp["neighbors_scvi_connectivities"] = graph.copy()
    a.uns["neighbors_scvi"] = {
        "params": {"n_neighbors": 15, "method": "umap", "use_rep": "X_scVI"},
        "connectivities_key": "neighbors_scvi_connectivities", "distances_key": "neighbors_scvi_distances",
        "rp_forest": {"hyperplanes": rng.normal(size=(200, 60)), "offsets": rng.normal(size=20)},
    }
    # a clustering's own entry, and another tool's: settings beside what the tool kept
    a.uns["leiden_scvi"] = {"params": {"resolution": 0.8, "neighbors_key": "neighbors_scvi"},
                            "trace": rng.normal(size=(100, 100))}
    a.uns["some_tool"] = {"params": {"alpha": 0.5}, "model": {"weights": rng.normal(size=(100, 100))}}
    a.uns["bag"] = {"a": rng.normal(size=(100, 100)), "b": "no settings here"}
    return a


@pytest.mark.parametrize("backed", [True, False])
def test_a_group_with_settings_is_judged_child_by_child_whatever_its_name(tmp_path, backed):
    """Review of 0.99: only scanpy's own names were judged child by child, so neighbours
    under ``key_added`` went whole, ``params`` and the obsp keys with them, and the plot
    reliability check found no stored graph (and silently built another)."""
    from scview.core import embedding_reliability

    p = tmp_path / "custom.h5ad"
    _custom_neighbours().write_h5ad(p)
    assert {e["name"] for e in uns_left_out.plan(p)} == {
        "neighbors_scvi/rp_forest", "leiden_scvi/trace", "some_tool/model", "bag"}
    a = anndata_adaptor.AnnDataAdaptor(str(p), backed=backed).adata
    assert set(a.uns["neighbors_scvi"]) == {"params", "connectivities_key", "distances_key"}
    assert a.uns["neighbors_scvi"]["params"]["use_rep"] == "X_scVI"
    assert a.uns["leiden_scvi"] == {"params": {"resolution": 0.8, "neighbors_key": "neighbors_scvi"}}
    assert set(a.uns["some_tool"]) == {"params"} and "bag" not in a.uns
    key, entry = embedding_reliability._graph_entry(a)
    assert key == "neighbors_scvi" and entry["distances_key"] in a.obsp  # the stored graph is found
    # a save keeps the settings in the working copy
    out = tmp_path / "copy.h5ad"
    h5_copy.compact_copy(p, out, uns_left_out.dropped(p, a))
    with h5py.File(out, "r") as f:
        assert set(f["uns/neighbors_scvi"]) == {"params", "connectivities_key", "distances_key"}
        assert set(f["uns/leiden_scvi"]) == {"params"} and "bag" not in f["uns"]


def test_a_graph_and_params_stay_under_any_settings_group(tmp_path):
    a = _custom_neighbours()
    rng = np.random.default_rng(3)
    a.uns["neighbors_scvi"]["distances"] = sp.random(N, N, density=0.3, format="csr", random_state=rng)
    a.uns["neighbors_scvi"]["params"]["big"] = rng.normal(size=(100, 100))  # params: never judged
    p = tmp_path / "custom.h5ad"
    a.write_h5ad(p)
    names = {e["name"] for e in uns_left_out.plan(p)}
    assert "neighbors_scvi/rp_forest" in names
    assert not any(n.startswith(("neighbors_scvi/distances", "neighbors_scvi/params")) for n in names)


def test_enrichment_tables_a_file_brings_are_read(tmp_path):
    """``GET /enrichment`` and the assessment read them (api/v1/enrichment.py)."""
    a = _adata()
    rng = np.random.default_rng(4)
    for key in ("enrichment_results", "enrich_results", "pathway_enrichment", "gsea_results"):
        a.uns[key] = {"a": pd.DataFrame(rng.normal(size=(2000, 8)), columns=[f"c{i}" for i in range(8)])}
    a.uns["cluster_nhood_enrichment"] = {"zscore": rng.normal(size=(100, 100)), "count": rng.normal(size=(100, 100))}
    a.uns["cluster_co_occurrence"] = {"occ": rng.normal(size=(20, 20, 49)), "interval": rng.normal(size=50)}
    p = tmp_path / "tables.h5ad"
    a.write_h5ad(p)
    assert {e["name"] for e in uns_left_out.plan(p)} == UNREAD
    got = uns_left_out.read_h5ad(p, backed="r")
    assert {"enrichment_results", "enrich_results", "pathway_enrichment", "gsea_results",
            "cluster_nhood_enrichment", "cluster_co_occurrence"} <= set(got.uns)


# --- anndata < 0.7: a column's labels live in uns -------------------------------------------


@pytest.mark.parametrize("backed", [None, "r"])
def test_an_old_file_keeps_the_labels_of_its_columns(tmp_path, backed):
    """anndata < 0.7 stores a categorical column as codes in obs and its labels in
    ``uns/<column>_categories``; left out, the column came back as numbers with no error."""
    p = tmp_path / "old.h5ad"
    _write_before_07(p)
    labels = np.array([f"cell type {i}".encode() for i in range(1000)])  # 64 kB as counted: "large" here
    codes = (np.arange(N) % 7).astype(np.int8)
    with h5py.File(p, "r+") as f:
        del f["obs"]
        f.create_dataset("obs", data=np.array(list(zip([f"c{i}".encode() for i in range(N)], codes, strict=True)),
                                              dtype=[("index", "S16"), ("cell_type", "i1")]))
        f.create_dataset("uns/cell_type_categories", data=labels)
        f.create_dataset("uns/other_categories_table", data=np.zeros((100, 100)))
    assert {e["name"] for e in uns_left_out.plan(p)} == {"neighbors/rp_forest", "other_categories_table"}
    whole = ad.read_h5ad(p)
    got = uns_left_out.read_h5ad(p, backed=backed)
    assert str(got.obs["cell_type"].dtype) == "category"
    assert list(got.obs["cell_type"].astype(str)) == list(whole.obs["cell_type"].astype(str))
    assert got.obs["cell_type"].iloc[8] == "cell type 1"
    # in a file of today's layout the same name is an entry like any other
    q = tmp_path / "new.h5ad"
    a = _adata()
    a.uns["cell_type_categories"] = np.zeros((100, 100))
    a.write_h5ad(q)
    assert "cell_type_categories" in {e["name"] for e in uns_left_out.plan(q)}


# --- a large dataset is edited in place: its file keeps them --------------------------------


def test_the_note_of_a_large_dataset_says_its_file_keeps_them(source, tmp_path, monkeypatch):
    """Review of 0.99: a large dataset's file is edited in place and never copied without
    the entries, while the note said the working copy does not hold them."""
    adaptor = anndata_adaptor.AnnDataAdaptor(str(source), backed=True)
    plain = adaptor.uns_left_out()["note"]
    assert "the working copy scView saves, and an .h5ad exported from that copy, do not" in plain
    monkeypatch.setattr(anndata_adaptor.AnnDataAdaptor, "is_large", property(lambda self: True))
    note = adaptor.uns_left_out()["note"]
    assert "working copy scView saves" not in note
    assert ("this large dataset's own file, which scView edits in place, keeps them on disk too (not read); "
            "an .h5ad exported from scView does not hold them") in note
    some = [{"name": "a", "memory_bytes": 1, "in_file": True}, {"name": "b", "memory_bytes": 1, "in_file": False}]
    assert "keeps 1 of them on disk too" in uns_left_out.note(some, in_place=True)
    # its download is written from the open dataset: it lacks them, and the info says so
    from scview.api.v1 import export

    assert export._left_out(source) is None  # the file itself holds them all
    assert {e["name"] for e in export._left_out(source, adaptor.adata)["entries"]} == UNREAD
    # a record written into the file in place (entries still there) names nothing the file holds
    held = tmp_path / "in_place.h5ad"
    held.write_bytes(source.read_bytes())
    with h5py.File(held, "r+") as f:
        f["uns"].create_dataset(uns_left_out.RECORD_KEY, data=adaptor.adata.uns[uns_left_out.RECORD_KEY])
    assert uns_left_out.file_entries(held) == []
    again = uns_left_out.read_h5ad(held, backed="r")
    assert all(e["in_file"] for e in uns_left_out.entries(again)) and len(uns_left_out.entries(again)) == len(UNREAD)
    adaptor.close()


def test_what_a_file_holds_is_found_at_each_read_not_taken_from_a_saved_record(source, tmp_path):
    """After a save that leaves them out, the new file's record may still say ``in_file``
    (written from memory): the next read finds they are not there, and a large dataset made
    from it gets the plain note."""
    a = uns_left_out.read_h5ad(source)
    assert all(e["in_file"] for e in uns_left_out.entries(a))
    out = tmp_path / "copy.h5ad"
    a.write_h5ad(out)  # a full write: the record as held in memory
    b = uns_left_out.read_h5ad(out, backed="r")
    assert {e["name"] for e in uns_left_out.entries(b)} == UNREAD
    assert not any(e["in_file"] for e in uns_left_out.entries(b))
    assert "working copy scView saves" in uns_left_out.summary(b, in_place=True)["note"]
    assert {e["name"] for e in uns_left_out.file_entries(out)} == UNREAD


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
