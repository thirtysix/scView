"""The doublet step's plan from a dataset file, without opening the file as a dataset
(``large_run.doublet_plan_on_disk``, ``read_plan_light``).

QA round 13 (0.98.0, a 647,366-cell atlas opened from disk at 16 GB): the Data Assessment
page's ``GET /preflight?steps=doublet_detection,...`` opened the file as a large run does
(``LargeRun.open`` -> ``read_light``), which read 7 GB of ``uns`` (the authors' neighbour
graph, two antibody matrices) a second time, held nowhere; beside a small run the server
was killed. The plan needs the cell table, three small ``uns`` records and sample rows.
"""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp

from scview.core import anndata_adaptor, large_run, memory_budget, preflight, provenance, spatial
from scview.core.pipeline import PipelineParams
from tests.test_doublet_channels import _dataset

API = "/api/v1"
GB = 1024**3
SIZES = [150, 260, 200]
UNS_VALUES = 4_000_000  # float64: 32 MB an entry, far over anything the plan reads


@pytest.fixture(autouse=True)
def _fresh_plans():
    large_run._DISK_PLANS.clear()
    yield
    large_run._DISK_PLANS.clear()


def _atlas(layout: str = "csr", big: int = 1000) -> ad.AnnData:
    """Three capture channels with a donor and a plate column; ``uns`` as the atlas had
    it: a neighbour graph in the anndata < 0.7 place and a matrix of another modality,
    ``big`` values each. ``layout``: dense | csr | csc (counts in X), raw (X log-normalised,
    counts in .raw, as CELLxGENE files), layer (X scaled, counts in layers['counts'])."""
    a = _dataset(SIZES)
    n = a.n_obs
    a.obs["donor"] = pd.Categorical([f"d{i % 5}" for i in range(n)])
    a.obs["plate"] = pd.Categorical([f"p{i % 4}" for i in range(n)])
    counts = sp.csr_matrix(a.X)
    if layout in ("csr", "csc"):
        a.X = counts if layout == "csr" else sp.csc_matrix(counts)
    elif layout in ("raw", "layer"):
        a.X = counts.copy()
        if layout == "layer":
            a.layers["counts"] = counts.copy()
        else:
            a.raw = a.copy()
        sc.pp.normalize_total(a)
        sc.pp.log1p(a)
        if layout == "layer":
            a.X = np.asarray(a.X.todense()) - 1.0
    rng = np.random.default_rng(0)
    a.uns["neighbors"] = {"params": {"n_neighbors": 15, "method": "umap"},
                          "connectivities": sp.random(n, n, density=0.02, format="csr", random_state=1),
                          "distances": rng.random(big)}
    a.uns["antibody_X"] = rng.random(big)
    a.obsm["X_pca"] = rng.random((n, 20))
    return a


def _write(a: ad.AnnData, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(path)
    return path


def _full_open_plan(path, params):
    """``doublet_plan_on_disk`` as 0.98.0 computed it: the file opened as a large run
    opens it (every table and all of ``uns`` read), the channels from obs when that fails."""
    run = large_run.LargeRun(Path(path), None, params)
    try:
        run.open()
        plan = run.costed_doublet_plan()
    except Exception:  # noqa: BLE001
        plan = None
    finally:
        run.cleanup()
    return preflight._file_doublet_plan(path, params) if plan is None else plan


def _numbers(plan):
    return None if plan is None else (plan.channels, plan.hvg, plan.costed)


# --- the same plan ----------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["dense", "csr", "csc", "raw", "layer"])
@pytest.mark.parametrize("key", ["", "gem_well", "donor", "__all__", "no_such_column"])
def test_the_plan_is_the_one_a_full_open_gave(tmp_path, layout, key):
    path = _write(_atlas(layout), tmp_path / "a.h5ad")
    params = PipelineParams(doublet_channel_key=key)
    want = _full_open_plan(path, params)
    got = large_run.doublet_plan_on_disk(path, params)
    assert _numbers(got) == _numbers(want)
    if key == "no_such_column":
        assert got is None
    elif layout == "csc":  # stored by columns: the channels alone, as before
        assert got.costed is None and sum(got.channels) == sum(SIZES)
    else:
        assert got.costed and got.hvg and not got.no_room
    # The dataset open from this file gives its tables: the same plan again.
    large_run._DISK_PLANS.clear()
    backed = ad.read_h5ad(path, backed="r")
    try:
        assert _numbers(large_run.doublet_plan_on_disk(path, params, light=backed)) == _numbers(want)
    finally:
        backed.file.close()


def test_a_recorded_batch_key_still_names_the_channels(tmp_path):
    """Without a channel, barcode or donor column the batch key a run recorded stands in
    (``qc_groups.sample_grouping``): the plan reads the provenance for it."""
    a = _atlas()
    a.obs = pd.DataFrame({"origin": pd.Categorical([f"p{i % 4}" for i in range(a.n_obs)])},
                         index=a.obs_names)
    provenance.record_step(a, step="batch_correction", tool="harmony", params={"batch_key": "origin"})
    path = _write(a, tmp_path / "a.h5ad")
    want = _full_open_plan(path, PipelineParams())
    assert len(want.channels) == 4  # by the recorded key, not one channel of every cell
    assert _numbers(large_run.doublet_plan_on_disk(path, PipelineParams())) == _numbers(want)


def _spots(n: int = 400) -> ad.AnnData:
    """A Visium section as scanpy writes it: a grid, one library, its images in ``uns``."""
    rng = np.random.default_rng(0)
    a = ad.AnnData(sp.csr_matrix(rng.poisson(1.0, (n, 60)).astype(np.float32)))
    a.obs_names = [f"s{i}" for i in range(n)]
    a.var_names = [f"G{i}" for i in range(60)]
    a.obs["array_row"], a.obs["array_col"] = np.arange(n) // 20, np.arange(n) % 20
    a.obs["library_id"] = pd.Categorical(["lib/1"] * n)
    a.obsm["spatial"] = rng.random((n, 2)) * 1000
    a.uns["spatial"] = {"lib/1": {"images": {"hires": rng.random((300, 300, 3))}, "metadata": {},
                                  "scalefactors": {"spot_diameter_fullres": 80.0,
                                                   "tissue_hires_scalef": 0.1}}}
    return a


def test_spots_have_no_doublet_step_and_their_images_stay_on_disk(tmp_path, monkeypatch):
    path = _write(_spots(), tmp_path / "spots.h5ad")
    assert _numbers(_full_open_plan(path, PipelineParams())) == ([], None, None)
    read = _spy_reads(monkeypatch)
    assert _numbers(large_run.doublet_plan_on_disk(path, PipelineParams())) == ([], None, None)
    assert any(name.endswith("/scalefactors") for name in read)
    assert not any("images" in name for name in read)
    light = large_run.read_plan_light(path)
    assert list(light.uns["spatial"]) == ["lib/1"]  # the library's name as typed
    assert spatial.is_spot_data(light)


# --- what is read -------------------------------------------------------------------------


def _spy_reads(monkeypatch) -> list[str]:
    """Every element read through ``anndata.io.read_elem`` (its h5 path), and a failure for
    opening the file as a dataset (``read_light``, ``anndata.read_h5ad``)."""
    import anndata.io as aio

    seen: list[str] = []
    real = aio.read_elem

    def spy(elem):
        seen.append(elem.name)
        return real(elem)

    def refuse(*_a, **_k):
        raise AssertionError("the file was opened as a dataset for an estimate")

    monkeypatch.setattr(aio, "read_elem", spy)
    monkeypatch.setattr(large_run, "read_light", refuse)
    monkeypatch.setattr(ad, "read_h5ad", refuse)
    return seen


@pytest.mark.parametrize("layout", ["csr", "raw"])
def test_the_plan_reads_the_cell_table_and_small_records_only(tmp_path, monkeypatch, layout):
    a = _atlas(layout)
    provenance.record_step(a, step="normalization", tool="scanpy", params={})
    path = _write(a, tmp_path / "a.h5ad")
    read = _spy_reads(monkeypatch)
    plan = large_run.doublet_plan_on_disk(path, PipelineParams())
    assert plan.costed
    allowed = {"/obs", "/var", "/raw/var", *(f"/uns/{k}" for k in large_run.PLAN_UNS_KEYS)}
    assert set(read) <= allowed and "/obs" in read and f"/uns/{provenance.UNS_KEY}" in read
    # With the open dataset's tables given, nothing but the genes of .raw.
    read.clear()
    large_run._DISK_PLANS.clear()
    monkeypatch.undo()
    backed = ad.read_h5ad(path, backed="r")
    try:
        read = _spy_reads(monkeypatch)
        assert large_run.doublet_plan_on_disk(path, PipelineParams(), light=backed).costed == plan.costed
        assert set(read) <= {"/raw/var"}
    finally:
        backed.file.close()


class _Recorded(dict):
    """A dict that notes every key asked of it."""

    def __init__(self, *a, seen: set, **k):
        super().__init__(*a, **k)
        self.seen = seen

    def get(self, key, default=None):
        self.seen.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.seen.add(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self.seen.add(key)
        return super().__contains__(key)


@pytest.mark.parametrize("make", [_atlas, _spots])
def test_every_uns_key_the_plan_asks_for_is_one_it_reads(tmp_path, make):
    """``read_plan_light`` holds only ``PLAN_UNS_KEYS`` and the libraries' scale factors: a
    plan that came to ask ``uns`` for anything else would get another answer from it than
    from the dataset. Add the key to the list (and its reading) with the code that asks."""
    a = make()
    a.obs = a.obs.drop(columns=[c for c in ("gem_well", "donor") if c in a.obs])  # to the last fallback
    path = _write(a, tmp_path / "a.h5ad")
    light = large_run.read_light(path)
    top: set = set()
    inner: set = set()
    full = dict(light.uns)
    if isinstance(full.get(spatial.KEY), dict):
        full[spatial.KEY] = {lib: _Recorded(v, seen=inner) for lib, v in full[spatial.KEY].items()}
    light.uns = _Recorded(full, seen=top)
    run = large_run.LargeRun(path, None, PipelineParams())
    try:
        run.open(light)
        plan = run.costed_doublet_plan()
    finally:
        run.cleanup()
    assert plan is not None
    assert top <= {*large_run.PLAN_UNS_KEYS, spatial.KEY}, top
    assert inner <= set(large_run.PLAN_LIBRARY_KEYS), inner
    assert top  # the plan did ask: the check is not empty


# --- its memory ---------------------------------------------------------------------------


def _peak(fn) -> int:
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_the_plan_takes_none_of_the_memory_uns_would(tmp_path):
    path = _write(_atlas("raw", big=UNS_VALUES), tmp_path / "a.h5ad")
    uns_bytes = 2 * UNS_VALUES * 8
    params = PipelineParams()
    warm = _write(_atlas("raw"), tmp_path / "warm.h5ad")
    large_run.doublet_plan_on_disk(warm, params)  # the libraries' first use is not the plan's
    assert _peak(lambda: _full_open_plan(path, params)) > uns_bytes  # the test can tell
    plan: list = []
    lean = _peak(lambda: plan.append(large_run.doublet_plan_on_disk(path, params)))
    assert plan[0].costed
    assert lean < uns_bytes / 4, f"{lean / 2**20:.1f} MiB"


def _rooms(monkeypatch, fits=lambda need: True):
    """``preflight``'s room as the budget gives it, recorded: (asked, released)."""
    asked: list[int] = []
    released: list[int] = []

    def room(need: int):
        asked.append(int(need))
        if not fits(need):
            return None
        return lambda: released.append(int(need))

    monkeypatch.setattr(preflight, "_budget_room", room)
    return asked, released


def test_both_reads_are_held_while_they_last(tmp_path, monkeypatch):
    a = _atlas("csr")
    path = _write(a, tmp_path / "a.h5ad")
    asked, released = _rooms(monkeypatch)
    plan = large_run.doublet_plan_on_disk(path, PipelineParams())
    assert plan.costed
    tables, n = large_run.plan_light_bytes(path)
    assert large_run.plan_light_bytes(path, read=False)[0] < tables / 2  # the choice alone
    # The count by the matrix's stored values (anndata's backed matrix gives none: every
    # gene of every cell was the fallback, 4 times this fixture's and 18 times the atlas's).
    per_cell = a.X.nnz / a.n_obs
    count = int(max(SIZES) * per_cell * preflight.DBL_PLAN_BYTES_PER_VALUE)
    assert n == a.n_obs and tables > 0
    assert asked == [tables, count] and sorted(released) == sorted(asked)
    assert count < max(SIZES) * a.n_vars * preflight.DBL_PLAN_BYTES_PER_VALUE
    # Kept per file: asked once.
    large_run.doublet_plan_on_disk(path, PipelineParams())
    assert len(asked) == 2


def test_without_room_the_plan_is_rough_says_so_and_reads_nothing(tmp_path, monkeypatch, request):
    path = _write(_atlas("csr"), tmp_path / "a.h5ad")
    params = PipelineParams()
    want = large_run.doublet_plan_on_disk(path, params)
    large_run._DISK_PLANS.clear()
    backed = ad.read_h5ad(path, backed="r")
    request.addfinalizer(backed.file.close)

    # No room for a large cell table: every cell as one channel, nothing read.
    tables = large_run.plan_light_bytes(path)[0]
    monkeypatch.setattr(large_run, "PLAN_SMALL_BYTES", tables - 1)
    asked, released = _rooms(monkeypatch, fits=lambda need: False)
    read = _spy_reads(monkeypatch)
    plan = large_run.doublet_plan_on_disk(path, params)
    assert (plan.channels, plan.costed, plan.no_room) == ([sum(SIZES)], None, True)
    assert len(asked) == 1 and not released and not read

    # A small one is read all the same, for the channels alone (the genes are not counted).
    monkeypatch.setattr(large_run, "PLAN_SMALL_BYTES", tables)
    asked, released = _rooms(monkeypatch, fits=lambda need: False)
    plan = large_run.doublet_plan_on_disk(path, params)
    assert (sorted(plan.channels), plan.costed, plan.no_room) == (sorted(SIZES), None, True)
    assert asked == [tables] and not released and "/obs" in read
    monkeypatch.setattr(large_run, "PLAN_SMALL_BYTES", tables - 1)

    # Room for the table, none for the count: the channels alone.
    asked, released = _rooms(monkeypatch, fits=lambda need: need == tables)
    plan = large_run.doublet_plan_on_disk(path, params)
    assert (sorted(plan.channels), plan.costed, plan.no_room) == (sorted(SIZES), None, True)
    assert len(asked) == 2 and released == [tables]

    # The same from the open dataset's own tables: the choice of channels held, no count.
    choice = large_run.plan_light_bytes(path, read=False)[0]
    read.clear()
    asked, released = _rooms(monkeypatch, fits=lambda need: need == choice)
    plan = large_run.doublet_plan_on_disk(path, params, light=backed)
    assert (sorted(plan.channels), plan.costed, plan.no_room) == (sorted(SIZES), None, True)
    assert len(asked) == 2 and released == [choice] and not read

    # No room even for that choice: the channels all the same (nothing is read for them).
    asked, released = _rooms(monkeypatch, fits=lambda need: False)
    plan = large_run.doublet_plan_on_disk(path, params, light=backed)
    assert (sorted(plan.channels), plan.costed, plan.no_room) == (sorted(SIZES), None, True)
    assert asked == [choice] and not released and not read
    assert not large_run._DISK_PLANS  # a rough plan is not kept: counted next time

    # Not kept: with room again the genes are counted.
    _rooms(monkeypatch)
    again = large_run.doublet_plan_on_disk(path, params)
    assert _numbers(again) == _numbers(want) and not again.no_room


RECORDED_SKIPS = [{"technology": "visium_hd", "unit": "bin"}, {"technology": "visium", "unit": "spot"},
                  {"technology": "visium_hd", "unit": "cell"}]


def _recorded(record: dict) -> ad.AnnData:
    """The atlas with what an import records of spots, bins or Visium HD's cells."""
    a = _atlas("csr")
    a.uns[spatial.INFO_KEY] = dict(record)
    return a


@pytest.mark.parametrize("record", RECORDED_SKIPS, ids=lambda r: f"{r['technology']}-{r['unit']}")
def test_a_recorded_skip_is_never_costed_room_or_not(tmp_path, monkeypatch, record):
    """The run skips the doublet step on spots, bins and Visium HD's cells. A plan given up
    for want of room took every bin as one channel of cells (the header rule knows no spot):
    the two recorded scalars are read before room is asked for anything."""
    path = _write(_recorded(record), tmp_path / "bins.h5ad")
    monkeypatch.setattr(large_run, "PLAN_SMALL_BYTES", 0)  # as a Visium HD section's table
    asked, released = _rooms(monkeypatch, fits=lambda need: False)
    read = _spy_reads(monkeypatch)
    plan = large_run.doublet_plan_on_disk(path, PipelineParams())
    assert (_numbers(plan), plan.no_room) == (([], None, None), False)
    assert not asked and not read  # no room asked, no table read

    large_run._DISK_PLANS.clear()
    asked, released = _rooms(monkeypatch)
    plan = large_run.doublet_plan_on_disk(path, PipelineParams())
    assert (_numbers(plan), plan.no_room) == (([], None, None), False) and not asked and not read


def test_tables_that_cannot_be_read_leave_the_channels_from_obs(tmp_path, monkeypatch):
    """As before the plan read its own tables: when they can't be read, the channels from
    obs alone (the variable genes not counted), the read held like the tables' own."""
    path = _write(_atlas("csr"), tmp_path / "a.h5ad")
    tables = large_run.plan_light_bytes(path)[0]

    def broken(_path):
        raise ValueError("an obsm entry anndata cannot read")

    monkeypatch.setattr(large_run, "read_plan_light", broken)
    asked, released = _rooms(monkeypatch)
    read = _spy_reads(monkeypatch)
    plan = large_run.doublet_plan_on_disk(path, PipelineParams())
    assert (sorted(plan.channels), plan.costed, plan.no_room) == (sorted(SIZES), None, False)
    assert asked == [tables] and released == [tables] and read == ["/obs"]
    assert not large_run._DISK_PLANS  # not kept: the genes may be countable next time


# --- the route ----------------------------------------------------------------------------


def _register(data_dir: Path, did: str, a: ad.AnnData) -> Path:
    d = data_dir / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    return _write(a, d / "data.h5ad")


def _budget(monkeypatch, *, limit: float, used: float) -> None:
    monkeypatch.setattr(memory_budget, "read_budget", lambda *_a, **_k: memory_budget.MemoryBudget(
        int(limit * GB), int(used * GB), True, "container limit"))


STEPS = "doublet_detection,highly_variable_genes,scaling,neighbors,marker_genes"


def _seen_plans(monkeypatch) -> list:
    seen: list = []
    real = preflight.estimate_run

    def spy(*a, **k):
        seen.append(k.get("doublets"))
        return real(*a, **k)

    monkeypatch.setattr(preflight, "estimate_run", spy)
    return seen


async def test_the_preflight_of_a_dataset_open_from_disk_reads_none_of_it_again(
        client, dataset_manager, monkeypatch):
    """The Data Assessment page's request: the dataset is open, so its own cell table gives
    the channels and only sample rows of the counts are read."""
    a = _atlas("raw")
    want = preflight.doublet_plan(a, PipelineParams(), room=lambda need: lambda: None)
    _register(dataset_manager.data_dir, "d", a)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    adaptor = await dataset_manager.get_or_load_dataset("d")
    assert adaptor.adata.isbacked
    _budget(monkeypatch, limit=16, used=8)
    held: list = []
    real_hold = dataset_manager.hold_read

    def hold(ids, need, label=""):
        held.append((int(need), label))
        return real_hold(ids, need, label)

    monkeypatch.setattr(dataset_manager, "hold_read", hold)
    read = _spy_reads(monkeypatch)
    monkeypatch.setattr(large_run, "read_plan_light", lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("the cell table was read again")))
    plans = _seen_plans(monkeypatch)
    r = await client.get(f"{API}/datasets/d/preflight?steps={STEPS}")
    assert r.status_code == 200, r.text
    assert plans[0] is not None and plans[0].costed == want.costed and plans[0].hvg == want.hvg
    assert set(read) <= {"/raw/var"}
    # The choice of channels and the count's sample, each held as a read, and let go.
    assert len(held) == 2 and all(need > 0 for need, _ in held)
    assert not dataset_manager._reads
    assert not any("estimated roughly" in n for n in r.json()["verdict"]["notes"])


@pytest.mark.parametrize("opened", [True, False])
async def test_a_preflight_without_room_answers_with_a_note_never_a_507(
        client, dataset_manager, monkeypatch, opened):
    a = _atlas("raw")
    _register(dataset_manager.data_dir, "d", a)
    monkeypatch.setattr(anndata_adaptor, "BACKED_MIN_BYTES", 0)
    monkeypatch.setattr(large_run, "PLAN_SMALL_BYTES", 0)  # as an atlas's cell table
    if opened:
        assert (await dataset_manager.get_or_load_dataset("d")).adata.isbacked
    _budget(monkeypatch, limit=16, used=15.9)
    read = _spy_reads(monkeypatch)
    plans = _seen_plans(monkeypatch)
    r = await client.get(f"{API}/datasets/d/preflight?steps={STEPS}")
    assert r.status_code == 200, r.text
    out = r.json()
    notes = out.get("in_memory_estimate", out)["verdict"]["notes"] + out["verdict"]["notes"]
    # Not open: every cell as one channel (its cell table is not read). Open: its own
    # channels, chosen on the cell table it holds; the variable genes counted in neither.
    assert preflight.NO_ROOM_NOTE + ("" if opened else preflight.NO_ROOM_ONE_CHANNEL) in notes
    assert (sorted(plans[0].channels), plans[0].costed, plans[0].no_room) == (
        sorted(SIZES) if opened else [a.n_obs], None, True)
    assert not {"/obs", "/uns", "/obsm"} & set(read)
    assert any(s["step"] == "doublet_detection" for s in out.get("in_memory_estimate", out)["steps"])


async def test_an_unopened_bin_dataset_without_room_has_no_doublet_cost(
        client, dataset_manager, monkeypatch):
    """Visium HD bins, not open, no room for their table: the estimate costs no doublet
    step (the run skips it) and has nothing rough to say about one."""
    _register(dataset_manager.data_dir, "d", _recorded(RECORDED_SKIPS[0]))
    monkeypatch.setattr(large_run, "PLAN_SMALL_BYTES", 0)
    _budget(monkeypatch, limit=16, used=15.9)
    read = _spy_reads(monkeypatch)
    plans = _seen_plans(monkeypatch)
    r = await client.get(f"{API}/datasets/d/preflight?steps={STEPS}")
    assert r.status_code == 200, r.text
    out = r.json()
    notes = out.get("in_memory_estimate", out)["verdict"]["notes"] + out["verdict"]["notes"]
    assert not any("estimated roughly" in n for n in notes)
    assert plans and all(p is None or (p.channels == [] and not p.no_room) for p in plans)
    assert not {"/obs", "/uns", "/obsm"} & set(read)
