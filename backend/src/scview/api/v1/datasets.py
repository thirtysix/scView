"""Dataset management endpoints – upload, list, get info, delete."""

import asyncio
import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File
from fastapi.responses import Response
from pydantic import BaseModel

from scview.api.v1.export import file_stem
from scview.config import Settings
from scview.dependencies import get_settings_dep, get_dataset_manager
from scview.core import assessment_gate, assessment_memory, cell_outlines, conversion, crispr, hashing, provenance, replay_script, run_manifest, spatial, transcripts, xenium
from scview.core.atac_import import dataset_state as atac_state
from scview.core.dataset_manager import DatasetInUseError, DatasetManager, DatasetMemoryError
from scview.core.obs_writes import is_locked
from scview.models.enums import DatasetStatus
from scview.models.schemas import DatasetUploadResponse

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_EXTENSIONS = {".h5ad", ".rds", ".rdata"}


def _suffix(filename: str) -> str:
    return Path(filename).suffix.lower()


def _make_readonly(path: Path) -> None:
    """Best-effort: mark an ingested source file read-only.

    Defense-in-depth so an unexpected process/bug surfaces a loud
    PermissionError instead of silently overwriting an irreplaceable source.
    All legitimate processing writes to the separate `derived/` layer, so the
    original never needs to be rewritten. Failures (e.g. cross-container
    ownership) are logged and ignored — the `derived/` redirect is the
    primary guarantee.
    """
    try:
        path.chmod(0o444)
    except OSError as e:
        logger.warning("Could not mark %s read-only: %s", path, e)


@router.post("/datasets/upload", response_model=DatasetUploadResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings_dep),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = _suffix(file.filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    dataset_id = str(uuid.uuid4())
    upload_dir = Path(settings.DATA_DIR) / "uploads" / dataset_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Only the name: a client-supplied "../x.h5ad" must not leave the upload dir.
    dest_path = upload_dir / Path(file.filename).name
    total_bytes = 0
    max_bytes = settings.max_upload_bytes

    with open(dest_path, "wb") as fh:
        while chunk := await file.read(1024 * 1024):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                fh.close()
                dest_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum upload size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
                )
            fh.write(chunk)

    # Protect the user's original upload — never written to again.
    _make_readonly(dest_path)

    # Peaks and no genes: refused, never read as genes (core/atac_import.py).
    if ext == ".h5ad":
        await _refuse_only_peaks(upload_dir, dest_path, file.filename)
    # Antibody / hashtag features in X: split off as the import wizard does.
    feature_split = await _split_feature_types(dm, dataset_id, dest_path, file.filename) \
        if ext == ".h5ad" else None

    velocity = await _move_velocity_layers(dm, dataset_id, dest_path, file.filename) if ext == ".h5ad" else None
    # Column-stored (CSC) matrices: the working source stores them by rows (core/csr_store.py).
    by_rows = await _store_by_rows(dm, dataset_id, dest_path, file.filename) if ext == ".h5ad" else None
    # A CELLxGENE file (Ensembl ids, symbols in var['feature_name']): symbols as gene names.
    gene_names = await _gene_symbols(dm, dataset_id, dest_path, file.filename) if ext == ".h5ad" else None
    # A spatial file holding the whole capture grid: the spots off the tissue left out.
    off_tissue = await _drop_off_tissue(dm, dataset_id, dest_path, file.filename) if ext == ".h5ad" else None

    needs_conversion = ext in (".rds", ".rdata")
    status = DatasetStatus.converting if needs_conversion else DatasetStatus.ready

    meta = {
        "id": dataset_id,
        "name": Path(file.filename).stem,
        "filename": file.filename,
        "extension": ext,
        "size_bytes": total_bytes,
        "status": status.value,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_cells": None,
        "n_genes": None,
        "available_embeddings": [],
        "obs_columns": [],
    }
    if feature_split:
        meta["feature_split"] = feature_split
    if velocity:
        meta["velocity"] = velocity
    if by_rows:
        meta["stored_by_rows"] = by_rows
    if gene_names:
        meta["gene_names"] = gene_names
    if off_tissue:
        meta["off_tissue"] = off_tissue
    meta_path = upload_dir / "metadata.json"
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    if needs_conversion:
        converted_dir = Path(settings.DATA_DIR) / "converted" / dataset_id
        converted_dir.mkdir(parents=True, exist_ok=True)
        output_path = converted_dir / f"{Path(file.filename).stem}.h5ad"
        # In the background: a large R object takes longer than a proxy waits
        # for this response. GET /datasets/{id} reports the converter's stages
        # meanwhile; the conversion output, a source like the upload, is made
        # read-only (processing writes to the derived/ layer instead).
        conversion.start(dataset_id, conversion.convert_upload(
            dataset_id, dest_path, output_path, settings.CONVERTER_URL, dm, _make_readonly,
        ))

    # Auto-load the dataset to populate metadata (cell/gene counts, embeddings)
    if meta["status"] == DatasetStatus.ready.value:
        await dm.load_dataset(dataset_id)

    return DatasetUploadResponse(id=dataset_id, name=meta["name"], status=meta["status"])


async def _refuse_only_peaks(upload_dir: Path, src: Path, filename: str) -> None:
    """A 422 (and nothing kept) for an .h5ad with ATAC peaks and no genes."""
    from scview.core import atac_import
    from scview.core.ingestion import feature_split

    types = await asyncio.to_thread(feature_split.feature_types, src)
    try:
        atac_import.refuse_only_peaks(types, Path(filename).name)
    except atac_import.AtacOnly as e:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(e))


async def _split_feature_types(dm: DatasetManager, dataset_id: str, src: Path,
                               filename: str) -> dict | None:
    """An .h5ad with antibody (CITE-seq) or CellPlex features in X: write the dataset's
    working source to ``ingested/{id}/`` with genes only in X and those features in obsm
    (``core/ingestion/feature_split.py``). The upload itself stays as sent. Streamed a
    block of rows at a time, in a worker thread. A layout the split cannot stream, or a
    failure, leaves the dataset as uploaded (what every upload did before) and says so
    in the result."""
    from scview.core import atac_import, modality_store
    from scview.core.ingestion import feature_split

    if not await asyncio.to_thread(feature_split.needs_split, src):
        return None
    atac_store = modality_store.store_path(dm.data_dir, dataset_id, atac_import.STORE)
    out_dir = dm.data_dir / "ingested" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / src.name
    partial = out_dir / f".{src.name}.partial"
    try:
        summary = await asyncio.to_thread(
            feature_split.split_h5ad, src, partial, original_filename=Path(filename).name,
            atac_store=atac_store)
        partial.replace(out)
    except Exception as e:  # never lose the upload over the split
        partial.unlink(missing_ok=True)
        atac_store.unlink(missing_ok=True)
        if not any(out_dir.iterdir()):
            out_dir.rmdir()
        logger.warning("Feature types of %s not split: %s", filename, e)
        return {"error": f"The antibody / hashtag features could not be split off ({e}); they stay "
                         "in the expression matrix."}
    _make_readonly(out)
    logger.info("Split feature types of %s: %s", filename, summary)
    return summary


async def _store_by_rows(dm: DatasetManager, dataset_id: str, src: Path, filename: str) -> dict | None:
    """An .h5ad whose X, a layer or ``.raw`` X is column-stored (CSC): the dataset's working
    source in ``ingested/{id}/`` holds them row-stored (CSR), same values and order, from the
    earlier steps' file when one ran (``core/csr_store.py``). A dataset opened from disk reads
    blocks of cells, which a CSC matrix cannot give without reading all of it. The upload
    itself stays as sent. Written a range of cells at a time in a worker thread, its memory
    counted beside the other requests'. A failure leaves the matrices as they are."""
    from scview.core import csr_store

    out_dir = dm.data_dir / "ingested" / dataset_id
    out = out_dir / src.name
    current = out if out.exists() else src
    where = await asyncio.to_thread(csr_store.csc_in_file, current)
    if not where:
        return None
    # The copy and the conversion's temporary files against the free disk, before anything is
    # written: short of it the dataset stays as uploaded (valid, and offered the rewrite later).
    from scview.core import store_by_rows

    try:
        store_by_rows.check_disk(dm.data_dir, await asyncio.to_thread(store_by_rows.file_disk_need, current),
                                 "Storing this upload by rows")
    except store_by_rows.NoDiskSpace as e:
        logger.warning("Matrices of %s left column-stored: %s", filename, e)
        return {"matrices": [], "left_column_stored": where, "note": str(e)}
    made_dir = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / f".{src.name}.csr.partial"
    release = dm.hold_read(dataset_id, csr_store.working_bytes(current), "storing the matrix by rows")
    try:
        done = await asyncio.to_thread(csr_store.rewrite_file, current, partial, out_dir)
        if out.exists():
            out.chmod(0o644)
        partial.replace(out)
    except Exception as e:  # never lose the upload over the layout
        logger.warning("Matrices of %s left column-stored: %s", filename, e)
        return None
    finally:
        release()
        partial.unlink(missing_ok=True)
        if made_dir and not any(out_dir.iterdir()):
            out_dir.rmdir()
    _make_readonly(out)
    logger.info("Stored by rows (CSR) for %s: %s", filename, ", ".join(done))
    return {"matrices": done}


async def _gene_symbols(dm: DatasetManager, dataset_id: str, src: Path, filename: str) -> dict | None:
    """A CELLxGENE .h5ad (Ensembl ids, symbols in var['feature_name']): the dataset's
    working source in ``ingested/{id}/`` gets the symbols as gene names, ids kept in
    var['gene_ids'] (``core/gene_symbols.py``), from the feature split's or velocity
    move's file when one ran. The upload itself stays as sent. var and raw/var only are
    rewritten (the matrices are copied as they are). A failure leaves the names as they
    are and says so in the result."""
    from scview.core import gene_symbols

    out_dir = dm.data_dir / "ingested" / dataset_id
    out = out_dir / src.name
    current = out if out.exists() else src
    try:
        if not await asyncio.to_thread(gene_symbols.file_applies, current):
            return None
    except Exception as e:  # an unreadable file is the loader's to report
        logger.warning("Gene names of %s not checked: %s", filename, e)
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / f".{src.name}.symbols.partial"

    def work() -> dict | None:
        shutil.copyfile(current, partial)
        partial.chmod(0o644)
        summary = gene_symbols.rewrite_file(partial)
        if summary:
            gene_symbols.record_in_file(partial, summary, Path(filename).name)
        return summary

    try:
        summary = await asyncio.to_thread(work)
        if out.exists():
            out.chmod(0o644)
        partial.replace(out)
    except Exception as e:  # never lose the upload over the gene names
        partial.unlink(missing_ok=True)
        logger.warning("Gene names of %s not changed to symbols: %s", filename, e)
        return {"error": f"Gene symbols could not be made the gene names ({e}); the Ensembl ids stay."}
    _make_readonly(out)
    logger.info("Gene symbols for %s: %s", filename, summary)
    return summary


async def _drop_off_tissue(dm: DatasetManager, dataset_id: str, src: Path, filename: str) -> dict | None:
    """A spatial .h5ad with obs ``in_tissue`` 0 rows (a CELLxGENE Visium slide holds the
    whole capture grid): the dataset's working source in ``ingested/{id}/`` leaves them out,
    as the Space Ranger reader does (``core/off_tissue.py``), from the earlier steps' file
    when one ran. The upload itself stays as sent. A failure keeps them and says so."""
    from scview.core import off_tissue

    out_dir = dm.data_dir / "ingested" / dataset_id
    out = out_dir / src.name
    current = out if out.exists() else src
    made_dir = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / f".{src.name}.tissue.partial"
    try:
        summary = await asyncio.to_thread(off_tissue.drop_in_file, current, partial,
                                          original_filename=Path(filename).name)
        if summary and partial.exists():
            if out.exists():
                out.chmod(0o644)
            partial.replace(out)
            _make_readonly(out)
    except Exception as e:  # never lose the upload over this
        logger.warning("Off-tissue spots of %s not left out: %s", filename, e)
        summary = {"error": f"The spots marked off-tissue could not be left out ({e}); they stay in."}
    finally:
        partial.unlink(missing_ok=True)
        if made_dir and not any(out_dir.iterdir()):
            out_dir.rmdir()
    return summary


async def _move_velocity_layers(dm: DatasetManager, dataset_id: str, src: Path, filename: str) -> dict | None:
    """An .h5ad with layers spliced and unspliced: they go to the modality store, and the
    dataset's working source in ``ingested/{id}/`` is written without them
    (``core/velocity_input.py``). From the feature split's file when that ran. The upload itself
    stays as sent. A failure leaves the layers where they are and says so in the result."""
    from scview.core import modality_store, velocity_input

    out_dir = dm.data_dir / "ingested" / dataset_id
    out = out_dir / src.name
    source = out if out.exists() else src
    if not await asyncio.to_thread(velocity_input.file_has_layers, source):
        return None
    made_dir = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        record = await asyncio.to_thread(velocity_input.adopt_upload, source, out, dataset_id, dm.data_dir,
                                         file_name=Path(filename).name)
    except Exception as e:  # never lose the upload over this
        logger.warning("Velocity layers of %s not moved: %s", filename, e)
        shutil.rmtree(modality_store.store_dir(dm.data_dir, dataset_id), ignore_errors=True)
        if made_dir:
            shutil.rmtree(out_dir, ignore_errors=True)
        return {"error": f"The spliced and unspliced layers could not be moved to their store ({e}); they stay in the "
                         "file, and attaching them in Unified View > Velocity is the way to use them."}
    _make_readonly(out)
    return record


@router.get("/datasets")
async def list_datasets(
    dm: DatasetManager = Depends(get_dataset_manager),
):
    datasets = dm.list_datasets()
    for meta in datasets:
        # Which cells (a share link finds its dataset by them): only when GET
        # /datasets/{id} has hashed them already; the list never loads or hashes.
        adaptor = dm.get_dataset(str(meta.get("id") or ""))
        fingerprint = adaptor.known_cells_fingerprint() if adaptor is not None else None
        if fingerprint:
            meta["cells_fingerprint"] = fingerprint
    return datasets


@router.post("/datasets/prune")
async def prune_datasets(
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Remove dataset entries that can't be opened (failed conversions / missing data)."""
    removed = dm.prune_orphans()
    return {"removed": removed, "count": len(removed)}


@router.get("/datasets/{dataset_id}")
async def get_dataset_info(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    info = dm.get_dataset_info(dataset_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if info.get("status") == DatasetStatus.converting.value:
        if not conversion.is_running(dataset_id):
            # scView restarted during the conversion: nothing will finish it.
            dm.update_dataset_metadata(dataset_id, {
                "status": DatasetStatus.error.value, "error_message": conversion.INTERRUPTED,
            })
            return dm.get_dataset_info(dataset_id) or info
        info["conversion_progress"] = conversion.read_progress(
            dm.data_dir / "converted" / dataset_id / conversion.PROGRESS_FILE
        )
        return info

    if dm.is_busy(dataset_id):
        # A pipeline run is changing it: the sidecar still describes the dataset
        # as it was, without waiting for the run or reading it half-processed.
        return info

    # Always ensure adaptor is loaded for ready datasets
    # (needed after restart when metadata.json has n_cells but adaptor is not in memory)
    adaptor = dm.get_dataset(dataset_id)
    if adaptor is None and info.get("status") == "ready":
        adaptor = await dm.load_dataset(dataset_id)
        info = dm.get_dataset_info(dataset_id) or info
    if adaptor is not None:
        embs = adaptor.available_embeddings()
        info["obs_columns"] = adaptor.obs_columns_info()
        info["active_clustering"] = adaptor.active_clustering_column()
        info["user_annotation_columns"] = adaptor.user_annotation_columns()
        info["app_annotation_columns"] = adaptor.app_annotation_columns()
        info["available_embeddings"] = [e["name"] for e in embs]
        info["embedding_dimensions"] = {e["name"]: e["dimensions"] for e in embs}
        info["n_cells"] = adaptor.n_cells()
        info["n_genes"] = adaptor.n_genes()
        info["expression_layers"] = adaptor.available_expression_layers()
        info["default_expression_layer"] = adaptor.default_expression_layer()
        info["protein"] = adaptor.protein_info()
        # Large uns entries of the file that scView does not read (core/uns_left_out.py).
        info["uns_left_out"] = adaptor.uns_left_out()
        info["atac"] = atac_state(adaptor.adata, dm.data_dir, dataset_id)  # 10x Multiome peaks
        info["perturbation"] = crispr.available(adaptor.adata)  # a CRISPR screen's guides
        info["hashing"] = hashing.available(adaptor.adata)  # hashtag counts or a saved call
        # Spatial data: libraries, image sizes, bounds (obsm + uns: small, also when large).
        info["spatial"] = spatial.info(adaptor.adata)
        if info["spatial"]:  # kept beside the dataset (core/cell_outlines.py, core/transcripts.py)
            info["spatial"]["outlines"] = cell_outlines.kinds_of(dm.data_dir, dataset_id)
            info["spatial"]["transcripts"] = transcripts.has_store(dm.data_dir, dataset_id)
            info["spatial"]["outlines_note"] = xenium.outlines_note(adaptor.adata)
        # A large dataset (matrices on disk): the gene store's state (checked once).
        info["large"] = await asyncio.to_thread(adaptor.large_info)
        # Which cells, in which order: a saved session checks it (hashing a
        # million barcodes takes a moment the first time, so off the loop).
        info["cells_fingerprint"] = await asyncio.to_thread(adaptor.cells_fingerprint)

    return info


@router.get("/datasets/{dataset_id}/qc")
async def get_qc_distributions(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Per-cell QC distributions (n_genes, total_counts, pct_mt, doublet_score if
    present) as histograms + summary stats + a downsampled counts-vs-genes scatter.
    Metrics absent from obs are computed on demand from X and cached (no disk write)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        # May need a pass over the counts (and the MALAT1 % extra): off the loop, held in the
        # memory budget beside the page's other requests (a 507 when it cannot fit).
        return await assessment_gate.run(
            dataset_id, ("qc", id(adaptor.adata)), adaptor.qc_distributions,
            budget=assessment_gate.Budget(dm, lambda: assessment_memory.per_cell_need(adaptor, ribo=True),
                                          "QC metrics"))
    except DatasetMemoryError:
        raise
    except Exception as e:  # noqa: BLE001 — surface a clean 500 rather than a stack trace
        raise HTTPException(status_code=500, detail=f"Could not compute QC metrics: {e}")


@router.get("/datasets/{dataset_id}/provenance")
async def get_provenance(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return the recorded scView history/source for a dataset, plus any
    recorded-vs-actual reconciliation issues. Empty history means scView hasn't
    transformed this file (inferred state is available via the assessment endpoint)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    recorded = provenance.read_provenance(adaptor.adata)
    return {
        "recorded": recorded,
        "has_history": bool(recorded.get("history") or recorded.get("source")),
        "reconcile_issues": provenance.reconcile(adaptor.adata),
    }


@router.get("/datasets/{dataset_id}/recipe")
async def get_recipe(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int | None = Query(None, ge=1),
    step: list[str] | None = Query(None),
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Return the ordered, replayable recipe (commit chain of step+params) — a
    portable record for reproducing this dataset's processing — with how the
    replay script reproduces each step (``replay``: status + note).

    ``step`` (repeatable) keeps those step kinds only; ``offset`` / ``limit`` page what
    is left (default: all). Each step carries its ``index`` in the whole recipe;
    ``n_total`` counts every step, ``n_matched`` those of the kinds asked for, and
    ``step_counts`` each kind's steps (196 hand labellings hid a pipeline run in QA-7)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    steps = provenance.recipe(adaptor.adata)
    replay = replay_script.describe(adaptor.adata)
    counts: dict[str, int] = {}
    for i, (s, r) in enumerate(zip(steps, replay)):
        s["replay"] = r
        s["index"] = i
        counts[s["step"]] = counts.get(s["step"], 0) + 1
    picked = [s for s in steps if s["step"] in set(step)] if step else steps
    page = picked[offset:offset + limit] if limit else picked[offset:]
    source = provenance.read_provenance(adaptor.adata).get("source") or {}
    return {"recipe": page, "source": source, "n_total": len(steps), "n_matched": len(picked),
            "offset": offset, "step_counts": counts,
            # Not a step: what scView did not read from the file's uns (core/uns_left_out.py).
            "left_out": adaptor.uns_left_out()}


def _recipe_parts(dm: DatasetManager, dataset_id: str) -> tuple[str, list[str]]:
    info = dm.get_dataset_info(dataset_id) or {}
    return str(info.get("name") or dataset_id), dm.h5ad_candidates(dataset_id)


@router.get("/datasets/{dataset_id}/recipe/script")
async def get_recipe_script(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """A standalone Python (scanpy) script that replays the recorded steps from
    the dataset's input file (``core/replay_script.py``), as a download."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    name, candidates = _recipe_parts(dm, dataset_id)

    def _build() -> str:  # hashes the stored input: off the event loop
        return replay_script.build_script(
            adaptor.adata, dataset_id=dataset_id, dataset_name=name,
            input_file=run_manifest.input_file(candidates))

    script = await asyncio.to_thread(_build)
    filename = f"{file_stem(name)}_replay.py"
    return Response(content=script, media_type="text/x-python; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/datasets/{dataset_id}/recipe/manifest")
async def get_recipe_manifest(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """RUN_MANIFEST.json: app and package versions, the dataset and its input
    (with the stored file's SHA-256), and every recorded step (``core/run_manifest.py``)."""
    adaptor = await dm.get_or_load_dataset(dataset_id)
    if adaptor is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    name, candidates = _recipe_parts(dm, dataset_id)
    manifest = await asyncio.to_thread(
        run_manifest.build_manifest, adaptor.adata, dataset_id=dataset_id,
        dataset_name=name, candidates=candidates)
    filename = f"{file_stem(name)}_RUN_MANIFEST.json"
    return Response(content=json.dumps(manifest, indent=2, default=str),
                    media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


class DatasetRenameBody(BaseModel):
    name: str


@router.patch("/datasets/{dataset_id}")
async def rename_dataset(
    dataset_id: str,
    body: DatasetRenameBody,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Rename a dataset (display name only; files and ids are unchanged)."""
    try:
        name = dm.rename_dataset(dataset_id, body.name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if name is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"id": dataset_id, "name": name}


@router.post("/datasets/{dataset_id}/close")
async def close_dataset(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    """Close a dataset: drop it from memory (its copy read in from a backed file included).
    It stays in the library; the next request opens it again. 409 while a run, an edit or a
    request's read holds it."""
    if dm.get_dataset_info(dataset_id) is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        out = await dm.close_dataset(dataset_id)
    except DatasetInUseError as e:
        raise HTTPException(status_code=409, detail=str(e))
    gb = 1024**3
    used = (out["used_before"], out["used_after"])
    return {"id": dataset_id, "was_open": out["was_open"],
            "memory_used_gb_before": round(used[0] / gb, 2) if used[0] is not None else None,
            "memory_used_gb_after": round(used[1] / gb, 2) if used[1] is not None else None}


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: str,
    dm: DatasetManager = Depends(get_dataset_manager),
):
    if dm.is_busy(dataset_id) or is_locked(dataset_id):
        # The run would write its file back afterwards: an orphan the library
        # can no longer list or prune.
        raise HTTPException(
            status_code=409,
            detail="This dataset is being processed. Delete it when the run has finished.",
        )
    removed = dm.remove_dataset(dataset_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return None
