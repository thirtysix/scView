"""``POST /datasets/{id}/labels/upload-table``: keep a label table on the server for the MCP
``import_labels`` (``core/label_tables.py``). Nothing is imported here: the answer is the
table's id, its header columns and row count, for a dry run and the import that follow."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from scview.config import Settings
from scview.core import label_tables
from scview.core.dataset_manager import DatasetManager
from scview.core.label_import import MAX_TABLE_BYTES
from scview.dependencies import get_dataset_manager, get_settings_dep

router = APIRouter()


@router.post("/datasets/{dataset_id}/labels/upload-table")
async def upload_label_table(
    dataset_id: str,
    file: UploadFile = File(...),
    dm: DatasetManager = Depends(get_dataset_manager),
    settings: Settings = Depends(get_settings_dep),
):
    """A per-cell label table (CSV/TSV, gzipped too) kept for ``label_tables.TTL_HOURS`` hours,
    e.g. ``curl -F file=@labels.tsv.gz .../datasets/<id>/labels/upload-table``; returns
    ``table_id`` for the MCP ``import_labels(table_id=...)``."""
    if dm.get_dataset_info(dataset_id) is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    data = await file.read(MAX_TABLE_BYTES + 1)
    if len(data) > MAX_TABLE_BYTES:
        raise HTTPException(status_code=413, detail=f"The table is larger than {MAX_TABLE_BYTES // 2**20} MB.")
    if not data.strip():
        raise HTTPException(status_code=400, detail="The file is empty.")
    try:
        out = await asyncio.to_thread(label_tables.store, settings.DATA_DIR, data, file.filename or "")
    except (ValueError, OSError, EOFError) as e:
        raise HTTPException(status_code=400, detail=f"Could not read the table: {e}")
    return {"dataset_id": dataset_id, **out,
            "next": f"MCP import_labels(dataset_id, column=..., table_id='{out['table_id']}', dry_run=true), "
                    "then the same without dry_run"}
