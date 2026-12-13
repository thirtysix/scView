"""Label tables uploaded ahead of an import: kept on the server under an id for a day.

An agent driving scView through MCP cannot send a per-cell table of an atlas as a tool argument
(647,366 labels are ~7 MB of JSON; the /mcp body cap is 512 KB, and a model cannot write them
out anyway). It uploads the file once over REST (``POST /datasets/{id}/labels/upload-table``,
the same curl as any upload) and names the ``table_id`` to the MCP ``import_labels``, which then
dry-runs and imports it as often as needed, as a job, without sending it again.

Files live in DATA_DIR/label_tables/<table_id>/<file name> and are removed ``TTL_HOURS`` after
upload (swept on every upload and lookup).
"""

from __future__ import annotations

import gzip
import re
import shutil
import time
import uuid
from pathlib import Path

from scview.core.label_import import MAX_TABLE_BYTES

TTL_HOURS = 24
_ID = re.compile(r"^[0-9a-f]{32}$")


class TableNotFound(LookupError):
    pass


def root(data_dir: str | Path) -> Path:
    return Path(data_dir) / "label_tables"


def sweep(data_dir: str | Path, now: float | None = None) -> int:
    """Remove tables older than TTL_HOURS; how many were removed."""
    base = root(data_dir)
    if not base.is_dir():
        return 0
    cutoff = (now if now is not None else time.time()) - TTL_HOURS * 3600
    removed = 0
    for d in base.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def _safe_name(filename: str) -> str:
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1][:200]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).lstrip(".")
    return name or "labels.tsv"


def text_of(data: bytes) -> bytes:
    """The table's bytes, gunzipped when gzipped; ValueError past MAX_TABLE_BYTES."""
    if data[:2] == b"\x1f\x8b":
        import io

        with gzip.GzipFile(fileobj=io.BytesIO(data)) as fh:
            data = fh.read(MAX_TABLE_BYTES + 1)
    if len(data) > MAX_TABLE_BYTES:
        raise ValueError(f"The table is larger than {MAX_TABLE_BYTES // 2**20} MB.")
    return data


def store(data_dir: str | Path, data: bytes, filename: str) -> dict:
    """Keep an uploaded table: its id, file name, size, header columns and row count."""
    sweep(data_dir)
    raw = text_of(data)
    text = raw.decode("utf-8-sig", "replace")
    first = text.split("\n", 1)[0].rstrip("\r")
    sep = "\t" if "\t" in first else "," if "," in first else ";" if ";" in first else "\t"
    columns = [c.strip().strip('"') for c in first.split(sep)] if first else []
    n_rows = max(0, sum(1 for line in text.splitlines() if line.strip()) - 1)
    table_id = uuid.uuid4().hex
    d = root(data_dir) / table_id
    d.mkdir(parents=True, exist_ok=True)
    name = _safe_name(filename)
    (d / name).write_bytes(data)
    return {"table_id": table_id, "filename": name, "bytes": len(data), "columns": columns[:50],
            "n_columns": len(columns), "n_rows": n_rows, "expires_in_hours": TTL_HOURS}


def path_of(data_dir: str | Path, table_id: str) -> Path:
    """The kept table's file; TableNotFound when the id names none (or it expired)."""
    if not _ID.match(table_id or ""):
        raise TableNotFound(f"'{table_id}' is not a table id (32 hex characters, from the upload).")
    sweep(data_dir)
    d = root(data_dir) / table_id
    files = [f for f in d.iterdir() if f.is_file()] if d.is_dir() else []
    if not files:
        raise TableNotFound(f"No label table '{table_id}' on the server: tables are kept {TTL_HOURS} h after "
                            "upload; upload it again.")
    return files[0]


def read(data_dir: str | Path, table_id: str) -> tuple[str, str]:
    """(text, file name) of a kept table (``path_of``)."""
    f = path_of(data_dir, table_id)
    return text_of(f.read_bytes()).decode("utf-8-sig", "replace"), f.name
