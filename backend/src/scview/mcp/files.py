"""The MCP tools for getting files into scView: how to upload from the client's disk
(``upload_instructions``), and ``import_server_path`` for a file or folder on the SERVER.

The MCP server runs inside the backend (a container), so it cannot see the client's
disk: a local file goes up over the REST routes the UI uses (``api/v1/ingest.py``).
``import_server_path`` reads only under the folders set in ``MCP_IMPORT_DIRS`` (off when
empty, and always off in public mode: a hub never reads its own disk for a caller). A path
must be absolute; it is resolved with its links and must stay inside one of those folders,
as must every file a folder holds (a link pointing out is refused). The files are COPIED
into an ingest session (never moved or linked: the originals are never touched), then the
session is committed as an upload is.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from scview.mcp import api, jobs
from scview.mcp.compact import dumps, pick
from scview.mcp.spatial import NEXT, _body, _result, _started
from scview.mcp.tools import READ, WRITE, DatasetId, _ds, _get, _line, _post, tool

MAX_FILES = 2000  # a folder with more is not one experiment
_CHUNK = 4 * 1024 * 1024

UPLOAD_RECIPE = """\
The MCP server cannot read files on your machine: upload them over scView's REST API (the routes the
browser UI uses). BASE is the backend's address (http://127.0.0.1:8080 by default; the UI's port 3000
serves /api too). With ACCESS_TOKEN set, add -H "Authorization: Bearer <token>" to every call.

One .h5ad (or .loom, .h5, .rds):
  curl -F "file=@/path/data.h5ad" BASE/api/v1/datasets/upload          -> {"id": ..., "name": ..., "status": ...}
  (the "id" is the dataset_id every tool takes)

Several files or a folder (10x MTX trio, Cell Ranger outs/, Multiome h5 + atac_fragments.tsv.gz + .tbi +
per_barcode_metrics.csv, V(D)J contigs, Space Ranger spatial/, several samples to merge):
  SID=$(curl -s -X POST BASE/api/v1/ingest/session | python3 -c 'import sys,json;print(json.load(sys.stdin)["session_id"])')
  curl -F "files=@outs/filtered_feature_bc_matrix.h5" -F "files=@outs/atac_fragments.tsv.gz" \\
       -F "files=@outs/atac_fragments.tsv.gz.tbi" -F "files=@outs/per_barcode_metrics.csv" \\
       BASE/api/v1/ingest/session/$SID/files
  # A folder keeps its layout: one -F "paths=<path inside the folder>" per file, in the files' order,
  # e.g. -F "files=@s1/outs/filtered_feature_bc_matrix/matrix.mtx.gz" \\
  #      -F "paths=s1/outs/filtered_feature_bc_matrix/matrix.mtx.gz" (same-named files stay apart, and the
  # folder names say which sample a file belongs to). Side files (fragments, metrics, contigs, guide calls,
  # spatial/) are recognised by name and attached to their sample. BAM, Loupe and HTML files are skipped.
  curl BASE/api/v1/ingest/session/$SID                                   # what was detected, issues
  curl -X POST -H "Content-Type: application/json" -d '{"name": "my data"}' BASE/api/v1/ingest/session/$SID/options
  curl -X POST BASE/api/v1/ingest/session/$SID/commit                    -> {"dataset_id": ...}

A side file for a dataset already in the library:
  curl --data-binary @atac_fragments.tsv.gz "BASE/api/v1/datasets/<id>/atac/fragments?name=atac_fragments.tsv.gz"
  curl --data-binary @atac_fragments.tsv.gz.tbi "BASE/api/v1/datasets/<id>/atac/fragments?name=atac_fragments.tsv.gz.tbi"
  curl -F "file=@per_barcode_metrics.csv" BASE/api/v1/datasets/<id>/atac/metrics

RNA velocity counts (spliced + unspliced) for a dataset already in the library: a velocyto .loom (one per
sample, sent together), an .h5ad with spliced and unspliced layers, or STARsolo's Velocyto files
(features.tsv, barcodes.tsv, spliced.mtx, unspliced.mtx, ambiguous.mtx). Matched to the cells by barcode:
  curl -F "files=@sample1.loom" -F "files=@sample2.loom" BASE/api/v1/datasets/<id>/velocity/attach
An .h5ad uploaded with spliced and unspliced layers has them attached at upload. Then get_velocity.

A per-cell label table (barcode + label columns; .csv/.tsv, gzipped too) of any size for import_labels:
  curl -F "file=@labels.tsv.gz" BASE/api/v1/datasets/<id>/labels/upload-table   -> {"table_id": ...}
then import_labels(dataset_id, column, table_id=..., dry_run=True), and again without dry_run. Kept 24 h.

Or drag the files onto the UI's Data tab. Then list_datasets.
"""


@tool(READ)
async def upload_instructions() -> str:
    """How to add files from your own machine: the MCP server runs inside scView's container and
    cannot read your disk, so local files go up over the REST API (curl recipes for one file, a
    multi-file or folder upload with its side files, a side file or RNA velocity counts for an existing
    dataset, a label table for import_labels),
    or through the UI's Data tab. import_server_path reads files already on the server."""
    s = api.settings()
    text = UPLOAD_RECIPE
    if s.ACCESS_TOKEN:
        text += "\nThis server has ACCESS_TOKEN set: send it with each call.\n"
    if s.mcp_import_dirs:
        text += ("\nFiles already on the SERVER under " + ", ".join(s.mcp_import_dirs)
                 + " can be imported with import_server_path instead.\n")
    return text


def _allowed_roots() -> list[Path]:
    s = api.settings()
    if s.is_public:
        raise ToolError("import_server_path is off in public mode: upload the files instead (upload_instructions).")
    dirs = s.mcp_import_dirs
    if not dirs:
        raise ToolError("import_server_path is off: the server sets no MCP_IMPORT_DIRS. Upload the files instead "
                        "(upload_instructions), or set MCP_IMPORT_DIRS to the server folders it may read.")
    roots = []
    for d in dirs:
        try:
            roots.append(Path(d).resolve(strict=True))
        except (OSError, RuntimeError):
            continue
    if not roots:
        raise ToolError("None of the MCP_IMPORT_DIRS folders exists on the server.")
    return roots


def _inside(p: Path, roots: list[Path]) -> Path | None:
    return next((r for r in roots if p == r or p.is_relative_to(r)), None)


def resolve_import(path: str, roots: list[Path]) -> tuple[Path, list[tuple[str, Path]], list[dict[str, Any]]]:
    """The real path and the files to stage ((relative path, real file)); refused (ToolError)
    when the path is not absolute, does not exist, or it or any file it holds leaves the
    allowed folders. Files scView never reads are listed as skipped."""
    from scview.core.ingestion.paths import UploadPathError, junk_reason, safe_relative_path

    if not path or "\x00" in path:
        raise ToolError("Give an absolute path on the server.")
    raw = Path(path)
    if not raw.is_absolute():
        raise ToolError(f"'{path}' is not absolute: give the full path on the server, under "
                        f"{', '.join(map(str, roots))}.")
    try:
        real = raw.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ToolError(f"'{path}' does not exist on the server.") from None
    root = _inside(real, roots)
    if root is None:
        raise ToolError(f"'{path}' is outside the folders import_server_path may read "
                        f"({', '.join(map(str, roots))}).")
    if real == root:
        raise ToolError("Name a file or a folder inside the import folder, not the folder itself.")
    files: list[tuple[str, Path]] = []
    skipped: list[dict[str, Any]] = []
    if real.is_file():
        files.append((real.name, real))
    elif real.is_dir():
        for dirpath, dirnames, filenames in os.walk(real, followlinks=False):
            for d in list(dirnames):
                if Path(dirpath, d).is_symlink():
                    raise ToolError(f"'{Path(dirpath, d)}' is a link to a folder: give its target instead.")
            for f in sorted(filenames):
                p = Path(dirpath, f)
                target = p.resolve()
                if _inside(target, roots) is None or not target.is_file():
                    raise ToolError(f"'{p}' links outside the folders import_server_path may read.")
                rel = f"{real.name}/{p.relative_to(real).as_posix()}"
                try:
                    rel = safe_relative_path(rel)
                except UploadPathError as e:
                    raise ToolError(str(e)) from None
                why = junk_reason(rel)
                if why:
                    skipped.append({"path": rel, "reason": why})
                    continue
                files.append((rel, target))
                if len(files) > MAX_FILES:
                    raise ToolError(f"'{path}' holds more than {MAX_FILES} files: name the experiment's folder.")
    else:
        raise ToolError(f"'{path}' is neither a file nor a folder.")
    if not files:
        raise ToolError(f"'{path}' holds no file scView reads.")
    return real, files, skipped


def _copy(src: Path, dest: Path) -> str:
    """Copy ``src`` to ``dest`` (never a link: the original stays untouched); its sha256."""
    digest = hashlib.sha256()
    try:
        with open(src, "rb") as fin, open(dest, "wb") as fout:
            while chunk := fin.read(_CHUNK):
                digest.update(chunk)
                fout.write(chunk)
        shutil.copystat(src, dest, follow_symlinks=True)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


@tool(WRITE)
async def import_server_path(
    path: Annotated[str, Field(max_length=4096, description=(
        "An absolute path ON THE SERVER (not your machine) to a file or a folder (e.g. a Cell Ranger outs/), "
        "under one of the folders the server allows (MCP_IMPORT_DIRS)."))],
    name: Annotated[str | None, Field(max_length=200, description="The dataset's name (default: from the files).")] = None,
) -> str:
    """Import a file or folder already on the SERVER (a mounted share, a batch node's disk) as a
    new dataset, as an upload of the same files would: copied in (the original is never
    changed), detected, bundled with its side files, saved. Only under the folders the server
    sets in MCP_IMPORT_DIRS; off when it sets none and always in public mode. For files on your
    own machine see upload_instructions. A job: returns job_id at once; job_status gives the
    new dataset_id."""
    roots = _allowed_roots()
    real, files, skipped = await asyncio.to_thread(resolve_import, path, roots)
    from scview.dependencies import get_ingest_session_manager

    mgr = api.dependency(get_ingest_session_manager)
    total = sum(f.stat().st_size for _, f in files)

    async def run(job: jobs.Job, on_event) -> None:
        sid = mgr.create_session()
        job.stage = sid
        partials: list[Path] = []
        committed = False
        try:
            items = []
            for i, (rel, src) in enumerate(files):
                if job.disconnect.is_set():  # cancel_job: nothing kept
                    return
                await on_event("progress", {"message": f"copying {i + 1}/{len(files)}: {rel}"})
                partial = mgr.partial_path(sid)
                partials.append(partial)
                items.append((rel, partial, await asyncio.to_thread(_copy, src, partial)))
            await asyncio.to_thread(mgr.stage, sid, items)
            if name:
                await api.post(f"/ingest/session/{sid}/options", _body(name=name))
            state = await api.get(f"/ingest/session/{sid}")
            await on_event("progress", {"message": "saving the dataset"})
            done = await api.post(f"/ingest/session/{sid}/commit")
            committed = True
            await on_event("complete", {"dataset_id": done.get("dataset_id"), "state": state})
        finally:
            for p in partials:
                p.unlink(missing_ok=True)
            if not committed:
                mgr.discard(sid)

    def finish(job: jobs.Job) -> dict[str, Any]:
        done = job.events.get("complete") or {}
        state = done.get("state") or {}
        validation = state.get("validation") or {}
        out = {**pick(done, "dataset_id"), "path": str(real), "n_files": len(files), "bytes": total,
               "warnings": [i.get("message") for i in validation.get("issues") or []
                            if isinstance(i, dict) and i.get("message")][:10]}
        if skipped:
            out["skipped"] = skipped[:20]
        out["next"] = "get_dataset(dataset_id), then assess_dataset"
        return out

    job = jobs.new("import_server_path", None, "", {"path": str(real)}, progress_line=_line, finish=finish,
                   runner=run)
    return dumps({"job_id": job.id, "status": job.status, "path": str(real), "n_files": len(files), "bytes": total,
                  **({"skipped": skipped[:20]} if skipped else {}), "next": NEXT})


LABEL_TABLE_MAX_BYTES = 512 * 1024 * 1024


def _read_label_file(path: str) -> tuple[str, str]:
    """(text, file name) of a label table on the server, under MCP_IMPORT_DIRS."""
    roots = _allowed_roots()
    if not path or "\x00" in path or not Path(path).is_absolute():
        raise ToolError("Give an absolute path on the server.")
    try:
        real = Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        raise ToolError(f"'{path}' does not exist on the server.") from None
    if _inside(real, roots) is None or not real.is_file():
        raise ToolError(f"'{path}' is not a file under the folders the server allows "
                        f"({', '.join(map(str, roots))}).")
    if real.stat().st_size > LABEL_TABLE_MAX_BYTES:
        raise ToolError("The table is larger than 512 MB.")
    data = real.read_bytes()
    if data[:2] == b"\x1f\x8b":
        import gzip

        data = gzip.decompress(data)
    return data.decode("utf-8-sig", "replace"), real.name


@tool(WRITE)
async def import_labels(
    dataset_id: DatasetId,
    column: Annotated[str, Field(min_length=1, max_length=64, description=(
        "The user annotation column to write: a new one (new_column), or one set_labels, an import or a "
        "joint embedding's combined label column made."))],
    labels: Annotated[dict[str, str | None] | None, Field(description=(
        "Cell name (barcode, as in the dataset's obs names) -> label. For a few thousand cells; "
        "a bigger table goes up once as a file and is named by table_id (see the tool's description)."))] = None,
    values: Annotated[list[str | None] | None, Field(description=(
        "One label per cell in the dataset's order (match by order): refused unless the count "
        "equals the dataset's cells."))] = None,
    table: Annotated[str | None, Field(description=(
        "CSV or TSV text with a header row: a barcode column and a label column."))] = None,
    path: Annotated[str | None, Field(max_length=4096, description=(
        "Or a CSV/TSV (.gz too) ON THE SERVER under MCP_IMPORT_DIRS, as import_server_path reads."))] = None,
    table_id: Annotated[str | None, Field(max_length=64, description=(
        "Or a table uploaded to the server beforehand (curl -F file=@labels.tsv.gz "
        ".../api/v1/datasets/<id>/labels/upload-table returns it; kept 24 h): the way for an atlas-sized "
        "table, uploaded once, then dry-run and imported by id."))] = None,
    barcode_column: Annotated[str | None, Field(description=(
        "table/path/table_id: the column of cell names (default: the first column)."))] = None,
    label_column: Annotated[str | None, Field(description=(
        "table/path/table_id: the column of labels (default: the one other column)."))] = None,
    match: Annotated[Literal["name", "order"], Field(description=(
        "table/path/table_id: by cell name (default), or by order: row i labels cell i, refused unless the "
        "row count equals the cell count."))] = "name",
    sample_column: Annotated[str | None, Field(description=(
        "table/path/table_id by order: the table's sample column, checked row by row against the dataset's "
        "column with those values (refused, naming the samples, when they do not line up). Default: "
        "any other column of the table whose values are a dataset column."))] = None,
    new_column: Annotated[bool, Field(description=(
        "Create the column (cells the table leaves out: 'Unassigned'). False: write into an existing "
        "user column; cells the table leaves out keep their label."))] = True,
    strip_suffix: Annotated[bool, Field(description=(
        "Remove a '-1'-style suffix from the cell names on both sides before matching."))] = False,
    min_match: Annotated[float, Field(ge=0, le=1, description=(
        "Refuse when fewer than this share of the table's labelled rows name a cell (default 0.9)."))] = 0.9,
    dry_run: Annotated[bool, Field(description="True: report the match, change nothing.")] = False,
) -> str:
    """Bring per-cell labels (an author annotation from GEO, a collaborator's table) into a user
    annotation column in one call, matched by cell name or by order. Says how many rows matched,
    rows naming no cell (n_extra, with examples), cells the table leaves out, and each label's
    count (n_changed: cells whose label changes); refused when under min_match of the rows match (a
    barcode format that differs) or, by order, when the counts differ or the table's sample column
    does not line up with the dataset's sample by sample. Recorded; a table read from a file replays from that file.
    A big table on your machine (an atlas's 647,366 rows are far over a tool call's 512 KB): upload it
    once, curl -F file=@labels.tsv.gz http://127.0.0.1:8080/api/v1/datasets/<id>/labels/upload-table
    (answers table_id, its columns and row count), then import_labels(table_id=..., dry_run=True) and
    again without dry_run. A job past 20 s (job_status), as set_labels."""
    given = [k for k, v in (("labels", labels), ("values", values), ("table", table), ("path", path),
                            ("table_id", table_id)) if v is not None]
    if len(given) != 1:
        raise ToolError("Give one of labels, values, table, path or table_id.")
    body: dict[str, Any] = {"column": column, "new_column": new_column, "strip_suffix": strip_suffix,
                            "min_match": min_match, "dry_run": dry_run}
    if labels is not None:
        body["labels"] = labels
    elif values is not None:
        body["values"] = values
    if path is not None:  # refused at once when the server allows no such path
        await asyncio.to_thread(_allowed_roots)
    elif table_id is not None:
        await asyncio.to_thread(_table_by_id, table_id, False)  # an unknown id: refused at once

    async def reply() -> str:
        if labels is None and values is None:
            if path:
                text, name = await asyncio.to_thread(_read_label_file, path)
            elif table_id:
                text, name = await asyncio.to_thread(_table_by_id, table_id)
            else:
                text, name = table, None
            body.update(table=text, filename=name, barcode_column=barcode_column, label_column=label_column,
                        match=match, sample_column=sample_column)
        r = await _post(f"/datasets/{dataset_id}/labels/import", body)
        out = {"dataset_id": dataset_id, **r}
        if not dry_run:
            out["next"] = (f"crosstab the new column against a known one to check it; set_labels edits it; "
                           f"colour by '{r.get('column')}' in the UI")
        return dumps(out)

    key = {"column": column, "source": given[0], "path": path, "table_id": table_id, "dry_run": dry_run,
           "match": match, "new_column": new_column}
    return await jobs.quick_or_job("import_labels", dataset_id, reply, body=key, edit=not dry_run,
                                   exclusive=False)


def _table_by_id(table_id: str, read: bool = True) -> tuple[str, str] | None:
    """(text, file name) of a table uploaded with /labels/upload-table; ``read`` False: only
    that it is there."""
    from scview.core import label_tables

    try:
        if not read:
            label_tables.path_of(api.settings().DATA_DIR, table_id)
            return None
        return label_tables.read(api.settings().DATA_DIR, table_id)
    except label_tables.TableNotFound as e:
        raise ToolError(str(e)) from None


# --- how a dataset's matrices are stored ---------------------------------------------------------

def _storage_line(event: str, data: Any) -> str | None:
    if event == "progress" and isinstance(data, dict) and data.get("total"):
        return f"{100 * data['done'] // data['total']}% of the stored values written by rows"
    return _line(event, data)


@tool(WRITE)
async def store_by_rows(
    dataset_id: DatasetId,
    dry_run: Annotated[bool, Field(description=(
        "True: only say which matrices are column-stored, whether that blocks large-dataset mode, and what "
        "storing them by rows costs (seconds, disk needed and free, memory); write nothing."))] = False,
) -> str:
    """Store a dataset's column-stored (CSC) matrices by rows (CSR): same values, dtype and order, the
    original upload untouched, recorded in the recipe. Only a dataset uploaded or converted before
    v0.85 has such matrices, and it matters in one place: a run that does not fit in memory goes to
    large-dataset mode, which reads cells in blocks and refuses a column-stored matrix (run_pipeline
    says so and names this tool). It does not lower the memory marker genes or cell-level DE need.
    Refused when the disk is short (the message names the GB needed and free) or a run is working on
    the dataset. A job: waits up to 20 s and answers with what was converted, else returns job_id."""
    plan = await _get(f"{_ds(dataset_id)}/storage")
    if dry_run or not plan.get("files"):
        if not plan.get("files"):
            plan["note"] = "Nothing is column-stored in this dataset: there is nothing to do."
        return dumps(plan)

    def finish(job: jobs.Job) -> dict[str, Any]:
        return {"dataset_id": dataset_id, **pick(_result(job), "converted", "seconds", "bytes_before", "bytes_after"),
                "note": "Stored by rows. A run refused for the column-stored matrix can be started again."}

    job = jobs.new("store_by_rows", dataset_id, f"{_ds(dataset_id)}/storage/by-rows", {},
                   progress_line=_storage_line, finish=finish)
    return await _started(job, 50)
