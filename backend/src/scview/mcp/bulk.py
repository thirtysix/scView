"""The MCP tools for bulk deconvolution with the open dataset as the reference: wrappers over
the routes the UI's Deconvolution tab calls (``api/v1/deconvolution.py``).

``deconvolution`` sends a bulk table that is already on the SERVER (under ``MCP_IMPORT_DIRS``,
as ``import_server_path`` reads; never the client's disk) to the upload route, or runs the last
file again; ``deconvolution_check`` is the leave-one-donor-out self-check (a stream: a job);
``get_deconvolution`` reads the last run or check back. The tools register on import
(``mcp/server.py``).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from scview.mcp import api, jobs
from scview.mcp.checks import _busy, _start
from scview.mcp.compact import DEFAULT_LIMIT, clamp, dumps, num, pick, table
from scview.mcp.files import _allowed_roots, _inside
from scview.mcp.spatial import _body, _result
from scview.mcp.tools import READ, WRITE, DatasetId, Limit, _ds, _fail, _get, _line, _max_chars, tool

CellType = Annotated[str | None, Field(max_length=256, description=(
    "The reference's cell-type column (default: the dataset's author cell types, else the clustering)."))]
Donor = Annotated[str | None, Field(max_length=256, description=(
    "The reference's donor column (default: detected; an empty string: no donor column). Donors "
    "decide the method: weighted (MuSiC-style) needs several."))]
Method = Annotated[Literal["auto", "weighted", "nnls"], Field(description=(
    "auto: weighted when the donors allow it, else NNLS on marker genes."))]
CellsColumn = Annotated[str | None, Field(max_length=256, description=(
    "Only cells with cells_column = cells_value form the reference (e.g. the untreated condition: a "
    "mixed-condition reference skews untreated bulk)."))]
CellsValue = Annotated[str | None, Field(max_length=512, description="The value of cells_column to keep.")]

_RUN_KEYS = ("result_id", "method", "method_name", "method_requested", "method_reason", "celltype_column",
             "donor_column", "donor_reason", "n_donors", "n_reference_cells", "n_reference_donors", "reference_cells",
             "counts_source", "filename", "n_samples", "n_genes_file", "n_genes_matched", "gene_share",
             "n_genes_used", "marker_source", "id_kind", "input_kind", "warnings", "notes", "elapsed_seconds")


def _run_reply(r: dict[str, Any], dataset_id: str, n: int) -> dict[str, Any]:
    """Each bulk sample's cell fractions per type (one row per sample) with its fit, and the
    route's warnings and flags; the RNA fractions are in the CSV."""
    types = [str(t) for t in r.get("types") or []]
    rows = [{"sample": s.get("sample"), **{t: (s.get("cell_fractions") or {}).get(t) for t in types},
             "r2": s.get("r2"), "genes": s.get("genes"), "converged": s.get("converged"),
             "flagged": ", ".join(s.get("flagged") or [])} for s in r.get("samples") or []]
    out = {"dataset_id": dataset_id, **pick(r, *_RUN_KEYS),
           "cell_fractions": table(rows, ["sample", *types, "r2", "genes", "converged", "flagged"], n)}
    if r.get("flags"):
        out["flags"] = table(r["flags"], list(dict.fromkeys(k for f in r["flags"] for k in f)), n)
    out["csv"] = (f"GET /api/v1/datasets/{dataset_id}/deconvolution/{r.get('result_id')}.csv: every sample's cell "
                  "and RNA fractions")
    return out


def _check_reply(c: dict[str, Any], dataset_id: str, n: int) -> dict[str, Any]:
    """The self-check's scores: overall and per type for each method (r, RMSE, bias); the
    points behind them are the UI's scatter."""
    out = {"dataset_id": dataset_id,
           **pick(c, "result_id", "celltype_column", "donor_column", "methods", "method_names", "n_mixtures", "seed",
                  "types", "n_points", "notes", "elapsed_seconds", "reference_cells"),
           "n_donors": len(c.get("donors") or []),
           "overall": table(c.get("overall") or [], list(dict.fromkeys(k for o in c.get("overall") or [] for k in o)),
                            n),
           "per_type": table(c.get("per_type") or [], ["method", "cell_type", "r", "rmse", "bias", "n"], 2 * n),
           "note": ("Each donor held out in turn: its pseudobulk and mixtures of its cells deconvolved with the "
                    "other donors as the reference, scored against the known shares (r, RMSE, bias).")}
    return out


def _read_bulk(path: str) -> tuple[bytes, str]:
    """A bulk table on the server under MCP_IMPORT_DIRS: (bytes, file name)."""
    from scview.core import deconvolution as dc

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
    if real.stat().st_size > dc.MAX_BULK_BYTES:
        raise ToolError(f"The table is larger than {dc.MAX_BULK_BYTES // 2**20} MB, the bulk tables' limit.")
    return real.read_bytes(), real.name


@tool(WRITE)
async def deconvolution(
    dataset_id: DatasetId,
    path: Annotated[str | None, Field(max_length=4096, description=(
        "A bulk expression table ON THE SERVER under MCP_IMPORT_DIRS (genes x samples: CSV, TSV, .gct, "
        ".gz too). Default: the last run's file again (e.g. with another reference)."))] = None,
    celltype_column: CellType = None,
    donor_column: Donor = None,
    method: Method = "auto",
    cells_column: CellsColumn = None,
    cells_value: CellsValue = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """Bulk deconvolution: each bulk sample's cell-type fractions estimated with this dataset as
    the reference (MuSiC-style weighted NNLS across donors, or NNLS on marker genes), with each
    sample's fit, the genes matched and the route's warnings and flags (a type over its share in
    the reference). Kept with the dataset's results and recorded. The table must be on the
    server; from your own machine: curl -F file=@bulk.tsv -F 'options={"celltype_column": "..."}'
    http://127.0.0.1:8080/api/v1/datasets/<id>/deconvolution/upload, then get_deconvolution.
    deconvolution_check says how well this reference recovers known mixtures first."""
    options = _body(celltype_column=celltype_column, donor_column=donor_column, method=method,
                    cells_column=cells_column, cells_value=cells_value)
    files: dict[str, tuple[str, bytes]] = {}
    if path:
        data, name = await asyncio.to_thread(_read_bulk, path)
        files["file"] = (name, data)
    try:
        r = await api.post_form(f"{_ds(dataset_id)}/deconvolution/upload", {"options": json.dumps(options)}, files)
    except api.RouteError as e:
        if not path and "Choose a bulk expression file" in e.detail:
            raise ToolError("No earlier deconvolution on this dataset to run again: give path, a bulk table on "
                            "the server under MCP_IMPORT_DIRS (or upload it with curl, see this tool's "
                            "description).") from None
        raise _fail(e) from None
    return dumps(_run_reply(r, dataset_id, clamp(limit)), _max_chars(2 * clamp(limit)))


@tool(WRITE)
async def deconvolution_check(
    dataset_id: DatasetId,
    celltype_column: CellType = None,
    donor_column: Donor = None,
    method: Method = "auto",
    cells_column: CellsColumn = None,
    cells_value: CellsValue = None,
    n_mixtures: Annotated[int | None, Field(ge=1, le=100, description=(
        "Random mixtures of each held-out donor's cells (default 50)."))] = None,
    seed: Annotated[int | None, Field(ge=0, description="Random seed (default 0).")] = None,
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The deconvolution self-check: each donor held out in turn, its pseudobulk and random
    mixtures of its cells deconvolved with the other donors as the reference and scored against
    the true shares (r, RMSE, bias; overall and per cell type, for each method). Reads the
    dataset, saves nothing but the result. A job (a few seconds per donor): returns job_id
    unless it ends within 20 s."""
    _busy(dataset_id, "deconvolution_check")
    d = await _get(f"{_ds(dataset_id)}/deconvolution/defaults")
    body = _body(celltype_column=celltype_column, donor_column=donor_column, method=method,
                 cells_column=cells_column, cells_value=cells_value, n_mixtures=n_mixtures, seed=seed)
    n = clamp(limit)

    def progress(event: str, data: Any) -> str | None:
        if event == "progress" and isinstance(data, dict) and data.get("total"):
            return f"{data.get('done')} of {data.get('total')} donors held out"
        return _line(event, data)

    def finish(job: jobs.Job) -> dict[str, Any]:
        return _check_reply(_result(job), dataset_id, n)

    job = jobs.new("deconvolution_check", dataset_id, f"{_ds(dataset_id)}/deconvolution/validate", body,
                   progress_line=progress, finish=finish)
    n_donors = d.get("n_donors") or 0
    return await _start(job, limit, {"n_donors": n_donors,
                                     "estimate_seconds": num((d.get("check_seconds_per_donor") or 0) * n_donors)})


@tool(READ)
async def get_deconvolution(
    dataset_id: DatasetId,
    kind: Annotated[Literal["run", "check"], Field(description=(
        "run: the last bulk deconvolution; check: the last self-check."))] = "run",
    limit: Limit = DEFAULT_LIMIT,
) -> str:
    """The last bulk deconvolution on this dataset (each sample's cell fractions, fit, warnings),
    or the last self-check's scores (kind='check'); the defaults a run would use when there is
    none yet."""
    path = f"{_ds(dataset_id)}/deconvolution" + ("/check" if kind == "check" else "")
    r = await _get(path, allow_empty=True)
    n = clamp(limit)
    if r is None:
        d = await _get(f"{_ds(dataset_id)}/deconvolution/defaults")
        return dumps({"dataset_id": dataset_id, "available": False,
                      "note": ("No self-check yet: deconvolution_check runs one." if kind == "check" else
                               "No deconvolution yet: deconvolution(path=...) runs one."),
                      "defaults": {k: v for k, v in d.items() if k != "reference_columns"}})
    reply = _check_reply(r, dataset_id, n) if kind == "check" else _run_reply(r, dataset_id, n)
    return dumps(reply, _max_chars(2 * n))
