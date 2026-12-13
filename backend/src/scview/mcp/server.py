"""scView's MCP server: an AI agent's tools, served at ``/mcp`` on the backend's own app.

Streamable HTTP (MCP SDK ``mcp`` 2.x, ``MCPServer``), mounted as one route on the
FastAPI app, so it shares the dataset cache, edit locks and memory budget with the
UI. ``McpEndpoint`` guards it before the SDK sees a request: 404 when
``MCP_ENABLED`` is off (default: on in private mode, off in public), the same
``ACCESS_TOKEN`` the ``/api`` routes take, and a Host / Origin check against DNS
rebinding (a web page in the user's browser must not reach a local scView's tools).
The SDK's own DNS-rebinding check is left off: this one is the one rule, the same
for every protocol version the SDK speaks.

The SDK's session manager runs inside the app's lifespan (``lifespan()``); a new one
each time, as one can run only once (tests start the app many times).
"""

from __future__ import annotations

import contextlib
import difflib
import hmac
import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit

from mcp.server.mcpserver import MCPServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ConfigDict, model_validator
from starlette.types import Receive, Scope, Send

from scview.mcp import (  # noqa: F401 - these register their tools
    api, bulk, checks, files, modalities, params, regulators, spatial, tools, trajectory,
)

INSTRUCTIONS = """\
scView: single-cell RNA-seq analysis running locally; these tools call the same routes as its browser UI.
- Start: list_datasets, get_dataset (columns, steps, storage: in memory/backed/large mode), assess_dataset; close_dataset
  drops one from memory (stays in the library). preflight before a big run. Long work is a job (run_pipeline, annotate_celltypist,
  milo, import_public_dataset, cnv, joint_embedding; others, label edits and scoring included, answer within 20 s or
  give a job_id): job_status(job_id, wait_seconds=50); cancel_job. A job goes on if your call is cut off.
- Conditions with donors: be donor-aware. differential_expression(method="pseudobulk") within a cell type,
  per_donor_expression, composition_test (donors as replicates), not cell-level p alone. Read the warnings.
- Cell types: annotate_celltypist (celltypist_models: your tissue's), marker_db_check, annotation_crosscheck; set_labels
  (a cluster's name, or donor AND day), rename_category (rename or merge), import_labels (a big table: upload it, then
  table_id), subset_dataset. Cluster checks: cluster_qc, count_split_check, merge_check, variable_gene_check; samples:
  sample_pseudobulk_qc, sex_check, library_concordance. Copy number: get_cnv, then cnv (reference_groups = normal cells).
- Regulation: tf_pathway_activity (PROGENy / CollecTRI per group or cell), tf_pathway_activity_de (from a DE result_id,
  reads no matrix), cytokine_response (CytoSig), tf_motif_candidates (promoter motifs of each group's markers).
  Bulk: deconvolution, deconvolution_check. coexpression. enrichment: a DE result_id (ORA or GSEA), genes or a group.
- plot returns a PNG (embedding, violin, dotplot, ATAC coverage). Spatial: plot(embedding="spatial"), spatial_autocorr,
  spatial_domains, nhood_enrichment, cooccurrence, spatial_niches, spot_composition; joint_embedding pools slides.
- Multiome (atac_status first): atac_fragment_qc, atac_lsi, wnn, atac_gene_activity, atac_differential, atac_links,
  atac_motif_enrichment, atac_chromvar. CRISPR: guide_assignment, mixscape. Hashing: hashing_demux, hashing_samples.
  CITE-seq: differential_expression / per_donor_expression with layer="protein"; wnn(modality="protein").
- Trajectory: paga(groupby), pseudotime(root_column + root_value, or root_cell; its warnings flag a wrong root), pseudotime_genes.
  Velocity: velocity (a job; order/root check the direction), get_velocity, velocity_direction; plot(overlay=...).
- The server cannot read your disk: upload a file (curl -F "file=@data.h5ad" http://127.0.0.1:8080/api/v1/datasets/upload);
  upload_instructions has folder and side-file recipes; import_server_path reads server paths when allowed.
- Results show in the browser UI too (http://127.0.0.1:3000). Tables come as the top rows with the total (limit <= 200).
"""

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]", "backend"}  # backend: nginx in compose


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("scview")
    except PackageNotFoundError:
        return ""


def build() -> MCPServer:
    server = MCPServer(name="scview", title="scView", instructions=INSTRUCTIONS, version=_version())
    for fn, hints in tools.TOOLS:
        server.add_tool(fn, annotations=hints, structured_output=False)
    _strict(server)
    return server


# Names an agent reaches for that a tool calls otherwise (QA round 10: one wasted call each),
# taken as the tool's own name when that is not given too. Per tool, and for every tool that
# has exactly one name of a family of names that mean the same column.
ALIASES: dict[str, dict[str, str]] = {
    "crosstab": {"column": "col", "row_column": "row", "col_column": "col"},
    "sex_check": {"sample_column": "column", "donor_column": "column", "sample_key": "column"},
}
SAME_NAMES = (
    {"sample_column", "sample_key", "replicate_key", "samples_column"},
    {"groupby", "group_by", "groupby_column"},
)


def resolve_names(tool: str, names: set[str], args: dict[str, Any]) -> dict[str, Any]:
    """``args`` with each alias renamed to the tool's own name; an unknown name otherwise
    is refused with the name meant and the tool's arguments (ValueError)."""
    out = dict(args)
    for given in [k for k in args if k not in names]:
        meant = ALIASES.get(tool, {}).get(given)
        if meant is None:
            family = next((f for f in SAME_NAMES if given in f), set())
            own = [n for n in family if n in names]
            meant = own[0] if len(own) == 1 else None
        if meant is not None and meant in names and meant not in out:
            out[meant] = out.pop(given)
            continue
        close = difflib.get_close_matches(given, sorted(names), n=1, cutoff=0.5)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise ValueError(f"Unknown argument '{given}' for {tool}.{hint} Its arguments: "
                         f"{', '.join(sorted(names))}.")
    return out


def _strict(server: MCPServer) -> None:
    """Every tool refuses arguments it does not have (``additionalProperties: false``):
    the SDK's argument models ignore unknown names, which would make a misspelt
    argument a call with its default. A refusal names the argument meant; the common
    other names of an argument (``ALIASES``, ``SAME_NAMES``) are taken as it. ``params``
    of the run tools gets the pipeline's own parameter schema (checked by the tool,
    with a hint)."""
    for t in server._tool_manager.list_tools():
        base = t.fn_metadata.arg_model
        names = {f.alias or n for n, f in base.model_fields.items()}

        def renamed(cls, data: Any, _tool: str = t.name, _names: set[str] = names) -> Any:
            return resolve_names(_tool, _names, data) if isinstance(data, dict) else data

        strict = type(base.__name__, (base,), {
            "model_config": ConfigDict(**{**base.model_config, "extra": "forbid"}),
            "__module__": base.__module__,
            "_names": model_validator(mode="before")(classmethod(renamed))})
        t.fn_metadata.arg_model = strict
        schema = strict.model_json_schema(by_alias=True)
        if t.name == "run_pipeline":
            pp = params.PipelineParamsInput.model_json_schema()
            schema["properties"]["params"] = {
                "anyOf": [{"type": "object", "properties": pp["properties"],
                           "additionalProperties": False}, {"type": "null"}],
                "default": None,
                "description": schema["properties"]["params"].get("description", ""),
            }
        t.parameters = schema


SERVER = build()


class _Holder:
    manager: StreamableHTTPSessionManager | None = None


def _origin_ok(origin: str, allowed: list[str]) -> bool:
    if origin.rstrip("/") in allowed:
        return True
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and (parts.hostname or "") in _LOCAL_HOSTS


def _hostname(netloc: str) -> str:
    try:
        return urlsplit("//" + netloc).hostname or ""  # "[::1]:8080" -> "::1"
    except ValueError:
        return ""


def _host_ok(host: str, allowed: list[str]) -> bool:
    name = _hostname(host)
    return name in _LOCAL_HOSTS or name in {urlsplit(o).hostname for o in allowed}


async def _reply(send: Send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class McpEndpoint:
    """The ``/mcp`` route: the guards, then the SDK's Streamable HTTP handler."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        settings = api.settings()
        if not settings.mcp_enabled:
            await _reply(send, 404, "Not Found")
            return
        headers = {k.decode().lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        allowed = settings.mcp_allowed_origins
        origin = headers.get("origin")
        if origin and not _origin_ok(origin, allowed):
            await _reply(send, 403, f"Origin '{origin}' is not allowed; add it to MCP_ALLOWED_ORIGINS.")
            return
        if not _host_ok(headers.get("host", ""), allowed):
            await _reply(send, 421, "Host not allowed; add the address to MCP_ALLOWED_ORIGINS.")
            return
        if settings.ACCESS_TOKEN:
            auth = headers.get("authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get("x-access-token", "")
            if not hmac.compare_digest(token.strip(), settings.ACCESS_TOKEN):
                await _reply(send, 401, "Missing or invalid access token.")
                return
        manager = _Holder.manager
        if manager is None:
            await _reply(send, 503, "The MCP server is starting; try again in a moment.")
            return
        await manager.handle_request(scope, receive, send)


@contextlib.asynccontextmanager
async def lifespan() -> AsyncIterator[None]:
    """Run a fresh session manager for the app's lifetime."""
    manager = StreamableHTTPSessionManager(
        app=SERVER._lowlevel_server,
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    async with manager.run():
        _Holder.manager = manager
        try:
            yield
        finally:
            _Holder.manager = None


def routes() -> list[Any]:
    from starlette.routing import Route

    endpoint = McpEndpoint()
    return [Route("/mcp", endpoint=endpoint, methods=["GET", "POST", "DELETE"]),
            Route("/mcp/", endpoint=endpoint, methods=["GET", "POST", "DELETE"])]
