"""Long runs as jobs: a tool starts one and returns its id at once; ``job_status``
waits for it (up to 50 s a call) and ``cancel_job`` stops it.

A job reads a streaming route (SSE) in a task, keeping the latest progress line
and the final event. Jobs live in this process's memory (one uvicorn worker):
after a restart their ids are gone, and the run they drove has stopped with the
backend as a browser's run does (a pipeline run saves nothing unless finished).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from scview.mcp import api, compact

KEEP = 50  # finished jobs kept for job_status
MAX_WAIT = 50.0


@dataclass
class Job:
    id: str
    kind: str
    dataset_id: str | None
    path: str
    body: dict[str, Any]
    progress_line: Callable[[str, Any], str | None]
    finish: Callable[[Job], Awaitable[dict[str, Any]] | dict[str, Any]]
    cancel_route: Callable[[Job], Awaitable[None]] | None = None
    # In place of the one stream: a coroutine that drives the job itself (several streams in
    # turn, or plain calls), handing each event to ``on_event`` as a stream's would be.
    runner: Callable[[Job, api.EventFn], Awaitable[None]] | None = None
    stage: str = ""  # which part a runner is in (for its cancel)
    # The reply size job_status gives its result: the starting tool's (a larger limit asks for more).
    max_chars: int = compact.MAX_CHARS
    brief: bool = False  # a read asked often (``quick_or_job`` with ``join``): kept only once its id was given
    edit: bool = False  # a save (``quick_or_job``): later edits of the dataset wait for it
    status: str = "running"  # running | complete | stopped | error | cancelled
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    progress: str = "starting"
    events: dict[str, Any] = field(default_factory=dict)  # the last data of each event type
    error: str | None = None
    result: dict[str, Any] | None = None
    disconnect: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    cancel_requested: bool = False

    def seconds(self) -> float:
        return round((self.ended or time.monotonic()) - self.started, 1)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"job_id": self.id, "kind": self.kind, "status": self.status,
                               "dataset_id": self.dataset_id, "seconds": self.seconds()}
        if self.status == "running":
            out["progress"] = self.progress
        if self.error:
            out["error"] = self.error
        if self.result is not None:
            out["result"] = self.result
        return out


_jobs: OrderedDict[str, Job] = OrderedDict()


def get(job_id: str) -> Job | None:
    return _jobs.get(job_id)


def running(kind: str | None = None) -> list[Job]:
    return [j for j in _jobs.values() if j.status == "running" and (kind is None or j.kind == kind)]


async def _drive(job: Job) -> None:
    async def on_event(event: str, data: Any) -> None:
        job.events[event] = data
        if event == "error":
            job.error = str(data.get("error") if isinstance(data, dict) else data)
        line = job.progress_line(event, data)
        if line:
            job.progress = line

    try:
        if job.runner is not None:
            await job.runner(job, on_event)
        else:
            await api.stream(job.path, job.body, on_event, job.disconnect)
        if job.error is None and job.cancel_requested:
            job.status = "cancelled"
        elif job.error is None and "cancelled" in job.events:
            job.status = "cancelled"
        elif job.error is not None:
            job.status = "cancelled" if job.cancel_requested else "error"
        else:
            out = job.finish(job)
            job.result = await out if asyncio.iscoroutine(out) else out
            if job.dataset_id is None and (job.result or {}).get("dataset_id"):
                job.dataset_id = job.result["dataset_id"]  # an import: the dataset it made
            status = (job.result or {}).get("status")
            # A pipeline run that stopped itself (nothing saved) is not "complete".
            job.status = status if status in ("cancelled", "stopped") else "complete"
    except api.RouteError as e:
        job.status, job.error = "error", e.detail
    except asyncio.CancelledError:
        job.status = "cancelled"
        raise
    except Exception as e:  # noqa: BLE001 — a job's failure is reported, never raised
        job.status, job.error = "error", str(e) or type(e).__name__
    finally:
        job.ended = time.monotonic()
        job.done.set()


def start(job: Job) -> Job:
    _jobs[job.id] = job
    job.task = asyncio.get_running_loop().create_task(_drive(job))
    kept = [k for k, j in _jobs.items() if not j.brief]
    finished = [k for k in kept if _jobs[k].status != "running"]
    for k in finished[: max(0, len(kept) - KEEP)]:
        _jobs.pop(k, None)
    return job


def new(kind: str, dataset_id: str | None, path: str, body: dict[str, Any], **kw: Any) -> Job:
    return start(Job(id=uuid.uuid4().hex[:12], kind=kind, dataset_id=dataset_id, path=path,
                     body=body, **kw))


async def wait(job: Job, seconds: float) -> None:
    seconds = max(0.0, min(MAX_WAIT, float(seconds)))
    if seconds and not job.done.is_set():
        try:
            await asyncio.wait_for(job.done.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass


# --- a call that may take minutes: answered at once when it is quick, else a job -------------

QUICK_SECONDS = 20.0  # a call that ends by then is answered as before it was a job
NEXT = "job_status(job_id, wait_seconds=50) until complete"


async def _runs_to_its_end(job: Job) -> None:
    job.cancel_requested = False  # it runs to its end: never reported as cancelled
    from mcp.server.mcpserver.exceptions import ToolError

    raise ToolError(f"A {job.kind} call cannot be stopped once it has started: it ends by itself (saving what it "
                    "saves). job_status(job_id) has its answer.")


def _reply_dict(reply: Any) -> dict[str, Any]:
    """A tool's reply as the job's result: a dict, or the tool's JSON text read back."""
    if isinstance(reply, dict):
        return reply
    import json

    try:
        out = json.loads(reply)
    except (TypeError, ValueError):
        return {"text": str(reply)}
    return out if isinstance(out, dict) else {"result": out}


async def quick_or_job(kind: str, dataset_id: str | None, reply: Callable[[], Awaitable[Any]],
                       max_chars: int = compact.MAX_CHARS, body: dict[str, Any] | None = None,
                       edit: bool = False, saves: bool | None = None, exclusive: bool | None = None,
                       join: bool | None = None) -> str:
    """Run ``reply()`` (the route calls and what the tool makes of them: a dict, or the tool's
    JSON text) as a job, in its own task: a client that goes away mid-call (a timeout, a closed
    tunnel) stops neither the work nor its answer. Ended within QUICK_SECONDS: the reply as the
    tool gave it before it was a job, its error as the tool's error. Still working: the job id;
    ``job_status`` gives the same reply as ``result``.

    The same call (kind, dataset and ``body``) is refused while it runs: an agent that lost the
    answer and asks again would start the same work twice. ``exclusive`` (default: not ``edit``):
    any call of the kind is refused while one runs on the dataset (work that replaces the same
    result). An edit (``edit`` True: a save) waits for the edits started before it on the dataset,
    so they land in the order they were asked, as one call after another did. ``saves`` (default:
    ``edit``): the work saves its result to the dataset, said in the job's note. ``join``
    (given at all: a read asked often, get_dataset): never refused, and a call answered in time
    leaves no job behind (KEEP of them would push out the results of real runs). True: the same
    call already running gives its answer; only while that one has read nothing an edit could
    have changed since (the dataset is still being opened)."""
    from mcp.server.mcpserver.exceptions import ToolError

    exclusive = (not edit) if exclusive is None else exclusive
    job = next((j for j in running(kind) if j.dataset_id == dataset_id and j.body == (body or {})), None) \
        if join else None
    if dataset_id is not None and join is None:
        for j in running(kind):
            if j.dataset_id == dataset_id and (exclusive or j.body == (body or {})):
                same = "" if exclusive else " with these arguments"
                raise ToolError(f"Job {j.id} ({kind}) is still running on this dataset{same}; wait for it with "
                                "job_status.")
    before = [j for j in running() if j.dataset_id == dataset_id and j.edit] if edit else []

    async def run(job: Job, on_event: api.EventFn) -> None:
        for j in before:
            job.progress = f"waiting for job {j.id} ({j.kind}) on this dataset to end"
            await j.done.wait()
        job.progress = "working"
        out = await reply()
        if isinstance(out, str):
            job.events["text"] = out  # answered within the wait: the tool's own text, as it was
        await on_event("result", _reply_dict(out))

    def finish(job: Job) -> dict[str, Any]:
        return job.events["result"]

    if job is None:
        job = new(kind, dataset_id, "", body or {}, progress_line=lambda _e, _d: None, finish=finish, runner=run,
                  cancel_route=_runs_to_its_end, max_chars=max_chars, edit=edit,
                  brief=join is not None)
    await wait(job, QUICK_SECONDS)
    if job.brief and job.status != "running":
        _jobs.pop(job.id, None)
    if job.status == "complete":
        text = job.events.get("text")
        return text if isinstance(text, str) else compact.dumps(job.result, max_chars)
    if job.status != "running":
        raise ToolError(job.error or f"The {kind} call ended without an answer.")
    job.brief = False  # its id is given out: kept as any job
    return compact.dumps({**job.summary(), "note": (
        f"Still working after {QUICK_SECONDS:.0f} s (a large dataset): it goes on"
        + (" and saves its result" if (edit if saves is None else saves) else "")
        + " whether or not you wait, and job_status gives its answer."),
        "next": NEXT}, max_chars)


async def cancel(job: Job) -> None:
    """Stop a running job: its route's cancel when it has one, else leave the stream
    (the route stops its work when its client goes, as for a closed tab)."""
    if job.status != "running":
        return
    job.cancel_requested = True
    if job.cancel_route is not None:
        try:
            await job.cancel_route(job)
            return
        except api.RouteError:
            pass  # nothing to cancel there (not started yet, or finished): leave the stream
    job.disconnect.set()
