"""How much memory the backend may use, and how much it uses now.

The start scripts write ``SCVIEW_MEMORY_GB`` to .env and docker-compose.yml turns
it into the container's memory limit, so a run that outgrows it stops scView,
not the computer (on Linux nothing else caps Docker or Podman). Inside the
container the limit is the cgroup's: ``memory.max`` (cgroup v2) or
``memory.limit_in_bytes`` (v1). Without one ("max", or v1's huge sentinel) the
budget is the memory of the machine the container sees, which under Docker
Desktop or Podman on Windows and macOS is their virtual machine.

"Used" leaves out the cgroup's inactive file cache, as ``docker stats`` does:
right after a large file is read its pages count in ``memory.current`` (1.3 GB of
3.3 GB after uploading Kang), but the kernel drops them before it would kill
anything. The sidebar gauge, the preflight note and the run watchdog all read
this one number, so they agree.

A backend that outgrows the limit is killed and restarted (``restart:
on-failure``), and its cgroup counters start again from zero, so the restart is
recognised by a run marker instead: written at startup and removed at a clean
shutdown. A marker left behind means the previous run was killed, unless the
computer restarted since (``mark_running``). Since v1.01 the marker is in
DATA_DIR (the data volume), not /tmp: /tmp survives a container restart but not
a recreate, and on a batch node each job has its own, so a server killed there
was never reported (QA round 13). A clean stop still removes it, so a recreate
or a new job after a clean stop reports nothing.

A stop signal (SIGTERM, SIGINT) writes ``stopping_at`` into the marker as it arrives
(``watch_stop_signals``, chained before uvicorn's own handler), and a marker that says so
is a stop, not a kill. Uvicorn reaches the lifespan shutdown that removes the marker only
once every open response ends: with a stream open (a run's progress, a co-pilot answer,
an MCP client's session stream) Docker's 10 s grace ran out first and its SIGKILL left
the marker, so a routine ``compose down`` read as an out-of-memory kill. The kernel's OOM
kill is a SIGKILL with no signal first, so it still leaves a marker without ``stopping_at``.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import signal
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

CGROUP = Path("/sys/fs/cgroup")
MEMINFO = Path("/proc/meminfo")
RUN_MARKER_NAME = ".scview-running"  # in DATA_DIR (``run_marker``)
LEGACY_RUN_MARKER = Path("/tmp/scview-running")  # before v1.01; read once, then removed
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
PROC_STAT = Path("/proc/stat")
# A marker from another boot whose run started this long after this machine booted came from
# another machine (a batch job on another node), not from before a restart of this one.
BOOT_SLACK_SECONDS = 60
# cgroup v1 reports "no limit" as a page-rounded 2^63 - 1.
_V1_UNLIMITED = 1 << 60


@dataclass
class MemoryBudget:
    limit_bytes: int | None  # what scView may use; None when unknown
    used_bytes: int | None  # without the reclaimable file cache
    limited: bool  # a container limit (SCVIEW_MEMORY_GB), not the machine's memory
    source: str  # "container limit" | "machine" | "unknown"
    cache_bytes: int = 0  # inactive file cache left out of used_bytes

    def to_dict(self) -> dict:
        d = asdict(self)
        d["available_bytes"] = (
            max(0, self.limit_bytes - self.used_bytes)
            if self.limit_bytes is not None and self.used_bytes is not None else None
        )
        return d


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _meminfo_kb(field: str, meminfo: Path) -> int | None:
    try:
        for line in meminfo.read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _process_rss() -> int | None:
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def own_peak_mb(status: Path = Path("/proc/self/status")) -> int:
    """This process's own memory high-water mark in MB (``VmHWM``), for a child process to
    report: ``VmHWM`` restarts at exec, while ``ru_maxrss`` keeps what the server held when it
    forked the child (every motif scan and chromVAR run reported the server's 9,122 MB)."""
    kb = _meminfo_kb("VmHWM", status)
    return round(kb / 1024) if kb is not None else 0


def _inactive_file(stat: Path, field: str) -> int:
    """A cgroup's inactive file cache (bytes), which the kernel reclaims first; 0 if unreadable."""
    try:
        for line in stat.read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == field:
                return int(value)
    except (OSError, ValueError):
        pass
    return 0


def read_budget(cgroup: Path = CGROUP, meminfo: Path = MEMINFO) -> MemoryBudget:
    """The backend's memory budget and current use (see the module docstring)."""
    if (cgroup / "memory.max").exists():  # cgroup v2
        limit = _read_int(cgroup / "memory.max")
        used = _read_int(cgroup / "memory.current")
        stat = (cgroup / "memory.stat", "inactive_file")
    else:  # cgroup v1, or none
        limit = _read_int(cgroup / "memory" / "memory.limit_in_bytes")
        used = _read_int(cgroup / "memory" / "memory.usage_in_bytes")
        stat = (cgroup / "memory" / "memory.stat", "total_inactive_file")
        if limit is not None and limit >= _V1_UNLIMITED:
            limit = None
    cache = 0
    if used is None:
        used = _process_rss()
    else:
        cache = min(used, _inactive_file(*stat))
        used -= cache
    if limit is not None:
        return MemoryBudget(limit, used, True, "container limit", cache)
    total_kb = _meminfo_kb("MemTotal", meminfo)
    if total_kb is not None:
        return MemoryBudget(total_kb * 1024, used, False, "machine", cache)
    return MemoryBudget(None, used, False, "unknown", cache)


def release_memory() -> None:
    """Give memory that dropped datasets or a finished run held back to the system.

    Python frees an evicted dataset only once nothing refers to it, and its arrays
    sit in reference cycles (an AnnData and its .raw), so they wait for the cycle
    collector; glibc then keeps freed memory instead of returning it. After a Kang
    run the process held 3.1 GB where a fresh load takes 1.25 GB; this brought it
    to 2.0 GB. The collection holds the GIL even in a worker thread (0.25 s after
    a Kang run), so call it once per run or load, not per request."""
    t = time.perf_counter()
    gc.collect()
    logger.info("Freed memory (garbage collection %.0f ms)", 1000 * (time.perf_counter() - t))
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


def settled_used() -> int | None:
    """What is used once freed memory is given back (``release_memory``): the floor a
    decision near its switch reads (``large_run.mode_rule``), not the moment's swing."""
    release_memory()
    return read_budget().used_bytes


_unclean_restart: dict | None = None
_marker: Path | None = None  # where mark_running wrote this run's marker


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def run_marker() -> Path:
    """The run marker's place: DATA_DIR, which outlives the container and the batch job."""
    from scview.config import get_settings

    return Path(get_settings().DATA_DIR) / RUN_MARKER_NAME


def _boot_time(stat: Path) -> float | None:
    """This machine's boot time (``btime`` of /proc/stat, seconds since the epoch)."""
    text = _read_text(stat) or ""
    for line in text.splitlines():
        if line.startswith("btime "):
            try:
                return float(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _epoch(iso: object) -> float | None:
    try:
        return datetime.fromisoformat(str(iso)).timestamp()
    except ValueError:
        return None


def _killed(prev: object, boot: str | None, stat: Path) -> bool:
    """The previous run left its marker without a clean stop, and the computer did not restart since:
    the same boot, or a run that started well after this machine booted (so on another machine:
    a batch job's earlier node). A marker from before this machine's boot is a restart."""
    if not isinstance(prev, dict) or prev.get("stopping_at"):
        return False  # stopped by a signal: a SIGKILL after it is the end of a stop's grace, not memory
    if prev.get("boot_id") == boot:
        return True
    booted, started = _boot_time(stat), _epoch(prev.get("started_at"))
    return booted is not None and started is not None and booted + BOOT_SLACK_SECONDS < started


def _write_marker(marker: Path, text: str) -> bool:
    try:
        marker.write_text(text)  # never creates DATA_DIR: a missing one means /tmp
        return True
    except OSError:
        return False


def mark_running(marker: Path | None = None, boot_id: Path = BOOT_ID, legacy: Path = LEGACY_RUN_MARKER,
                 stat: Path = PROC_STAT) -> dict | None:
    """Write the run marker; return (and keep for ``unclean_restart``) when the
    previous run ended without a clean shutdown, else None.
    A marker from another boot is a restarted computer, not a killed backend, unless that run
    started after this machine booted (another node of a batch system: ``_killed``).
    ``marker``: default DATA_DIR's (``run_marker``); /tmp when DATA_DIR cannot be written.
    The /tmp marker of an earlier version (``legacy``) is read when DATA_DIR has none."""
    global _unclean_restart, _marker
    marker = run_marker() if marker is None else marker
    prev = None
    for place in (marker, legacy):
        try:
            prev = json.loads(place.read_text())
            break
        except (OSError, ValueError):
            continue
    if marker != legacy:
        try:
            legacy.unlink(missing_ok=True)
        except OSError:
            pass
    boot = _read_text(boot_id)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _unclean_restart = (
        {"restarted_at": now, "previous_start": prev.get("started_at")}
        if _killed(prev, boot, stat) else None
    )
    text = json.dumps({"started_at": now, "boot_id": boot})
    _marker = marker if _write_marker(marker, text) else legacy if _write_marker(legacy, text) else None
    return _unclean_restart


def mark_stopped(marker: Path | None = None) -> None:
    """Clean shutdown: remove the run marker (the one ``mark_running`` wrote)."""
    marker = marker or _marker
    if marker is None:
        return
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass


def mark_stopping(marker: Path | None = None) -> None:
    """A stop was asked for (a signal): the marker says so, so a kill before the clean
    shutdown (Docker's SIGKILL at the end of its grace) is not taken for an out-of-memory kill."""
    marker = marker or _marker
    if marker is None:
        return
    try:
        rec = json.loads(marker.read_text())
    except (OSError, ValueError):
        rec = {}
    if not isinstance(rec, dict) or rec.get("stopping_at"):
        return
    rec["stopping_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_marker(marker, json.dumps(rec))


STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def watch_stop_signals() -> bool:
    """Record a stop signal in the run marker, then hand it to the handler that was there
    (uvicorn's, which starts the graceful shutdown). Call it at startup, after uvicorn
    installed its handlers (the app's lifespan). False when it could not (not the main
    thread: a test client's lifespan)."""
    try:
        for sig in STOP_SIGNALS:
            prev = signal.getsignal(sig)
            if getattr(prev, "_scview_stop", False):
                continue

            def handler(signum, frame, prev=prev):
                mark_stopping()
                if callable(prev):
                    prev(signum, frame)
                elif prev != signal.SIG_IGN:  # the default action: end the process
                    signal.signal(signum, signal.SIG_DFL)
                    signal.raise_signal(signum)

            handler._scview_stop = True
            signal.signal(sig, handler)
    except ValueError:  # signal only works in the main thread
        return False
    return True


def unclean_restart() -> dict | None:
    """Set when this backend started after the previous one was killed (see ``mark_running``)."""
    return _unclean_restart


# ---------------------------------------------------------------------------
# How to get more memory, in words: a local install vs a hosted site
# ---------------------------------------------------------------------------

LOCAL_RAISE = "Raise SCVIEW_MEMORY_GB in .env (then restart scView)"


def hosted() -> bool:
    """scView runs as a hosted site (``DEPLOYMENT_MODE=public``): its users cannot edit its
    .env or restart it, so memory advice sends them to the site admin."""
    try:
        from scview.config import get_settings

        return bool(get_settings().is_public)
    except Exception:  # noqa: BLE001 - settings unreadable: the local wording
        return False


def _gb_text(n: int) -> str:
    gb = n / 1024**3
    return f"{gb:.0f}" if gb >= 10 else f"{gb:.1f}"


def more_memory_advice(alternative: str = "", *, limit_bytes: int | None = None,
                       target_gb: int | None = None, service: str = "",
                       hosted_site: bool | None = None) -> str:
    """The ONE sentence on how to give scView more memory, ending in a full stop: on a hosted
    site (``hosted``) "Ask the site admin for more memory (this site has 6.0 GB)", else
    ``LOCAL_RAISE``. Every message a user sees that says how to get more memory comes from
    here (507s, preflight, a stopped run, the joint embedding, public import, R export).

    ``alternative``: what else would do (", or leave this step out"), without its "or".
    ``limit_bytes``: the limit to name (default: the budget's own). ``target_gb``: what the
    work needs in all, said on a hosted site (preflight says it locally in its own words).
    ``service``: another container ("the R converter"): the admin is asked for its memory.
    ``hosted_site``: the mode when the caller already knows it (default: ``hosted()``)."""
    tail = f", or {alternative}" if alternative else ""
    if not (hosted() if hosted_site is None else hosted_site):
        return f"{LOCAL_RAISE}{tail}."
    if limit_bytes is None:
        try:
            limit_bytes = read_budget().limit_bytes if not service else None
        except Exception:  # noqa: BLE001
            limit_bytes = None
    has = []
    if limit_bytes:
        has.append(f"{'it' if service else 'this site'} has {_gb_text(limit_bytes)} GB")
    if target_gb:
        has.append(f"this needs at least {target_gb} GB")
    who = f"to give {service} more memory" if service else "for more memory"
    return f"Ask the site admin {who}{' (' + '; '.join(has) + ')' if has else ''}{tail}."
