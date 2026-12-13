"""The backend's memory budget from cgroup v2 / v1 files, else the machine's memory."""

from __future__ import annotations

import json
import time
from pathlib import Path

from scview.core.memory_budget import mark_running, mark_stopped, read_budget, unclean_restart

GB = 1 << 30


def _meminfo(tmp: Path, total_kb: int = 16 * (1 << 20)) -> Path:
    p = tmp / "meminfo"
    p.write_text(f"MemTotal:       {total_kb} kB\nMemFree:        1000 kB\n")
    return p


def test_cgroup_v2_limit(tmp_path):
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text(f"{4 * GB}\n")
    (cg / "memory.current").write_text(f"{GB}\n")
    b = read_budget(cg, _meminfo(tmp_path)).to_dict()
    assert b == {"limit_bytes": 4 * GB, "used_bytes": GB, "limited": True,
                 "source": "container limit", "cache_bytes": 0, "available_bytes": 3 * GB}


def test_reclaimable_file_cache_is_not_counted_as_used(tmp_path):
    # After reading a big file its pages sit in memory.current; the kernel drops
    # them before it kills anything (docker stats leaves them out too).
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text(f"{6 * GB}\n")
    (cg / "memory.current").write_text(f"{3 * GB}\n")
    (cg / "memory.stat").write_text(f"anon {2 * GB}\nfile {GB}\ninactive_file {GB}\n")
    b = read_budget(cg, _meminfo(tmp_path))
    assert (b.used_bytes, b.cache_bytes, b.to_dict()["available_bytes"]) == (2 * GB, GB, 4 * GB)
    v1 = tmp_path / "v1"
    (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text(f"{6 * GB}\n")
    (v1 / "memory" / "memory.usage_in_bytes").write_text(f"{3 * GB}\n")
    (v1 / "memory" / "memory.stat").write_text(f"cache {GB}\ntotal_inactive_file {GB // 2}\n")
    assert read_budget(v1, _meminfo(tmp_path)).used_bytes == 3 * GB - GB // 2


def test_no_limit_falls_back_to_the_machine(tmp_path):
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "memory.max").write_text("max\n")
    (cg / "memory.current").write_text(f"{GB}\n")
    b = read_budget(cg, _meminfo(tmp_path))
    assert (b.limit_bytes, b.limited, b.source) == (16 * GB, False, "machine")


def test_cgroup_v1_and_its_unlimited_sentinel(tmp_path):
    cg = tmp_path / "cg"
    (cg / "memory").mkdir(parents=True)
    (cg / "memory" / "memory.limit_in_bytes").write_text(f"{2 * GB}\n")
    (cg / "memory" / "memory.usage_in_bytes").write_text(f"{GB}\n")
    assert read_budget(cg, _meminfo(tmp_path)).limit_bytes == 2 * GB
    (cg / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    assert read_budget(cg, _meminfo(tmp_path)).source == "machine"


def test_nothing_readable(tmp_path):
    b = read_budget(tmp_path / "none", tmp_path / "no-meminfo")
    assert b.limit_bytes is None and b.source == "unknown"
    assert b.to_dict()["available_bytes"] is None


async def test_endpoint(client):
    body = (await client.get("/api/v1/system/memory")).json()
    assert set(body) == {"limit_bytes", "used_bytes", "limited", "source", "cache_bytes", "available_bytes",
                         "unclean_restart", "hosted"}


def test_run_marker_recognises_a_killed_backend(tmp_path):
    marker, boot, legacy = tmp_path / "running", tmp_path / "boot_id", tmp_path / "legacy"
    stat = _stat(tmp_path, booted=time.time() + 3600)  # this machine booted after every run here
    boot.write_text("boot-a\n")
    assert mark_running(marker, boot, legacy, stat) is None  # first start
    assert mark_running(marker, boot, legacy, stat) is not None  # killed: no mark_stopped in between
    assert unclean_restart()["previous_start"]
    mark_stopped(marker)
    assert not marker.exists()
    assert mark_running(marker, boot, legacy, stat) is None  # clean shutdown before
    boot.write_text("boot-b\n")
    assert mark_running(marker, boot, legacy, stat) is None  # the computer restarted, not the backend


def _stat(tmp_path, booted: float):
    p = tmp_path / f"stat-{booted:.0f}"
    p.write_text(f"cpu  1 2 3\nbtime {booted:.0f}\nprocesses 9\n")
    return p


def test_run_marker_outlives_a_new_tmp(tmp_path):
    """QA round 13: on a batch node every job has its own /tmp, so a marker there never saw the kill.
    In DATA_DIR it does: the killed server's marker is read by the next one, whatever its /tmp."""
    data, boot = tmp_path / "data", tmp_path / "boot_id"
    data.mkdir()
    boot.write_text("boot-a\n")
    stat = _stat(tmp_path, booted=time.time() - 86400)
    first_tmp, second_tmp = tmp_path / "tmp1", tmp_path / "tmp2"
    first_tmp.mkdir()
    second_tmp.mkdir()
    marker = data / ".scview-running"
    assert mark_running(marker, boot, first_tmp / "scview-running", stat) is None
    # killed: no mark_stopped; the next server has a fresh /tmp
    assert mark_running(marker, boot, second_tmp / "scview-running", stat) is not None
    mark_stopped()
    assert not marker.exists()
    assert mark_running(marker, boot, second_tmp / "scview-running", stat) is None  # after a clean stop


def test_run_marker_another_node_vs_a_reboot(tmp_path):
    """Another boot id is a restarted computer only when that computer booted after the killed run started;
    a run that started well after this machine booted ran on another machine (a batch job's earlier node)."""
    marker, boot, legacy = tmp_path / "running", tmp_path / "boot_id", tmp_path / "legacy"
    boot.write_text("node-1\n")
    mark_running(marker, boot, legacy, _stat(tmp_path, booted=time.time() - 86400))
    boot.write_text("node-2\n")
    # node 2 has been up for a day: the previous run (started a moment ago) was on node 1, and was killed
    assert mark_running(marker, boot, legacy, _stat(tmp_path, booted=time.time() - 86400)) is not None
    boot.write_text("node-1-rebooted\n")
    # this machine booted after the previous run started: a reboot, not a kill
    assert mark_running(marker, boot, legacy, _stat(tmp_path, booted=time.time() + 5)) is None
    # no boot time to read: another boot id stays a restart, as before
    boot.write_text("node-3\n")
    assert mark_running(marker, boot, legacy, tmp_path / "no-stat") is None


def test_run_marker_reads_the_old_tmp_marker_once(tmp_path):
    """A server killed under an earlier version left /tmp/scview-running: the first start of this version
    reads it, removes it and writes its own marker in DATA_DIR."""
    data, boot, legacy = tmp_path / "data", tmp_path / "boot_id", tmp_path / "scview-running"
    data.mkdir()
    boot.write_text("boot-a\n")
    legacy.write_text(json.dumps({"started_at": "2026-12-01T10:00:00+00:00", "boot_id": "boot-a"}))
    stat = _stat(tmp_path, booted=0)
    got = mark_running(data / ".scview-running", boot, legacy, stat)
    assert got is not None and got["previous_start"] == "2026-12-01T10:00:00+00:00"
    assert not legacy.exists() and (data / ".scview-running").exists()


def test_run_marker_default_place_is_data_dir(tmp_path, monkeypatch):
    from scview.config import get_settings

    data, boot, legacy = tmp_path / "data", tmp_path / "boot_id", tmp_path / "legacy"
    data.mkdir()
    boot.write_text("boot-a\n")
    monkeypatch.setenv("DATA_DIR", str(data))
    get_settings.cache_clear()
    try:
        mark_running(None, boot, legacy, _stat(tmp_path, booted=0))
        assert (data / ".scview-running").exists() and not legacy.exists()
        mark_stopped()
        assert not (data / ".scview-running").exists()
        # DATA_DIR that cannot be written (missing here): the marker goes to /tmp, and is removed from there
        monkeypatch.setenv("DATA_DIR", str(tmp_path / "missing"))
        get_settings.cache_clear()
        mark_running(None, boot, legacy, _stat(tmp_path, booted=0))
        assert legacy.exists()
        mark_stopped()
        assert not legacy.exists()
    finally:
        get_settings.cache_clear()


def test_own_peak_is_the_child_s_not_the_forking_parent_s(tmp_path):
    """A child's peak_mb (motif scan, chromVAR) is its own VmHWM: ru_maxrss carries the
    server's high-water mark across fork + exec (every child reported the server's 9,122 MB)."""
    import resource
    import subprocess
    import sys

    from scview.core.memory_budget import own_peak_mb

    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmPeak:\t 900000 kB\nVmHWM:\t  204800 kB\nVmRSS:\t 1000 kB\n")
    assert own_peak_mb(status) == 200
    assert own_peak_mb(tmp_path / "missing") == 0

    block = bytearray(300 * 1024**2)  # the parent's high-water mark rises by 300 MB
    block[::4096] = b"x" * len(block[::4096])
    code = "from scview.core.memory_budget import own_peak_mb; print(own_peak_mb())"
    own = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    del block
    assert 0 < own < 250 <= parent


# A real uvicorn server with the app's marker calls and one endpoint that streams until the client goes
_STREAM_SERVER = """
import asyncio, contextlib, sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, StreamingResponse

from scview.core import memory_budget as mb

marker, boot, port = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])


@contextlib.asynccontextmanager
async def lifespan(app):
    mb.mark_running(marker, boot, marker.with_name("legacy"), marker.with_name("stat"))
    mb.watch_stop_signals()
    yield
    mb.mark_stopped()


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
def ping():
    return PlainTextResponse("ok")


@app.get("/stream")
async def stream():
    async def beats():
        while True:
            yield ": keep-alive\\n\\n"
            await asyncio.sleep(0.2)
    return StreamingResponse(beats(), media_type="text/event-stream")


uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
"""


def _serve(tmp_path):
    import os
    import signal  # noqa: F401 - used by callers through the process
    import socket
    import subprocess
    import sys
    import urllib.request

    marker, boot = tmp_path / "running", tmp_path / "boot_id"
    boot.write_text("boot-a\n")
    _stat(tmp_path, booted=time.time() + 3600).rename(tmp_path / "stat")
    script = tmp_path / "server.py"
    script.write_text(_STREAM_SERVER)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    proc = subprocess.Popen([sys.executable, str(script), str(marker), str(boot), str(port)], env=env)
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=1).read()
            break
        except OSError:
            if proc.poll() is not None:
                raise AssertionError("test server did not start") from None
            time.sleep(0.1)
    return proc, port, marker, boot


def _open_stream(port):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/stream")
    res = conn.getresponse()
    assert res.status == 200 and res.read1(64)  # the stream is open
    return conn


def test_a_stop_with_a_stream_open_is_no_oom_kill(tmp_path):
    """Review of v1.01: uvicorn reaches the lifespan shutdown (which removes the marker) only once every
    response ends, so with a stream open Docker's SIGKILL at the end of its 10 s grace left the marker and
    the next start said scView had run out of memory. A stop signal now marks the stop at once."""
    import signal

    proc, port, marker, boot = _serve(tmp_path)
    conn = _open_stream(port)
    try:
        proc.send_signal(signal.SIGTERM)
        time.sleep(1.5)
        assert proc.poll() is None  # uvicorn waits for the stream: the grace would run out
        proc.kill()  # Docker's SIGKILL
        proc.wait(10)
    finally:
        conn.close()
        if proc.poll() is None:
            proc.kill()
    assert json.loads(marker.read_text())["stopping_at"]
    assert mark_running(marker, boot, tmp_path / "legacy", tmp_path / "stat") is None


def test_a_kill_with_no_stop_signal_is_still_reported(tmp_path):
    """The kernel's out-of-memory kill is a SIGKILL with no signal before it."""
    proc, port, marker, boot = _serve(tmp_path)
    conn = _open_stream(port)
    try:
        proc.kill()
        proc.wait(10)
    finally:
        conn.close()
    assert "stopping_at" not in json.loads(marker.read_text())
    assert mark_running(marker, boot, tmp_path / "legacy", tmp_path / "stat") is not None


def test_a_stop_signal_with_nothing_open_ends_cleanly(tmp_path):
    import signal

    proc, port, marker, boot = _serve(tmp_path)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(15) is not None
    assert not marker.exists()  # the lifespan shutdown ran: removed, as before


def test_watch_stop_signals_chains_once_and_off_the_main_thread_says_so(tmp_path, monkeypatch):
    import signal
    import threading

    from scview.core import memory_budget as mb

    seen = []
    old = {s: signal.getsignal(s) for s in mb.STOP_SIGNALS}
    try:
        signal.signal(signal.SIGTERM, lambda s, f: seen.append(s))
        marker = tmp_path / "running"
        marker.write_text(json.dumps({"started_at": "2026-12-13T10:00:00+00:00", "boot_id": "b"}))
        monkeypatch.setattr(mb, "_marker", marker)
        assert mb.watch_stop_signals() and mb.watch_stop_signals()
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert seen == [signal.SIGTERM]  # handed on, once: the second call did not wrap the first
        assert json.loads(marker.read_text())["stopping_at"]
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        out = []
        t = threading.Thread(target=lambda: out.append(mb.watch_stop_signals()))
        t.start()
        t.join()
        assert out == [False]
    finally:
        for s, h in old.items():
            signal.signal(s, h)
