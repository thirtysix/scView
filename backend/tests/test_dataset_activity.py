"""GET /datasets/{id}/activity: what holds a dataset, without opening or waiting for it (v0.92).

QA round 10: with a large-mode run saving, the Data Assessment page showed spinners for 3.8
minutes and the header said "ready"; its requests waited 227-235 s behind the run's edit.
"""

from __future__ import annotations

import asyncio

from scview.core import processing
from scview.core.obs_writes import dataset_lock
from scview.core.run_watchdog import RunControl

API = "/api/v1"


async def test_activity_names_the_run_and_its_step_and_an_edit(client, dataset_manager, monkeypatch):
    url = f"{API}/datasets/held/activity"
    r = await client.get(url)  # no such dataset: nothing holds it, and nothing is opened
    assert r.status_code == 200 and r.json() == {"dataset_id": "held", "run": None, "edit": False, "compute": []}

    dataset_manager.mark_busy("held")  # a run claimed it, before its first step
    assert (await client.get(url)).json()["run"] == {"step": None, "cancelling": False}
    control = RunControl()
    control.current_step = "clustering"
    monkeypatch.setitem(processing._runs, "held", control)
    assert (await client.get(url)).json()["run"] == {"step": "clustering", "cancelling": False}
    control.cancel()
    assert (await client.get(url)).json()["run"]["cancelling"] is True
    processing._runs.pop("held")
    dataset_manager.mark_idle("held")

    lock = dataset_lock("held")
    await lock.acquire()  # an edit: a label save, markers being computed, a CNV run
    try:
        body = (await client.get(url)).json()
        assert body["run"] is None and body["edit"] is True
    finally:
        lock.release()
    assert (await client.get(url)).json()["edit"] is False


async def test_activity_answers_while_the_dataset_is_held(client, dataset_manager):
    """The route never waits on the dataset (an open waits for a busy one up to 240 s)."""
    dataset_manager.mark_busy("held")
    try:
        r = await asyncio.wait_for(client.get(f"{API}/datasets/held/activity"), 2)
        assert r.json()["run"] is not None
    finally:
        dataset_manager.mark_idle("held")
