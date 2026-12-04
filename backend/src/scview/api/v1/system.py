"""The backend's own state: its memory budget (``core/memory_budget.py``), its version
(``core/version_check.py``), and what is working on a dataset now (``dataset_activity``)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from scview.config import get_settings
from scview.core import version_check
from scview.core.dataset_manager import DatasetManager
from scview.core.memory_budget import hosted, read_budget, unclean_restart
from scview.dependencies import get_dataset_manager

router = APIRouter()


@router.get("/system/memory")
async def system_memory() -> dict:
    """How much memory scView may use (``limit_bytes``), uses now (``used_bytes``)
    and has left (``available_bytes``); ``limited`` when it is the container limit
    set by SCVIEW_MEMORY_GB rather than the machine's memory. ``unclean_restart``
    is set when the previous backend was killed, most often for running out of
    memory, and restarted. ``hosted``: a hosted site (DEPLOYMENT_MODE=public), whose users
    cannot change its memory: the UI's advice names the site admin, not .env."""
    return {**read_budget().to_dict(), "unclean_restart": unclean_restart(), "hosted": hosted()}


@router.get("/system/version")
async def system_version() -> dict:
    """This scView's ``version``; with UPDATE_CHECK on (the default), ``latest`` release on
    GitHub (asked at most once a day, null when it could not be read) and
    ``update_available`` + ``release_url`` when it is newer. ``check`` is "on" or "off"."""
    return await version_check.status(get_settings().UPDATE_CHECK)


@router.get("/datasets/{dataset_id}/activity")
async def dataset_activity(dataset_id: str, dm: DatasetManager = Depends(get_dataset_manager)) -> dict:
    """What holds this dataset now, so a page can say why its requests wait instead of showing
    spinners (QA round 10: 3.8 minutes of spinners during a large-mode run's save, the header
    saying "ready"). ``run``: the pipeline run working on it (``step``: the step it is on; null
    before the first and while it saves), or null; ``edit``: another change holds its edit lock
    (a label save, markers being computed, a result being saved); ``compute``: the long
    computations working on it that hold neither (``core/activity_registry.py``: copy number,
    the variable-gene check, ...), each ``{kind, label, started}``, earliest first, empty when
    none. Never opens or waits for the dataset."""
    from scview.core import activity_registry, processing
    from scview.core.obs_writes import is_locked

    control = processing.active_run(dataset_id)
    run = None
    if control is not None or dm.is_busy(dataset_id):
        step = control.current_step if control is not None else None
        run = {"step": step, "cancelling": bool(control is not None and control.cancelled)}
    return {"dataset_id": dataset_id, "run": run, "edit": run is None and is_locked(dataset_id),
            "compute": activity_registry.running(dataset_id)}
