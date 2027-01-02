"""Messages that arrive while a stream is sending earlier ones are sent too, not counted as sent."""

from __future__ import annotations

import re
from pathlib import Path

import scview
from scview.core import atac_motifs as am
from tests.test_atac_api import _register_multiome
from tests.test_atac_motifs_api import _scan


class _Late(list):
    """A build's events; one more arrives right after the stream has read them."""

    late = {"stage": "scan"}

    def __getitem__(self, k):
        out = list.__getitem__(self, k)
        if isinstance(k, slice) and self.late is not None:
            self.append(self.late)
            self.late = None
        return out


class _Build:
    cancelled, error = False, None

    def __init__(self):
        self.events, self._reads = _Late([{"stage": "read"}]), 0

    @property
    def done(self) -> bool:
        self._reads += 1
        return self._reads > 1


async def test_a_progress_message_during_the_sending_is_sent(client, dataset_manager, monkeypatch):
    did, *_ = _register_multiome(dataset_manager)
    monkeypatch.setattr(am, "start_build", lambda *a, on_end=None, **k: (on_end and on_end(), _Build())[1])
    events = await _scan(client, did)
    assert [d["stage"] for e, d in events if e == "progress"] == ["read", "scan"]


def test_no_stream_takes_the_length_after_sending_for_what_it_sent():
    api = Path(scview.__file__).parent / "api"
    bad = [p.name for p in api.rglob("*.py") if re.search(r"\bsent = len\(\w+\.events\)", p.read_text())]
    assert not bad, f"count each message as it is sent (sent += 1): {bad}"
