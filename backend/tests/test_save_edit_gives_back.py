"""``obs_writes.save_edit`` gives the save's freed memory back (gc + malloc_trim), also when the save fails.
QA round 12: label saves on a backed 709k-cell atlas each freed ~0.7 GB that glibc kept; 57 saves through
the server held 8 GB of 16."""

from __future__ import annotations

import pytest

from scview.core import memory_budget, obs_writes


class _Adaptor:
    is_large = False
    h5ad_path = "src.h5ad"


@pytest.mark.parametrize("fails", [False, True])
def test_save_edit_releases_memory_after_the_save(monkeypatch, fails):
    calls: list[str] = []

    def write(*_a, **_k):
        calls.append("write")
        if fails:
            raise OSError("disk full")

    monkeypatch.setattr(obs_writes, "write_derived", write)
    monkeypatch.setattr(memory_budget, "release_memory", lambda: calls.append("release"))
    if fails:
        with pytest.raises(OSError):
            obs_writes.save_edit(_Adaptor(), object(), "out.h5ad")
    else:
        obs_writes.save_edit(_Adaptor(), object(), "out.h5ad")
    assert calls == ["write", "release"]
