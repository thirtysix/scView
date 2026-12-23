"""Every stored result of a kind for the co-pilot, not only the newest.

Before v1.05 the co-pilot was given one composition test, one pseudobulk DE run and
one cytokine run: the newest of each. On a time course (QA round 14) a user asked
about a DE trend that existed as an older result, and the co-pilot answered that no
such result existed.

Each kind's module turns its stored results into ``Fact`` s, newest first, each with
its own tag (``result:<kind>:<first 8 characters of the result id>``, stable while the
result is kept). ``block`` lays them out within a fixed room:

- one index line per result (its tag, what it compared, when), at most ``MAX_LISTED``,
  and a line saying how many more there are;
- the full numbers for at most ``MAX_FULL``: the newest (or the kind's preferred one),
  then the results the question or the screen names (by their levels, groups, columns,
  method), then (``fill``) the next newest; the rest are listed only, with a line telling the
  model to name them by their tag and never guess their numbers.

A result computed before the data changed (``stale``, core/results_store.py) is listed
too, at most ``MAX_STALE`` per kind: its tag, what it compared and why it is out of date,
never its numbers (before v1.07 it was left out, and the co-pilot said no such result
existed). An older run of a comparison that was run again (``superseded``) is left out:
the newer run stands for it, also when the older one is pinned and stale. A run still in
memory is checked like a stored one, whether its entry is written yet or was dropped by the
store's size cap, and is not offered once its result is deleted (``read_entries``).

``claims.resolve_tag`` reads ``[result:<kind>:<id>]`` as that result and ``[result:<kind>]``
as all of the kind's, so the claims ledger checks either; ``claims.check_answer`` never
supports a number by a stale one.

``collect`` is the whole path for a kind whose results are read from the results store
(ligand-receptor and its comparison, Milo, neighbourhood DE, DE audit, cell-level DE, merge
check, count split, TF motifs, motifs in peaks, off-target): the module says how to describe
one result (``Described``) and calls ``remember_last`` when a run ends. ``line_block`` lays
out a kind whose results are one line each (off-target).
"""

from __future__ import annotations

import re
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from scview.core import results_store

MAX_FULL = 3  # results of one kind with their numbers in the context
MAX_LISTED = 12  # results of one kind with an index line
MAX_STALE = 5  # out-of-date results of one kind with a line
ID_CHARS = 8  # of the result id, in its tag
# A question about several results of a kind ("each of the two Milo runs", "every result"): the next newest
# are given with their numbers too, also for a kind kept short (``fill`` False)
_SEVERAL_RX = re.compile(
    r"\b(?:runs|results|checks|comparisons|analyses|clusterings|(?:each|both|all) of (?:them|those|these)|"
    r"(?:each|every|per) (?:[\w'-]+ ){0,2}(?:run|result|check|comparison|clustering|column|analysis))\b", re.I)
SCREEN_BONUS = 100  # the result on screen outranks any word match


@dataclass
class Fact:
    """One stored result, as the co-pilot gets it."""

    ref: str  # its citable tag
    title: str  # what was compared, one line
    detail: str  # the ChatSource detail: the head line's text
    lines: list[str] = field(default_factory=list)  # the numbers, after the head line
    terms: tuple[str, ...] = ()  # the words a question names it by (levels, groups, columns)
    when: float | None = None  # when it was computed (epoch seconds)
    result_id: str | None = None
    preferred: bool = False  # the kind's own first choice (composition: the newest tested run)
    stale: str | None = None  # why it no longer describes the data; its numbers are then never given
    # A column and its groups' own lines: given instead of ``lines`` while one is highlighted.
    by_group: tuple[str, dict[str, list[str]]] | None = None
    columns: tuple[str, ...] = ()  # the obs columns it reads: "leiden 3" names cluster 3

    def body(self, view_context: dict | None = None) -> list[str]:
        hl = (view_context or {}).get("highlighted")
        if self.by_group and isinstance(hl, dict) and hl.get("column") == self.by_group[0]:
            return self.by_group[1].get(str(hl.get("value")), self.lines)
        return self.lines


def tag(base: str, result_id: str | None) -> str:
    """``result:<kind>:<id8>``, or the kind's bare tag for a result not stored yet."""
    return f"{base}:{result_id[:ID_CHARS]}" if result_id else base


def stale_fact(base: str, entry: dict[str, Any], reason: str | None = None) -> Fact:
    """An out-of-date result from its results-store entry alone (its label names what was
    compared): nothing of the result itself is read."""
    title = entry.get("label") or "an earlier result"
    return Fact(ref=tag(base, entry["id"]), title=title, detail=title, when=entry.get("created_at"),
                result_id=entry["id"],
                stale=reason or entry.get("stale_reason") or "the data changed after this result")


def read_entries(adaptor: Any, kind: str, last_id: str | None = None, *, by_label: bool = False,
                 ) -> tuple[list[dict[str, Any]], bool]:
    """The kind's entries, newest first, each with ``rerun``: a newer run of the same
    comparison exists (its key; its label with ``by_label``); and whether the in-memory last
    run (``last_id``) may be offered: not when its result was deleted. A last run without a
    stored entry is led by its own entry when it is stale, so it is treated as any stale one."""
    did = results_store.dataset_id_of(adaptor)
    if not did:
        return [], True
    out = results_store.entries(did, kind, adaptor=adaptor)
    deleted = results_store.was_deleted(last_id)
    name = "label" if by_label else "key"
    seen = set()
    first = []
    if last_id and not deleted and all(e["id"] != last_id for e in out):
        e = results_store.unlisted(did, last_id, adaptor)
        if e is not None:
            seen.add(e[name])
            first = [{**e, "rerun": False}] if e.get("stale") else []
    for e in out:
        e["rerun"] = e.get(name) in seen
        seen.add(e.get(name))
    return first + out, not deleted


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "this session"


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", (text or "").lower())


def _names(term: str, text: str) -> bool:
    """Whether ``text`` (normalised, space-padded) names ``term``: the whole term as words,
    or every word of a several-word term in any order, a word of 4+ letters also with an
    ending ("Monocyte CD14" in "CD14 monocytes"); a short term only exactly ("V1", not "V10")."""
    if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text):
        return True
    words = term.split()
    return len(words) > 1 and all(
        re.search(rf"(?<![a-z0-9]){re.escape(w)}" + ("" if len(w) >= 4 else "(?![a-z0-9])"), text)
        for w in words)


def _names_short(term: str, columns: tuple[str, ...], text: str) -> bool:
    """Whether ``text`` names a one-character group ("3", "B"): only after "cluster", "group" or
    its column's name, alone or in a list ("clusters 1, 3 and 5", "group A vs B"). In its own
    case, so "is this cluster a doublet" does not name group "A"."""
    heads = "|".join(["clusters?", "groups?", *(re.escape(_norm(c).strip()) for c in columns)])
    unit = r"(?!\s+(?:donors?|samples?|cells?|genes?|replicates?|patients?|conditions?|markers?)\b)"
    return re.search(rf"(?<![a-z0-9])(?i:{heads})\s*[=:#]?\s*[\"']?"
                     rf"(?:{re.escape(term)}|\w{{1,3}}(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s*[&/+]\s*|\s+(?:and|or|vs\.?|versus)\s+)"
                     rf"\w{{1,3}})*?(?:\s*,\s*(?:and\s+|or\s+)?|\s*[&/+]\s*|\s+(?:and|or|vs\.?|versus)\s+){re.escape(term)}{unit})"
                     r"(?![A-Za-z0-9]|\.\d)", re.sub(r"[\s_\-]+", " ", text)) is not None


def score(fact: Fact, text: str) -> int:
    """How many of the fact's terms ``text`` names."""
    t = f" {_norm(text)} "
    n = sum(1 for term in {_norm(x).strip() for x in fact.terms if x} if len(term) >= 2 and _names(term, t))
    return n + sum(1 for term in {x.strip() for x in fact.terms if x}
                   if len(term) == 1 and _names_short(term, fact.columns, text or ""))


def _highlights(fact: Fact, view_context: dict | None) -> bool:
    """Whether the highlighted group is a one-character term of the fact (of its column, when
    the fact names its columns)."""
    hl = (view_context or {}).get("highlighted")
    if not isinstance(hl, dict) or len(value := str(hl.get("value") or "")) != 1:
        return False
    return value in fact.terms and (not fact.columns or hl.get("column") in fact.columns)


def _view_text(view_context: dict | None) -> str:
    vc = view_context or {}
    hl = vc.get("highlighted")
    parts = [str(vc.get("color_by") or "")]
    if isinstance(hl, dict):
        parts += [str(hl.get("column") or ""), str(hl.get("value") or "")]
    return " ".join(parts)


def _on_screen_id(view_context: dict | None) -> str | None:
    scr = (view_context or {}).get("on_screen")
    rid = scr.get("id") if isinstance(scr, dict) else None
    return str(rid) if rid else None


def choose(facts: list[Fact], query: str = "", view_context: dict | None = None,
           limit: int | None = None, fill: bool = True) -> list[int]:
    """The indices of the facts given in full: the preferred one (else the newest),
    then those the question, the highlighted group or the result on screen names, best
    first, then with ``fill`` the next newest; at most ``limit``, in the facts' order."""
    if not facts:
        return []
    limit = MAX_FULL if limit is None else limit
    first = next((i for i, f in enumerate(facts) if f.preferred), 0)
    screen = _on_screen_id(view_context)
    view = _view_text(view_context)
    ranked = []
    for i, f in enumerate(facts):
        s = score(f, query) * 2 + score(f, view) + _highlights(f, view_context)
        if screen and f.result_id and f.result_id == screen:
            s += SCREEN_BONUS
        ranked.append((-s, i))
    picked = [first]
    for neg, i in sorted(ranked):
        if len(picked) >= limit:
            break
        if neg < 0 and i not in picked:
            picked.append(i)
    for i in range(len(facts) if fill else 0):
        if len(picked) >= limit:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked)


Cite = tuple[str, str, str, bool]  # (ref, detail, evidence, stale): one result's ChatSource


def _stale_lines(facts: list[Fact]) -> tuple[list[str], list[Cite]]:
    """The lines for a kind's out-of-date results: a tag, a title and a reason each."""
    if not facts:
        return [], []
    lines, cites = [], []
    for f in facts[:MAX_STALE]:
        text = f"{f.title} ({_when(f.when)}): STALE, {f.stale}; numbers not given"
        lines.append(f"- [{f.ref}] {text}")
        cites.append((f.ref, f"{f.title} (stale: {f.stale})", text, True))
    if len(facts) > MAX_STALE:
        lines.append(f"- {len(facts) - MAX_STALE} older stale results of this kind are not listed.")
    lines.append("- A stale result was run, on data that changed since. If asked about it, say it exists, "
                 "by its tag, and that it must be re-run; never say there is no such result, and never give "
                 "its numbers, not even from earlier in the conversation.")
    return lines, cites


def block(heading: str, facts: list[Fact], query: str = "", view_context: dict | None = None,
          notes: list[str] | None = None, *, fill: bool = True) -> tuple[list[str], list[Cite]]:
    """The context lines for one kind's results and a ``(ref, detail, evidence, stale)`` per
    result for its ChatSource. One result: its numbers under ``heading``. Several: an
    index line each (newest first), then the numbers of the ones ``choose`` picks (without
    ``fill``, a shorter context: only the newest and those named or on screen, unless the
    question asks about several, ``_SEVERAL_RX``). Stale
    results come last, listed only, and are never among those ``choose`` picks from."""
    notes = notes or []
    old_lines, old_cites = _stale_lines([f for f in facts if f.stale])
    facts = [f for f in facts if not f.stale]
    if not facts:
        return ([f"\n## {heading}: no current result, only stale ones", *old_lines] if old_lines else []), old_cites
    if len(facts) == 1:
        f = facts[0]
        lines = [f"\n## {heading}", f"- {f.detail} [{f.ref}].", *f.body(view_context), *notes]
        return [*lines, *old_lines], [(f.ref, f.detail, "\n".join(lines[1:]), False), *old_cites]
    listed = facts[:MAX_LISTED]
    full = set(choose(listed, query, view_context, fill=fill or bool(_SEVERAL_RX.search(query or ""))))
    lines = [f"\n## {heading}: {len(facts)} results, newest first (cite each by its own tag)"]
    for i, f in enumerate(listed):
        shown = "numbers below" if i in full else "listed only, its numbers are not in this context"
        lines.append(f"- [{f.ref}] {f.title} ({_when(f.when)}): {shown}")
    if len(facts) > len(listed):
        lines.append(f"- {len(facts) - len(listed)} older results of this kind are not listed "
                     f"(at most {MAX_LISTED} are).")
    if len(full) < len(listed):
        lines.append(f"- Numbers are given for {len(full)} of the {len(listed)} listed: the newest and "
                     "those the question names. For another, say it exists by its tag and that the user "
                     "can ask about it by its levels or groups; never guess its numbers.")
    lines.extend(notes)
    out: list[Cite] = []
    for i, f in enumerate(listed):
        if i in full:
            body = [f"### [{f.ref}] {f.title}", f"- {f.detail} [{f.ref}].", *f.body(view_context)]
            lines.extend(body)
            out.append((f.ref, f.detail, "\n".join(body[1:]), False))
        else:
            out.append((f.ref, f.title, f"{f.title} ({_when(f.when)}); its numbers are not in the context",
                        False))
    return [*lines, *old_lines], [*out, *old_cites]


def line_block(heading: str, facts: list[Fact], query: str = "", view_context: dict | None = None,
               notes: list[str] | None = None, *, limit: int = 5) -> tuple[list[str], list[Cite]]:
    """``block`` for a kind whose results are one line each: the numbers stand in the index
    line itself, for the ``limit`` results ``choose`` picks; the others are listed only."""
    old_lines, old_cites = _stale_lines([f for f in facts if f.stale])
    facts = [f for f in facts if not f.stale]
    if not facts:
        return ([f"\n## {heading}: no current result, only stale ones", *old_lines] if old_lines else []), old_cites
    listed = facts[:MAX_LISTED]
    full = set(choose(listed, query, view_context, limit=limit))
    lines, cites = [f"\n## {heading}"], []
    for i, f in enumerate(listed):
        text = f.detail if i in full else f"{f.title}: listed only, its numbers are not in this context"
        lines.append(f"- {text} [{f.ref}]")
        cites.append((f.ref, f.detail if i in full else f.title, lines[-1], False))
    if len(facts) > len(listed):
        lines.append(f"- {len(facts) - len(listed)} older results of this kind are not listed "
                     f"(at most {MAX_LISTED} are).")
    return [*lines, *(notes or []), *old_lines], [*cites, *old_cites]


# ---------------------------------------------------------------------------
# A kind whose results are read from the results store
# ---------------------------------------------------------------------------


@dataclass
class Described:
    """One result as its module describes it, and what the data must still hold for it."""

    detail: str
    lines: list[str] = field(default_factory=list)
    terms: tuple[str, ...] = ()
    columns: tuple[str | None, ...] = ()  # obs columns it reads
    groups: tuple[str, frozenset[str]] | None = None  # a column and the groups it must still have
    n_cells: int | None = None  # the dataset's cells when it ran
    by_group: tuple[str, dict[str, list[str]]] | None = None  # see ``Fact``

    def fits(self, obs: pd.DataFrame | None) -> bool:
        if obs is None:
            return True
        if self.n_cells is not None and self.n_cells != len(obs):
            return False
        if any(c and c not in obs.columns for c in self.columns):
            return False
        return self.groups is None or self.groups[1] <= set(obs[self.groups[0]].dropna().astype(str))


@dataclass
class _Last:
    value: Any
    result_id: str | None  # None: not stored (the dataset is not one of the store's)
    label: str


_last: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # adaptor -> {kind: _Last}
# Stored results never change: described once, so a question does not read every stored
# Milo run again. Text only, never the results themselves.
_described: OrderedDict[str, Described] = OrderedDict()
_KEEP_DESCRIBED = 200
_lock = threading.Lock()


def remember_last(adaptor: Any, kind: str, value: Any, result_id: str | None, label: str) -> None:
    """The run that just ended, under its stored id: given to the co-pilot before the
    store's background write lands."""
    try:
        with _lock:
            _last.setdefault(adaptor, {})[kind] = _Last(value, result_id, label)
    except TypeError:  # not weak-referenceable (a test double)
        pass


def last_run_id(adaptor: Any, kind: str) -> str | None:
    """The stored id of the kind's remembered last run."""
    try:
        with _lock:
            last = (_last.get(adaptor) or {}).get(kind)
    except TypeError:
        return None
    return last.result_id if last is not None else None


def _describe(result_id: str | None, value: Any, describe: Callable[[Any], Described]) -> Described:
    d = describe(value)
    if result_id:
        with _lock:
            _described[result_id] = d
            while len(_described) > _KEEP_DESCRIBED:
                _described.popitem(last=False)
    return d


def collect(adaptor: Any, kind: str, base: str, describe: Callable[[Any], Described],
            obs: pd.DataFrame | None, *, by_label: bool = False,
            only: Callable[[dict[str, Any]], bool] | None = None, need_fingerprint: bool = False,
            title: Callable[[dict[str, Any]], str] | None = None) -> list[Fact]:
    """Every stored result of ``kind``, newest first, as facts tagged ``base``: the current
    ones described, the stale ones (also one whose columns, groups or cells are gone) by
    their label. Superseded ones are left out; ``by_label``: unless their label is not one
    of the newer results' (a kind whose key does not name the whole comparison). ``only``:
    the entries that are this fact's (cell-level DE shares its kind with pseudobulk DE).
    ``need_fingerprint``: a result stored without the data's fingerprint, whose staleness
    nobody can tell, is listed like a stale one. ``title``: an entry's title, when its stored
    label alone does not say what was compared."""
    try:
        with _lock:
            last = (_last.get(adaptor) or {}).get(kind)
    except TypeError:
        return []
    did = results_store.dataset_id_of(adaptor)
    entries, offer = read_entries(adaptor, kind, last.result_id if last else None, by_label=by_label)
    if not offer:
        last = None
    if only is not None:
        entries = [e for e in entries if only(e)]
    if title is not None:
        entries = [{**e, "label": title(e)} for e in entries]
    out: list[Fact] = []
    labels: set[str] = set()
    name = "label" if by_label else "key"
    pending = None  # what the last run compared (``name``), while its store entry is not there
    n_current = 0

    def fact(d: Described, label: str, rid: str | None, when: float | None) -> Fact:
        return Fact(ref=tag(base, rid), title=label, detail=d.detail, lines=d.lines, terms=d.terms,
                    when=when, result_id=rid, by_group=d.by_group,
                    columns=tuple(c for c in d.columns if c))

    if last is not None and all(e["id"] != last.result_id for e in entries):  # not written yet, or never
        d = _describe(last.result_id, last.value, describe)
        if d.fits(obs):
            out.append(fact(d, last.label, last.result_id, None))
            handed = results_store.unlisted(did, last.result_id) if did and last.result_id else None
            pending = last.label if by_label else (handed or {}).get("key")
            labels.add(last.label)
            n_current += 1
    for e in entries:
        label = e.get("label") or ""
        superseded = e.get("status") == "superseded" and (label in labels or not by_label)
        if superseded or (pending is not None and e.get(name) == pending) or (e.get("stale") and e["rerun"]):
            continue  # the same comparison was run again since
        labels.add(label)
        if e.get("stale"):
            out.append(stale_fact(base, e))
            continue
        if need_fingerprint and not e.get("fingerprint"):
            if not e["rerun"]:
                out.append(stale_fact(base, e, "it was stored without a record of the data it was computed on"))
            continue
        if n_current >= MAX_LISTED:  # counted by ``block``, never listed: not read
            out.append(Fact(ref=tag(base, e["id"]), title=label, detail=label, when=e.get("created_at"),
                            result_id=e["id"]))
            continue
        with _lock:
            d = _described.get(e["id"])
        if d is None:
            if last is not None and last.result_id == e["id"]:
                value = last.value
            else:
                value = results_store.recall(did, e["id"], kind)
            if value is None:  # unreadable, or dropped since
                continue
            d = _describe(e["id"], value, describe)
        if not d.fits(obs):
            if not e["rerun"]:
                out.append(stale_fact(base, e, "its columns, groups or cells changed after this result"))
            continue
        out.append(fact(d, label, e["id"], e.get("created_at")))
        n_current += 1
    return out
