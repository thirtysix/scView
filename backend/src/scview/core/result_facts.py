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
  method), then the next newest; the rest are listed only, with a line telling the
  model to name them by their tag and never guess their numbers.

``claims.resolve_tag`` reads ``[result:<kind>:<id>]`` as that result and ``[result:<kind>]``
as all of the kind's, so the claims ledger checks either.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

MAX_FULL = 3  # results of one kind with their numbers in the context
MAX_LISTED = 12  # results of one kind with an index line
ID_CHARS = 8  # of the result id, in its tag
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


def tag(base: str, result_id: str | None) -> str:
    """``result:<kind>:<id8>``, or the kind's bare tag for a result not stored yet."""
    return f"{base}:{result_id[:ID_CHARS]}" if result_id else base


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


def score(fact: Fact, text: str) -> int:
    """How many of the fact's terms ``text`` names."""
    t = f" {_norm(text)} "
    return sum(1 for term in {_norm(x).strip() for x in fact.terms if x} if len(term) >= 2 and _names(term, t))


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
           limit: int | None = None) -> list[int]:
    """The indices of the facts given in full: the preferred one (else the newest),
    then those the question, the highlighted group or the result on screen names, best
    first, then the next newest; at most ``limit``, in the facts' order."""
    if not facts:
        return []
    limit = MAX_FULL if limit is None else limit
    first = next((i for i, f in enumerate(facts) if f.preferred), 0)
    screen = _on_screen_id(view_context)
    view = _view_text(view_context)
    ranked = []
    for i, f in enumerate(facts):
        s = score(f, query) * 2 + score(f, view)
        if screen and f.result_id and f.result_id == screen:
            s += SCREEN_BONUS
        ranked.append((-s, i))
    picked = [first]
    for neg, i in sorted(ranked):
        if len(picked) >= limit:
            break
        if neg < 0 and i not in picked:
            picked.append(i)
    for i in range(len(facts)):
        if len(picked) >= limit:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked)


def block(heading: str, facts: list[Fact], query: str = "", view_context: dict | None = None,
          notes: list[str] | None = None) -> tuple[list[str], list[tuple[str, str, str]]]:
    """The context lines for one kind's results and a ``(ref, detail, evidence)`` per
    result for its ChatSource. One result: its numbers under ``heading``. Several: an
    index line each (newest first), then the numbers of the ones ``choose`` picks."""
    if not facts:
        return [], []
    notes = notes or []
    if len(facts) == 1:
        f = facts[0]
        lines = [f"\n## {heading}", f"- {f.detail} [{f.ref}].", *f.lines, *notes]
        return lines, [(f.ref, f.detail, "\n".join(lines[1:]))]
    listed = facts[:MAX_LISTED]
    full = set(choose(listed, query, view_context))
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
    out: list[tuple[str, str, str]] = []
    for i, f in enumerate(listed):
        if i in full:
            body = [f"### [{f.ref}] {f.title}", f"- {f.detail} [{f.ref}].", *f.lines]
            lines.extend(body)
            out.append((f.ref, f.detail, "\n".join(body[1:])))
        else:
            out.append((f.ref, f.title, f"{f.title} ({_when(f.when)}); its numbers are not in the context"))
    return lines, out
