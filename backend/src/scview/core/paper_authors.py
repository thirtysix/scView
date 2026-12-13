"""Authors, title, journal and year of the papers behind CELLxGENE Discover's collections,
from Crossref, so the Discover search finds a dataset by an author's name (v1.02).

Discover's own record names no authors: ``collection_doi_label`` is often a consortium
("CITIID-NIHR COVID-19 BioResource Collaboration et al. (2021) Nat Med" for Stephenson 2021)
and ``citation`` is Discover's own text. Crossref's REST API has every author of a DOI it
registered. scView asks it for the collection DOIs of the listing only: nothing a user types,
no dataset and no machine detail is sent.

- **Few requests.** One list query per 50 DOIs (``GET /works?filter=doi:A,doi:B,...`` with
  ``select``), as Crossref's tips ask ("fewer, larger-scope requests"): the 395 DOIs of the
  2,306-dataset listing (2026-12-13) take 8 requests. One request at a time, spaced by the
  rate Crossref reports (``x-rate-limit-limit`` / ``x-rate-limit-interval``: 1 a second in the
  public list pool); a 429 waits its ``Retry-After`` (at most ``MAX_RETRY_AFTER``) and is
  retried ``RETRIES_429`` times; any other failure ends the batch, and the next search tries
  again after ``RETRY_AFTER_FAILURE``.
- **When.** A search of the listing starts a background batch for the DOIs not on disk yet
  (``ensure``); the search itself never waits. Opening the import panel runs a search, so the
  batch (about 10 s) is usually done before a name is typed. The import path (``find``, the
  download) never asks Crossref.
- **Cache.** One table, ``DATA_DIR/public_import/crossref_works.json``. A DOI's entry is never
  fetched again (published author lists do not change); a DOI Crossref does not have (a
  DataCite DOI) is asked again after ``MISSING_TTL``. Delete the file to fetch everything again.
- **Off.** ``CROSSREF_LOOKUP=false``; and ``PUBLIC_IMPORT_LOCAL_DIR`` (zero-network batch
  nodes) never asks: a table copied into DATA_DIR is still read. Hosted (``DEPLOYMENT_MODE=
  public``) sites do the lookup when public import is on there: only Discover's DOIs leave the
  server, once per DOI per server, and no request a user makes can repeat it.
- **Polite pool.** ``CROSSREF_MAILTO`` (empty by default) is sent as Crossref's ``mailto``
  parameter when an admin sets it. The User-Agent names scView and its repository.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

API = "https://api.crossref.org/works"
REPO_URL = "https://github.com/thirtysix/scView"
CACHE_FILE = "crossref_works.json"
BATCH = 50  # DOIs per list query (a URL under 2 kB)
SELECT = "DOI,author,title,container-title,short-container-title,issued"
TIMEOUT = httpx.Timeout(30.0, connect=10.0)
RETRIES_429 = 3
MAX_RETRY_AFTER = 60.0
DEFAULT_SPACING = 1.0  # seconds between requests when Crossref reports no rate
RETRY_AFTER_FAILURE = 300.0
MISSING_TTL = 30 * 24 * 3600.0
MAX_AUTHORS = 500  # per paper kept (consortium papers list thousands)

# Discover's DOIs are plain "10.x/y"; one holding a comma cannot go in a filter list.
_DOI = re.compile(r"^10\.\d{4,9}/[^\s,]+$")


def user_agent() -> str:
    from scview.core.version_check import current_version

    return f"scView/{current_version()} ({REPO_URL}; Discover author search)"


def new_client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False, headers={"User-Agent": user_agent()})


def fold(text: str) -> str:
    """Lower case without accents, typographic hyphens as "-": "Göttgens" -> "gottgens"."""
    norm = unicodedata.normalize("NFKD", (text or "").replace("\u2010", "-").replace("\u2011", "-"))
    return "".join(c for c in norm if not unicodedata.combining(c)).lower()


def clean_title(title: str) -> str:
    """A Crossref title without its markup and line breaks ("<i>IDH</i>\n ‐Associated")."""
    return " ".join(re.sub(r"<[^>]+>", "", title or "").split())


def initials(given: str) -> str:
    """"Emily" -> "E", "Jean-Pierre" -> "JP", "M. A." -> "MA"."""
    return "".join(p[0] for p in re.split(r"[\s.\-]+", given or "") if p).upper()


def _name(a: list[str]) -> str:
    family, given = a[0], a[1] if len(a) > 1 else ""
    return f"{family} {initials(given)}".strip()


def _first(v: Any) -> str:
    if isinstance(v, list):
        return str(v[0]) if v else ""
    return v if isinstance(v, str) else ""


def slim_work(item: dict) -> dict:
    """The fields kept for one Crossref work: authors as [family, given] (people) and names
    (consortia), title, journal (short name first), year."""
    people: list[list[str]] = []
    groups: list[str] = []
    for a in item.get("author") or []:
        if not isinstance(a, dict):
            continue
        if a.get("family"):
            people.append([str(a["family"]), str(a.get("given") or "")])
        elif a.get("name"):
            groups.append(str(a["name"]))
    year = None
    parts = (item.get("issued") or {}).get("date-parts") or []
    if parts and parts[0] and isinstance(parts[0][0], int):
        year = parts[0][0]
    if len(people) > MAX_AUTHORS:  # the last author stays: shown as "last"
        kept = people[:MAX_AUTHORS - 1] + people[-1:]
    else:
        kept = people
    work = {"authors": kept, "n_authors": len(people), "groups": groups[:20],
            "title": clean_title(_first(item.get("title"))),
            "journal": _first(item.get("short-container-title")) or _first(item.get("container-title")),
            "year": year}
    work["text"] = search_text(work)
    return work


def search_text(work: dict) -> str:
    """Author names (family, given; consortia) and title, folded, as the search reads them."""
    names = [" ".join(a[:2]) for a in work.get("authors") or []]
    return fold(" ".join([*names, *(work.get("groups") or []), work.get("title") or ""]))


def short_authors(work: dict) -> str:
    """"Stephenson E", "Stephenson E, Haniffa M", or "Stephenson E et al. (last: Haniffa M)";
    a consortium name when no person is listed."""
    people = work.get("authors") or []
    if not people:
        return (work.get("groups") or [""])[0]
    if len(people) == 1:
        return _name(people[0])
    if len(people) == 2:
        return f"{_name(people[0])}, {_name(people[1])}"
    return f"{_name(people[0])} et al. (last: {_name(people[-1])})"


def paper_line(work: dict) -> str:
    """Authors, journal and year in one line: "Stephenson E et al. (last: Haniffa M), Nat Med 2021"."""
    tail = " ".join(str(x) for x in (work.get("journal"), work.get("year")) if x)
    who = short_authors(work)
    return f"{who}, {tail}" if who and tail else who or tail


@dataclass
class Status:
    state: str  # ready | fetching | failed | off | offline
    n_papers: int
    n_known: int
    reason: str = ""

    def note(self) -> str | None:
        """One sentence for a search reply when author names are not (all) searched; None when they are."""
        if self.state == "ready" or self.n_papers == 0:
            return None
        if self.state == "off":
            return "Author names are not searched: the Crossref lookup is off on this server (CROSSREF_LOOKUP)."
        if self.state == "offline" and not self.n_known:
            return ("Author names are not searched: this server makes no network requests for public "
                    "datasets (PUBLIC_IMPORT_LOCAL_DIR).")
        if self.state == "offline":
            return (f"Author names are searched for {self.n_known} of {self.n_papers} papers (fetched earlier); "
                    "this server makes no network requests for public datasets (PUBLIC_IMPORT_LOCAL_DIR).")
        if self.state == "fetching":
            return (f"Author names are being fetched from Crossref ({self.n_known} of {self.n_papers} papers so "
                    "far): search again in a few seconds to include them.")
        return (f"Author search is not available just now: Crossref could not be reached ({self.reason}); "
                f"names are searched for {self.n_known} of {self.n_papers} papers, the other fields for all.")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AuthorStore:
    """The Crossref table on disk, and the one background batch that fills it."""

    def __init__(self, data_dir: str | Path, client_factory: Callable[[], httpx.Client] | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.path = Path(data_dir) / "public_import" / CACHE_FILE
        self._client_factory = client_factory
        self._sleep = sleep
        self._lock = threading.Lock()
        self._works: dict[str, dict] | None = None
        self._thread: threading.Thread | None = None
        self._failed_at: float | None = None
        self._reason = ""
        self.requests = 0  # Crossref requests made (for tests and measurements)

    # -- the table ----------------------------------------------------------
    def _load(self) -> dict[str, dict]:
        if self._works is None:
            try:
                data = json.loads(self.path.read_text())
                self._works = {str(k): v for k, v in (data.get("works") or {}).items() if isinstance(v, dict)}
            except (OSError, ValueError, AttributeError):
                self._works = {}
        return self._works

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps({"source": API, "works": self._works}))
        part.replace(self.path)

    def works(self) -> dict[str, dict]:
        """DOI (lower case) -> work, for the DOIs Crossref has (a copy; never blocks on a batch)."""
        with self._lock:
            return {k: v for k, v in self._load().items() if not v.get("missing")}

    def _wanted(self, dois: Iterable[str]) -> list[str]:
        now = time.time()
        works = self._load()
        out = []
        for d in dict.fromkeys(str(x).strip().lower() for x in dois if x):
            w = works.get(d)
            if w is None or (w.get("missing") and now - float(w.get("checked", 0)) > MISSING_TTL):
                if _DOI.match(d):
                    out.append(d)
        return out

    # -- the batch ----------------------------------------------------------
    def ensure(self, dois: Iterable[str], allowed: bool, offline: bool, wait: bool = False) -> Status:
        """Start a background batch for the DOIs not on disk (unless one runs, it is off or offline,
        or the last one failed under ``RETRY_AFTER_FAILURE`` ago); the status of ``dois`` now."""
        dois = list(dict.fromkeys(str(x).strip().lower() for x in dois if x))
        with self._lock:
            known = {k for k, v in self._load().items() if not v.get("missing")}
            n_known = sum(1 for d in dois if d in known)
            if not allowed:
                return Status("off", len(dois), n_known)
            if offline:
                return Status("offline", len(dois), n_known)
            todo = self._wanted(dois)
            running = self._thread is not None and self._thread.is_alive()
            if not todo and not running:
                return Status("ready", len(dois), n_known)
            recent_fail = self._failed_at is not None and time.monotonic() - self._failed_at < RETRY_AFTER_FAILURE
            if not running and recent_fail:
                return Status("failed", len(dois), n_known, self._reason)
            if not running:
                self._thread = threading.Thread(target=self._run, args=(todo,), name="crossref-authors",
                                                daemon=True)
                self._thread.start()
            thread = self._thread
        if wait and thread is not None:
            thread.join()
            return self.ensure(dois, allowed, offline)
        return Status("fetching", len(dois), n_known)

    def _run(self, dois: list[str]) -> None:
        from scview.config import get_settings

        mailto = get_settings().CROSSREF_MAILTO.strip()
        t0 = time.monotonic()
        spacing = DEFAULT_SPACING
        try:
            with (self._client_factory or new_client)() as client:
                for i in range(0, len(dois), BATCH):
                    if i:
                        self._sleep(spacing)
                    chunk = dois[i:i + BATCH]
                    items, spacing = self._query(client, chunk, mailto)
                    with self._lock:
                        works = self._load()
                        got = set()
                        for it in items:
                            doi = str(it.get("DOI") or "").lower()
                            if doi:
                                works[doi] = slim_work(it)
                                got.add(doi)
                        for d in chunk:
                            if d not in got:
                                works[d] = {"missing": True, "checked": time.time()}
                        self._save()
            with self._lock:
                self._failed_at = None
            logger.info("Crossref: %d DOIs in %d requests, %.1f s", len(dois), self.requests, time.monotonic() - t0)
        except Exception as e:  # noqa: BLE001 - fail soft: the search reads the other fields
            with self._lock:
                self._failed_at = time.monotonic()
                self._reason = str(e)[:200] or type(e).__name__
            logger.warning("Crossref author lookup stopped: %s", e)

    def _query(self, client: httpx.Client, chunk: list[str], mailto: str) -> tuple[list[dict], float]:
        params = {"filter": ",".join(f"doi:{d}" for d in chunk), "rows": str(len(chunk)), "select": SELECT}
        if mailto:
            params["mailto"] = mailto
        for attempt in range(RETRIES_429 + 1):
            self.requests += 1
            try:
                r = client.get(API, params=params)
            except httpx.TimeoutException:
                raise RuntimeError("Crossref did not answer in time") from None
            except httpx.HTTPError as e:
                raise RuntimeError(f"Crossref could not be reached: {type(e).__name__}") from None
            if r.status_code == 429 and attempt < RETRIES_429:
                self._sleep(_retry_after(r.headers.get("retry-after")))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"Crossref answered HTTP {r.status_code}")
            try:
                items = r.json()["message"]["items"]
            except (ValueError, KeyError, TypeError):
                raise RuntimeError("Crossref sent a reply of an unexpected shape") from None
            return [i for i in items if isinstance(i, dict)], _spacing(r.headers)
        raise RuntimeError("Crossref answered HTTP 429")  # pragma: no cover - the loop returns or raises


def _retry_after(value: str | None) -> float:
    try:
        return min(MAX_RETRY_AFTER, max(1.0, float(value or 0)))
    except ValueError:
        return 5.0


def _spacing(headers: Any) -> float:
    """Seconds between requests from Crossref's reported rate ("5" per "1s")."""
    try:
        limit = float(headers.get("x-rate-limit-limit") or 0)
        interval = float(str(headers.get("x-rate-limit-interval") or "1s").rstrip("s"))
    except ValueError:
        return DEFAULT_SPACING
    return interval / limit if limit > 0 else DEFAULT_SPACING


_stores: dict[str, AuthorStore] = {}


def store(data_dir: str | Path) -> AuthorStore:
    key = str(data_dir)
    s = _stores.get(key)
    if s is None:
        s = _stores[key] = AuthorStore(data_dir)
    return s
