"""Import a public dataset from CELLxGENE Discover, pinned to its dataset version.

Discover (https://cellxgene.cziscience.com) publishes curated, annotated datasets;
every dataset version is immutable and has its own id. scView lists them through
Discover's public curation API (``GET /curation/v1/datasets``, documented at
https://api.cellxgene.cziscience.com/curation/ui/), caches the listing in
``DATA_DIR/public_import`` for a day, and downloads one version's h5ad from the
fixed host ``datasets.cellxgene.cziscience.com/{dataset_version_id}.h5ad``. The
URL is built here from a validated UUID: nothing the client sends becomes a URL
(no SSRF), and redirects are not followed.

A Discover h5ad (schema 7) holds normalised values in X, the raw counts in
``raw.X``, Ensembl ids as the gene index with symbols in ``var["feature_name"]``,
and curated obs columns (``cell_type``, ``tissue``, ``disease``, ...). The
downloaded file is kept as sent (``uploads/{id}/``, read-only, its SHA-256
recorded); the dataset's working source (``ingested/{id}/``) is a copy whose gene
index is the symbols (Ensembl ids kept in ``var["gene_ids"]``), with ``cell_type``
first among the obs columns (the author annotation every per-type view picks),
and with the source recorded in provenance and in ``uns["about_*"]`` (read by the
co-pilot, the methods writer and the report). Only those small tables are
rewritten; the matrices are copied byte for byte.

Licence: Discover distributes every dataset under CC BY 4.0 (the submission
policy requires it; the Census on the AWS Open Data registry lists CC-BY 4.0), so
the citation must travel with the data: it is shown in the dataset info and the
methods / report.

Census slices (``cellxgene_census`` / tiledbsoma) were evaluated and not built:
see the batch 18 report.

Offline: with ``PUBLIC_IMPORT_LOCAL_DIR`` set, a version whose h5ad is already there
(``{version_id}.h5ad``, fetched beforehand) is copied from it instead of downloaded,
its header is read from it, and its listing record (``{version_id}.json``, one
record of ``GET /curation/v1/datasets``) stands in for the listing when present.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import shutil
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from scview.core import off_tissue, paper_authors

logger = logging.getLogger(__name__)

SOURCE = "CELLxGENE Discover"
API_BASE = "https://api.cellxgene.cziscience.com/curation/v1"
FILES_BASE = "https://datasets.cellxgene.cziscience.com"
LICENSE = "CC BY 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
LISTING_TTL_SECONDS = 24 * 3600
CACHE_DIR = "public_import"
LISTING_FILE = "discover_datasets.json"
DESCRIPTION_MAX = 4000  # characters of a collection's description kept for the search
CHUNK = 1024 * 1024
# Disk kept free beyond the two copies (the download and the working copy).
DISK_MARGIN = 1024**3
TIMEOUT = httpx.Timeout(60.0, connect=20.0)

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def new_client() -> httpx.Client:
    """Every request to Discover: fixed hosts, redirects not followed."""
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False)


class PublicImportError(Exception):
    """A request that cannot be served; ``status`` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ImportCancelled(Exception):
    pass


def check_uuid(value: str, what: str = "dataset version id") -> str:
    v = (value or "").strip().lower()
    if not _UUID_RE.fullmatch(v):
        raise PublicImportError(f"Not a valid {what}: expected a UUID.", 422)
    return v


def file_url(version_id: str) -> str:
    """The h5ad of one dataset version, on Discover's fixed file host."""
    return f"{FILES_BASE}/{check_uuid(version_id)}.h5ad"


def local_copy(version_id: str, suffix: str = ".h5ad") -> Path | None:
    """The version's file in ``PUBLIC_IMPORT_LOCAL_DIR`` (fetched beforehand), if there."""
    from scview.config import get_settings

    folder = get_settings().PUBLIC_IMPORT_LOCAL_DIR
    if not folder:
        return None
    path = Path(folder) / f"{check_uuid(version_id)}{suffix}"
    return path if path.is_file() else None


# ---------------------------------------------------------------------------
# The listing
# ---------------------------------------------------------------------------


def _labels(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    return [str(i.get("label")) for i in items if isinstance(i, dict) and i.get("label")]


def slim(rec: dict) -> dict | None:
    """The fields scView shows and records, from one curation API dataset record;
    None for one without an h5ad or not public."""
    if rec.get("tombstone") or rec.get("visibility", "PUBLIC") != "PUBLIC":
        return None
    h5ad = [a for a in rec.get("assets") or [] if isinstance(a, dict) and a.get("filetype") == "H5AD"]
    vid = str(rec.get("dataset_version_id") or "").lower()
    if not h5ad or not _UUID_RE.fullmatch(vid):
        return None
    return {
        "dataset_id": rec.get("dataset_id"),
        "dataset_version_id": vid,
        "collection_id": rec.get("collection_id"),
        "collection_version_id": rec.get("collection_version_id"),
        "collection_name": rec.get("collection_name"),
        "collection_doi": rec.get("collection_doi"),
        "collection_doi_label": rec.get("collection_doi_label"),
        "title": rec.get("title") or "",
        "citation": rec.get("citation") or "",
        "organism": _labels(rec.get("organism")),
        "tissue": _labels(rec.get("tissue")),
        "disease": _labels(rec.get("disease")),
        "assay": _labels(rec.get("assay")),
        "n_cell_types": len(_labels(rec.get("cell_type"))),
        "suspension_type": [str(s) for s in rec.get("suspension_type") or []],
        "cell_count": int(rec.get("cell_count") or 0),
        "size_bytes": int(h5ad[0].get("filesize") or 0),
        "schema_version": rec.get("schema_version"),
        "published_at": rec.get("published_at"),
        "revised_at": rec.get("revised_at"),
        "explorer_url": rec.get("explorer_url"),
        "license": LICENSE,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Listing:
    datasets: list[dict]
    fetched_at: str
    from_cache: bool


class DiscoverCatalog:
    """Discover's dataset listing, cached in ``DATA_DIR/public_import``."""

    def __init__(self, data_dir: str | Path, client_factory: Callable[[], httpx.Client] | None = None,
                 ttl: float = LISTING_TTL_SECONDS) -> None:
        self.dir = Path(data_dir) / CACHE_DIR
        self.ttl = ttl
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self._mem: Listing | None = None

    def _client(self) -> httpx.Client:
        return (self._client_factory or new_client)()

    def _get_json(self, path: str) -> Any:
        with self._client() as c:
            try:
                r = c.get(f"{API_BASE}{path}")
            except httpx.HTTPError as e:
                raise PublicImportError(f"CELLxGENE Discover could not be reached ({e}).", 502)
        if r.status_code == 404:
            raise PublicImportError("CELLxGENE Discover does not know that dataset.", 404)
        if r.status_code != 200:
            raise PublicImportError(f"CELLxGENE Discover answered {r.status_code}.", 502)
        try:
            return r.json()
        except ValueError:
            raise PublicImportError("CELLxGENE Discover sent a reply that is not JSON.", 502)

    def listing(self, refresh: bool = False) -> Listing:
        """The slimmed listing: from memory or the cache file while under a day old,
        else fetched again (a stale cache is used when Discover cannot be reached)."""
        with self._lock:
            path = self.dir / LISTING_FILE
            cached: Listing | None = self._mem
            if cached is None and path.is_file():
                try:
                    data = json.loads(path.read_text())
                    cached = Listing(list(data["datasets"]), str(data["fetched_at"]), True)
                except (OSError, ValueError, KeyError, TypeError):
                    cached = None
            # A listing cached before descriptions were kept is fetched again once.
            described = not cached or not cached.datasets or "collection_description" in cached.datasets[0]
            if cached is not None and not refresh and self._fresh(cached.fetched_at) and described:
                self._mem = cached
                return Listing(cached.datasets, cached.fetched_at, True)
            try:
                raw = self._get_json("/datasets")
            except PublicImportError:
                if cached is not None:
                    logger.warning("Discover unreachable: using the listing from %s", cached.fetched_at)
                    self._mem = cached
                    return Listing(cached.datasets, cached.fetched_at, True)
                raise
            if not isinstance(raw, list):
                raise PublicImportError("CELLxGENE Discover's listing has an unexpected shape.", 502)
            datasets = [s for s in (slim(r) for r in raw if isinstance(r, dict)) if s]
            described = self._descriptions()
            for s in datasets:
                s["collection_description"] = described.get(str(s.get("collection_id")), "")
            fresh = Listing(datasets, _now(), False)
            self.dir.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            part.write_text(json.dumps({"fetched_at": fresh.fetched_at, "datasets": datasets}))
            part.replace(path)
            self._mem = fresh
            return fresh

    def _descriptions(self) -> dict[str, str]:
        """collection id -> its description (the abstract), for the search: a study's
        words are often only there (Otero-Garcia 2022: "neurofibrillary" in no title).
        Empty when Discover will not give them: the search then reads titles alone."""
        try:
            raw = self._get_json("/collections")
        except PublicImportError as e:
            logger.warning("Discover collections not fetched (%s): searching titles only", e)
            return {}
        if not isinstance(raw, list):
            return {}
        return {str(c["collection_id"]): str(c.get("description") or "")[:DESCRIPTION_MAX]
                for c in raw if isinstance(c, dict) and c.get("collection_id")}

    def _fresh(self, fetched_at: str) -> bool:
        try:
            t = datetime.fromisoformat(fetched_at).timestamp()
        except ValueError:
            return False
        return time.time() - t < self.ttl

    def find(self, version_id: str, dataset_id: str | None = None) -> dict:
        """One dataset version: from the listing (current versions), else, given its
        dataset id, from that dataset's version history (an older, pinned version)."""
        vid = check_uuid(version_id)
        record = local_copy(vid, ".json")
        if record is not None:
            try:
                s = slim({"visibility": "PUBLIC", **json.loads(record.read_text())})
            except (OSError, ValueError, TypeError) as e:
                raise PublicImportError(f"The local record {record.name} cannot be read ({e}).", 500)
            if s and s["dataset_version_id"] == vid:
                return s
        for d in self.listing().datasets:
            if d["dataset_version_id"] == vid:
                return d
        if dataset_id:
            did = check_uuid(dataset_id, "dataset id")
            versions = self._get_json(f"/datasets/{did}/versions")
            for rec in versions if isinstance(versions, list) else []:
                if isinstance(rec, dict) and str(rec.get("dataset_version_id", "")).lower() == vid:
                    s = slim({**rec, "visibility": "PUBLIC"})
                    if s:
                        return s
        raise PublicImportError("That dataset version is not in CELLxGENE Discover's listing.", 404)


def _matches(values: list[str], wanted: str | None) -> bool:
    if not wanted:
        return True
    w = wanted.strip().lower()
    return any(v.lower() == w for v in values)


def _contains(value: str, wanted: str) -> bool:
    """Every word of ``wanted`` starts a word of ``value``, ignoring case: "visium" is in
    "Visium Spatial Gene Expression V1", "10x 3'" in "10x 3' v3", "ventricle" in "heart left
    ventricle"; "v3" is not in "Slide-seqV2"."""
    v = value.lower()
    return all(re.search(r"(?<![\w])" + re.escape(w), v) for w in wanted.lower().split())


# Filters matched loosely when no dataset has the exact name (``_filter``). Organism stays
# exact: its names are few and Latin ("human" would never be a part of "Homo sapiens").
LOOSE_FIELDS = ("assay", "tissue", "disease")


def _filter(hits: list[dict], field: str, wanted: str | None,
            loose: dict[str, list[str]]) -> list[dict]:
    """``hits`` whose ``field`` has ``wanted``: the exact name (any case) when some dataset
    has it, so "10x 3' v3" never takes in "10x 3' v2"; otherwise, for ``LOOSE_FIELDS``, the
    names that contain its words (``_contains``), recorded in ``loose``."""
    if not wanted:
        return hits
    exact = [d for d in hits if _matches(d[field], wanted)]
    if exact or field not in LOOSE_FIELDS or not wanted.strip():
        return exact
    out = [d for d in hits if any(_contains(v, wanted) for v in d[field])]
    loose[field] = sorted({v for d in out for v in d[field] if _contains(v, wanted)})
    return out


# A DOI or a Discover id in the query, matched whole (v1.01, QA round 13: the paper's DOI found 4 unrelated
# datasets, its parts "10" and "1038" matching other text). A pasted doi.org or Discover link works too.
_DOI_IN = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>]+", re.IGNORECASE)
_UUID_IN = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_URL = re.compile(r"https?://\S+", re.IGNORECASE)


def _identifiers(q: str) -> tuple[list[str], str]:
    """(the DOIs and Discover ids in ``q``, lower case; ``q`` without them and without the links
    and "doi" words around them)."""
    ids = [m.group(0).rstrip(".,;:)]}").lower() for m in _DOI_IN.finditer(q)]
    ids += [m.group(0).lower() for m in _UUID_IN.finditer(_DOI_IN.sub(" ", q))]
    if not ids:
        return [], q
    rest = _UUID_IN.sub(" ", _DOI_IN.sub(" ", _URL.sub(" ", q)))  # a link's ids are in ``ids`` already
    rest = re.sub(r"\bdoi\b:?", " ", rest, flags=re.IGNORECASE)
    return list(dict.fromkeys(ids)), rest


def _ids_of(d: dict) -> set[str]:
    return {str(d.get(k) or "").lower() for k in ("collection_doi", "dataset_id", "dataset_version_id",
                                                  "collection_id", "collection_version_id")} - {""}


# Name parts that are not a family name on their own ("van der Berg": "berg" names the author).
_PARTICLES = {"van", "von", "der", "den", "del", "de", "di", "da", "la", "le", "dos", "das", "du", "ten", "ter"}


def _family_keys(family: str) -> set[str]:
    f = paper_authors.fold(family)
    return {f} | {p for p in re.split(r"[\s\-']+", f) if len(p) >= 3 and p not in _PARTICLES}


def _paper_text(work: dict | None) -> str:
    """The paper's authors (family and given names, consortia) and title, folded: searched at word starts."""
    if not work:
        return ""
    return work.get("text") or paper_authors.search_text(work)


def _at_start(word: str, text: str) -> bool:
    return bool(text) and re.search(r"(?<![\w])" + re.escape(word), text) is not None


def _matched_by(words: list[str], work: dict | None, base: str) -> list[str]:
    """Why a dataset matched, in its paper: an author ("first author: Stephenson E", "author:
    Lindeboom RGH", also for a word its own fields hold) or, for a word its own fields do not
    hold, the paper's title."""
    if not work:
        return []
    out: list[str] = []
    people = work.get("authors") or []
    for w in words:
        fw = paper_authors.fold(w)
        at = next((i for i, a in enumerate(people) if fw in _family_keys(a[0])), None)
        if at is not None:
            role = "first author" if at == 0 else "last author" if at == len(people) - 1 else "author"
            why = f"{role}: {paper_authors._name(people[at])}"
        elif _has(w, base):
            continue
        elif _at_start(fw, paper_authors.fold(work.get("title") or "")):
            why = "paper title"
        else:
            who = next((a for a in people if len(a) > 1 and _at_start(fw, paper_authors.fold(a[1]))), None)
            group = next((g for g in work.get("groups") or [] if _at_start(fw, paper_authors.fold(g))), None)
            if who is not None:
                why = f"author: {paper_authors._name(who)}"
            elif group is not None:
                why = f"author: {group[:60]}"
            else:
                continue
        if why not in out:
            out.append(why)
    return out[:4]


def _lead_authors(words: list[str], work: dict | None) -> int:
    """How many of ``words`` are the family name of the paper's first or last author."""
    people = (work or {}).get("authors") or []
    if not people or not words:
        return 0
    keys = _family_keys(people[0][0]) | _family_keys(people[-1][0])
    return sum(1 for w in words if paper_authors.fold(w) in keys)


def _has(word: str, t: str) -> bool:
    return word in t or (len(word) > 3 and word.endswith("s") and word[:-1] in t)


def paper_summary(work: dict) -> dict:
    """The paper shown with a dataset: authors (first, last, et al.), journal, year, title."""
    return {"authors": paper_authors.short_authors(work), "n_authors": work.get("n_authors", 0),
            "journal": work.get("journal") or None, "year": work.get("year"), "title": work.get("title") or None,
            "line": paper_authors.paper_line(work)}


def search(datasets: list[dict], q: str | None = None, organism: str | None = None,
           tissue: str | None = None, disease: str | None = None, assay: str | None = None,
           max_bytes: int | None = None, sort: str = "cells", limit: int = 50,
           offset: int = 0, works: dict[str, dict] | None = None) -> dict:
    """Datasets matching every given filter (``q``: its words, each anywhere in the title,
    collection name or description, tissues, diseases, assays or DOI label; a word ending
    in "s" also matches without it), with counts per organism and tissue over the
    text-matched set so the filters show what is there. A DOI or a Discover id (or a link
    holding one) is one word, matched whole against the dataset's DOI and ids. When no dataset
    has every word, the ones with the most of them, and ``partial`` saying which words were not
    found.

    ``works`` (collection DOI -> Crossref work, ``core/paper_authors.py``): a word also matches
    the start of a word of the paper's author names (accents ignored) or title. An author match
    counts as one matched word, like a title word; and a word no dataset's own fields hold that
    names a paper's first or last author puts that paper's datasets first, each group in the
    order asked for (a family name that is also a topic word, "Lung", "Young", reorders nothing).
    A dataset with a paper gets ``paper`` (authors, journal, year), and ``matched_by`` when a
    word matched there ("first author: Stephenson E")."""
    idents, rest = _identifiers(q or "")
    words = idents + [w for w in re.findall(r"[\w'’-]+", rest.lower()) if w]
    works = works or {}
    plain = [w for w in words if w not in idents]

    def work_of(d: dict) -> dict | None:
        return works.get(str(d.get("collection_doi") or "").lower()) if works else None

    def text(d: dict) -> str:
        return " ".join([d.get("title") or "", d.get("collection_name") or "",
                         d.get("collection_description") or "",
                         d.get("collection_doi_label") or "", *d["tissue"], *d["disease"],
                         *d["assay"], *d["organism"]]).lower()

    def matched(d: dict) -> list[str]:
        t, own = text(d), _ids_of(d) if idents else set()
        paper = _paper_text(work_of(d))

        def found(w: str) -> bool:
            if w in idents:
                return w in own
            return _has(w, t) or _at_start(paper_authors.fold(w), paper)

        return [w for w in words if found(w)]

    texts = [text(d) for d in datasets] if works and plain else []
    found = [(d, matched(d)) for d in datasets]
    best = max((len(m) for _, m in found), default=0)
    partial = None
    if words and best < len(words) and best > 0 and len(words) > 1:
        hits = [d for d, m in found if len(m) == best]
        seen = {w for _, m in found if len(m) == best for w in m}
        partial = {"words_matched": best, "of": len(words),
                   "not_found_together": [w for w in words if w not in seen] or words}
    else:
        hits = [d for d, m in found if len(m) == len(words)]
    organisms = Counter(o for d in hits for o in d["organism"])
    tissues = Counter(t for d in hits if _matches(d["organism"], organism) for t in d["tissue"])
    hits = [d for d in hits if _matches(d["organism"], organism)
            and (max_bytes is None or d["size_bytes"] <= max_bytes)]
    loose: dict[str, list[str]] = {}
    for field, wanted in (("tissue", tissue), ("disease", disease), ("assay", assay)):
        hits = _filter(hits, field, wanted, loose)
    key = {"cells": lambda d: -d["cell_count"], "size": lambda d: d["size_bytes"],
           "title": lambda d: d["title"].lower(),
           "newest": lambda d: "".join(chr(0x10FFFF - ord(c)) for c in (d.get("published_at") or ""))}
    hits.sort(key=key.get(sort, key["cells"]))
    if works and plain and hits:
        # A name no dataset's own fields hold ("Stephenson") puts the papers it leads (first or
        # last author) first, in the order asked for: Stephenson E co-authored 30 Discover papers.
        # A word some dataset's fields hold ("lung") is a topic, never a reason to reorder.
        names = [w for w in plain if not any(_has(w, t) for t in texts)]
        if names:
            hits.sort(key=lambda d: -_lead_authors(names, work_of(d)))
    results = []
    for d in hits[offset:offset + limit]:
        # The description is searched, not sent: hundreds of words per dataset.
        r = {k: v for k, v in d.items() if k != "collection_description"}
        w = work_of(d)
        if w:
            r["paper"] = paper_summary(w)
            why = _matched_by(plain, w, text(d))
            if why:
                r["matched_by"] = why
        results.append(r)
    out = {
        "total": len(hits),
        "results": results,
        "facets": {"organism": organisms.most_common(), "tissue": tissues.most_common(60)},
    }
    if partial:
        out["partial"] = partial
    if loose:  # no dataset had the exact name: the names that matched in part
        out["matched"] = loose
    return out


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def check_disk(where: Path, size_bytes: int) -> None:
    """Room for the download and the working copy beside it, with a margin."""
    where.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(where).free
    need = 2 * size_bytes + DISK_MARGIN
    if free < need:
        gb = 1024**3
        raise PublicImportError(
            f"Not enough disk: the import needs about {need / gb:.1f} GB (the file twice: as "
            f"downloaded and scView's working copy) and {free / gb:.1f} GB is free.", 507)


def download(version_id: str, dest: Path, expected_size: int, cancel: threading.Event,
             client: httpx.Client | None = None) -> Iterator[tuple[int, int]]:
    """Stream the version's h5ad to ``dest`` (through a ``.part`` file), yielding
    (bytes so far, total). Raises ``ImportCancelled`` when ``cancel`` is set and
    ``PublicImportError`` on an HTTP error or a size mismatch; the partial file is
    removed either way."""
    url = file_url(version_id)
    part = dest.with_name(f".{dest.name}.part")
    local = local_copy(version_id)
    if local is not None:
        yield from _copy_local(local, part, dest, expected_size, cancel)
        return
    own = client is None
    client = client or new_client()
    try:
        with client.stream("GET", url) as r:
            if r.status_code != 200:
                raise PublicImportError(f"The download from CELLxGENE Discover failed (HTTP "
                                        f"{r.status_code}).", 502)
            total = int(r.headers.get("content-length") or expected_size or 0)
            done = 0
            with open(part, "wb") as fh:
                for chunk in r.iter_bytes(CHUNK):
                    if cancel.is_set():
                        raise ImportCancelled()
                    fh.write(chunk)
                    done += len(chunk)
                    yield done, total
        if expected_size and done != expected_size:
            raise PublicImportError(f"The download is incomplete: {done:,} of {expected_size:,} "
                                    "bytes.", 502)
        part.replace(dest)
    except httpx.HTTPError as e:
        part.unlink(missing_ok=True)
        raise PublicImportError(f"The download from CELLxGENE Discover failed ({e}).", 502)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    finally:
        if own:
            client.close()


def _copy_local(src: Path, part: Path, dest: Path, expected_size: int,
                cancel: threading.Event) -> Iterator[tuple[int, int]]:
    """``download`` from a file fetched beforehand: the same progress, checks and cleanup."""
    total = src.stat().st_size
    if expected_size and total != expected_size:
        raise PublicImportError(f"The local copy {src} has {total:,} bytes, Discover lists "
                                f"{expected_size:,}.", 502)
    done = 0
    try:
        with open(src, "rb") as fin, open(part, "wb") as fout:
            while chunk := fin.read(CHUNK):
                if cancel.is_set():
                    raise ImportCancelled()
                fout.write(chunk)
                done += len(chunk)
                yield done, total
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(8 * CHUNK):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# The working copy
# ---------------------------------------------------------------------------

# Obs columns Discover curates, in the order they are put first (cell_type leads:
# the author annotation every per-type view takes, before its ontology-id column).
LEADING_OBS = ("cell_type", "tissue", "disease", "donor_id", "assay", "sex")


def unique_symbols(symbols: list[str], ids: list[str]) -> list[str]:
    """Symbols as the gene index: an empty one becomes its Ensembl id; repeats get
    ``-1``, ``-2`` ... (``anndata.utils.make_index_unique``, as the replay does)."""
    import anndata as ad
    import pandas as pd

    names = [s if s and s.lower() != "nan" else i for s, i in zip(symbols, ids)]
    return [str(n) for n in ad.utils.make_index_unique(pd.Index(names))]


def _symbol_var(group) -> dict | None:
    """Rewrite one ``var`` table (``/var`` or ``/raw/var``) to symbols in place."""
    from anndata.io import read_elem, write_elem

    var = read_elem(group)
    if "feature_name" not in var.columns or "gene_ids" in var.columns:
        return None
    ids = [str(v) for v in var.index]
    var["gene_ids"] = ids
    var.index = unique_symbols([str(v) for v in var["feature_name"].astype(str)], ids)
    parent, name = group.parent, group.name.rsplit("/", 1)[-1]
    del parent[name]
    write_elem(parent, name, var)
    return {"n_genes": len(ids), "renamed": int(sum(a != b for a, b in zip(ids, var.index)))}


def about(rec: dict, sha256: str, size: int, downloaded_at: str) -> dict[str, str]:
    """``uns["about_*"]`` and the dataset info: where the data came from, to cite it."""
    doi = rec.get("collection_doi") or ""
    return {
        "about_title": str(rec.get("title") or ""),
        "about_source": SOURCE,
        "about_citation": str(rec.get("citation") or ""),
        "about_publication": str(rec.get("collection_doi_label") or ""),
        "about_doi": str(doi),
        "about_collection": str(rec.get("collection_name") or ""),
        "about_collection_id": str(rec.get("collection_id") or ""),
        "about_dataset_id": str(rec.get("dataset_id") or ""),
        "about_dataset_version_id": str(rec.get("dataset_version_id") or ""),
        "about_schema_version": str(rec.get("schema_version") or ""),
        "about_license": LICENSE,
        "about_url": file_url(rec["dataset_version_id"]),
        "about_downloaded_at": downloaded_at,
        "about_sha256": sha256,
        "about_size_bytes": str(size),
    }


def citation_text(info: dict) -> str:
    """One line to cite: the publication, then Discover's own citation, licence."""
    parts = []
    if info.get("about_publication") or info.get("about_doi"):
        pub = info.get("about_publication") or ""
        doi = info.get("about_doi")
        parts.append(f"{pub} doi:{doi}".strip() if doi else pub)
    if info.get("about_citation"):
        parts.append(info["about_citation"])
    parts.append(f"Licence {info.get('about_license') or LICENSE}.")
    return " ".join(p if p.endswith(".") else p + "." for p in parts if p)


def prepare(src: Path, out: Path, rec: dict, info: dict[str, str]) -> dict:
    """Write the working copy ``out`` of the downloaded ``src``: symbols as the gene
    index (X and raw), ``cell_type`` first in obs, provenance and ``about_*`` in uns."""
    import anndata as ad
    import h5py
    import pandas as pd
    from anndata.io import read_elem, write_elem

    from scview.core import provenance

    from scview.core import csr_store

    part = out.with_name(f".{out.name}.part")
    csr_store.copy_file(src, part)  # a plain copy, unless a matrix is CSC: then stored by rows
    summary: dict[str, Any] = {}
    try:
        with h5py.File(part, "r+") as f:
            if "var" in f:
                summary["var"] = _symbol_var(f["var"])
            if "raw" in f and "var" in f["raw"]:
                summary["raw_var"] = _symbol_var(f["raw"]["var"])
            obs = f["obs"]
            order = [c.decode() if isinstance(c, bytes) else str(c)
                     for c in obs.attrs.get("column-order", [])]
            lead = [c for c in LEADING_OBS if c in order]
            if lead:
                obs.attrs["column-order"] = lead + [c for c in order if c not in lead]
            summary["author_annotation"] = "cell_type" if "cell_type" in order else None
            n_obs = len(read_elem(obs[obs.attrs["_index"]])) if obs.attrs.get("_index") in obs else 0
            n_vars = int(f["X"].attrs["shape"][1]) if "shape" in f["X"].attrs else int(f["X"].shape[1])
            holder = ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(n_obs)]),
                                var=pd.DataFrame(index=[str(i) for i in range(n_vars)]))
            uns = f["uns"] if "uns" in f else f.create_group("uns")
            if provenance.UNS_KEY in uns:
                holder.uns[provenance.UNS_KEY] = read_elem(uns[provenance.UNS_KEY])
            provenance.init_source(holder, origin=SOURCE.lower().replace(" ", "_"),
                                   original_filename=src.name, fmt="h5ad",
                                   when=info["about_downloaded_at"], overwrite=True)
            params = {"public_import": {
                "source": SOURCE,
                "dataset_id": rec.get("dataset_id"),
                "dataset_version_id": rec.get("dataset_version_id"),
                "collection_id": rec.get("collection_id"),
                "collection_version_id": rec.get("collection_version_id"),
                "doi": rec.get("collection_doi"),
                "schema_version": rec.get("schema_version"),
                "license": LICENSE,
                "url": info["about_url"],
                "sha256": info["about_sha256"],
                "size_bytes": int(info["about_size_bytes"]),
                "var_names": "feature_name (Ensembl ids in var['gene_ids'])",
                "author_annotation": summary["author_annotation"],
            }}
            provenance.record_step(holder, step="ingest", tool="scview.public_import", params=params)
            holder.uns.update(info)
            for key, value in holder.uns.items():
                if key in uns:
                    del uns[key]
                write_elem(uns, key, value)
        part.replace(out)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return summary


# ---------------------------------------------------------------------------
# Memory, and the import as a whole
# ---------------------------------------------------------------------------


def memory_verdict(path: Path) -> dict:
    """How the downloaded file would open (``dataset_manager.load_plan``, from its
    header): ``fits`` in memory, ``backed`` (matrices stay on disk: large-dataset
    handling), or ``wont_fit`` even backed with every other dataset closed."""
    from scview.core.dataset_manager import load_plan

    return plan_verdict(load_plan(str(path)))


def plan_verdict(plan) -> dict:
    """``memory_verdict`` of a ``dataset_manager.LoadPlan``."""
    from scview.core import memory_budget
    from scview.core.dataset_manager import LOAD_MARGIN, working_reserve
    from scview.core.memory_budget import more_memory_advice

    budget = memory_budget.read_budget()
    gb = 1024**3
    out: dict[str, Any] = {"in_memory_bytes": plan.in_memory, "backed_bytes": plan.backed,
                           "limit_bytes": budget.limit_bytes}
    if not budget.limited or budget.limit_bytes is None:
        out.update(verdict="fits", message="No memory limit is set for scView.")
        return out
    room = budget.limit_bytes - working_reserve(budget.limit_bytes)
    if plan.in_memory is not None and plan.in_memory * LOAD_MARGIN <= room:
        out.update(verdict="fits", message=f"Opens in memory: about {plan.in_memory / gb:.1f} GB at "
                                           f"its peak of scView's {budget.limit_bytes / gb:.1f} GB.")
    elif plan.backed * LOAD_MARGIN <= room:
        out.update(verdict="backed", message=(
            "Too big to read into memory: it opens from disk (the expression matrix stays in the "
            f"file), about {plan.backed / gb:.1f} GB at its peak; pipeline steps that read the "
            "expression matrix run in large-dataset mode, which converts it (neighbours, "
            "clustering and UMAP on its stored PCA do not)."))
    else:
        out.update(verdict="wont_fit", message=(
            f"Needs about {plan.backed / gb:.1f} GB even with its matrices on disk; scView has "
            f"{budget.limit_bytes / gb:.1f} GB. {more_memory_advice(limit_bytes=budget.limit_bytes)}"))
    return out


# ---------------------------------------------------------------------------
# Memory before the download: the file's header read over HTTP ranges
# ---------------------------------------------------------------------------

HEADER_BLOCK = 1 << 20  # bytes per ranged request (h5py reads the header in small pieces)
HEADER_MAX_REQUESTS = 48  # a header spread wider than this is not read (no estimate)
HEADER_MAX_SECONDS = 8.0  # a slow file host: stop here, and the import checks the downloaded file
_HEADERS: dict[str, Any] = {}  # version id -> header (a version never changes)
_HEADERS_MAX = 32
# Version id -> (when, why) of a header that could not be read: the check and the import
# right after it give the same answer at once instead of waiting for the host again.
_UNREADABLE: dict[str, tuple[float, str]] = {}
UNREADABLE_TTL = 600.0


class RangeFile(io.RawIOBase):
    """A remote file read with HTTP range requests, a block at a time, each block kept:
    h5py opens it to read an h5ad's header (shapes, encodings, column lists) without its
    matrices. Raises ``PublicImportError`` when the host does not serve ranges or the
    header needs more than ``max_requests`` blocks or ``max_seconds``."""

    def __init__(self, url: str, size: int, client: httpx.Client, block: int = HEADER_BLOCK,
                 max_requests: int | None = None, max_seconds: float | None = None) -> None:
        super().__init__()
        self.url, self.size, self.client = url, int(size), client
        self.block = block
        self.max_requests = HEADER_MAX_REQUESTS if max_requests is None else max_requests
        self.max_seconds = HEADER_MAX_SECONDS if max_seconds is None else max_seconds
        self.started = time.monotonic()
        self.pos = 0
        self.requests = 0
        self._blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, base + int(offset))
        return self.pos

    def _get(self, i: int) -> bytes:
        if i not in self._blocks:
            if self.requests >= self.max_requests:
                raise PublicImportError("The file's header is spread too widely to read before "
                                        "downloading it.", 502)
            if self.requests and time.monotonic() - self.started > self.max_seconds:
                raise PublicImportError(f"CELLxGENE Discover served the file's header too slowly to "
                                        f"read before downloading it ({self.requests} parts in "
                                        f"{self.max_seconds:g} s).", 502)
            start = i * self.block
            end = min(self.size, start + self.block) - 1
            self.requests += 1
            r = self.client.get(self.url, headers={"Range": f"bytes={start}-{end}"})
            if r.status_code != 206 or len(r.content) != end - start + 1:
                raise PublicImportError(f"CELLxGENE Discover did not serve a part of the file "
                                        f"(HTTP {r.status_code}).", 502)
            self._blocks[i] = r.content
        return self._blocks[i]

    def readinto(self, b) -> int:
        n = min(len(b), max(0, self.size - self.pos))
        done = 0
        while done < n:
            i, off = divmod(self.pos + done, self.block)
            chunk = self._get(i)[off:off + n - done]
            b[done:done + len(chunk)] = chunk
            done += len(chunk)
        self.pos += done
        return done


def remote_header(rec: dict, client: httpx.Client | None = None):
    """The header of a dataset version's h5ad (``preflight``: shapes, stored values, what
    it holds) read from Discover's file host by ranges, before any download; kept per
    version. Raises ``PublicImportError`` when it cannot be read."""
    from scview.core import preflight
    from scview.core.anndata_adaptor import opens_backed

    vid = check_uuid(rec["dataset_version_id"])
    if vid in _HEADERS:
        return _HEADERS[vid]
    local = local_copy(vid)
    if local is not None:  # fetched beforehand: read here, no request
        h = preflight.read_header(local, "h5ad")
        if h.format != "h5ad":
            raise PublicImportError(f"Could not read the local copy's header ({h.note}).", 502)
        return h
    size = int(rec.get("size_bytes") or 0)
    if size <= 0:
        raise PublicImportError("Discover gives no size for this file.", 502)
    failed = _UNREADABLE.get(vid)
    if failed is not None and time.monotonic() - failed[0] < UNREADABLE_TTL:
        raise PublicImportError(failed[1], 502)
    own = client is None
    client = client or new_client()
    t0 = time.monotonic()
    try:
        with RangeFile(file_url(vid), size, client) as fh:
            h = preflight._read_h5ad(fh)
            n = fh.requests
    except PublicImportError as e:
        _UNREADABLE[vid] = (time.monotonic(), str(e))
        raise
    except httpx.HTTPError as e:
        raise PublicImportError(f"Could not reach CELLxGENE Discover ({e}).", 502)
    except Exception as e:  # noqa: BLE001 - not an h5ad header h5py can read
        raise PublicImportError(f"Could not read the file's header ({type(e).__name__}: {e}).", 502)
    finally:
        if own:
            client.close()
    h.file_bytes = size
    h.backed = opens_backed(size) or h.large
    logger.info("Header of %s read remotely: %d requests, %.1f s", vid, n, time.monotonic() - t0)
    if len(_HEADERS) >= _HEADERS_MAX:
        _HEADERS.pop(next(iter(_HEADERS)))
    _HEADERS[vid] = h
    return h


def memory_before_download(rec: dict, client: httpx.Client | None = None) -> dict:
    """``memory_verdict`` of a dataset version before it is downloaded, from its header read
    remotely (``remote_header``): the memory opening it needs (in memory, and with its
    matrices on disk) against what scView has. ``verdict`` "unknown" (with the reason) when
    the header cannot be read: the import then checks the file once it is downloaded."""
    from scview.core.dataset_manager import plan_of_header

    try:
        h = remote_header(rec, client)
    except PublicImportError as e:
        return {"verdict": "unknown", "message": f"{e} The memory is checked once it is downloaded.",
                "source": "none"}
    out = plan_verdict(plan_of_header(h, bool(h.large)))
    out.update(source="the file's header, read from the local copy" if local_copy(rec["dataset_version_id"])
               else "the file's header, read from Discover before downloading",
               n_cells=h.n_cells, n_genes=h.n_genes,
               matrices=[{"where": m.where, "sparse": m.sparse, "nnz": m.nnz, "bytes": m.nbytes}
                         for m in h.matrices])
    return out


# Words that name a spatial assay in Discover's assay names (Visium Spatial Gene Expression V1,
# Slide-seqV2, Visium CytAssist, MERFISH, ...).
SPATIAL_ASSAY = re.compile(r"visium|slide-?seq|spatial|merfish|xenium|cosmx|stereo-?seq|starmap|seqfish|dbit",
                           re.I)


def spatial_assay(rec: dict) -> str | None:
    """The record's first assay that is a spatial one, or None."""
    return next((a for a in rec.get("assay") or [] if SPATIAL_ASSAY.search(str(a))), None)


def positions_note(rec: dict, path: Path) -> str | None:
    """A sentence when the record names a spatial assay but the file holds no positions
    (obsm 'spatial'): a pooled CELLxGENE file (Guilliams 2022 NAFLD) opens as plain
    single-cell data, with nothing else saying it was spatial."""
    import h5py

    assay = spatial_assay(rec)
    if assay is None:
        return None
    try:
        with h5py.File(path, "r") as f:
            if "obsm" in f and "spatial" in f["obsm"]:
                return None
    except OSError:
        return None
    return (f"Discover lists a spatial assay ({assay}), but this file holds no spot positions (obsm "
            "'spatial'): it opens as single-cell data, with no tissue plot or spatial tools. A study's "
            "per-section files may hold the positions its pooled file left out.")


def dataset_name(rec: dict) -> str:
    from scview.core.dataset_manager import DATASET_NAME_MAX

    name = " ".join(str(rec.get("title") or "CELLxGENE dataset").split())
    return name[:DATASET_NAME_MAX]


def run_import(rec: dict, data_dir: Path, dataset_id: str, cancel: threading.Event,
               name: str | None = None, client: httpx.Client | None = None,
               verdict: Callable[[Path], dict] | None = None) -> Iterator[tuple[str, dict]]:
    """Download, check and register one dataset version, yielding SSE (event, data):
    ``stage``, ``progress`` (four a second at most), ``memory``, then ``registered``
    with the metadata. Everything written is removed when it fails or is cancelled."""
    vid = rec["dataset_version_id"]
    size = int(rec.get("size_bytes") or 0)
    upload_dir = data_dir / "uploads" / dataset_id
    ingest_dir = data_dir / "ingested" / dataset_id
    ok = False
    try:
        check_disk(data_dir, size)
        upload_dir.mkdir(parents=True, exist_ok=True)
        src = upload_dir / f"{vid}.h5ad"
        yield "stage", {"stage": "download", "message": f"Downloading {file_url(vid)}",
                        "total": size}
        last = 0.0
        for done, total in download(vid, src, size, cancel, client=client):
            now = time.monotonic()
            if now - last >= 0.25 or done == total:
                last = now
                yield "progress", {"done": done, "total": total}
        if cancel.is_set():
            raise ImportCancelled()
        yield "stage", {"stage": "verify", "message": "Checking the file and the memory it needs"}
        sha = file_sha256(src)
        mem = (verdict or memory_verdict)(src)
        yield "memory", mem
        if mem.get("verdict") == "wont_fit":
            raise PublicImportError(mem["message"], 507)
        if cancel.is_set():
            raise ImportCancelled()
        yield "stage", {"stage": "prepare", "message": "Writing scView's working copy (gene symbols, "
                                                       "source and citation)"}
        info = about(rec, sha, src.stat().st_size, _now())
        no_positions = positions_note(rec, src)
        if no_positions:
            info["about_spatial_note"] = no_positions
            yield "stage", {"stage": "note", "message": no_positions}
        ingest_dir.mkdir(parents=True, exist_ok=True)
        out = ingest_dir / f"{vid}.h5ad"
        summary = prepare(src, out, rec, info)
        tissue = None
        counted = off_tissue.file_count(out)
        if counted and counted[0]:  # a Visium slide's whole capture grid (core/off_tissue.py)
            yield "stage", {"stage": "tissue", "message": f"Leaving out the {counted[0]:,} spots marked "
                                                          "off-tissue (in_tissue 0)"}
            part = out.with_name(f".{out.name}.tissue.part")
            try:
                tissue = off_tissue.drop_in_file(out, part, original_filename=src.name)
                if part.exists():
                    part.replace(out)
            finally:
                part.unlink(missing_ok=True)
        for p in (src, out):
            try:
                p.chmod(0o444)
            except OSError:
                pass
        meta = {
            "id": dataset_id,
            "name": (name or "").strip()[:120] or dataset_name(rec),
            "filename": src.name,
            "extension": ".h5ad",
            "size_bytes": src.stat().st_size,
            "status": "ready",
            "created_at": _now(),
            "n_cells": None,
            "n_genes": None,
            "available_embeddings": [],
            "obs_columns": [],
            "public_source": {**info, "citation_text": citation_text(info),
                              "author_annotation": summary.get("author_annotation")},
        }
        if tissue:
            meta["off_tissue"] = tissue
        (upload_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
        ok = True
        yield "registered", meta
    finally:
        if not ok:
            shutil.rmtree(upload_dir, ignore_errors=True)
            shutil.rmtree(ingest_dir, ignore_errors=True)
