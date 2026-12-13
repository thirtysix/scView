"""Discover search by author name: Crossref authors per collection DOI (core/paper_authors.py,
public_import.search ``works``, the search route and MCP ``search_public_datasets``).

QA round 13 (F1): "Stephenson COVID-19 PBMC" did not find Stephenson et al. 2021, whose Discover
label names a consortium. The Crossref fixture is a real list-query reply recorded 2026-12-13
(``GET /works?filter=doi:...&select=DOI,author,title,container-title,short-container-title,issued``)
for the four fixture collections and Stephenson 2021, author lists over 12 cut to the first 10
and the last 2, fields scView does not read removed. No test reaches the network: conftest makes
every Crossref request fail, and the tests here route them to a fake."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest

from scview.config import Settings
from scview.core import paper_authors as pa, public_import as pi
from tests.test_public_import import LISTING, FakeDiscover

API = "/api/v1"
FIX = Path(__file__).parent / "fixtures" / "discover"
CROSSREF = json.loads((FIX / "crossref_works_2026-12-13.json").read_text())
ITEMS = {i["DOI"].lower(): i for i in CROSSREF["message"]["items"]}
STEPHENSON_DOI = "10.1038/s41591-021-01329-2"
STEPHENSON_VID = "fe2e847c-1602-4f1b-86a4-112e4dc7a8e3"


def stephenson() -> dict:
    """Discover's record of Stephenson 2021 (its public listing fields), on a fixture record's frame."""
    rec = json.loads(json.dumps(LISTING[0]))
    rec.update(dataset_version_id=STEPHENSON_VID, collection_doi=STEPHENSON_DOI,
               collection_id="ddfad306-714d-4cc0-9985-d9072820c530",
               collection_name="Single-cell multi-omics analysis of the immune response in COVID-19",
               collection_doi_label="Cambridge Institute of Therapeutic Immunology and Infectious Disease-"
                                    "National Institute of Health Research (CITIID-NIHR) COVID-19 BioResource "
                                    "Collaboration et al. (2021) Nat Med",
               title="Single-cell multi-omics analysis of the immune response in COVID-19",
               cell_count=647366, disease=[{"label": "COVID-19"}, {"label": "normal"}],
               tissue=[{"label": "blood"}])
    return rec


def datasets() -> list[dict]:
    out = [pi.slim(r) for r in LISTING] + [pi.slim(stephenson())]
    for d in out:
        d["collection_description"] = ""
    return out


class FakeCrossref:
    """Answers Crossref's list query from the fixture; counts requests, can answer 429 / fail."""

    def __init__(self, status: list[int] | None = None, fail: bool = False, retry_after: str = "2"):
        self.requests: list[httpx.Request] = []
        self.status = list(status or [])
        self.fail = fail
        self.retry_after = retry_after
        self.gate: threading.Event | None = None  # set: replies wait until it is set

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail:
            raise httpx.ConnectError("Crossref is down")
        if self.status:
            code = self.status.pop(0)
            if code != 200:
                return httpx.Response(code, headers={"retry-after": self.retry_after}, json={})
        assert str(request.url).startswith(pa.API)
        dois = [f[4:] for f in request.url.params["filter"].split(",")]
        items = [ITEMS[d] for d in dois if d in ITEMS]
        return httpx.Response(200, headers={"x-rate-limit-limit": "4", "x-rate-limit-interval": "1s"},
                              json={"status": "ok", "message": {"total-results": len(items), "items": items}})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), headers={"User-Agent": pa.user_agent()})


def all_works() -> dict[str, dict]:
    return {d: pa.slim_work(i) for d, i in ITEMS.items()}


# ---------------------------------------------------------------------------
# The papers' fields
# ---------------------------------------------------------------------------


def test_a_paper_is_shown_by_first_and_last_author_journal_and_year():
    w = pa.slim_work(ITEMS[STEPHENSON_DOI])
    assert w["authors"][0] == ["Stephenson", "Emily"] and w["groups"][0].startswith("Cambridge Institute")
    assert pa.short_authors(w) == "Stephenson E et al. (last: Haniffa M)"
    assert pa.paper_line(w) == "Stephenson E et al. (last: Haniffa M), Nat Med 2021"
    assert w["journal"] == "Nat Med" and w["year"] == 2021
    assert pa.short_authors({"authors": [["Andrews", "Tallulah S."]]}) == "Andrews TS"
    assert pa.short_authors({"authors": [["Sampath Kumar", "Abhishek"], ["Meissner", "Alexander"]]}) == (
        "Sampath Kumar A, Meissner A")
    assert pa.short_authors({"authors": [], "groups": ["A consortium"]}) == "A consortium"
    assert pa.initials("Jean-Pierre") == "JP" and pa.fold("Göttgens") == "gottgens"
    # A long author list keeps its last author
    many = {"author": [{"family": f"A{i}", "given": "B"} for i in range(pa.MAX_AUTHORS + 50)]}
    w = pa.slim_work(many)
    assert len(w["authors"]) == pa.MAX_AUTHORS and w["n_authors"] == pa.MAX_AUTHORS + 50
    assert pa.short_authors(w).endswith(f"(last: A{pa.MAX_AUTHORS + 49} B)")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _found(q: str, works: dict | None = None) -> tuple[list[str], dict]:
    r = pi.search(datasets(), q=q, works=all_works() if works is None else works)
    return [d["dataset_version_id"] for d in r["results"]], r


def test_an_author_name_finds_the_dataset_and_says_why():
    """QA-13 F1: the label names a consortium, so "Stephenson" found nothing."""
    ids, r = _found("Stephenson", works={})
    assert ids == []  # without the Crossref table: as before
    for q in ("Stephenson", "stephenson covid", "Stephenson COVID-19", "Stephenson E", "Stephenson, Emily",
              "Haniffa", "Stephenson Haniffa 2021"):
        ids, r = _found(q)
        assert ids == [STEPHENSON_VID], q
        assert "partial" not in r, q
    res = _found("Stephenson COVID")[1]["results"][0]
    assert res["matched_by"] == ["first author: Stephenson E"]
    assert res["paper"]["line"] == "Stephenson E et al. (last: Haniffa M), Nat Med 2021"
    assert res["paper"]["authors"] == "Stephenson E et al. (last: Haniffa M)" and res["paper"]["year"] == 2021
    assert _found("Haniffa")[1]["results"][0]["matched_by"] == ["last author: Haniffa M"]
    # Every dataset with a paper shows it, matched by its fields or not
    ids, r = _found("liver")
    assert r["results"][0]["paper"]["authors"].startswith("Andrews") and "matched_by" not in r["results"][0]


def test_author_names_match_at_a_word_start_any_author_and_accents_ignored():
    liver, mouse = LISTING[3]["dataset_version_id"], LISTING[2]["dataset_version_id"]
    assert _found("MacParland")[0] == [liver]  # the last author
    assert _found("Hernandez")[0] == [mouse]  # "Hernández", middle of the list
    assert _found("Hernández")[0] == [mouse]
    assert _found("sampath kumar")[0] == [mouse]
    assert _found("Kumar")[1]["results"][0]["matched_by"] == ["first author: Sampath Kumar A"]
    assert _found("phenson")[0] == []  # inside a name: no
    # A word found only in the paper's title says so; one Discover's fields hold gives no reason
    ids, r = _found("spatiotemporal")
    assert ids == [mouse] and r["results"][0]["matched_by"] == ["paper title"]
    assert "matched_by" not in _found("multi-omics")[1]["results"][0]
    glioma = pa.slim_work(ITEMS["10.1002/mco2.71022"])
    assert "<i>" not in glioma["title"] and "IDH ‐Associated" in glioma["title"]
    # A consortium in the author list
    w = all_works()
    w[STEPHENSON_DOI]["groups"] = ["Example BioResource Collaboration"]
    w[STEPHENSON_DOI]["text"] = pa.search_text(w[STEPHENSON_DOI])
    ids, r = _found("bioresource collaboration", works=w)
    assert ids == [STEPHENSON_VID]


def test_an_author_match_counts_as_one_word_and_a_lead_authors_name_ranks_first():
    """A family name that is also a topic word must not push other datasets down; a name no
    dataset's fields hold puts the papers it leads (first or last author) first."""
    ds = datasets()
    works = all_works()
    # An author whose family name is a word in another dataset's title
    works["10.1002/hep4.1854"]["authors"].append(["Thymus", "Alex"])
    works["10.1002/hep4.1854"]["text"] = pa.search_text(works["10.1002/hep4.1854"])
    r = pi.search(ds, q="thymus", works=works)
    cells = [d["cell_count"] for d in r["results"]]
    assert len(cells) == 2 and cells == sorted(cells, reverse=True)  # most cells first, as asked
    # ("Thymus" is the liver paper's last author now, but a word in a dataset's title: no reordering)
    # A name no dataset's fields hold puts the papers it leads first, then the others
    ds = datasets()
    stephenson_ds = next(d for d in ds if d["dataset_version_id"] == STEPHENSON_VID)
    stephenson_ds["cell_count"] = 10
    works = all_works()
    glioma = works["10.1002/mco2.71022"]
    glioma["authors"].insert(3, ["Stephenson", "Alex"])
    glioma["text"] = pa.search_text(glioma)
    r = pi.search(ds, q="stephenson", works=works)
    assert [d["dataset_version_id"] for d in r["results"]] == [STEPHENSON_VID, LISTING[0]["dataset_version_id"]]
    assert r["results"][1]["matched_by"] == ["author: Stephenson A"]
    r = pi.search(ds, q="stephenson", works=works, sort="size")
    assert r["results"][0]["dataset_version_id"] == STEPHENSON_VID
    # A partial match: an author word counts like any other word
    r = pi.search(datasets(), q="Stephenson zebrafish", works=all_works())
    assert [d["dataset_version_id"] for d in r["results"]] == [STEPHENSON_VID]
    assert r["partial"]["not_found_together"] == ["zebrafish"]


# ---------------------------------------------------------------------------
# The Crossref table and its batch
# ---------------------------------------------------------------------------


DOIS = [str(r["collection_doi"]) for r in LISTING] + [STEPHENSON_DOI, "10.9999/not-in-crossref"]


def test_one_list_query_per_50_dois_cached_on_disk_and_never_asked_again(tmp_path, monkeypatch):
    fake = FakeCrossref()
    sleeps: list[float] = []
    store = pa.AuthorStore(tmp_path, client_factory=fake.client, sleep=sleeps.append)
    st = store.ensure(DOIS, allowed=True, offline=False, wait=True)
    assert st.state == "ready" and st.n_papers == 6 and st.n_known == 5 and st.note() is None
    assert len(fake.requests) == 1 and store.requests == 1
    req = fake.requests[0]
    assert req.headers["user-agent"].startswith("scView/") and pa.REPO_URL in req.headers["user-agent"]
    assert "mailto" not in req.url.params  # no address unless an admin sets one
    assert req.url.params["select"] == pa.SELECT and req.url.params["rows"] == "6"
    assert store.works()[STEPHENSON_DOI]["authors"][0] == ["Stephenson", "Emily"]
    assert (tmp_path / "public_import" / pa.CACHE_FILE).is_file()
    # A restart reads the table: no request, also not for the DOI Crossref does not have
    again = pa.AuthorStore(tmp_path, client_factory=fake.client, sleep=sleeps.append)
    assert again.ensure(DOIS, allowed=True, offline=False, wait=True).state == "ready"
    assert len(fake.requests) == 1
    # ... until it is a month old
    data = json.loads((tmp_path / "public_import" / pa.CACHE_FILE).read_text())
    data["works"]["10.9999/not-in-crossref"]["checked"] -= pa.MISSING_TTL + 1
    (tmp_path / "public_import" / pa.CACHE_FILE).write_text(json.dumps(data))
    third = pa.AuthorStore(tmp_path, client_factory=fake.client, sleep=sleeps.append)
    third.ensure(DOIS, allowed=True, offline=False, wait=True)
    assert len(fake.requests) == 2 and fake.requests[1].url.params["filter"] == "doi:10.9999/not-in-crossref"
    # Many DOIs: 50 a request, spaced by the rate Crossref reports (4 a second)
    many = [f"10.5555/x{i}" for i in range(120)]
    pa.AuthorStore(tmp_path / "b", client_factory=fake.client, sleep=sleeps.append).ensure(
        many, allowed=True, offline=False, wait=True)
    assert len(fake.requests) == 5 and sleeps[-2:] == [0.25, 0.25]


def test_the_polite_pool_address_is_sent_only_when_set(tmp_path, monkeypatch):
    from scview import config

    assert Settings().CROSSREF_MAILTO == "" and Settings().CROSSREF_LOOKUP is True
    monkeypatch.setattr(config, "get_settings", lambda: Settings(CROSSREF_MAILTO="admin@example.org"))
    fake = FakeCrossref()
    pa.AuthorStore(tmp_path, client_factory=fake.client).ensure(DOIS, allowed=True, offline=False, wait=True)
    assert fake.requests[0].url.params["mailto"] == "admin@example.org"


def test_a_429_waits_its_retry_after_and_a_failure_leaves_the_search_working(tmp_path):
    fake = FakeCrossref(status=[429, 200], retry_after="3")
    sleeps: list[float] = []
    store = pa.AuthorStore(tmp_path, client_factory=fake.client, sleep=sleeps.append)
    assert store.ensure(DOIS, allowed=True, offline=False, wait=True).state == "ready"
    assert sleeps == [3.0] and len(fake.requests) == 2
    # 429 every time: the batch stops, the search says so in one sentence, and the next search
    # does not ask again at once
    fake = FakeCrossref(status=[429] * 10, retry_after="600")
    sleeps.clear()
    store = pa.AuthorStore(tmp_path / "b", client_factory=fake.client, sleep=sleeps.append)
    st = store.ensure(DOIS, allowed=True, offline=False, wait=True)
    assert st.state == "failed" and len(fake.requests) == pa.RETRIES_429 + 1
    assert sleeps == [pa.MAX_RETRY_AFTER] * pa.RETRIES_429
    assert st.note().startswith("Author search is not available just now: Crossref could not be reached")
    assert store.ensure(DOIS, allowed=True, offline=False).state == "failed"
    assert len(fake.requests) == pa.RETRIES_429 + 1
    # Down: the same, and the search reads the other fields
    down = FakeCrossref(fail=True)
    store = pa.AuthorStore(tmp_path / "c", client_factory=down.client)
    st = store.ensure(DOIS, allowed=True, offline=False, wait=True)
    assert st.state == "failed" and "ConnectError" in st.note()
    ids = [d["dataset_version_id"] for d in pi.search(datasets(), q="covid", works=store.works())["results"]]
    assert ids == [STEPHENSON_VID]


def test_off_and_zero_network_make_no_request(tmp_path):
    fake = FakeCrossref()
    store = pa.AuthorStore(tmp_path, client_factory=fake.client)
    st = store.ensure(DOIS, allowed=False, offline=False, wait=True)
    assert st.state == "off" and "CROSSREF_LOOKUP" in st.note()
    st = store.ensure(DOIS, allowed=True, offline=True, wait=True)
    assert st.state == "offline" and "PUBLIC_IMPORT_LOCAL_DIR" in st.note()
    assert fake.requests == []
    # A table fetched elsewhere and copied in is read with no request
    pa.AuthorStore(tmp_path / "net", client_factory=fake.client).ensure(DOIS, allowed=True, offline=False,
                                                                       wait=True)
    (tmp_path / "public_import").mkdir()
    (tmp_path / "public_import" / pa.CACHE_FILE).write_bytes(
        (tmp_path / "net" / "public_import" / pa.CACHE_FILE).read_bytes())
    n = len(fake.requests)
    copied = pa.AuthorStore(tmp_path, client_factory=fake.client)
    st = copied.ensure(DOIS, allowed=True, offline=True)
    assert st.n_known == 5 and STEPHENSON_DOI in copied.works() and len(fake.requests) == n


# ---------------------------------------------------------------------------
# The route and the MCP tool
# ---------------------------------------------------------------------------


@pytest.fixture()
def discover(monkeypatch):
    """Discover's listing (the fixture + Stephenson 2021) and Crossref, both faked."""
    from scview.api.v1 import public_import as api

    listing = json.loads(json.dumps(LISTING)) + [stephenson()]
    f = FakeDiscover()

    def handler(request):
        if str(request.url) == f"{pi.API_BASE}/datasets":
            f.listing_calls += 1
            return httpx.Response(200, json=listing)
        return httpx.Response(404, json={})

    f.handler = handler
    monkeypatch.setattr(pi, "new_client", f.client)
    crossref = FakeCrossref()
    monkeypatch.setattr(pa, "new_client", crossref.client)
    api._catalogs.clear()
    yield crossref
    api._catalogs.clear()


def _join(settings: Settings) -> None:
    t = pa.store(settings.DATA_DIR)._thread
    if t is not None:
        t.join(10)


@pytest.mark.asyncio
async def test_api_fetches_authors_in_the_background_then_finds_by_author(client, discover, test_settings):
    discover.gate = threading.Event()  # Crossref answers only once the first search has replied
    r = await client.get(f"{API}/public-import/discover/datasets", params={"q": "Stephenson COVID"})
    assert r.status_code == 200
    first = r.json()
    # The first search does not wait: it says the names are coming
    assert first["authors"]["state"] == "fetching"
    assert first["partial"]["not_found_together"] == ["stephenson"]  # "covid" alone, so far
    assert first["authors_note"] == ("Author names are being fetched from Crossref (0 of 5 papers so far): "
                                     "search again in a few seconds to include them.")
    discover.gate.set()
    _join(test_settings)
    r = await client.get(f"{API}/public-import/discover/datasets", params={"q": "Stephenson COVID"})
    body = r.json()
    assert body["total"] == 1 and body["results"][0]["dataset_version_id"] == STEPHENSON_VID
    assert body["results"][0]["matched_by"] == ["first author: Stephenson E"]
    assert body["authors"] == {"state": "ready", "n_papers": 5, "n_known": 5} and "authors_note" not in body
    assert len(discover.requests) == 1  # five DOIs: one request, once
    # The dataset's detail shows its paper, from the table on disk
    r = await client.get(f"{API}/public-import/discover/datasets/{STEPHENSON_VID}")
    assert r.json()["paper"]["line"] == "Stephenson E et al. (last: Haniffa M), Nat Med 2021"
    assert len(discover.requests) == 1


@pytest.mark.asyncio
async def test_api_says_when_author_search_is_off_or_down(client, discover, test_settings, monkeypatch):
    test_settings.CROSSREF_LOOKUP = False
    r = (await client.get(f"{API}/public-import/discover/datasets", params={"q": "Stephenson"})).json()
    assert r["total"] == 0 and r["authors"]["state"] == "off" and "CROSSREF_LOOKUP" in r["authors_note"]
    r = (await client.get(f"{API}/public-import/discover/datasets")).json()
    assert "authors_note" not in r  # no words, no note
    test_settings.CROSSREF_LOOKUP = True
    test_settings.PUBLIC_IMPORT_LOCAL_DIR = "/nonexistent"
    r = (await client.get(f"{API}/public-import/discover/datasets", params={"q": "covid"})).json()
    assert r["total"] == 1 and r["authors"]["state"] == "offline"
    assert discover.requests == []
    test_settings.PUBLIC_IMPORT_LOCAL_DIR = ""
    discover.fail = True
    await client.get(f"{API}/public-import/discover/datasets", params={"q": "covid"})
    _join(test_settings)
    r = (await client.get(f"{API}/public-import/discover/datasets", params={"q": "covid"})).json()
    assert r["total"] == 1 and r["authors"]["state"] == "failed"
    assert r["authors_note"].startswith("Author search is not available just now")


@pytest.mark.asyncio
async def test_mcp_search_shows_the_paper_and_why(client, discover, test_settings):
    from tests.test_mcp import _call

    await client.get(f"{API}/public-import/discover/datasets")  # starts the batch
    _join(test_settings)
    r = await _call("search_public_datasets", {"query": "Stephenson COVID-19 PBMC"})
    # "PBMC" is in no field of this record: the most words, Stephenson's dataset among them
    top = next(d for d in r["datasets"] if d["dataset_version_id"] == STEPHENSON_VID)
    assert top["paper"] == "Stephenson E et al. (last: Haniffa M), Nat Med 2021"
    assert top["matched_by"] == ["first author: Stephenson E"]
    r = await _call("search_public_datasets", {"query": "Stephenson"})
    assert [d["dataset_version_id"] for d in r["datasets"]] == [STEPHENSON_VID] and "authors_note" not in r
