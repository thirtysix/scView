"""v1.05: the co-pilot gets every stored result of a kind, not only the newest
(QA round 14: asked about a DE trend that existed as an older result, it said there
was none), and a composition / DE fact says which cells it used and how the samples
were paired or blocked (sub-shares were read as shares of all cells). Also: why there
is no literature on a server without literature search, and which column scView took
as the condition."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scview.api.v1.de import differential_expression_trend
from scview.core import composition as comp
from scview.core import pseudobulk, result_facts, results_store
from scview.core.assistant import build_grounding_context
from scview.core.claims import Vocab, check_answer, resolve_tag
from scview.core.composition import composition_test
from scview.core.rag.router import asks_for_literature
from tests.test_composition_design import _obs as _depot_obs
from tests.test_de_trend_api import _req
from tests.test_mcp import msigdb_dir, test_settings  # noqa: F401 - fixtures
from tests.test_pseudobulk_trend import _adata

API = "/api/v1"


class _StoredAdaptor:
    """An adaptor the results store can file results for (its path names the dataset)."""

    def __init__(self, root: Path, dataset_id: str, adata: ad.AnnData) -> None:
        self.h5ad_path = str(root / "derived" / dataset_id / "data.h5ad")
        self.adata = adata

    def cells_fingerprint(self) -> str:
        return hashlib.sha256("\n".join(self.adata.obs_names).encode()).hexdigest()[:16]

    # what build_grounding_context reads besides the stored results
    def n_cells(self):
        return self.adata.n_obs

    def n_genes(self):
        return self.adata.n_vars

    def available_embeddings(self):
        return []

    def protein_info(self):
        return None

    def obs_columns_info(self):
        return []

    def marker_columns(self):
        return []


class _DM:
    def __init__(self, adaptor):
        self.adaptor = adaptor

    async def get_or_load_dataset(self, _id):
        return self.adaptor

    def dataset_name(self, dataset_id):
        return dataset_id

    async def reserve(self, *_a, **_k):
        return None

    def hold_read(self, *_a, **_k):
        return lambda: None


def _fact(ref: str, title: str, terms=(), when=None, rid=None) -> result_facts.Fact:
    return result_facts.Fact(ref=ref, title=title, detail=f"{title}: 12 of 300 genes", lines=["- more"],
                             terms=tuple(terms), when=when, result_id=rid)


# --- the layout (core/result_facts.py) -------------------------------------------


def test_one_result_reads_as_before_and_several_get_an_index():
    one = [_fact("result:x:aaaa1111", "A vs B")]
    lines, cites = result_facts.block("Things", one)
    assert lines[:3] == ["\n## Things", "- A vs B: 12 of 300 genes [result:x:aaaa1111].", "- more"]
    assert [c[0] for c in cites] == ["result:x:aaaa1111"]

    many = [_fact(f"result:x:{i:08d}", f"run {i}", terms=[f"L{i}"], when=1.7e9 - i, rid=f"{i:08d}")
            for i in range(5)]
    lines, cites = result_facts.block("Things", many, query="what changed at L3?")
    text = "\n".join(lines)
    assert "## Things: 5 results, newest first (cite each by its own tag)" in text
    for i in range(5):  # every result has its index line and a source to cite
        assert f"- [result:x:{i:08d}] run {i} (" in text
    assert [c[0] for c in cites] == [f"result:x:{i:08d}" for i in range(5)]
    # numbers for the newest, the one the question names (L3), then the next newest
    full = [c[0] for c in cites if not c[2].endswith("its numbers are not in the context")]
    assert full == ["result:x:00000000", "result:x:00000001", "result:x:00000003"]
    assert "### [result:x:00000003] run 3" in text and "### [result:x:00000004]" not in text
    assert ("- Numbers are given for 3 of the 5 listed: the newest and those the question names. For "
            "another, say it exists by its tag") in text
    assert "run 4 (" in text and "listed only, its numbers are not in this context" in text


def test_the_cap_on_listed_results_is_stated(monkeypatch):
    monkeypatch.setattr(result_facts, "MAX_LISTED", 3)
    lines, cites = result_facts.block("Things", [_fact(f"result:x:{i}", f"run {i}") for i in range(5)])
    assert "- 2 older results of this kind are not listed (at most 3 are)." in lines
    assert len(cites) == 3


def test_the_result_on_screen_and_the_highlighted_group_get_their_numbers(monkeypatch):
    monkeypatch.setattr(result_facts, "MAX_FULL", 2)
    facts = [_fact(f"result:x:{i}", f"run {i}", terms=["Mono"] if i == 2 else (), rid=f"id{i}")
             for i in range(4)]
    assert result_facts.choose(facts, view_context={"on_screen": {"kind": "de", "id": "id3"}}) == [0, 3]
    assert result_facts.choose(facts, view_context={"highlighted": {"column": "ct", "value": "Mono"}}) == [0, 2]
    assert result_facts.score(facts[2], "in mono cells") == 1  # whole words, any case
    assert result_facts.score(facts[2], "monocytes") == 0
    within = _fact("r", "t", terms=["Monocyte CD14", "V1"])
    assert result_facts.score(within, "In CD14 monocytes, what peaks?") == 1  # words in any order
    assert result_facts.score(within, "at V10") == 0 and result_facts.score(within, "at v1?") == 1


# --- pseudobulk DE: every run, each by its own tag --------------------------------


async def test_every_pseudobulk_run_reaches_the_copilot_and_the_older_one_is_cited(tmp_path, monkeypatch):
    a = _adata()
    a.obs["compartment"] = pd.Categorical(["Mono"] * a.n_obs)
    adaptor = _StoredAdaptor(tmp_path, "x", a)
    dm = _DM(adaptor)
    first = await differential_expression_trend("x", _req(), dm)  # L1 < ... < L5, all cells
    second = await differential_expression_trend(
        "x", _req(levels=["L1", "L2", "L3"], within_column="compartment", within_value="Mono"), dm)
    third = await differential_expression_trend("x", _req(levels=["L2", "L3", "L4"]), dm)
    results_store.flush()
    ids = [r.result_id[:8] for r in (third, second, first)]  # newest first

    monkeypatch.setattr(result_facts, "MAX_FULL", 2)
    context, sources = build_grounding_context(adaptor, {"groups"}, query="Which genes rise from L1 to L5?")
    refs = [s.ref for s in sources if s.ref.startswith("result:pseudobulk")]
    assert refs == [f"result:pseudobulk:{i}" for i in ids]  # all three, each citable
    assert "## Pseudobulk DE (donors as replicates): 3 results, newest first" in context
    # numbers: the newest, and the oldest because the question names L5 (only it has L5)
    assert f"### [result:pseudobulk:{ids[0]}]" in context and f"### [result:pseudobulk:{ids[2]}]" in context
    assert f"- [result:pseudobulk:{ids[1]}] Mono: trend over L1 < L2 < L3" in context
    assert "listed only, its numbers are not in this context" in context
    # the subset run says which cells it used, and every run its model
    by_ref = {f.ref: f.detail for f in pseudobulk.copilot_facts(adaptor)}
    assert "cells within compartment = Mono" in by_ref[f"result:pseudobulk:{ids[1]}"]
    assert "all cells; one sample per 'donor' value; model ~" in by_ref[f"result:pseudobulk:{ids[2]}"]

    # The claims ledger checks a sentence that cites the older result by its tag.
    n_sig = sum(g.pval_adj < 0.05 for g in first.genes)
    old = f"result:pseudobulk:{ids[2]}"
    assert resolve_tag(old, [s.ref for s in sources]) == [old]
    assert set(resolve_tag("pseudobulk", [s.ref for s in sources])) == set(refs)
    vocab = Vocab(genes=frozenset(), groups=["L1", "L5"], numeric_groups=frozenset())
    claim, = check_answer(f"{n_sig} genes have a linear trend from L1 to L5 [{old}].", sources, context, vocab)
    assert claim.verdict == "supported", claim.reason


async def test_the_last_run_keeps_its_id_before_the_store_write_lands(tmp_path):
    a = _adata()
    adaptor = _StoredAdaptor(tmp_path, "y", a)
    r = await differential_expression_trend("y", _req(), _DM(adaptor))
    facts = pseudobulk.copilot_facts(adaptor)  # whether or not the write has landed
    results_store.flush()
    again = pseudobulk.copilot_facts(adaptor)
    assert [f.ref for f in facts] == [f.ref for f in again] == [f"result:pseudobulk:{r.result_id[:8]}"]


# --- composition: what the shares are shares of, and the blocking -----------------


def test_composition_facts_say_the_subset_and_the_blocking_and_list_every_run(tmp_path):
    obs = _depot_obs()
    obs["klass"] = obs["group"].map({"g0": "T", "g1": "T", "g2": "M"})
    obs = obs.astype("category")
    adata = ad.AnnData(np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
    adaptor = _StoredAdaptor(tmp_path, "z", adata)
    plain = composition_test(adata.obs, "depot", "sample", "group")
    within = composition_test(adata.obs, "depot", "sample", "group", covariates=["donor_id"],
                              within_column="klass", within_values=["T"])
    ids = [comp.remember(adaptor, plain), comp.remember(adaptor, within)]
    results_store.flush()

    lines, cites = comp.grounding_lines(adaptor, adata.obs)
    refs = [c[0] for c in cites]
    assert refs == [f"result:composition:{ids[1][:8]}", f"result:composition:{ids[0][:8]}"]
    sub, whole = cites[0][1], cites[1][1]
    assert "shares of the cells within klass = T, " in sub and "cells (not of all cells)" in sub
    assert "blocked on / adjusted for donor_id (a term in the model)" in sub
    assert "independent" not in sub and "unpaired" not in sub
    assert "shares of all cells" in whole
    assert "samples treated as independent (no donor term in the model)" in whole
    text = "\n".join(lines)
    assert re.search(r"- g0: [\d.]+% -> [\d.]+% of T cells \(ING -> PG\)", text)
    assert "Composition tests (samples as replicates, propeller-style): 2 results" in text

    # the same comparison run again is listed once
    comp.remember(adaptor, composition_test(adata.obs, "depot", "sample", "group"))
    results_store.flush()
    _, cites = comp.grounding_lines(adaptor, adata.obs)
    assert len(cites) == 2


# --- literature search not set up -------------------------------------------------


def _register(dm, did: str) -> str:
    d = Path(dm.data_dir) / "uploads" / did
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps({"id": did, "name": did, "status": "ready"}))
    a = ad.AnnData(np.random.default_rng(0).poisson(0.3, size=(60, 20)).astype("float32"))
    a.var_names = [f"G{i}" for i in range(20)]
    a.obs_names = [f"C{i}" for i in range(60)]
    a.obs["cluster"] = pd.Categorical(["A"] * 30 + ["B"] * 30)
    a.write_h5ad(d / "data.h5ad")
    return did


async def test_a_literature_question_without_literature_search_is_told_why(client, dataset_manager):
    assert asks_for_literature("What does the literature say about cluster A?")
    assert asks_for_literature("Is this reported in other studies?")
    assert not asks_for_literature("Which genes mark cluster A?")
    did = _register(dataset_manager, "lit1")
    r = await client.post(f"{API}/datasets/{did}/assistant/chat",
                          json={"query": "What does the literature say about cluster A?"})
    assert r.status_code == 200, r.text
    body = r.json()  # no LLM key in tests: the answer lays out the context
    assert ("Literature and tutorial search is not set up on this scView server (no literature database "
            "is configured on it)") in body["answer"]
    assert "not that scView lacks it" in body["answer"]
    assert "app:literature" in [s["ref"] for s in body["sources"]]
    r = await client.post(f"{API}/datasets/{did}/assistant/chat", json={"query": "Which genes mark cluster A?"})
    assert "app:literature" not in [s["ref"] for s in r.json()["sources"]]


# --- the condition column ---------------------------------------------------------


def test_the_summary_says_the_condition_was_taken_by_name_and_when_it_is_a_donor_trait(tmp_path):
    obs = pd.DataFrame({
        "donor_id": [f"d{i // 20}" for i in range(120)],
        "visit": [f"V{(i // 10) % 2 + 1}" for i in range(120)],
        "CMV_status": ["pos" if (i // 20) % 2 else "neg" for i in range(120)],
    }, index=[f"c{i}" for i in range(120)]).astype("category")
    adata = ad.AnnData(np.zeros((120, 2), dtype=np.float32), obs=obs)
    context, _ = build_grounding_context(_StoredAdaptor(tmp_path, "w", adata), {"markers"})
    line = next(ln for ln in context.splitlines() if ln.startswith("- Condition column 'CMV_status'"))
    assert "scView took it as a condition from its name" in line and "the user can name it" in line
    assert ("Each 'donor_id' value has one 'CMV_status' value, so it describes the donors, not a treatment "
            "or time point") in line
