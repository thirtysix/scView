"""Long computations working on a dataset now, for ``GET /datasets/{id}/activity`` (v0.93).

A pipeline run says itself there (``processing.active_run``), and so does an edit that
holds the dataset's lock. Most streamed analyses (copy number, the variable-gene check,
layout stability, NMF programs, spot composition, ATAC steps, ...) do neither while they
compute: they read the dataset for minutes and take the edit lock only to save. The v0.92
live check had the header saying "ready" through a whole copy-number run.

Each such route enters this registry for as long as its computation runs: ``tracked``
wraps a stream's event generator (entered at its first event, left when it ends, fails,
is cancelled or its client goes away), ``enter`` gives a one-shot ``leave`` for work that
outlives its stream (the motif scan, storing by rows). Several may run at once.
In process memory only: the backend is one uvicorn worker.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

# kind -> what the page says ("running: Copy number"). Every kind a route enters is here.
LABELS: dict[str, str] = {
    "cnv": "Copy number",
    "count_split": "Count-split markers",
    "variable_gene_check": "Variable-gene check",
    "merge_check": "Merge check",
    "resolution_sweep": "Resolution sweep",
    "keep_resolution": "Clustering",
    "layout_stability": "Layout stability",
    "gene_programs": "Gene programs",
    "spot_composition": "Spot composition",
    "spot_composition_check": "Spot composition self-check",
    "deconvolution_check": "Deconvolution self-check",
    "wnn": "WNN",
    "atac_run": "ATAC analysis",
    "atac_wnn": "WNN (RNA + ATAC)",
    "atac_differential": "Differential peaks",
    "atac_links": "Peak-gene links",
    "atac_chromvar": "chromVAR",
    "motif_scan": "Motif scan",
    "fragment_qc": "Fragment QC",
    "milo": "Milo",
    "milo_de": "Milo DE",
    "velocity": "RNA velocity",
    "mixscape": "Mixscape",
    "learned_gate": "Learned gate",
    "communication": "Ligand-receptor",
    "communication_compare": "Ligand-receptor comparison",
    "batch_compare": "Batch correction comparison",
    "marker_panel": "Marker panel",
    "reference_mapping": "Reference mapping",
    "de_audit": "DE audit",
    "de_compare": "Differential expression",
    "pseudobulk_de": "Pseudobulk DE",
    "transcripts_index": "Transcript index",
    "spatial_domains": "Spatial domains",
    "nhood_enrichment": "Neighbourhood enrichment",
    "spatial_niches": "Composition niches",
    "cooccurrence": "Co-occurrence",
    "spatial_autocorr": "Moran's I",
    "study_planner": "Study planner",
    "export": "Export",
    "store_by_rows": "Storing by rows",
    "pseudotime": "Pseudotime",
    "paga": "PAGA",
    "geneset_score": "Gene-set scoring",
    "tf_activity": "TF and pathway activity",
    "cytokines": "Cytokine response",
}


@dataclass(frozen=True)
class Compute:
    dataset_id: str
    kind: str
    label: str
    started: datetime

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "label": self.label, "started": self.started.isoformat()}


_lock = threading.Lock()  # a motif scan leaves from its own thread
_entries: dict[int, Compute] = {}
_ids = itertools.count(1)


def enter(dataset_id: str, kind: str) -> Callable[[], None]:
    """Say ``kind`` is computing on ``dataset_id`` until the returned ``leave`` is called
    (from any thread; a second call does nothing). An unknown kind raises KeyError."""
    entry = Compute(dataset_id, kind, LABELS[kind], datetime.now(timezone.utc))
    with _lock:
        token = next(_ids)
        _entries[token] = entry

    def leave() -> None:
        with _lock:
            _entries.pop(token, None)

    return leave


@contextmanager
def computing(dataset_id: str, kind: str) -> Iterator[None]:
    """``enter`` for the body of a ``with``: left on return, error and cancellation."""
    leave = enter(dataset_id, kind)
    try:
        yield
    finally:
        leave()


async def tracked(dataset_id: str, kind: str, events: AsyncIterator[str]) -> AsyncIterator[str]:
    """``events``, with ``kind`` entered from its first event until it ends. A client that
    goes away closes this generator (``sse.keepalive``), which closes ``events`` first, so
    its own clean-up has run when the entry goes."""
    leave = enter(dataset_id, kind)
    try:
        async for item in events:
            yield item
    finally:
        try:
            aclose = getattr(events, "aclose", None)
            if aclose is not None:
                await aclose()
        finally:
            leave()


def running(dataset_id: str) -> list[dict[str, str]]:
    """The computations on ``dataset_id`` now, the earliest first."""
    with _lock:
        found = [e for e in _entries.values() if e.dataset_id == dataset_id]
    return [e.to_dict() for e in sorted(found, key=lambda e: e.started)]
