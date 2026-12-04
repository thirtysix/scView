"""scanpy's UMAP with umap-learn's layout epochs run without the GIL (v0.92).

umap-learn compiles one epoch of the layout's optimisation with ``numba.njit`` and no
``nogil``, so each epoch holds the GIL from start to end. With one uvicorn worker that
stops the event loop: on a 100,064-cell large-mode run (2 CPUs) ``GET /system/memory``,
which touches no dataset, took up to 3.5 s through the whole UMAP step, and py-spy showed the run
thread in ``optimize_layout_euclidean`` holding the GIL (QA round 10 saw 13-15 s on a busier
machine). The same function compiled with ``nogil=True`` gives the same layout bit for bit
(the flag only lets go of the GIL during the call; the arrays it writes belong to the call).

Use ``umap(adata, **kwargs)`` for every ``sc.tl.umap`` in the server (a guard test scans the
source); the replay script keeps plain ``sc.tl.umap``.
"""

from __future__ import annotations

import threading

# umap-learn 0.5.12: module-level dispatchers of ``_optimize_layout_euclidean_single_epoch``
_EPOCH = {"_nb_optimize_layout_euclidean_single_epoch": False,
          "_nb_optimize_layout_euclidean_single_epoch_parallel": True}
_lock = threading.Lock()


def release_gil() -> bool:
    """Swap umap-learn's epoch dispatchers for the same function compiled with ``nogil``,
    once per process. False when umap-learn has no such dispatchers (another version):
    the layout then runs as before."""
    import numba
    import umap.layouts as layouts

    fn = getattr(layouts, "_optimize_layout_euclidean_single_epoch", None)
    with _lock:
        done = True
        for name, parallel in _EPOCH.items():
            d = getattr(layouts, name, None)
            if fn is None or d is None:
                done = False
                continue
            if not getattr(d, "targetoptions", {}).get("nogil"):
                setattr(layouts, name, numba.njit(fn, fastmath=True, parallel=parallel, nogil=True))
        return done


def umap(adata, **kwargs) -> None:
    """``sc.tl.umap(adata, **kwargs)`` with the layout's epochs off the GIL."""
    import scanpy as sc

    release_gil()
    sc.tl.umap(adata, **kwargs)
