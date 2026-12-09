"""Inference-time scoring helpers.

ALS item factors are not scale-free: an item that is played thousands of times
by a handful of power users can end up with a very large vector norm.  A plain
dot product then rewards that magnitude even when the direction (cosine) is a
poor match for the listener.  See the evaluation notes in README.md for the
``Die drei ???`` example.

The helpers here apply a configurable norm damping at inference time:

    score_i = <u, v_i> / ||v_i|| ** exponent

``exponent=0`` keeps the original dot product, ``exponent=1`` is cosine
ranking, and ``0 < exponent < 1`` is a tunable compromise.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def item_norms(item_factors: np.ndarray) -> np.ndarray:
    """Return the L2 norm of every item factor row."""
    return np.linalg.norm(item_factors, axis=1)


def damped_item_factors(item_factors: np.ndarray, exponent: float) -> np.ndarray:
    """Return item factors scaled by ``1 / ||v|| ** exponent``.

    Zero vectors are left untouched (a separate safety guard keeps their norm
    at zero instead of dividing by zero).
    """
    if exponent <= 0:
        return item_factors

    norms = item_norms(item_factors)
    safe_norms = np.where(norms > 0, norms, 1.0)
    scale = safe_norms ** float(exponent)
    damped = item_factors / scale[:, None]
    return damped.astype(item_factors.dtype, copy=False)


def apply_norm_damping(model: Any, exponent: float) -> Any:
    """Apply norm damping to an ALS model in place and invalidate cached Gram matrix.

    ``implicit`` caches ``YtY`` for fold-in recommendations.  After changing
    ``item_factors`` the cached matrix must be recomputed; ``None`` lets the
    property rebuild it lazily on the next call.
    """
    factors = getattr(model, "item_factors", None)
    if factors is None or exponent <= 0:
        return model

    model.item_factors = damped_item_factors(np.asarray(factors), exponent)

    # implicit >= 0.6 stores the Gram matrix in ``_YtY``; setting it to None
    # makes the ``YtY`` property recompute it from the damped factors.
    if hasattr(model, "_YtY"):
        try:
            model._YtY = None
        except Exception:
            pass

    return model


def norm_percentiles(norms: np.ndarray) -> np.ndarray:
    """Return the percentile rank (0-100) of every norm within the catalog."""
    if len(norms) == 0:
        return norms
    order = np.argsort(norms, kind="mergesort")
    sorted_norms = norms[order]
    # Rank position of each original item, with ties mapped to the right edge.
    ranks = np.searchsorted(sorted_norms, norms, side="right")
    return ranks / len(norms) * 100.0
