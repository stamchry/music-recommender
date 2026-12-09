import numpy as np
import pytest

from src.scoring import (
    apply_norm_damping,
    damped_item_factors,
    item_norms,
    norm_percentiles,
)


def test_full_damping_switches_from_norm_to_cosine():
    factors = np.array([[10.0, 0.0], [1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    user = np.array([1.0, 1.0], dtype=np.float32)

    raw_scores = factors @ user
    assert int(np.argmax(raw_scores)) == 0

    damped = damped_item_factors(factors, 1.0)
    damped_scores = damped @ user
    assert int(np.argmax(damped_scores)) == 1


def test_apply_norm_damping_resets_cached_gram_matrix():
    class Model:
        item_factors = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
        _YtY = "stale"

    model = apply_norm_damping(Model(), 0.5)
    assert model._YtY is None
    assert np.isclose(np.linalg.norm(model.item_factors[0]), np.sqrt(5.0))


def test_zero_exponent_is_a_noop():
    factors = np.array([[3.0, 4.0]], dtype=np.float32)
    out = damped_item_factors(factors, 0.0)
    assert out is factors


def test_zero_vectors_are_safe():
    factors = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    out = damped_item_factors(factors, 1.0)
    assert np.all(out[0] == 0.0)
    assert np.isclose(np.linalg.norm(out[1]), 1.0)


def test_norm_percentiles_are_monotonic():
    norms = np.array([1.0, 2.0, 3.0, 4.0])
    pcts = norm_percentiles(norms)
    assert list(pcts) == [25.0, 50.0, 75.0, 100.0]


def test_item_norms_matches_manual():
    factors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    assert np.allclose(item_norms(factors), [5.0, 0.0])
