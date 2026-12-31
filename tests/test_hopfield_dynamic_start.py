"""Warm-up end: shared center, variance scale, and k-means++ prototypes."""

import json
from pathlib import Path

import numpy as np
import pytest

from fabricpc.hopfield import HopfieldDynamicConfig, initialize_hopfield_dynamic
from fabricpc.hopfield.dynamic_start import draw_centroids, start_hopfield_dynamic

CASE = json.loads(
    (Path(__file__).parent / "reference" / "hopfield_dynamic.json").read_text(
        encoding="utf-8"
    )
)["start"]
CONFIG = HopfieldDynamicConfig(
    node_name="embedding", max_memories=7, initial_memories=4
)


def start(latents, config=CONFIG, **options):
    latents = np.asarray(latents)
    empty = initialize_hopfield_dynamic(config, latents.shape[1])
    return start_hopfield_dynamic(config, empty, latents, **{"seed": 0, **options})


def test_start_matches_reference_from_the_same_centroids():
    state = start(CASE["latents"], centroids=CASE["centroids"])

    for name in ("memory", "uncertainty", "center", "variance_scale"):
        np.testing.assert_allclose(
            getattr(state, name), CASE[name], rtol=1e-5, atol=1e-5, err_msg=name
        )
    np.testing.assert_array_equal(state.active_mask, CASE["active_mask"])
    assert state.ready
    assert int(state.version) == 1
    assert not np.any(state.velocity)


def test_kmeans_plus_plus_covers_separated_modes_and_is_reproducible():
    rng = np.random.default_rng(3)
    modes = 100.0 * np.eye(4)
    points = np.repeat(modes, 25, axis=0) + rng.normal(size=(100, 4))

    drawn = draw_centroids(points, 4, np.random.default_rng(0))
    assert sorted(drawn.argmax(axis=1)) == [0, 1, 2, 3]

    first, second = start(points, seed=5), start(points, seed=5)
    np.testing.assert_array_equal(first.memory, second.memory)
    found = np.asarray(first.memory)[:4]
    np.testing.assert_allclose(
        found[found.argmax(axis=1).argsort()],
        points.reshape(4, 25, 4).mean(axis=1),
        rtol=1e-5,
        atol=1e-5,
    )


def test_prototype_on_the_center_gets_a_direction():
    config = HopfieldDynamicConfig(
        node_name="embedding",
        max_memories=2,
        initial_memories=1,
        min_active_memories=1,
    )
    # One cluster always settles on the shared center.
    state = start([[1.0, 1.0], [-1.0, -1.0], [2.0, -2.0], [-2.0, 2.0]], config)
    np.testing.assert_allclose(state.center, [0.0, 0.0], atol=1e-7)
    expected = np.sqrt(float(state.variance_scale)) * 1e-2
    np.testing.assert_allclose(state.memory[0], [expected, 0.0], rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "latents, error",
    [
        (np.ones((4, 3)), ValueError),
        (np.ones((9, 3)), ValueError),
        (np.full((9, 3), np.nan), FloatingPointError),
    ],
)
def test_unusable_latents_are_rejected(latents, error):
    with pytest.raises(error):
        start(latents)


def test_wrong_shapes_are_rejected():
    empty = initialize_hopfield_dynamic(CONFIG, 3)
    with pytest.raises(ValueError, match="bank width"):
        start_hopfield_dynamic(CONFIG, empty, np.ones((9, 2)), seed=0)
    with pytest.raises(ValueError, match="centroids"):
        start(CASE["latents"], centroids=np.ones((2, 5)))
