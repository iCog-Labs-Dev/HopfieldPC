"""Principal-axis spawning, capacity, and adaptive bookkeeping."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldSpawningConfig,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    spawn_hopfield_bank,
)
from fabricpc.hopfield.spawning import _spawning_assignments


def test_spawning_splits_along_principal_axis_and_resets_both_children():
    bank = initialize_hopfield_hybrid(
        jnp.array([[10.0, 3.0], [jnp.nan, jnp.nan], [50.0, 50.0]], dtype=jnp.float32),
        active_mask=[True, False, True],
    )._replace(
        uncertainty=jnp.array([3.0, jnp.nan, 1.0], dtype=jnp.float32),
        velocity=jnp.ones((3, 2), dtype=jnp.float32),
        observation_counts=jnp.array([8, 4, 3], dtype=jnp.int32),
        update_counts=jnp.array([2, 1, 2], dtype=jnp.int32),
    )
    observations = np.array([[0, 0], [2, 2], [4, 4], [np.nan, 0]], dtype=np.float32)
    policy = HopfieldSpawningConfig(
        uncertainty_threshold=1, split_scale=0.5, initial_uncertainty=0.25
    )
    result, touched = spawn_hopfield_bank(
        bank, observations, [0, 0, 0, 0], policy=policy
    )
    np.testing.assert_allclose(result.memory, [[11, 4], [9, 2], [50, 50]])
    np.testing.assert_array_equal(touched, [True, True, False])
    np.testing.assert_array_equal(result.active_mask, [True, True, True])
    np.testing.assert_array_equal(result.uncertainty, [0.25, 0.25, 1])
    np.testing.assert_array_equal(result.velocity, [[0, 0], [0, 0], [1, 1]])
    for field in ("version", "observation_counts", "update_counts"):
        np.testing.assert_array_equal(getattr(result, field), getattr(bank, field))
    np.testing.assert_array_equal(bank.active_mask, [True, False, True])


@pytest.mark.parametrize("uncertainty,parent", [([2, 3, 0], 1), ([3, 3, 0], 0)])
def test_spawning_prioritizes_uncertainty_then_index(uncertainty, parent):
    bank = initialize_hopfield_kalman(
        jnp.array([[0.0], [10.0], [20.0]], dtype=jnp.float32),
        active_mask=[True, True, False],
    )._replace(uncertainty=jnp.asarray(uncertainty, dtype=jnp.float32))
    policy = HopfieldSpawningConfig(1, 1 / np.sqrt(2))
    observations = np.array([[0], [2], [10], [12]], dtype=np.float32)
    result, touched = spawn_hopfield_bank(
        bank, observations, [0, 0, 1, 1], policy=policy
    )
    np.testing.assert_array_equal(np.flatnonzero(touched), [parent, 2])
    np.testing.assert_allclose(
        np.asarray(result.memory)[[parent, 2], 0], [10 * parent + 1, 10 * parent - 1]
    )


@pytest.mark.parametrize(
    "case", ["threshold", "full", "singleton", "identical", "tied", "collapsed"]
)
def test_spawning_skips_ineligible_or_degenerate_splits(case):
    bank = initialize_hopfield_kalman(
        jnp.array([[10.0, 10.0], [0.0, 0.0]], dtype=jnp.float32),
        active_mask=[True, case == "full"],
        initial_uncertainty=1 if case == "threshold" else 2,
    )
    observations = {
        "singleton": [[0, 0]],
        "identical": [[1, 1], [1, 1]],
        "tied": [[1, 0], [-1, 0], [0, 1], [0, -1]],
    }.get(case, [[0, 0], [2, 0]])
    observations = np.array(observations, dtype=np.float32)
    policy = HopfieldSpawningConfig(1, 1e-12 if case == "collapsed" else 1)
    result, touched = spawn_hopfield_bank(
        bank, observations, [0] * len(observations), policy=policy
    )
    assert result is bank
    assert not np.asarray(touched).any()


def test_spawning_records_only_committed_finite_assignments_from_the_read_snapshot():
    bank = initialize_hopfield_kalman(
        jnp.array([[0.0], [4.0], [2.0]], dtype=jnp.float32),
        active_mask=[True, True, False],
    )
    latents = jnp.array([[2.0], [5.0], [jnp.nan]], dtype=jnp.float32)
    with_commit = jax.jit(_spawning_assignments)
    _, accepted = with_commit(bank, latents, jnp.asarray(True))
    _, rejected = with_commit(bank, latents, jnp.asarray(False))
    np.testing.assert_array_equal(accepted, [0, 1, -1])
    np.testing.assert_array_equal(rejected, [-1, -1, -1])


@pytest.mark.parametrize(
    "options",
    [
        {"uncertainty_threshold": -1},
        {"split_scale": 0},
        {"initial_uncertainty": np.inf},
    ],
)
def test_spawning_validates_policy(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        HopfieldSpawningConfig(
            **({"uncertainty_threshold": 1, "split_scale": 1} | options)
        )
