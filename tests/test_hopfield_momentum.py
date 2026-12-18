"""Numerical and state contracts for the momentum prototype update."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldMomentumConfig,
    initialize_hopfield_momentum,
    update_hopfield_momentum,
)


def test_momentum_carries_velocity_across_batches_under_jit():
    bank = initialize_hopfield_momentum(jnp.asarray([[0.0]]))
    np.testing.assert_array_equal(bank.velocity, [[0.0]])
    batch = jnp.asarray([[1.0], [3.0]])
    update = jax.jit(
        lambda state, latents: update_hopfield_momentum(state, latents, gamma=0.5)
    )

    first = update(bank, batch)
    second = update(first, batch)
    np.testing.assert_array_equal(first.velocity, [[1.0]])
    np.testing.assert_array_equal(first.memory, [[1.0]])
    np.testing.assert_array_equal(second.velocity, [[1.0]])
    np.testing.assert_array_equal(second.memory, [[2.0]])
    np.testing.assert_array_equal(second.observation_counts, [4])
    np.testing.assert_array_equal(second.update_counts, [2])
    assert int(second.version) == 2


def test_momentum_assigns_only_finite_observations_to_active_rows():
    bank = initialize_hopfield_momentum(
        jnp.asarray([[0.0], [4.0], [20.0], [np.nan]]),
        active_mask=[True, True, True, False],
    )._replace(velocity=jnp.asarray([[6.0], [-6.0], [3.0], [np.nan]]))
    batch = jnp.asarray([[2.0], [0.0], [5.0], [np.inf]])

    # Zero gamma discards velocity history for supported rows. The first
    # observation is equally close to two active rows and goes to row zero.
    updated = update_hopfield_momentum(bank, batch, gamma=0)
    np.testing.assert_array_equal(updated.memory, [[1.0], [5.0], [20.0], [np.nan]])
    np.testing.assert_array_equal(updated.velocity, [[1.0], [1.0], [3.0], [np.nan]])
    np.testing.assert_array_equal(updated.active_mask, bank.active_mask)
    np.testing.assert_array_equal(updated.observation_counts, [2, 1, 0, 0])
    np.testing.assert_array_equal(updated.update_counts, [1, 1, 0, 0])


@pytest.mark.parametrize("reason", ["no_finite_observations", "counter", "overflow"])
def test_momentum_rejects_the_entire_proposal(reason):
    big = jnp.finfo(jnp.float32).max
    bank = initialize_hopfield_momentum(jnp.asarray([[-big], [4.0]]))
    batch = jnp.asarray([[-big], [5.0]])
    if reason == "no_finite_observations":
        batch = jnp.asarray([[np.nan], [np.inf]])
    elif reason == "counter":
        bank = bank._replace(update_counts=jnp.asarray([0, jnp.iinfo(jnp.int32).max]))
    else:
        bank = bank._replace(velocity=jnp.asarray([[-big], [0.0]]))

    updated = update_hopfield_momentum(bank, batch, gamma=0.5)
    for actual, expected in zip(updated, bank, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_momentum_handles_overflowing_displacement_when_velocity_fits():
    big = jnp.finfo(jnp.float32).max
    bank = initialize_hopfield_momentum(jnp.asarray([[-big]]))
    updated = jax.jit(
        lambda state: update_hopfield_momentum(state, jnp.asarray([[big]]), gamma=0.5)
    )(bank)
    np.testing.assert_array_equal(updated.memory, [[0.0]])
    np.testing.assert_array_equal(updated.velocity, [[big]])
    assert int(updated.version) == 1


def test_momentum_promotes_velocity_and_detaches_the_update():
    bank = initialize_hopfield_momentum(jnp.asarray([[0.0]], dtype=jnp.float16))
    batch = jnp.asarray([[2.0]], dtype=jnp.float16)
    updated = update_hopfield_momentum(bank, batch, gamma=0.5)
    assert updated.memory.dtype == jnp.float16
    assert updated.velocity.dtype == jnp.float32

    def update_sum(velocity, observations):
        result = update_hopfield_momentum(
            bank._replace(velocity=velocity), observations, gamma=0.5
        )
        return result.memory.sum() + result.velocity.sum()

    velocity_grad, batch_grad = jax.grad(update_sum, argnums=(0, 1))(
        bank.velocity, batch
    )
    np.testing.assert_array_equal(velocity_grad, [[0.0]])
    np.testing.assert_array_equal(batch_grad, [[0.0]])


@pytest.mark.parametrize("gamma", [-0.5, 1, math.inf, math.nan, True])
def test_momentum_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError, match="gamma"):
        HopfieldMomentumConfig("hidden", gamma)
    bank = initialize_hopfield_momentum(jnp.ones((1, 1)))
    with pytest.raises(ValueError, match="gamma"):
        update_hopfield_momentum(bank, jnp.ones((1, 1)), gamma=gamma)
