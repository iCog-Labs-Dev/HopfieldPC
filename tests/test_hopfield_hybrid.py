"""Numerical and state contracts for hybrid prototype adaptation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldHybridConfig,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    initialize_hopfield_momentum,
    update_hopfield_hybrid,
    update_hopfield_kalman,
    update_hopfield_momentum,
)


def test_hybrid_gain_scales_velocity_and_both_carry_forward_under_jit():
    bank = initialize_hopfield_hybrid(jnp.asarray([[0.0]]), initial_uncertainty=2.0)

    @jax.jit
    def update(state, batch):
        return update_hopfield_hybrid(
            state, batch, gamma=0.5, process_noise=0.25, noise_floor=1.0
        )

    # The first mean is 2, R=2, and K=1/2. The gain scales the position
    # update, and the stored velocity is still the full smoothed displacement.
    first = update(bank, jnp.asarray([[1.0], [3.0]]))
    np.testing.assert_allclose(first.velocity, [[1.0]], rtol=1e-6)
    np.testing.assert_allclose(first.memory, [[0.5]], rtol=1e-6)
    np.testing.assert_allclose(first.uncertainty, [1.25], rtol=1e-6)

    # The second mean is 2 with no spread, so R=1 and K=5/9. Velocity
    # uses the last velocity and the displacement from the updated prototype.
    second = update(first, jnp.asarray([[2.0], [2.0]]))
    np.testing.assert_allclose(second.velocity, [[1.25]], rtol=1e-6)
    np.testing.assert_allclose(second.memory, [[43 / 36]], rtol=1e-6)
    np.testing.assert_allclose(second.uncertainty, [29 / 36], rtol=1e-6)
    assert int(second.version) == 2
    np.testing.assert_array_equal(second.observation_counts, [4])
    np.testing.assert_array_equal(second.update_counts, [2])


def test_zero_momentum_recovers_kalman_only_bank_and_uncertainty():
    initial = jnp.asarray([[0.0], [4.0], [np.nan]])
    mask = [True, True, False]
    hybrid = initialize_hopfield_hybrid(initial, active_mask=mask)._replace(
        velocity=jnp.asarray([[8.0], [-9.0], [np.nan]])
    )
    kalman = initialize_hopfield_kalman(initial, active_mask=mask)
    options = {"process_noise": 0.25, "noise_floor": 0.5}
    for observations in ([[2.0], [0.0], [5.0]], [[0.0], [2.0], [7.0]]):
        batch = jnp.asarray(observations)
        hybrid = update_hopfield_hybrid(hybrid, batch, gamma=0.0, **options)
        kalman = update_hopfield_kalman(kalman, batch, **options)
        for field in kalman._fields:
            np.testing.assert_array_equal(
                getattr(hybrid, field), getattr(kalman, field)
            )


def test_unit_gain_in_working_precision_recovers_momentum_only_movement():
    memory = jnp.asarray([[0.0]], dtype=jnp.float32)
    velocity = jnp.asarray([[2.0]], dtype=jnp.float32)
    # A singleton has R=1. The large finite prior makes K round to 1 in float32.
    hybrid = initialize_hopfield_hybrid(memory, initial_uncertainty=2**30)._replace(
        velocity=velocity
    )
    momentum = initialize_hopfield_momentum(memory)._replace(velocity=velocity)
    batch = jnp.asarray([[3.0]], dtype=jnp.float32)
    hybrid = update_hopfield_hybrid(
        hybrid, batch, gamma=0.5, process_noise=0.25, noise_floor=1.0
    )
    momentum = update_hopfield_momentum(momentum, batch, gamma=0.5)
    for field in momentum._fields:
        np.testing.assert_array_equal(getattr(hybrid, field), getattr(momentum, field))
    np.testing.assert_array_equal(hybrid.uncertainty, [1.25])


def test_hybrid_keeps_unassigned_and_inactive_velocity_and_uncertainty():
    initial = initialize_hopfield_hybrid(
        jnp.asarray([[0.0], [4.0], [20.0], [np.nan]]),
        active_mask=[True, True, True, False],
    )._replace(
        velocity=jnp.asarray([[0.0], [0.0], [6.0], [np.nan]]),
        uncertainty=jnp.asarray([2.0, 1.0, 10.0, np.nan]),
    )
    batch = jnp.asarray([[2.0], [0.0], [5.0], [np.inf]])
    updated = update_hopfield_hybrid(
        initial, batch, gamma=0.5, process_noise=0.25, noise_floor=1.0
    )
    np.testing.assert_allclose(updated.memory, [[0.25], [4.25], [20.0], [np.nan]])
    np.testing.assert_allclose(updated.velocity, [[0.5], [0.5], [6.0], [np.nan]])
    np.testing.assert_allclose(updated.uncertainty, [1.25, 0.75, 10.0, np.nan])
    np.testing.assert_array_equal(updated.observation_counts, [2, 1, 0, 0])
    np.testing.assert_array_equal(updated.update_counts, [1, 1, 0, 0])


@pytest.mark.parametrize("reason", ["empty", "counter", "noise", "velocity"])
def test_hybrid_rejects_the_entire_bank_transaction(reason):
    bank = initialize_hopfield_hybrid(jnp.asarray([[-1e25], [4.0]]))
    batch = jnp.asarray([[-1e25], [5.0]])
    gamma = 0.5
    if reason == "empty":
        batch = jnp.asarray([[np.nan], [np.inf]])
    elif reason == "counter":
        bank = bank._replace(update_counts=jnp.asarray([0, jnp.iinfo(jnp.int32).max]))
    elif reason == "noise":
        batch = jnp.asarray([[-1e25], [-3e25], [5.0]])
    else:
        # A large difference needs a velocity outside storage range even
        # though the gain-weighted prototype would be representable.
        big = float(jnp.finfo(jnp.float32).max)
        bank = initialize_hopfield_hybrid(jnp.asarray([[-big], [-big]]))
        batch = jnp.asarray([[big]])
        gamma = 0.25
    updated = update_hopfield_hybrid(
        bank, batch, gamma=gamma, process_noise=0.25, noise_floor=1.0
    )
    for actual, expected in zip(updated, bank, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_hybrid_promotes_and_detaches_velocity_and_uncertainty():
    bank = initialize_hopfield_hybrid(jnp.asarray([[0.0]], dtype=jnp.float16))
    batch = jnp.asarray([[2.0]], dtype=jnp.float16)

    def update_sum(velocity, prior, latents):
        update = update_hopfield_hybrid(
            bank._replace(velocity=velocity, uncertainty=prior),
            latents,
            gamma=0.5,
            process_noise=0.25,
            noise_floor=1.0,
        )
        assert update.memory.dtype == jnp.float16
        assert update.velocity.dtype == update.uncertainty.dtype == jnp.float32
        return update.memory.sum() + update.velocity.sum() + update.uncertainty.sum()

    grads = jax.grad(update_sum, argnums=(0, 1, 2))(
        bank.velocity, bank.uncertainty, batch
    )
    for grad in grads:
        np.testing.assert_array_equal(grad, jnp.zeros_like(grad))


@pytest.mark.parametrize("field", ["gamma", "process_noise", "noise_floor"])
def test_hybrid_validates_all_policy_scalars(field):
    options = {"gamma": 0.5, "process_noise": 0.25, "noise_floor": 1.0, field: -1.0}
    with pytest.raises(ValueError, match=field):
        HopfieldHybridConfig("hidden", **options)
    bank = initialize_hopfield_hybrid(jnp.ones((1, 1)))
    with pytest.raises(ValueError, match=field):
        update_hopfield_hybrid(bank, jnp.ones((1, 1)), **options)
