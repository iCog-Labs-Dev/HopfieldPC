"""Numerical and state contracts for scalar uncertainty adaptation."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldKalmanConfig,
    initialize_hopfield_kalman,
    update_hopfield_kalman,
)


def test_kalman_gain_uses_assigned_mean_noise_and_carries_uncertainty():
    bank = initialize_hopfield_kalman(jnp.asarray([[0.0]]), initial_uncertainty=2.0)

    @jax.jit
    def update(state, batch):
        return update_hopfield_kalman(state, batch, process_noise=0.25, noise_floor=1.0)

    # The mean of [1, 3] has estimated sampling variance 1. R=2 and P=2 give K=1/2.
    first = update(bank, jnp.asarray([[1.0], [3.0]]))
    np.testing.assert_allclose(first.memory, [[1.0]], rtol=1e-6)
    np.testing.assert_allclose(first.uncertainty, [1.25], rtol=1e-6)

    # The second mean is still 2, with zero spread. R=1 and P=1.25 give K=5/9.
    second = update(first, jnp.asarray([[2.0], [2.0]]))
    np.testing.assert_allclose(second.memory, [[14 / 9]], rtol=1e-6)
    np.testing.assert_allclose(second.uncertainty, [29 / 36], rtol=1e-6)
    np.testing.assert_array_equal(second.observation_counts, [4])
    np.testing.assert_array_equal(second.update_counts, [2])
    assert int(second.version) == 2


def test_kalman_averages_noise_across_features_and_uses_full_assignment_count():
    bank = initialize_hopfield_kalman(
        jnp.asarray([[0.0, 0.0]]), initial_uncertainty=2.0
    )
    batch = jnp.asarray([[0.0, 4.0], [2.0, 4.0], [4.0, 4.0]])
    updated = update_hopfield_kalman(bank, batch, process_noise=0.0, noise_floor=1.0)
    # The first feature's sample variance is 4, the second's is 0. The
    # mean variance is (4 + 0) / (2 * 3); thus R=5/3 and K=6/11.
    np.testing.assert_allclose(updated.memory, [[12 / 11, 24 / 11]], rtol=1e-6)
    np.testing.assert_allclose(updated.uncertainty, [10 / 11], rtol=1e-6)


def test_kalman_applies_process_noise_only_to_supported_active_slots():
    bank = initialize_hopfield_kalman(
        jnp.asarray([[0.0], [4.0], [20.0], [np.nan]]),
        active_mask=[True, True, True, False],
    )._replace(uncertainty=jnp.asarray([2.0, 1.0, 5.0, np.nan]))
    batch = jnp.asarray([[2.0], [0.0], [5.0], [np.inf]])
    updated = update_hopfield_kalman(bank, batch, process_noise=0.25, noise_floor=1.0)

    # The tie goes to the first slot. The singleton at the second slot uses
    # the noise floor and both supported rows move with gain 1/2.
    np.testing.assert_allclose(updated.memory, [[0.5], [4.5], [20.0], [np.nan]])
    np.testing.assert_allclose(updated.uncertainty, [1.25, 0.75, 5.0, np.nan])
    np.testing.assert_array_equal(updated.active_mask, bank.active_mask)
    np.testing.assert_array_equal(updated.observation_counts, [2, 1, 0, 0])
    np.testing.assert_array_equal(updated.update_counts, [1, 1, 0, 0])


@pytest.mark.parametrize(
    "reason", ["empty", "count", "noise_overflow", "prior_overflow"]
)
def test_kalman_rejects_an_invalid_batch_as_one_transaction(reason):
    bank = initialize_hopfield_kalman(jnp.asarray([[-1e25], [4.0]]))
    batch = jnp.asarray([[-1e25], [5.0]])
    options = {"process_noise": 0.25, "noise_floor": 1.0}
    if reason == "empty":
        batch = jnp.asarray([[np.nan], [np.inf]])
    elif reason == "count":
        bank = bank._replace(update_counts=jnp.asarray([0, jnp.iinfo(jnp.int32).max]))
    elif reason == "noise_overflow":
        batch = jnp.asarray([[-1e25], [-3e25], [5.0]])
    else:
        big = float(jnp.finfo(jnp.float32).max)
        bank = bank._replace(uncertainty=jnp.asarray([big, 1.0]))
        options = {"process_noise": big, "noise_floor": big}
    updated = update_hopfield_kalman(bank, batch, **options)
    for actual, expected in zip(updated, bank, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("noise_floor", [jnp.finfo(jnp.float32).max, 1.0])
def test_kalman_preserves_representable_gain_and_uncertainty_at_extreme_scales(
    noise_floor,
):
    big = float(jnp.finfo(jnp.float32).max)
    bank = initialize_hopfield_kalman(jnp.asarray([[-big]]), initial_uncertainty=big)
    updated = update_hopfield_kalman(
        bank, jnp.asarray([[big]]), process_noise=0.0, noise_floor=noise_floor
    )
    expected = (0.0, big / 2) if noise_floor == big else (big, 1.0)
    np.testing.assert_array_equal(updated.memory, [[expected[0]]])
    np.testing.assert_array_equal(updated.uncertainty, [expected[1]])


def test_kalman_promotes_uncertainty_and_detaches_observations_and_prior():
    bank = initialize_hopfield_kalman(jnp.asarray([[0.0]], dtype=jnp.float16))
    batch = jnp.asarray([[2.0]], dtype=jnp.float16)

    def update_sum(prior, observations):
        updated = update_hopfield_kalman(
            bank._replace(uncertainty=prior),
            observations,
            process_noise=0.25,
            noise_floor=1.0,
        )
        assert updated.memory.dtype == jnp.float16
        assert updated.uncertainty.dtype == jnp.float32
        return updated.memory.sum() + updated.uncertainty.sum()

    prior_grad, observation_grad = jax.grad(update_sum, argnums=(0, 1))(
        bank.uncertainty, batch
    )
    np.testing.assert_array_equal(prior_grad, [0.0])
    np.testing.assert_array_equal(observation_grad, [[0.0]])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("process_noise", -1),
        ("process_noise", math.inf),
        ("noise_floor", 0),
        ("noise_floor", math.nan),
        ("noise_floor", True),
    ],
)
def test_kalman_rejects_invalid_policy_scalars(field, value):
    options = {"process_noise": 0.25, "noise_floor": 1.0, field: value}
    with pytest.raises(ValueError, match=field):
        HopfieldKalmanConfig("hidden", **options)
    bank = initialize_hopfield_kalman(jnp.ones((1, 1)))
    with pytest.raises(ValueError, match=field):
        update_hopfield_kalman(bank, jnp.ones((1, 1)), **options)


def test_kalman_validates_uncertainty_initialization_and_working_dtype():
    memory = jnp.ones((1, 1), dtype=jnp.float32)
    for value in (-1, math.inf, 1e-100):
        with pytest.raises(ValueError, match="initial_uncertainty"):
            initialize_hopfield_kalman(memory, initial_uncertainty=value)
    bank = initialize_hopfield_kalman(memory, initial_uncertainty=0)
    with pytest.raises(ValueError, match="noise_floor.*float32"):
        update_hopfield_kalman(bank, memory, process_noise=0.0, noise_floor=1e-100)
    # With zero prior uncertainty and positive process noise, the first
    # accepted update primes future movement without moving this prototype.
    updated = update_hopfield_kalman(
        bank, 2 * memory, process_noise=0.25, noise_floor=1.0
    )
    np.testing.assert_array_equal(updated.memory, bank.memory)
    np.testing.assert_array_equal(updated.uncertainty, [0.25])
