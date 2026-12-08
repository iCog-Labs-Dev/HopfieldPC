"""Epoch support, ordering, and state contracts for Hopfield pruning."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldPruningConfig,
    initialize_hopfield_ema,
    initialize_hopfield_hybrid,
    initialize_hopfield_pruning,
    prune_hopfield_bank,
)


def test_pruning_counts_epoch_deltas_and_resets_on_sufficient_support():
    bank = initialize_hopfield_hybrid(
        jnp.arange(4, dtype=jnp.float32)[:, None], active_mask=[True, True, True, False]
    )._replace(
        observation_counts=jnp.asarray([50, 90, 20, 200], dtype=jnp.int32),
        velocity=jnp.arange(4, dtype=jnp.float32)[:, None],
        uncertainty=jnp.arange(4, dtype=jnp.float32),
    )
    state = initialize_hopfield_pruning(bank)
    policy = HopfieldPruningConfig(min_assignments=2, patience=2, min_active=1)

    @jax.jit
    def finish_epoch(current, pruning, observations):
        start = current.observation_counts
        end = current._replace(observation_counts=start + observations)
        return prune_hopfield_bank(end, pruning, start, policy=policy)

    epoch1, state = finish_epoch(
        bank, state, jnp.asarray([2, 0, 1, 0], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(epoch1.active_mask, bank.active_mask)
    np.testing.assert_array_equal(state.low_support_epochs, [0, 1, 1, 0])
    end, state = finish_epoch(epoch1, state, jnp.asarray([1, 2, 0, 0], dtype=jnp.int32))
    np.testing.assert_array_equal(end.active_mask, [True, True, False, False])
    np.testing.assert_array_equal(state.low_support_epochs, [1, 0, 0, 0])
    np.testing.assert_array_equal(end.observation_counts, [53, 92, 21, 200])
    for field in ("memory", "velocity", "uncertainty", "version", "update_counts"):
        np.testing.assert_array_equal(getattr(end, field), getattr(bank, field))


def test_pruning_orders_by_support_then_slot_index_at_the_active_floor():
    bank = initialize_hopfield_ema(jnp.arange(4, dtype=jnp.float32)[:, None])
    state = initialize_hopfield_pruning(bank)
    policy = HopfieldPruningConfig(min_assignments=2, patience=1, min_active=3)
    end = bank._replace(observation_counts=jnp.asarray([1, 0, 0, 2], dtype=jnp.int32))
    pruned, state = prune_hopfield_bank(
        end, state, bank.observation_counts, policy=policy
    )
    np.testing.assert_array_equal(pruned.active_mask, [True, False, True, True])
    np.testing.assert_array_equal(state.low_support_epochs, [1, 0, 1, 0])

    end = pruned._replace(observation_counts=jnp.asarray([1, 0, 0, 3], dtype=jnp.int32))
    pruned, state = prune_hopfield_bank(
        end, state, pruned.observation_counts, policy=policy
    )
    np.testing.assert_array_equal(pruned.active_mask, [True, False, True, True])
    np.testing.assert_array_equal(state.low_support_epochs, [1, 0, 1, 1])


@pytest.mark.parametrize("bad_snapshot", [False, True])
def test_pruning_skips_empty_epochs_and_invalid_counter_deltas(bad_snapshot):
    bank = initialize_hopfield_ema(jnp.arange(2, dtype=jnp.float32)[:, None])
    bank = bank._replace(observation_counts=jnp.asarray([2, 1], dtype=jnp.int32))
    state = initialize_hopfield_pruning(bank)._replace(
        low_support_epochs=jnp.asarray([1, 1], dtype=jnp.int32)
    )
    start = (
        jnp.asarray([1, 2], dtype=jnp.int32)
        if bad_snapshot
        else bank.observation_counts
    )
    policy = HopfieldPruningConfig(min_assignments=3, patience=2, min_active=1)
    updated, decision = prune_hopfield_bank(bank, state, start, policy=policy)
    np.testing.assert_array_equal(updated.active_mask, bank.active_mask)
    np.testing.assert_array_equal(decision.low_support_epochs, state.low_support_epochs)


def test_pruning_streak_saturates_at_the_int32_limit():
    limit = np.iinfo(np.int32).max
    bank = initialize_hopfield_ema(jnp.arange(2, dtype=jnp.float32)[:, None])
    end = bank._replace(observation_counts=jnp.asarray([0, 1], dtype=jnp.int32))
    state = initialize_hopfield_pruning(bank)._replace(
        low_support_epochs=jnp.asarray([limit, 0], dtype=jnp.int32)
    )
    policy = HopfieldPruningConfig(min_assignments=1, patience=limit, min_active=2)
    pruned, state = prune_hopfield_bank(
        end, state, bank.observation_counts, policy=policy
    )
    np.testing.assert_array_equal(pruned.active_mask, bank.active_mask)
    np.testing.assert_array_equal(state.low_support_epochs, [limit, 0])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_active", 0),
        ("patience", 0),
        ("patience", 1.5),
        ("min_assignments", -1),
        ("min_assignments", True),
        ("min_assignments", 2**31),
    ],
)
def test_pruning_policy_validates_integers(field, value):
    options = {"min_assignments": 2, "patience": 1, "min_active": 1, field: value}
    with pytest.raises(ValueError, match=field):
        HopfieldPruningConfig(**options)
