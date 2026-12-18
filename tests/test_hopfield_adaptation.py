"""Local EMA prototype updates and adaptive bank checkpoint continuation."""

import math
import runpy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldEMAConfig,
    initialize_hopfield_ema,
    update_hopfield_ema,
)


@pytest.mark.parametrize("alpha", [0.25, 1.0])
def test_ema_assigns_to_active_prototypes_and_updates_using_batch_means(alpha):
    memory = jnp.asarray([[0.0, 0.0], [4.0, 0.0], [20.0, 20.0], [np.nan, np.inf]])
    state = initialize_hopfield_ema(memory, active_mask=[True, True, True, False])
    observations = jnp.asarray(
        [[2.0, 0.0], [0.0, 2.0], [5.0, 0.0], [7.0, 0.0], [np.nan, 0.0]]
    )
    update = jax.jit(lambda bank, batch: update_hopfield_ema(bank, batch, alpha=alpha))

    # The first observation ties; the lowest active index wins. The third
    # prototype gets no observations, and the fourth is masked out.
    updated = update(state, observations)
    np.testing.assert_array_equal(
        updated.memory,
        [[alpha, alpha], [4.0 + 2.0 * alpha, 0.0], [20.0, 20.0], [np.nan, np.inf]],
    )
    np.testing.assert_array_equal(updated.active_mask, state.active_mask)
    np.testing.assert_array_equal(updated.observation_counts, [2, 2, 0, 0])
    np.testing.assert_array_equal(updated.update_counts, [1, 1, 0, 0])
    assert int(updated.version) == 1
    assert int(state.version) == 0
    np.testing.assert_array_equal(state.memory, memory)
    deterministic = update(state, observations)
    for actual, expected in zip(deterministic, updated, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_ema_no_op_for_a_batch_with_no_finite_observations():
    state = initialize_hopfield_ema(jnp.asarray([[1.0], [2.0]]))
    observations = jnp.asarray([[np.nan], [np.inf]])
    updated = update_hopfield_ema(state, observations, alpha=0.5)
    for actual, expected in zip(updated, state, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_ema_preserves_storage_dtype_and_detaches_observations(dtype):
    state = initialize_hopfield_ema(jnp.ones((1, 2), dtype=dtype))
    observations = jnp.asarray([[2.0, 0.0], [0.0, 4.0]], dtype=dtype)
    updated = update_hopfield_ema(state, observations, alpha=0.5)
    assert updated.memory.dtype == dtype
    np.testing.assert_array_equal(updated.memory, [[1.0, 1.5]])
    grads = jax.grad(
        lambda x: update_hopfield_ema(state, x, alpha=0.5)
        .memory.astype(jnp.float32)
        .sum()
    )(observations)
    np.testing.assert_array_equal(grads, jnp.zeros_like(observations))


def test_ema_handles_distances_that_would_overflow_when_squared():
    big = jnp.finfo(jnp.float32).max / 2
    state = initialize_hopfield_ema(jnp.asarray([[-big], [big]]))
    updated = update_hopfield_ema(state, jnp.asarray([[big], [big]]), alpha=1.0)
    np.testing.assert_array_equal(updated.memory, state.memory)
    np.testing.assert_array_equal(updated.observation_counts, [0, 2])
    np.testing.assert_array_equal(updated.update_counts, [0, 1])


def test_ema_assignment_is_independent_of_unrelated_large_values():
    update = jax.jit(lambda state, batch: update_hopfield_ema(state, batch, alpha=0.5))
    bank = initialize_hopfield_ema(jnp.asarray([[0.0, 0.0], [10.0, 0.0]]))
    large_bank = initialize_hopfield_ema(
        jnp.asarray([[0.0, 0.0], [10.0, 0.0], [0.0, 1e28]])
    )
    observation = jnp.asarray([[9.0, 0.0]])
    alone = update(bank, observation)
    mixed = update(bank, jnp.asarray([[9.0, 0.0], [0.0, 1e28]]))
    large_candidate = update(large_bank, observation)

    np.testing.assert_array_equal(alone.observation_counts, [0, 1])
    np.testing.assert_array_equal(mixed.observation_counts, [1, 1])
    np.testing.assert_array_equal(large_candidate.observation_counts, [0, 1, 0])
    np.testing.assert_array_equal(mixed.memory[1], alone.memory[1])
    np.testing.assert_array_equal(large_candidate.memory[1], alone.memory[1])


def test_ema_does_not_treat_tiny_distances_as_exact_matches():
    bank = initialize_hopfield_ema(jnp.asarray([[0.0], [1e-24]]))
    updated = update_hopfield_ema(bank, jnp.asarray([[1e-24]]), alpha=0.5)
    np.testing.assert_array_equal(updated.observation_counts, [0, 1])


def test_ema_distinguishes_distances_when_both_subtractions_overflow():
    big = jnp.finfo(jnp.float32).max
    bank = initialize_hopfield_ema(jnp.asarray([[-big], [-big / 2]]))
    updated = update_hopfield_ema(bank, jnp.asarray([[big]]), alpha=0.5)
    np.testing.assert_array_equal(updated.observation_counts, [0, 1])


def test_ema_preserves_the_entire_bank_when_a_counter_cannot_advance():
    state = initialize_hopfield_ema(jnp.asarray([[0.0], [4.0]]))
    state = state._replace(
        observation_counts=jnp.asarray([jnp.iinfo(jnp.int32).max, 0], dtype=jnp.int32)
    )
    updated = update_hopfield_ema(state, jnp.asarray([[1.0], [3.0]]), alpha=0.5)
    for actual, expected in zip(updated, state, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("alpha", [0, -0.5, 1.25, math.inf, math.nan, True])
def test_ema_rejects_invalid_rate(alpha):
    with pytest.raises(ValueError, match="alpha"):
        HopfieldEMAConfig("hidden", alpha)
    state = initialize_hopfield_ema(jnp.ones((1, 1)))
    with pytest.raises(ValueError, match="alpha"):
        update_hopfield_ema(state, jnp.ones((1, 1)), alpha=alpha)


@pytest.mark.parametrize(
    ("method", "prune", "spawn"),
    [
        ("ema", False, False),
        ("momentum", False, False),
        ("kalman", False, False),
        ("hybrid", False, False),
        pytest.param("hybrid", True, False, id="hybrid-pruning"),
        pytest.param("hybrid", False, True, id="hybrid-spawning"),
    ],
)
def test_adaptive_checkpoint_reproduces_the_next_update(
    tmp_path, monkeypatch, method, prune, spawn
):
    script = (
        Path(__file__).resolve().parents[1] / "examples" / "hopfield_adaptive_bank.py"
    )
    monkeypatch.syspath_prepend(str(script.parent))
    example = runpy.run_path(str(script))
    directory = tmp_path / "adaptive"
    result, metrics = example["run_example"](
        directory, method=method, prune=prune, spawn=spawn
    )
    state_arg = f"hopfield_{method}_state"
    assert math.isfinite(metrics["energy"])
    assert int(getattr(result, state_arg).version) == 2
    restored = example["restore_checkpoint"](
        directory, method=method, prune=prune, spawn=spawn
    )
    state = restored[state_arg]
    assert int(state.version) == 1
    assert int(state.observation_counts.sum()) == 2
    assert restored["next_epoch"] == 1
    if method in ("momentum", "hybrid"):
        assert np.any(np.asarray(state.velocity) != 0)
    if method in ("kalman", "hybrid"):
        initial = example["initial_bank"](method, spawn=spawn)
        assert np.any(np.asarray(state.uncertainty) != np.asarray(initial.uncertainty))
    if prune:
        np.testing.assert_array_equal(state.active_mask, [True, False, True])
        np.testing.assert_array_equal(
            restored["hopfield_pruning_state"].low_support_epochs, [1, 0, 1]
        )
        assert int(result.hopfield_hybrid_state.active_mask.sum()) == 1
    if spawn:
        np.testing.assert_array_equal(state.active_mask, [True, False, False])
        assert float(state.uncertainty[0]) == 0.25
        final = result.hopfield_hybrid_state
        np.testing.assert_array_equal(final.active_mask, [True, True, False])
        np.testing.assert_array_equal(final.uncertainty[:2], [0.5, 0.5])
        np.testing.assert_array_equal(final.velocity[:2], np.zeros((2, 2)))
