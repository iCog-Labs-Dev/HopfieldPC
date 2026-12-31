"""Batch writes of the dynamic bank: assign, update, repel, and commit."""

import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldDynamicConfig,
    initialize_hopfield_dynamic,
    update_hopfield_dynamic,
)
from fabricpc.hopfield.dynamic_thresholds import dynamic_betas, repulsion_similarity
from fabricpc.hopfield.dynamic_update import (
    assign_dynamic,
    repel_dynamic,
    update_dynamic,
)

CASE = json.loads(
    (Path(__file__).parent / "reference" / "hopfield_dynamic.json").read_text(
        encoding="utf-8"
    )
)["update"]
CONFIG = HopfieldDynamicConfig(
    node_name="embedding", max_memories=6, initial_memories=2
)
write = jax.jit(partial(update_hopfield_dynamic, config=CONFIG))


def bank(snapshot):
    fields = {
        name: jnp.asarray(value, jnp.bool_ if name == "active_mask" else jnp.float32)
        for name, value in snapshot.items()
    }
    empty = initialize_hopfield_dynamic(CONFIG, 5)
    return empty._replace(ready=jnp.asarray(True), **fields)


def close(actual, expected, name=""):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, err_msg=name)


def assert_same_state(actual, expected):
    for name, a, b in zip(actual._fields, actual, expected, strict=True):
        np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize("step", range(len(CASE["steps"])))
def test_assign_and_write_match_reference(step):
    before = CASE["steps"][step - 1]["end"] if step else CASE["start"]
    state, record = bank(before), CASE["steps"][step]
    latents = jnp.asarray(record["latents"], jnp.float32)

    _, beta = dynamic_betas(5, jnp.sum(state.active_mask))
    weights, similarities = assign_dynamic(
        latents,
        state.memory,
        state.center,
        state.active_mask,
        beta=beta,
        eps=CONFIG.eps_norm,
    )
    close(weights, record["responsibilities"])
    close(similarities, record["similarities"])

    after = write(state, latents, record["accuracy"])
    for name, expected in record["end"].items():
        close(getattr(after, name), expected, name)
    assert int(after.version) == 1


def test_write_sequence_matches_reference():
    state = bank(CASE["start"])
    for record in CASE["steps"]:
        state = write(
            state, jnp.asarray(record["latents"], jnp.float32), record["accuracy"]
        )
    for name, expected in CASE["steps"][-1]["end"].items():
        close(getattr(state, name), expected, name)
    assert int(state.version) == len(CASE["steps"])


def test_repulsion_matches_reference_and_separates_the_close_pair():
    state = bank(CASE["start"])
    repelled = repel_dynamic(
        state.memory,
        state.center,
        state.active_mask,
        similarity=repulsion_similarity(CONFIG),
        eps=CONFIG.eps_norm,
    )
    close(repelled, CASE["repelled"])

    def pair_similarity(memory):
        offsets = np.asarray(memory - state.center)[[0, 4]]
        return offsets[0] @ offsets[1] / np.prod(np.linalg.norm(offsets, axis=1))

    assert pair_similarity(repelled) < pair_similarity(state.memory)


def test_single_active_slot_is_not_repelled():
    state = bank(CASE["start"])
    mask = jnp.arange(6) == 1
    repelled = repel_dynamic(
        state.memory, state.center, mask, similarity=0.0, eps=CONFIG.eps_norm
    )
    np.testing.assert_array_equal(repelled, state.memory)


def test_unsupported_slot_keeps_its_value_velocity_and_uncertainty():
    state = bank(CASE["start"])
    weights = jnp.zeros((3, 6)).at[:, 1].set(1.0)
    memory, velocity, uncertainty = update_dynamic(
        jnp.ones((3, 5)),
        weights,
        state.memory,
        jnp.zeros_like(state.velocity),
        state.uncertainty,
        state.active_mask,
        config=CONFIG,
        process_noise=0.01,
        observation_noise=0.1,
        bounds=(1e-6, 100.0),
    )
    close(memory[0], state.memory[0])
    close(velocity[0], jnp.zeros(5))
    close(uncertainty[0], state.uncertainty[0])
    assert np.abs(np.asarray(memory[1] - state.memory[1])).max() > 1e-3


def test_inactive_storage_is_ignored_and_kept():
    state = bank(CASE["start"])
    record = CASE["steps"][0]
    latents = jnp.asarray(record["latents"], jnp.float32)
    free = ~state.active_mask
    dirty = state._replace(
        memory=jnp.where(free[:, None], jnp.nan, state.memory),
        velocity=jnp.where(free[:, None], jnp.inf, state.velocity),
    )
    clean, after = write(state, latents, 0.5), write(dirty, latents, 0.5)
    np.testing.assert_array_equal(
        after.memory[state.active_mask], clean.memory[state.active_mask]
    )
    assert np.isnan(after.memory[free]).all()
    assert int(after.version) == 1


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf, -jnp.inf])
def test_nonfinite_latents_leave_the_state_unchanged(bad):
    state = bank(CASE["start"])
    latents = jnp.ones((4, 5)).at[2, 3].set(bad)
    assert_same_state(write(state, latents, 0.5), state)


@pytest.mark.parametrize("accuracy", [jnp.nan, -0.1, 1.1])
def test_invalid_accuracy_leaves_the_state_unchanged(accuracy):
    state = bank(CASE["start"])
    assert_same_state(write(state, jnp.ones((4, 5)), accuracy), state)


def test_overflowing_proposal_leaves_the_state_unchanged():
    state = bank(CASE["start"])
    assert_same_state(write(state, jnp.full((4, 5), 3e38), 0.5), state)


def test_bank_waits_for_the_warmup():
    empty = initialize_hopfield_dynamic(CONFIG, 5)
    assert_same_state(write(empty, jnp.ones((4, 5)), 0.5), empty)


def test_latents_must_match_the_bank_width():
    with pytest.raises(ValueError, match="bank width"):
        write(bank(CASE["start"]), jnp.ones((4, 3)), 0.5)
