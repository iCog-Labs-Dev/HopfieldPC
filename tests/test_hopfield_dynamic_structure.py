"""Epoch-end rules of the dynamic bank: statistics, prune, merge, and split."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.hopfield import (
    HopfieldDynamicConfig,
    adapt_hopfield_dynamic,
    initialize_hopfield_dynamic,
)
from fabricpc.hopfield.dynamic_structure import (
    collect_statistics,
    merge_dynamic,
    prune_dynamic,
    split_dynamic,
)

CASES = json.loads(
    (Path(__file__).parent / "reference" / "hopfield_dynamic.json").read_text(
        encoding="utf-8"
    )
)["structure"]
SLOT_FIELDS = (
    "memory",
    "velocity",
    "uncertainty",
    "active_mask",
    "smoothed_mass",
    "smoothed_squared_mass",
    "has_history",
    "starvation_streaks",
)


def make_config(slots=8, **options):
    return HopfieldDynamicConfig(
        node_name="embedding", max_memories=slots, initial_memories=2, **options
    )


def bank(config, dim, **fields):
    """Build a ready state, casting each field to its stored dtype."""
    state = initialize_hopfield_dynamic(config, dim)
    fields = {
        name: jnp.asarray(value, getattr(state, name).dtype)
        for name, value in fields.items()
    }
    return state._replace(ready=jnp.asarray(True), **fields)


def small_bank(config, memory, **fields):
    """Fill the first slots of a bank centered on the origin."""
    fields = {"memory": memory, **fields}
    padded = {"active_mask": np.arange(config.max_memories) < len(memory)}
    for name, values in fields.items():
        values = np.asarray(values, np.float64)
        padded[name] = np.zeros((config.max_memories, *values.shape[1:]))
        padded[name][: len(values)] = values
    return bank(config, np.shape(memory)[1], **padded)


def assert_same_state(actual, expected):
    for name, a, b in zip(actual._fields, actual, expected, strict=True):
        np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize("case", CASES)
def test_epoch_end_matches_reference(case):
    config = make_config()
    state = adapt_hopfield_dynamic(
        config,
        bank(config, 8, **case["start"]),
        case["latents"],
        case["accuracy"],
        allow_split=case["allow_split"],
    )
    # The sign of a split direction is arbitrary, so two children may trade
    # places. Map each pair onto the reference's order before comparing.
    order = np.arange(8)
    found = np.asarray(state.memory)
    for parent, child in case["split_pairs"]:
        gaps = np.abs(found[[parent, child]] - case["end"]["memory"][parent])
        if gaps[0].max() > gaps[1].max():
            order[[parent, child]] = child, parent
    for name in SLOT_FIELDS:
        np.testing.assert_allclose(
            np.asarray(getattr(state, name))[order],
            case["end"][name],
            rtol=1e-5,
            atol=1e-5,
            err_msg=name,
        )
    np.testing.assert_array_equal(
        np.asarray(state.merge_streaks)[np.ix_(order, order)],
        case["end"]["merge_streaks"],
    )
    assert int(state.prune_count) == case["pruned"]
    assert int(state.merge_count) == case["merged"]
    assert int(state.split_count) == len(case["split_pairs"])
    assert int(state.version) == 1


def test_statistics_of_a_hand_calculated_bank():
    config = make_config()
    state = small_bank(config, [[1.0, 0.0], [-1.0, 0.0]])
    latents = np.array([[2.0, 0.0], [0.0, 3.0]])
    statistics = collect_statistics(config, state, latents)
    # The second latent is equally far from both slots.
    np.testing.assert_allclose(statistics.responsibilities[1, :2], [0.5, 0.5])
    np.testing.assert_allclose(statistics.responsibilities.sum(axis=1), 1.0)
    first = statistics.responsibilities[0, 0]
    np.testing.assert_allclose(statistics.mass[0], first + 0.5)
    np.testing.assert_allclose(statistics.squared_mass[0], first**2 + 0.25)
    assert not statistics.mass[2:].any()


def test_pruning_needs_patience_and_respects_the_minimum():
    config = make_config(5)
    mass = [50.0, 1.0, 0.5, 0.0]
    state = small_bank(
        config, np.eye(4), smoothed_mass=mass, smoothed_squared_mass=mass
    )
    once = prune_dynamic(config, state, samples=100)
    np.testing.assert_array_equal(once.starvation_streaks, [0, 1, 1, 1, 0])
    assert once.active_mask.sum() == 4

    # Three slots are due, and the best supported of them stays.
    twice = prune_dynamic(config, once, samples=100)
    np.testing.assert_array_equal(twice.active_mask, [True, True, False, False, False])
    assert int(twice.prune_count) == 2
    assert not twice.memory[2:].any()


def test_merge_combines_mass_position_and_uncertainty():
    config = make_config(4, coalescence_patience=1)
    state = small_bank(
        config,
        [[1.0, 0.0], [3.0, 0.0], [0.0, 1.0]],
        smoothed_mass=[3.0, 1.0, 5.0],
        uncertainty=[0.2, 0.4, 0.1],
        velocity=[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]],
    )
    merged, absorbed = merge_dynamic(config, state)
    np.testing.assert_array_equal(merged.active_mask, [True, False, True, False])
    np.testing.assert_array_equal(absorbed, [True, False, False, False])
    np.testing.assert_allclose(merged.memory[0], [1.5, 0.0], rtol=1e-6)
    np.testing.assert_allclose(merged.velocity[0], [0.5, 0.0], rtol=1e-6)
    # 0.75 * (0.2 + 0.25 / 2) + 0.25 * (0.4 + 2.25 / 2)
    np.testing.assert_allclose(merged.uncertainty[0], 0.625, rtol=1e-6)
    assert merged.smoothed_mass[0] == 4.0
    assert int(merged.merge_count) == 1


def test_merging_needs_patience_and_stops_at_the_minimum():
    config = make_config(4)
    state = small_bank(config, [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    once, _ = merge_dynamic(config, state)
    assert once.active_mask.sum() == 4
    twice, _ = merge_dynamic(config, once)
    assert twice.active_mask.sum() == config.min_active_memories


def test_split_centers_children_on_the_weighted_mean_and_fills_free_slots():
    config = make_config(3)
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(200, 2)) * [0.1, 1.0] + [4.0, 0.0]
    state = small_bank(
        config,
        [[4.0, 0.0], [-4.0, 0.0]],
        uncertainty=[5.0, 6.0],
        smoothed_mass=[200.0, 200.0],
        smoothed_squared_mass=[200.0, 200.0],
    )
    weights = np.zeros((200, 3))
    weights[:, 0] = 1.0
    split = split_dynamic(config, state, latents, weights, 0.1)
    # Slot 1 is more uncertain but has no latents, so slot 0 takes the free slot.
    assert int(split.split_count) == 1
    assert split.active_mask.all()
    np.testing.assert_allclose(
        split.memory[[0, 2]].mean(axis=0), latents.mean(axis=0), atol=1e-12
    )
    assert split.memory[0, 1] > split.memory[2, 1]
    assert split.uncertainty[0] == split.uncertainty[2] < 5.0

    full = split_dynamic(config, split, latents, weights, 0.1)
    assert_same_state(full, split)


def test_active_count_reaches_and_respects_both_limits():
    config = make_config(6)
    rng = np.random.default_rng(1)
    state = small_bank(config, 3 * np.eye(5)[:3], uncertainty=[1.0] * 3)
    counts = []
    # Broad latents fill the bank. One tight mode without splits empties it.
    for modes, noise, allow_split in ((5, 1.0, True), (1, 0.01, False)):
        for _ in range(8):
            latents = 3 * np.eye(5)[rng.integers(0, modes, size=300)]
            latents = latents + noise * rng.normal(size=(300, 5))
            state = adapt_hopfield_dynamic(
                config, state, latents, 0.9, allow_split=allow_split
            )
            counts.append(int(state.active_mask.sum()))
    assert max(counts) == config.max_memories, counts
    assert min(counts) == counts[-1] == config.min_active_memories, counts
    assert int(state.version) == 16


@pytest.mark.parametrize(
    "change",
    [
        {"latents": np.full((240, 8), np.nan)},
        {"accuracy": float("nan")},
        {"config": make_config(adapt_structure=False)},
        {"ready": False},
    ],
)
def test_state_is_unchanged_when_the_epoch_cannot_be_used(change):
    case = CASES[0]
    config = change.get("config", make_config())
    state = bank(config, 8, **case["start"])
    state = state._replace(ready=jnp.asarray(change.get("ready", True)))
    after = adapt_hopfield_dynamic(
        config,
        state,
        change.get("latents", case["latents"]),
        change.get("accuracy", case["accuracy"]),
        allow_split=True,
    )
    assert_same_state(after, state)
