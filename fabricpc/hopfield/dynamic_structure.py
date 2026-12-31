"""Epoch-end structure changes for the dynamic Hopfield bank.

These functions run on the host in float64. They take a state whose fields are
NumPy arrays and return a new one, so each rule can be tested on its own.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from .dynamic import HopfieldDynamicConfig, HopfieldDynamicState, _place_like
from .dynamic_thresholds import (
    dynamic_noises,
    smoothing_factor,
    split_scale,
    split_uncertainty,
    steady_state_uncertainty,
    support_thresholds,
    uncertainty_bounds,
)


class DynamicStatistics(NamedTuple):
    """Support of each slot over one epoch's latents.

    ``responsibilities`` has shape ``[samples, slots]``. ``dispersion`` is the
    weighted standard deviation of the cosine distance to the prototype.
    """

    responsibilities: np.ndarray
    mass: np.ndarray
    squared_mass: np.ndarray
    dispersion: np.ndarray


def _host_state(state: HopfieldDynamicState) -> HopfieldDynamicState:
    """Copy every field to the host, with float64 arithmetic."""

    def copy(value):
        value = np.array(value)
        return value.astype(np.float64) if value.dtype.kind == "f" else value

    return HopfieldDynamicState(*(copy(value) for value in state))


def _set_slot(state, slot, *, memory, uncertainty, active) -> None:
    """Overwrite one slot of an already copied state and clear its history."""
    state.memory[slot] = memory
    state.active_mask[slot] = active
    state.velocity[slot] = 0
    state.uncertainty[slot] = uncertainty
    state.smoothed_mass[slot] = 0
    state.smoothed_squared_mass[slot] = 0
    state.has_history[slot] = False
    state.starvation_streaks[slot] = 0
    state.merge_streaks[slot, :] = 0
    state.merge_streaks[:, slot] = 0


def _unit_rows(offsets: np.ndarray, eps: float) -> np.ndarray:
    return offsets / np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), eps)


def collect_statistics(
    config: HopfieldDynamicConfig, state: HopfieldDynamicState, latents: np.ndarray
) -> DynamicStatistics:
    """Assign the epoch's latents to the current bank and summarize the slots."""
    active = np.flatnonzero(state.active_mask)
    dim = latents.shape[1]
    beta = 1.5 * math.sqrt(dim) + math.log(max(len(active), 2))
    keys = _unit_rows(state.memory[active] - state.center, config.eps_norm)
    similarities = _unit_rows(latents - state.center, config.eps_norm) @ keys.T
    weights = np.exp(beta * (similarities - similarities.max(axis=1, keepdims=True)))
    weights /= weights.sum(axis=1, keepdims=True)

    mass = weights.sum(axis=0)
    distances = np.clip(1.0 - similarities, 0.0, 2.0)
    total = np.maximum(mass, config.eps_stab)
    mean = (weights * distances).sum(axis=0) / total
    variance = (weights * distances**2).sum(axis=0) / total - mean**2
    dispersion = np.sqrt(np.maximum(variance, 0.0) + config.eps_stab)

    slots = len(state.active_mask)
    responsibilities = np.zeros((len(latents), slots))
    responsibilities[:, active] = weights
    columns = []
    for values in (
        mass,
        np.square(weights).sum(axis=0),
        np.where(mass > config.eps_stab, dispersion, 0.0),
    ):
        column = np.zeros(slots)
        column[active] = values
        columns.append(column)
    return DynamicStatistics(responsibilities, *columns)


def smooth_support(
    config: HopfieldDynamicConfig,
    state: HopfieldDynamicState,
    statistics: DynamicStatistics,
) -> HopfieldDynamicState:
    """Blend this epoch's support into the history. New slots start from it."""
    keep = np.where(state.has_history, smoothing_factor(config), 0.0)
    return state._replace(
        smoothed_mass=keep * state.smoothed_mass + (1.0 - keep) * statistics.mass,
        smoothed_squared_mass=keep * state.smoothed_squared_mass
        + (1.0 - keep) * statistics.squared_mass,
        has_history=state.has_history | state.active_mask,
    )


def update_structural_uncertainty(
    config: HopfieldDynamicConfig,
    state: HopfieldDynamicState,
    dispersion: np.ndarray,
    observation_noise: float,
) -> HopfieldDynamicState:
    """Raise the uncertainty of slots whose latents are widely spread."""
    scale = float(state.variance_scale)
    sharpness = np.clip(
        state.smoothed_squared_mass / (state.smoothed_mass + config.eps_stab), 0.0, 1.0
    )
    noise = observation_noise + scale * (
        config.lambda_disp * dispersion + config.lambda_sharp * (1.0 - sharpness)
    )
    injected = (
        scale * sharpness * (config.process_noise + config.lambda_disp * dispersion**2)
    )
    weighted = sharpness * state.uncertainty
    gain = weighted / (weighted + noise + config.eps_stab)
    updated = np.clip(
        (1.0 - gain) * state.uncertainty + injected, *uncertainty_bounds(scale)
    )
    return state._replace(
        uncertainty=np.where(state.active_mask, updated, state.uncertainty)
    )


def prune_dynamic(
    config: HopfieldDynamicConfig, state: HopfieldDynamicState, samples: int
) -> HopfieldDynamicState:
    """Remove slots that stayed starved for ``prune_patience`` epochs."""
    state = _host_state(state)
    active = state.active_mask.copy()
    min_mass, min_squared_mass, _ = support_thresholds(
        samples, int(active.sum()), state.memory.shape[1]
    )
    starved = active & (
        (state.smoothed_mass < min_mass)
        | (state.smoothed_squared_mass < min_squared_mass)
    )
    state.starvation_streaks[:] = np.where(starved, state.starvation_streaks + 1, 0)

    due = np.flatnonzero(state.starvation_streaks >= config.prune_patience)
    due = due[np.argsort(state.smoothed_squared_mass[due], kind="stable")]
    due = due[: max(int(active.sum()) - config.min_active_memories, 0)]
    for slot in due:
        _set_slot(
            state,
            slot,
            memory=0.0,
            uncertainty=float(state.variance_scale),
            active=False,
        )
    return state._replace(prune_count=state.prune_count + len(due))


def _overlaps(config, state) -> np.ndarray:
    """Similarity of each active pair ``i < j``, and -inf everywhere else."""
    keys = _unit_rows(state.memory - state.center, config.eps_norm)
    pairs = np.triu(np.outer(state.active_mask, state.active_mask), k=1)
    return np.where(pairs, keys @ keys.T, -np.inf)


def merge_dynamic(
    config: HopfieldDynamicConfig, state: HopfieldDynamicState
) -> tuple[HopfieldDynamicState, np.ndarray]:
    """Fuse pairs that overlapped for ``coalescence_patience`` epochs.

    The most similar pair merges first, into its lower slot. Also returns a
    mask of the slots that absorbed another one.
    """
    state = _host_state(state)
    merged = np.zeros_like(state.active_mask)
    if state.active_mask.sum() <= config.min_active_memories:
        return state, merged
    overlaps = _overlaps(config, state)
    state.merge_streaks[:] = np.where(
        overlaps > config.tau_coal, state.merge_streaks + 1, 0
    )
    low, high = uncertainty_bounds(float(state.variance_scale))
    count = 0
    while state.active_mask.sum() > config.min_active_memories:
        ready = (state.merge_streaks >= config.coalescence_patience) & (
            overlaps > config.tau_coal
        )
        if not ready.any():
            break
        best = np.argmax(np.where(ready, overlaps, -np.inf))
        pair = np.array(np.unravel_index(best, overlaps.shape))
        keep, drop = pair
        mass = state.smoothed_mass[pair]
        if mass.sum() <= config.eps_stab:
            share = np.full(2, 0.5)
        else:
            share = mass / (mass.sum() + config.eps_stab)
        fused = share @ state.memory[pair]
        # The distance between the two prototypes becomes uncertainty.
        spread = np.square(state.memory[pair] - fused).mean(axis=1)
        uncertainty = share @ (state.uncertainty[pair] + spread)

        state.memory[keep] = fused
        state.velocity[keep] = share @ state.velocity[pair]
        state.uncertainty[keep] = np.clip(uncertainty, low, high)
        state.smoothed_mass[keep] = mass.sum()
        state.starvation_streaks[keep] = 0
        state.merge_streaks[keep, :] = 0
        state.merge_streaks[:, keep] = 0
        _set_slot(
            state,
            drop,
            memory=0.0,
            uncertainty=float(state.variance_scale),
            active=False,
        )
        merged[keep], merged[drop] = True, False
        count += 1
        overlaps = _overlaps(config, state)
    return state._replace(merge_count=state.merge_count + count), merged


def _principal_split(config, latents, weights, center):
    """Return two children on the main axis of a slot's weighted latents."""
    weights = weights / weights.sum()
    mean = weights @ latents
    centered = latents - mean
    covariance = centered.T @ (weights[:, None] * centered)
    values, vectors = np.linalg.eigh(covariance)
    direction = vectors[:, -1]
    # An eigenvector's sign is arbitrary. Fix it, so that reruns agree.
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    deviation = math.sqrt(max(values[-1], 0.0))
    scale = split_scale(config, float(np.linalg.norm(mean - center)), deviation)
    shift = scale * deviation * direction
    return mean + shift, mean - shift, shift


def split_dynamic(
    config: HopfieldDynamicConfig,
    state: HopfieldDynamicState,
    latents: np.ndarray,
    responsibilities: np.ndarray,
    observation_noise: float,
) -> HopfieldDynamicState:
    """Split well-supported slots whose uncertainty exceeds the threshold.

    The most uncertain slot goes first. One child keeps the parent's slot and
    the other takes the lowest free one. Every split uses the responsibilities
    of the bank as it was before the first split.
    """
    state = _host_state(state)
    scale = float(state.variance_scale)
    active = np.flatnonzero(state.active_mask)
    threshold = split_uncertainty(config, scale, observation_noise)
    _, _, min_effective = support_thresholds(
        len(latents), len(active), latents.shape[1]
    )
    effective = state.smoothed_mass**2 / (state.smoothed_squared_mass + config.eps_stab)
    mass = responsibilities.sum(axis=0)
    low, high = uncertainty_bounds(scale)
    steady = steady_state_uncertainty(scale * config.process_noise, observation_noise)
    floor = min(high, max(low, steady))
    count = 0
    for parent in active[np.argsort(-state.uncertainty[active], kind="stable")]:
        free = np.flatnonzero(~state.active_mask)
        if not len(free):
            break
        if (
            state.uncertainty[parent] <= threshold
            or effective[parent] < min_effective
            or mass[parent] <= config.eps_stab
        ):
            continue
        first, second, shift = _principal_split(
            config, latents, responsibilities[:, parent], state.center
        )
        distances = np.linalg.norm(np.stack((first, second)) - state.center, axis=1)
        if distances.min() <= config.eps_norm:
            continue
        # Splitting explains part of the parent's uncertainty.
        uncertainty = np.clip(
            state.uncertainty[parent] - np.square(shift).mean(), floor, high
        )
        for slot, child in ((parent, first), (free[0], second)):
            _set_slot(state, slot, memory=child, uncertainty=uncertainty, active=True)
        count += 1
    return state._replace(split_count=state.split_count + count)


def adapt_hopfield_dynamic(
    config: HopfieldDynamicConfig,
    state: HopfieldDynamicState,
    latents: np.ndarray,
    accuracy: float,
    *,
    allow_split: bool,
) -> HopfieldDynamicState:
    """Apply the epoch-end rules: uncertainty, prune, merge, then split.

    ``latents`` are the whole training set under the epoch's final weights and
    ``accuracy`` is the epoch's forward training accuracy. The state is
    returned unchanged before the warm-up ends, for a bank with a fixed
    structure, and when the latents or the accuracy are not finite.
    """
    latents = np.asarray(latents, dtype=np.float64)
    if latents.ndim != 2 or latents.shape[1] != state.memory.shape[1]:
        raise ValueError("latents must have shape [samples, bank width].")
    if (
        not config.adapt_structure
        or not bool(state.ready)
        or not len(latents)
        or not np.isfinite(latents).all()
        or not 0 <= accuracy <= 1
    ):
        return state

    bank = _host_state(state)
    _, observation_noise = dynamic_noises(config, float(bank.variance_scale), accuracy)
    statistics = collect_statistics(config, bank, latents)
    bank = smooth_support(config, bank, statistics)
    bank = update_structural_uncertainty(
        config, bank, statistics.dispersion, observation_noise
    )
    bank = prune_dynamic(config, bank, len(latents))
    bank, merged = merge_dynamic(config, bank)
    if merged.any():
        statistics = collect_statistics(config, bank, latents)
        bank = bank._replace(
            smoothed_squared_mass=np.where(
                merged, statistics.squared_mass, bank.smoothed_squared_mass
            )
        )
    if allow_split:
        bank = split_dynamic(
            config, bank, latents, statistics.responsibilities, observation_noise
        )
    bank = bank._replace(version=bank.version + 1)
    with np.errstate(over="ignore"):
        fields = [
            np.asarray(new, old.dtype) for new, old in zip(bank, state, strict=True)
        ]
    if not all(np.isfinite(field).all() for field in fields):
        return state
    return _place_like(HopfieldDynamicState(*fields), state)
