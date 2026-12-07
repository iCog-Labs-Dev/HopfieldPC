"""Epoch-boundary pruning for fixed-capacity adaptive Hopfield banks."""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

from .adaptation import (
    HopfieldEMAState,
    HopfieldHybridState,
    HopfieldKalmanState,
    HopfieldMomentumState,
)

_BankState = TypeVar(
    "_BankState",
    HopfieldEMAState,
    HopfieldMomentumState,
    HopfieldKalmanState,
    HopfieldHybridState,
)


@dataclass(frozen=True)
class HopfieldPruningConfig:
    """Deactivate slots with too few assignments for consecutive epochs."""

    min_assignments: int
    patience: int
    min_active: int

    def __post_init__(self) -> None:
        limit = np.iinfo(np.int32).max
        for name, value, minimum in (
            ("min_assignments", self.min_assignments, 0),
            ("patience", self.patience, 1),
            ("min_active", self.min_active, 1),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or not minimum <= value <= limit
            ):
                raise ValueError(f"{name} must be an integer in [{minimum}, {limit}].")


class HopfieldPruningState(NamedTuple):
    """Consecutive low-support epochs for each allocated row."""

    low_support_epochs: jax.Array


def initialize_hopfield_pruning(bank: _BankState) -> HopfieldPruningState:
    """Start with zero low-support epochs for each adaptive bank slot."""
    return HopfieldPruningState(jnp.zeros_like(bank.observation_counts))


def _validate_pruning_state(state, bank, policy) -> None:
    if not isinstance(state, HopfieldPruningState):
        raise ValueError("hopfield_pruning_state must be a HopfieldPruningState.")
    streak = np.asarray(state.low_support_epochs)
    _validate_counter_vector(streak, bank.active_mask.shape, "low_support_epochs")
    if np.any(streak < 0):
        raise ValueError("low_support_epochs must be nonnegative.")
    if np.count_nonzero(np.asarray(bank.active_mask)) < policy.min_active:
        raise ValueError("min_active cannot exceed the starting active slot count.")


def _validate_counter_vector(values, shape, name):
    if values.shape != shape or values.dtype != jnp.int32:
        raise ValueError(f"{name} must have shape {shape} and dtype int32.")


def prune_hopfield_bank(
    bank: _BankState,
    state: HopfieldPruningState,
    epoch_start_counts: jax.Array,
    *,
    policy: HopfieldPruningConfig,
) -> tuple[_BankState, HopfieldPruningState]:
    """Apply one completed epoch's support counts to the active mask.

    Snapshot ``bank.observation_counts`` before the epoch's first batch.
    With no committed assignments, neither the mask nor the streaks advance.
    Eligible rows are ordered by current epoch support, then slot index.
    Keep ``policy`` static when compiling this function.
    """
    active = bank.active_mask
    start_counts = jnp.asarray(epoch_start_counts)
    streak = jnp.asarray(state.low_support_epochs)
    _validate_counter_vector(start_counts, active.shape, "epoch_start_counts")
    _validate_counter_vector(streak, active.shape, "low_support_epochs")
    support = bank.observation_counts - start_counts
    has_support = jnp.all((start_counts >= 0) & (support >= 0)) & jnp.any(
        active & (support > 0)
    )

    low_support = active & (support < policy.min_assignments)
    # Saturate at patience to avoid overflow when the minimum active count
    # keeps a long-underused slot in the bank.
    next_streak = jnp.where(
        low_support, jnp.minimum(streak, policy.patience - 1) + 1, 0
    )
    eligible = low_support & (next_streak >= policy.patience)
    slots = jnp.arange(active.size)
    priority = jnp.lexsort((slots, support, ~eligible))
    removable = jnp.maximum(jnp.sum(active, dtype=jnp.int32) - policy.min_active, 0)
    count = jnp.minimum(removable, jnp.sum(eligible, dtype=jnp.int32))
    drop = jnp.zeros_like(active).at[priority].set(slots < count)

    next_mask = active & ~drop
    next_streak = jnp.where(next_mask, next_streak, 0)
    return (
        bank._replace(active_mask=jnp.where(has_support, next_mask, active)),
        HopfieldPruningState(jnp.where(has_support, next_streak, streak)),
    )
