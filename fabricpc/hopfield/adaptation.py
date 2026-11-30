"""Explicit local EMA updates for fixed-capacity Hopfield prototypes."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._validation import prepare_hopfield_bank, prepare_inputs


def _validate_alpha(alpha: float) -> None:
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, numbers.Real)
        or not math.isfinite(alpha)
        or not 0 < alpha <= 1
    ):
        raise ValueError("alpha must be a finite real number in (0, 1].")


@dataclass(frozen=True)
class HopfieldEMAConfig:
    """Adapt one named hidden node after each predictive-coding training batch."""

    node_name: str
    alpha: float

    def __post_init__(self) -> None:
        _validate_alpha(self.alpha)


class HopfieldEMAState(NamedTuple):
    """Checkpointable bank and counters kept outside the model parameters.

    `version` counts accepted minibatch updates. `observation_counts` and
    `update_counts` count assigned observations and updates per prototype.
    """

    memory: jax.Array
    active_mask: jax.Array
    version: jax.Array
    observation_counts: jax.Array
    update_counts: jax.Array

    def node_buffers(self) -> dict[str, jax.Array]:
        """Expose the current bank as read-only inference inputs."""
        return {
            "hopfield_memory": self.memory,
            "hopfield_active_mask": self.active_mask,
        }


def initialize_hopfield_ema(
    memory: jax.Array, *, active_mask: jax.Array | None = None
) -> HopfieldEMAState:
    """Validate the supplied prototypes on the host and start the counters."""
    bank = prepare_hopfield_bank(memory, active_mask=active_mask)
    memory = bank["hopfield_memory"]
    return HopfieldEMAState(
        memory=memory,
        active_mask=bank["hopfield_active_mask"],
        version=jnp.zeros((), dtype=jnp.int32),
        observation_counts=jnp.zeros((memory.shape[0],), dtype=jnp.int32),
        update_counts=jnp.zeros((memory.shape[0],), dtype=jnp.int32),
    )


def _validate_ema_state(state: HopfieldEMAState) -> None:
    """Check a concrete starting or restored state at the training boundary."""
    if not isinstance(state, HopfieldEMAState) or state.active_mask is None:
        raise ValueError("hopfield_ema_state must contain a bank and an active mask.")
    prepare_hopfield_bank(state.memory, active_mask=state.active_mask)
    capacity = state.memory.shape[0]
    for name, shape in (
        ("version", ()),
        ("observation_counts", (capacity,)),
        ("update_counts", (capacity,)),
    ):
        counter = np.asarray(getattr(state, name))
        if counter.shape != shape or counter.dtype != np.int32:
            raise ValueError(f"{name} must be int32 with shape {shape}.")
        if np.any(counter < 0):
            raise ValueError(f"{name} must be nonnegative.")


def _nearest_active_prototypes(
    queries: jax.Array, prototypes: jax.Array, active_mask: jax.Array
) -> jax.Array:
    """Find nearest active prototypes using pairwise scaled squared distances."""
    queries = queries[:, None, :]
    prototypes = prototypes[None, :, :]
    differences = queries - prototypes
    # An overflowing subtraction fits after halving both operands. Record the
    # factor of two so these pairs still compare correctly with other pairs.
    halved = jnp.any(jnp.isinf(differences), axis=-1, keepdims=True)
    differences = jnp.where(halved, 0.5 * queries - 0.5 * prototypes, differences)
    _, scale_exponent = jnp.frexp(jnp.max(jnp.abs(differences), axis=-1, keepdims=True))
    scaled = jnp.ldexp(differences, -scale_exponent)
    fraction, exponent = jnp.frexp(jnp.sum(jnp.square(scaled), axis=-1))
    exponent = exponent + 2 * (scale_exponent[..., 0] + halved[..., 0])

    # Keeping the exponent separate avoids squaring very large or tiny
    # magnitudes. An exact match sorts first. Argmin breaks ties by row index.
    limits = jnp.iinfo(jnp.int32)
    exponent = jnp.where(fraction == 0, limits.min, exponent)
    active = active_mask[None, :]
    best_exponent = jnp.min(
        jnp.where(active, exponent, limits.max), axis=1, keepdims=True
    )
    return jnp.argmin(
        jnp.where(active & (exponent == best_exponent), fraction, jnp.inf), axis=1
    )


def update_hopfield_ema(
    state: HopfieldEMAState, observations: jax.Array, *, alpha: float
) -> HopfieldEMAState:
    """Propose and validate one label-free EMA update from a batch of latents.

    Observations have shape `[batch, dim]` and the bank's floating dtype.
    Finite observations choose the nearest active row by squared Euclidean
    distance, with ties going to the lowest row index. Nonfinite observations
    are ignored. Unsupported and inactive rows keep their original values.
    A nonfinite proposal or exhausted counter leaves the state unchanged.
    The inputs are read-only and detached. Keep `alpha` static under JIT.
    """
    _validate_alpha(alpha)
    memory = jax.lax.stop_gradient(state.memory)
    observations = jax.lax.stop_gradient(jnp.asarray(observations))
    queries, prototypes, mask = prepare_inputs(observations, memory, state.active_mask)
    valid = jnp.all(jnp.isfinite(queries), axis=1)
    queries = jnp.where(valid[:, None], queries, 0)

    nearest = _nearest_active_prototypes(queries, prototypes, mask)
    assigned = (nearest[:, None] == jnp.arange(memory.shape[0])) & valid[:, None]
    assigned = assigned & mask[None, :]
    counts = jnp.sum(assigned, axis=0, dtype=jnp.int32)
    supported = counts > 0

    # Divide before the reduction to limit overflow in the batch mean.
    # Reducing the batch axis also combines observations across data shards.
    weights = assigned.astype(queries.dtype) / jnp.maximum(counts, 1).astype(
        queries.dtype
    )
    means = jnp.sum(weights[:, :, None] * queries[:, None, :], axis=0)
    moved = ((1 - alpha) * prototypes + alpha * means).astype(memory.dtype)
    proposed = jnp.where(supported[:, None], moved, memory)
    finite = jnp.all(jnp.where(mask[:, None], jnp.isfinite(proposed), True))
    counter_limit = jnp.iinfo(jnp.int32).max
    can_count = (
        (state.version < counter_limit)
        & jnp.all(counts <= counter_limit - state.observation_counts)
        & jnp.all(~supported | (state.update_counts < counter_limit))
    )
    commit = jnp.any(supported) & finite & can_count
    return HopfieldEMAState(
        memory=jnp.where(commit, proposed, memory),
        active_mask=state.active_mask,
        version=state.version + commit.astype(jnp.int32),
        observation_counts=state.observation_counts + jnp.where(commit, counts, 0),
        update_counts=state.update_counts + (commit & supported).astype(jnp.int32),
    )
