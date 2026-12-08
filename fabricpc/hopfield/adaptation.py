"""Local batch-boundary updates for fixed-capacity Hopfield prototypes."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._validation import prepare_hopfield_bank, prepare_inputs, working_dtype


def _validate_alpha(alpha: float) -> None:
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, numbers.Real)
        or not math.isfinite(alpha)
        or not 0 < alpha <= 1
    ):
        raise ValueError("alpha must be a finite real number in (0, 1].")


def _validate_gamma(gamma: float) -> None:
    if (
        isinstance(gamma, bool)
        or not isinstance(gamma, numbers.Real)
        or not math.isfinite(gamma)
        or not 0 <= gamma < 1
    ):
        raise ValueError("gamma must be a finite real number in [0, 1).")


@dataclass(frozen=True)
class HopfieldEMAConfig:
    """Adapt one named hidden node after each predictive-coding training batch."""

    node_name: str
    alpha: float

    def __post_init__(self) -> None:
        _validate_alpha(self.alpha)


@dataclass(frozen=True)
class HopfieldMomentumConfig:
    """Adapt one named hidden node with per-prototype velocity."""

    node_name: str
    gamma: float

    def __post_init__(self) -> None:
        _validate_gamma(self.gamma)


def _validate_kalman_scalar(value, name, *, allow_zero, dtype=None) -> None:
    minimum = "nonnegative" if allow_zero else "positive"
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
        or value < 0
        or (not allow_zero and value == 0)
    ):
        raise ValueError(f"{name} must be a finite {minimum} real number.")
    if dtype is not None and value > 0:
        limits = jnp.finfo(dtype)
        if not float(limits.tiny) <= value <= float(limits.max):
            raise ValueError(
                f"{name} must be representable as a normal value in {dtype}."
            )


def _validate_kalman_noise(process_noise, noise_floor, dtype=None) -> None:
    _validate_kalman_scalar(
        process_noise, "process_noise", allow_zero=True, dtype=dtype
    )
    _validate_kalman_scalar(noise_floor, "noise_floor", allow_zero=False, dtype=dtype)


@dataclass(frozen=True)
class HopfieldKalmanConfig:
    """Adapt one hidden node using a scalar uncertainty and noise floor."""

    node_name: str
    process_noise: float
    noise_floor: float

    def __post_init__(self) -> None:
        _validate_kalman_noise(self.process_noise, self.noise_floor)


@dataclass(frozen=True)
class HopfieldHybridConfig:
    """Adapt one hidden node using momentum and a scalar Kalman-inspired gain."""

    node_name: str
    gamma: float
    process_noise: float
    noise_floor: float

    def __post_init__(self) -> None:
        _validate_gamma(self.gamma)
        _validate_kalman_noise(self.process_noise, self.noise_floor)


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


class HopfieldMomentumState(NamedTuple):
    """Checkpointable bank, counters, and velocity outside model parameters.

    Velocity is stored in the Hopfield working dtype, which is at least float32.
    The counters have the same meaning as in :class:`HopfieldEMAState`.
    """

    memory: jax.Array
    active_mask: jax.Array
    version: jax.Array
    observation_counts: jax.Array
    update_counts: jax.Array
    velocity: jax.Array

    def node_buffers(self) -> dict[str, jax.Array]:
        """Expose the prototypes and mask for inference."""
        return {
            "hopfield_memory": self.memory,
            "hopfield_active_mask": self.active_mask,
        }


class HopfieldKalmanState(NamedTuple):
    """Checkpointable bank with one scalar uncertainty per prototype.

    Uncertainty uses the Hopfield working dtype. The counters have the
    same meaning as in :class:`HopfieldEMAState`.
    """

    memory: jax.Array
    active_mask: jax.Array
    version: jax.Array
    observation_counts: jax.Array
    update_counts: jax.Array
    uncertainty: jax.Array

    def node_buffers(self) -> dict[str, jax.Array]:
        """Expose the prototypes and mask for inference."""
        return {
            "hopfield_memory": self.memory,
            "hopfield_active_mask": self.active_mask,
        }


class HopfieldHybridState(NamedTuple):
    """Checkpointable bank, counters, per-row velocity, and scalar uncertainty."""

    memory: jax.Array
    active_mask: jax.Array
    version: jax.Array
    observation_counts: jax.Array
    update_counts: jax.Array
    velocity: jax.Array
    uncertainty: jax.Array

    def node_buffers(self) -> dict[str, jax.Array]:
        """Expose the prototypes and mask for inference."""
        return {
            "hopfield_memory": self.memory,
            "hopfield_active_mask": self.active_mask,
        }


def _initial_bank_fields(memory, active_mask):
    bank = prepare_hopfield_bank(memory, active_mask=active_mask)
    memory = bank["hopfield_memory"]
    counts = jnp.zeros((memory.shape[0],), dtype=jnp.int32)
    return (
        memory,
        bank["hopfield_active_mask"],
        jnp.zeros((), jnp.int32),
        counts,
        counts,
    )


def initialize_hopfield_ema(
    memory: jax.Array, *, active_mask: jax.Array | None = None
) -> HopfieldEMAState:
    """Validate the supplied prototypes on the host and start the counters."""
    return HopfieldEMAState(*_initial_bank_fields(memory, active_mask))


def initialize_hopfield_momentum(
    memory: jax.Array, *, active_mask: jax.Array | None = None
) -> HopfieldMomentumState:
    """Validate the initial prototypes and initialize one zero velocity per row."""
    fields = _initial_bank_fields(memory, active_mask)
    memory = fields[0]
    velocity = jnp.zeros_like(memory, dtype=working_dtype(memory.dtype))
    return HopfieldMomentumState(*fields, velocity=velocity)


def initialize_hopfield_kalman(
    memory: jax.Array,
    *,
    initial_uncertainty: float = 1.0,
    active_mask: jax.Array | None = None,
) -> HopfieldKalmanState:
    """Validate the bank and initialize each prototype's uncertainty to P₀."""
    fields = _initial_bank_fields(memory, active_mask)
    uncertainty = _initial_uncertainty(fields[0], initial_uncertainty)
    return HopfieldKalmanState(*fields, uncertainty=uncertainty)


def _initial_uncertainty(memory, initial_uncertainty):
    dtype = working_dtype(memory.dtype)
    _validate_kalman_scalar(
        initial_uncertainty, "initial_uncertainty", allow_zero=True, dtype=dtype
    )
    return jnp.full((memory.shape[0],), initial_uncertainty, dtype=dtype)


def initialize_hopfield_hybrid(
    memory: jax.Array,
    *,
    initial_uncertainty: float = 1.0,
    active_mask: jax.Array | None = None,
) -> HopfieldHybridState:
    """Initialize a validated bank with zero velocity and the supplied P₀."""
    fields = _initial_bank_fields(memory, active_mask)
    memory = fields[0]
    return HopfieldHybridState(
        *fields,
        velocity=jnp.zeros_like(memory, dtype=working_dtype(memory.dtype)),
        uncertainty=_initial_uncertainty(memory, initial_uncertainty),
    )


def _validate_bank_fields(
    state: (
        HopfieldEMAState
        | HopfieldMomentumState
        | HopfieldKalmanState
        | HopfieldHybridState
    ),
) -> None:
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


def _validate_ema_state(state: HopfieldEMAState) -> None:
    """Check a concrete starting or restored EMA state."""
    if not isinstance(state, HopfieldEMAState) or state.active_mask is None:
        raise ValueError("hopfield_ema_state must contain a bank and an active mask.")
    _validate_bank_fields(state)


def _validate_momentum_state(state: HopfieldMomentumState) -> None:
    """Check a concrete starting or restored momentum state."""
    if not isinstance(state, HopfieldMomentumState) or state.active_mask is None:
        raise ValueError(
            "hopfield_momentum_state must contain a bank and an active mask."
        )
    _validate_bank_fields(state)
    _validate_stored_velocity(state)


def _validate_stored_velocity(state):
    velocity = np.asarray(state.velocity)
    _validate_velocity_metadata(
        velocity, state.memory.shape, working_dtype(state.memory.dtype)
    )
    if not np.isfinite(velocity[np.asarray(state.active_mask)]).all():
        raise ValueError("Active momentum velocity values must be finite.")


def _validate_velocity_metadata(velocity, shape, dtype) -> None:
    if velocity.shape != shape or velocity.dtype != dtype:
        raise ValueError(f"velocity must have shape {shape} and dtype {dtype}.")


def _validate_uncertainty_metadata(uncertainty, capacity, dtype) -> None:
    if uncertainty.shape != (capacity,) or uncertainty.dtype != dtype:
        raise ValueError(
            f"uncertainty must have shape ({capacity},) and dtype {dtype}."
        )


def _validate_kalman_state(state: HopfieldKalmanState) -> None:
    """Check a concrete starting or restored Kalman-inspired state."""
    if not isinstance(state, HopfieldKalmanState) or state.active_mask is None:
        raise ValueError(
            "hopfield_kalman_state must contain a bank and an active mask."
        )
    _validate_bank_fields(state)
    _validate_stored_uncertainty(state)


def _validate_hybrid_state(state: HopfieldHybridState) -> None:
    """Check a concrete starting or restored hybrid state."""
    if not isinstance(state, HopfieldHybridState) or state.active_mask is None:
        raise ValueError(
            "hopfield_hybrid_state must contain a bank and an active mask."
        )
    _validate_bank_fields(state)
    _validate_stored_velocity(state)
    _validate_stored_uncertainty(state)


def _validate_stored_uncertainty(state):
    uncertainty = np.asarray(state.uncertainty)
    _validate_uncertainty_metadata(
        uncertainty, state.memory.shape[0], working_dtype(state.memory.dtype)
    )
    active = uncertainty[np.asarray(state.active_mask)]
    if np.any(~np.isfinite(active) | (active < 0)):
        raise ValueError("Active prototype uncertainty must be finite and nonnegative.")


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


def _assigned_queries(observations, memory, active_mask):
    """Prepare observations and return their nearest active row, or -1."""
    observations = jax.lax.stop_gradient(jnp.asarray(observations))
    queries, prototypes, mask = prepare_inputs(observations, memory, active_mask)
    valid = jnp.all(jnp.isfinite(queries), axis=1)
    queries = jnp.where(valid[:, None], queries, 0)

    nearest = _nearest_active_prototypes(queries, prototypes, mask)
    return queries, prototypes, mask, jnp.where(valid, nearest, -1)


def _prototype_batch(observations, memory, active_mask):
    """Prepare observations and compute hard assignments and their summaries."""
    queries, prototypes, mask, nearest = _assigned_queries(
        observations, memory, active_mask
    )
    assigned = nearest[:, None] == jnp.arange(memory.shape[0])
    assigned = assigned & mask[None, :]
    counts = jnp.sum(assigned, axis=0, dtype=jnp.int32)

    # Divide before the reduction to limit overflow in the batch mean.
    # Reducing the batch axis also combines observations across data shards.
    weights = assigned.astype(queries.dtype) / jnp.maximum(counts, 1).astype(
        queries.dtype
    )
    means = jnp.sum(weights[:, :, None] * queries[:, None, :], axis=0)
    return prototypes, mask, means, counts, queries, assigned


def _commit_proposal(state, counts, finite):
    """Commit the entire update and its counters in a single decision."""
    supported = counts > 0
    counter_limit = jnp.iinfo(jnp.int32).max
    can_count = (
        (state.version < counter_limit)
        & jnp.all(counts <= counter_limit - state.observation_counts)
        & jnp.all(~supported | (state.update_counts < counter_limit))
    )
    commit = jnp.any(supported) & finite & can_count
    version = state.version + commit.astype(jnp.int32)
    observation_counts = state.observation_counts + jnp.where(commit, counts, 0)
    update_counts = state.update_counts + (commit & supported).astype(jnp.int32)
    return commit, version, observation_counts, update_counts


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
    prototypes, mask, means, counts, _, _ = _prototype_batch(
        observations, memory, state.active_mask
    )
    moved = ((1 - alpha) * prototypes + alpha * means).astype(memory.dtype)
    proposed = jnp.where((counts > 0)[:, None], moved, memory)
    finite = jnp.all(jnp.where(mask[:, None], jnp.isfinite(proposed), True))
    commit, version, observation_counts, update_counts = _commit_proposal(
        state, counts, finite
    )
    return HopfieldEMAState(
        memory=jnp.where(commit, proposed, memory),
        active_mask=state.active_mask,
        version=version,
        observation_counts=observation_counts,
        update_counts=update_counts,
    )


def _next_velocity(prototypes, means, velocity, supported, gamma):
    carry = gamma * jnp.where(supported[:, None], velocity, 0)
    displacement = means - prototypes
    next_velocity = carry + (1 - gamma) * displacement
    # The displacement can overflow even when the smoothed velocity fits.
    half_displacement = 0.5 * means - 0.5 * prototypes
    half_velocity = 0.5 * carry + (1 - gamma) * half_displacement
    return jnp.where(jnp.isinf(displacement), 2 * half_velocity, next_velocity)


def update_hopfield_momentum(
    state: HopfieldMomentumState, observations: jax.Array, *, gamma: float
) -> HopfieldMomentumState:
    """Move supported prototypes using smoothed displacements to batch means.

    The assignment, observation and commit rules match `update_hopfield_ema`.
    Prototype and velocity rows advance together. Keep `gamma` static under JIT.
    """
    _validate_gamma(gamma)
    memory = jax.lax.stop_gradient(state.memory)
    velocity = jax.lax.stop_gradient(jnp.asarray(state.velocity))
    prototypes, mask, means, counts, _, _ = _prototype_batch(
        observations, memory, state.active_mask
    )
    _validate_velocity_metadata(velocity, memory.shape, prototypes.dtype)
    supported = counts > 0
    next_velocity = _next_velocity(prototypes, means, velocity, supported, gamma)
    moved = means if gamma == 0 else prototypes + next_velocity
    proposed = jnp.where(supported[:, None], moved.astype(memory.dtype), memory)
    proposed_velocity = jnp.where(supported[:, None], next_velocity, velocity)
    finite = jnp.all(
        jnp.where(
            mask[:, None],
            jnp.isfinite(proposed) & jnp.isfinite(proposed_velocity),
            True,
        )
    )
    commit, version, observation_counts, update_counts = _commit_proposal(
        state, counts, finite
    )
    return HopfieldMomentumState(
        memory=jnp.where(commit, proposed, memory),
        active_mask=state.active_mask,
        version=version,
        observation_counts=observation_counts,
        update_counts=update_counts,
        velocity=jnp.where(commit, proposed_velocity, velocity),
    )


def _assigned_mean_noise(queries, assigned, means, counts, noise_floor):
    """Estimate the noise in each assigned mean from within-row dispersion."""
    size = counts.astype(queries.dtype)
    # Scale residuals before squaring to avoid overflowing an intermediate
    # sum when the variance of the mean fits the working dtype.
    scale = (
        jax.lax.rsqrt(jnp.maximum(size, 1))
        * jax.lax.rsqrt(jnp.maximum(size - 1, 1))
        / math.sqrt(queries.shape[1])
    )
    scale = scale[None, :, None]
    query_rows = queries[:, None, :]
    centered = query_rows - means[None, :, :]
    half_centered = 0.5 * query_rows - 0.5 * means[None, :, :]
    residual = jnp.where(
        jnp.isinf(centered), (2 * scale) * half_centered, scale * centered
    )
    residual = jnp.where((assigned & (counts > 1))[:, :, None], residual, 0)
    return noise_floor + jnp.sum(jnp.square(residual), axis=(0, 2))


def _kalman_terms(uncertainty, mask, noise, process_noise, noise_floor):
    """Return gain, retention, next uncertainty, and validity per row."""
    valid_noise = jnp.isfinite(noise)
    valid_prior = jnp.isfinite(uncertainty) & (uncertainty >= 0)
    prior = jnp.where(mask & valid_prior, uncertainty, 0)
    safe_noise = jnp.where(valid_noise, noise, noise_floor)

    # Normalize P and R before adding them. P*R/(P+R) is the posterior
    # uncertainty, evaluated without the overflowing product P*R.
    scale = jnp.maximum(prior, safe_noise)
    scaled_prior = prior / scale
    scaled_noise = safe_noise / scale
    total = scaled_prior + scaled_noise
    gain = scaled_prior / total
    retain = scaled_noise / total
    next_uncertainty = jnp.minimum(prior, safe_noise) / total + process_noise
    return gain, retain, next_uncertainty, valid_noise & valid_prior


def update_hopfield_kalman(
    state: HopfieldKalmanState,
    observations: jax.Array,
    *,
    process_noise: float,
    noise_floor: float,
) -> HopfieldKalmanState:
    """Move supported prototypes toward assigned means using a scalar gain.

    Estimate measurement noise from the finite settled observations assigned
    to each row. A singleton uses the configured noise floor. Inject process
    noise only when that row's update commits. Keep both scalars static under JIT.
    """
    memory = jax.lax.stop_gradient(state.memory)
    uncertainty = jax.lax.stop_gradient(jnp.asarray(state.uncertainty))
    prototypes, mask, means, counts, queries, assigned = _prototype_batch(
        observations, memory, state.active_mask
    )
    _validate_kalman_noise(process_noise, noise_floor, prototypes.dtype)
    _validate_uncertainty_metadata(uncertainty, memory.shape[0], prototypes.dtype)

    noise = _assigned_mean_noise(queries, assigned, means, counts, noise_floor)
    gain, retain, next_uncertainty, valid_statistics = _kalman_terms(
        uncertainty, mask, noise, process_noise, noise_floor
    )
    moved = retain[:, None] * prototypes + gain[:, None] * means

    supported = counts > 0
    proposed = jnp.where(supported[:, None], moved.astype(memory.dtype), memory)
    proposed_uncertainty = jnp.where(supported, next_uncertainty, uncertainty)
    valid = (
        jnp.all(jnp.isfinite(proposed), axis=1)
        & jnp.isfinite(proposed_uncertainty)
        & valid_statistics
    )
    finite = jnp.all(~mask | valid)
    commit, version, observation_counts, update_counts = _commit_proposal(
        state, counts, finite
    )
    return HopfieldKalmanState(
        memory=jnp.where(commit, proposed, memory),
        active_mask=state.active_mask,
        version=version,
        observation_counts=observation_counts,
        update_counts=update_counts,
        uncertainty=jnp.where(commit, proposed_uncertainty, uncertainty),
    )


def update_hopfield_hybrid(
    state: HopfieldHybridState,
    observations: jax.Array,
    *,
    gamma: float,
    process_noise: float,
    noise_floor: float,
) -> HopfieldHybridState:
    """Apply the scalar Kalman-inspired gain to the new momentum velocity.

    Assign each observation once. Use the same assigned mean for movement
    and the noise estimate. Commit prototypes, velocities, uncertainties,
    and counters together. Keep the three policy scalars static under JIT.
    """
    _validate_gamma(gamma)
    memory = jax.lax.stop_gradient(state.memory)
    velocity = jax.lax.stop_gradient(jnp.asarray(state.velocity))
    uncertainty = jax.lax.stop_gradient(jnp.asarray(state.uncertainty))
    prototypes, mask, means, counts, queries, assigned = _prototype_batch(
        observations, memory, state.active_mask
    )
    dtype = prototypes.dtype
    _validate_velocity_metadata(velocity, memory.shape, dtype)
    _validate_uncertainty_metadata(uncertainty, memory.shape[0], dtype)
    _validate_kalman_noise(process_noise, noise_floor, dtype)

    supported = counts > 0
    next_velocity = _next_velocity(prototypes, means, velocity, supported, gamma)
    noise = _assigned_mean_noise(queries, assigned, means, counts, noise_floor)
    gain, retain, next_uncertainty, valid_statistics = _kalman_terms(
        uncertainty, mask, noise, process_noise, noise_floor
    )
    if gamma == 0:
        # Use the same convex blend as Kalman-only when velocity has no history.
        moved = retain[:, None] * prototypes + gain[:, None] * means
    else:
        moved = prototypes + gain[:, None] * next_velocity
    proposed = jnp.where(supported[:, None], moved.astype(memory.dtype), memory)
    proposed_velocity = jnp.where(supported[:, None], next_velocity, velocity)
    proposed_uncertainty = jnp.where(supported, next_uncertainty, uncertainty)
    valid = (
        jnp.all(jnp.isfinite(proposed) & jnp.isfinite(proposed_velocity), axis=1)
        & jnp.isfinite(proposed_uncertainty)
        & valid_statistics
    )
    commit, version, observation_counts, update_counts = _commit_proposal(
        state, counts, jnp.all(~mask | valid)
    )
    return HopfieldHybridState(
        memory=jnp.where(commit, proposed, memory),
        active_mask=state.active_mask,
        version=version,
        observation_counts=observation_counts,
        update_counts=update_counts,
        velocity=jnp.where(commit, proposed_velocity, velocity),
        uncertainty=jnp.where(commit, proposed_uncertainty, uncertainty),
    )
