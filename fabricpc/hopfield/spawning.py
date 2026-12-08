"""Split high-uncertainty prototypes into fixed-capacity bank slots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

import jax
import jax.numpy as jnp
import numpy as np

from ._validation import prepare_inputs, working_dtype
from .adaptation import (
    HopfieldHybridState,
    HopfieldKalmanState,
    _nearest_active_prototypes,
    _validate_kalman_scalar,
)

_Bank = TypeVar("_Bank", HopfieldKalmanState, HopfieldHybridState)


@dataclass(frozen=True)
class HopfieldSpawningConfig:
    """Split supported slots whose scalar uncertainty exceeds a threshold."""

    uncertainty_threshold: float
    split_scale: float
    initial_uncertainty: float = 1.0

    def __post_init__(self) -> None:
        _validate_kalman_scalar(
            self.uncertainty_threshold, "uncertainty_threshold", allow_zero=True
        )
        _validate_kalman_scalar(self.split_scale, "split_scale", allow_zero=False)
        _validate_kalman_scalar(
            self.initial_uncertainty, "initial_uncertainty", allow_zero=True
        )


def _validate_spawning_bank(bank, policy):
    if not isinstance(bank, (HopfieldKalmanState, HopfieldHybridState)):
        raise ValueError("Hopfield spawning requires a Kalman-inspired or hybrid bank.")
    _validate_kalman_scalar(
        policy.initial_uncertainty,
        "initial_uncertainty",
        allow_zero=True,
        dtype=working_dtype(bank.memory.dtype),
    )


def _spawning_assignments(bank, latents, committed):
    """Read assignments from the same bank snapshot as the batch updater."""
    latents = jax.lax.stop_gradient(latents)
    queries, prototypes, mask = prepare_inputs(latents, bank.memory, bank.active_mask)
    valid = jnp.all(jnp.isfinite(queries), axis=1)
    slots = _nearest_active_prototypes(
        jnp.where(valid[:, None], queries, 0), prototypes, mask
    )
    return latents, jnp.where(valid & committed, slots, -1)


def _split_children(parent, cluster, split_scale, dtype):
    """Return two representable children when the leading direction is unique."""
    cluster = cluster.astype(np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        relative = cluster - cluster[0]
        half_scale = 0
        if not np.isfinite(relative).all():
            relative = 0.5 * cluster - 0.5 * cluster[0]
            half_scale = 1
        scale = np.max(np.abs(relative))
        if scale == 0:
            return None
        normalized = relative / scale
        centered = normalized - normalized.mean(axis=0)
        try:
            _, singular, directions = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            return None
        tolerance = np.finfo(np.float64).eps * max(centered.shape) * singular[0]
        if singular[0] <= 0 or (
            singular.size > 1 and singular[0] - singular[1] <= tolerance
        ):
            return None
        direction = directions[0]
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        scale_fraction, scale_exponent = np.frexp(scale)
        split_fraction, split_exponent = np.frexp(split_scale)
        shift = np.ldexp(
            direction
            * (singular[0] / np.sqrt(len(cluster) - 1))
            * scale_fraction
            * split_fraction,
            scale_exponent + split_exponent + half_scale,
        )
        parent = parent.astype(np.float64)
        children = np.stack((parent + shift, parent - shift)).astype(dtype)
    if np.isfinite(children).all() and not np.array_equal(children[0], children[1]):
        return children
    return None


def spawn_hopfield_bank(
    bank: _Bank,
    observations: np.ndarray,
    assignments: np.ndarray,
    *,
    policy: HopfieldSpawningConfig,
) -> tuple[_Bank, jax.Array]:
    """Split surviving active slots using their accepted epoch observations.

    ``assignments`` gives each observation's original slot, or -1 to ignore it.
    This host operation returns the updated bank and a mask marking both rows
    of each successful split. Process parents by highest uncertainty, then
    lowest slot index, and allocate the lowest free slot for each split.
    """
    _validate_spawning_bank(bank, policy)
    observations, assignments = np.asarray(observations), np.asarray(assignments)
    if observations.ndim != 2 or observations.shape[1] != bank.memory.shape[1]:
        raise ValueError("observations must have shape [samples, bank width].")
    if observations.dtype != bank.memory.dtype:
        raise ValueError("observations must share the bank's floating dtype.")
    if assignments.shape != (len(observations),) or assignments.dtype.kind not in "iu":
        raise ValueError("assignments must be a vector of integer slot indices.")
    active = np.asarray(bank.active_mask).copy()
    if np.any(assignments < -1) or np.any(assignments >= active.size):
        raise ValueError("assignments must be -1 or an allocated slot index.")
    touched = np.zeros_like(active)
    free = iter(np.flatnonzero(~active))
    child = next(free, None)
    if child is None:
        return bank, jax.device_put(touched, bank.active_mask.sharding)

    uncertainty = np.asarray(bank.uncertainty).copy()
    parents = np.flatnonzero(
        active & np.isfinite(uncertainty) & (uncertainty > policy.uncertainty_threshold)
    )
    parents = parents[np.argsort(-uncertainty[parents], kind="stable")]
    memory = np.asarray(bank.memory).copy()
    finite = np.isfinite(observations).all(axis=1)
    for parent in parents:
        cluster = observations[finite & (assignments == parent)]
        if len(cluster) < 2:
            continue
        children = _split_children(
            memory[parent], cluster, policy.split_scale, memory.dtype
        )
        if children is None:
            continue
        memory[[parent, child]] = children
        uncertainty[[parent, child]] = policy.initial_uncertainty
        touched[[parent, child]] = True
        active[child] = True
        child = next(free, None)
        if child is None:
            break

    if touched.any():
        fields = {
            "memory": jax.device_put(memory, bank.memory.sharding),
            "active_mask": jax.device_put(active, bank.active_mask.sharding),
            "uncertainty": jax.device_put(uncertainty, bank.uncertainty.sharding),
        }
        if isinstance(bank, HopfieldHybridState):
            velocity = np.asarray(bank.velocity).copy()
            velocity[touched] = 0
            fields["velocity"] = jax.device_put(velocity, bank.velocity.sharding)
        bank = bank._replace(**fields)
    return bank, jax.device_put(touched, bank.active_mask.sharding)
