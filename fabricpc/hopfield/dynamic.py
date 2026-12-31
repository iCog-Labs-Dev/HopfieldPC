"""Label-free dynamic Hopfield bank that observes a predictive-coding run.

The bank follows Experiment 4 of ``hopfieldpc-memory-core``. It never enters
the training graph, so it cannot change inference or the weight updates.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .adaptation import _validate_kalman_scalar

WRITE_SOURCES = ("forward", "settled")


def _validate_positive_int(value, name) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or not 1 <= value <= jnp.iinfo(jnp.int32).max
    ):
        raise ValueError(f"{name} must be a positive int32 integer.")


@dataclass(frozen=True)
class HopfieldDynamicConfig:
    """Settings for one dynamic bank. The defaults are Experiment 4's.

    ``node_name`` is the embedding node the bank observes. ``write_source``
    selects its forward output (``"forward"``) or its latent after inference
    (``"settled"``), for the batch writes and the epoch-end statistics.
    ``adapt_structure=False`` keeps the initial slots and still applies the
    batch updates, which is Experiment 4's fixed-capacity control. ``seed``
    drives the k-means++ draw at the end of the warm-up.
    """

    node_name: str
    write_source: str = "forward"
    adapt_structure: bool = True
    seed: int = 0
    max_memories: int = 80
    initial_memories: int = 10
    min_active_memories: int = 2
    warmup_epochs: int = 1
    num_updates: int = 1
    gamma_mom: float = 0.9
    gamma_john: float = 1.0
    process_noise: float = 0.01
    tau_coal: float = 0.95
    coalescence_patience: int = 2
    prune_patience: int = 2
    lambda_disp: float = 2.0
    lambda_sharp: float = 0.5
    eps_stab: float = 1e-8
    eps_norm: float = 1e-8

    def __post_init__(self) -> None:
        if self.write_source not in WRITE_SOURCES:
            raise ValueError(f"write_source must be one of {WRITE_SOURCES}.")
        if not isinstance(self.adapt_structure, bool):
            raise ValueError("adapt_structure must be a boolean.")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, numbers.Integral)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer.")
        for name in (
            "max_memories",
            "initial_memories",
            "min_active_memories",
            "warmup_epochs",
            "num_updates",
            "coalescence_patience",
            "prune_patience",
        ):
            _validate_positive_int(getattr(self, name), name)
        if not (self.min_active_memories <= self.initial_memories <= self.max_memories):
            raise ValueError(
                "Require min_active_memories <= initial_memories <= max_memories."
            )
        for name, allow_zero in (
            ("gamma_mom", True),
            ("gamma_john", False),
            ("process_noise", True),
            ("tau_coal", False),
            ("lambda_disp", True),
            ("lambda_sharp", True),
            ("eps_stab", False),
            ("eps_norm", False),
        ):
            _validate_kalman_scalar(getattr(self, name), name, allow_zero=allow_zero)
        if self.gamma_mom > 1:
            raise ValueError("gamma_mom must be in [0, 1].")


class HopfieldDynamicState(NamedTuple):
    """Checkpointable fixed-size arrays for one dynamic bank.

    ``ready`` turns true when the warm-up ends and the prototypes are seeded.
    ``smoothed_mass`` and ``smoothed_squared_mass`` are the epoch-smoothed
    sums of the responsibilities and of their squares. ``merge_streaks[i, j]``
    with ``i < j`` counts consecutive epochs in which two slots overlapped.
    """

    memory: jax.Array
    active_mask: jax.Array
    velocity: jax.Array
    uncertainty: jax.Array
    center: jax.Array
    variance_scale: jax.Array
    smoothed_mass: jax.Array
    smoothed_squared_mass: jax.Array
    has_history: jax.Array
    starvation_streaks: jax.Array
    merge_streaks: jax.Array
    ready: jax.Array
    version: jax.Array
    split_count: jax.Array
    merge_count: jax.Array
    prune_count: jax.Array

    def node_buffers(self) -> dict[str, jax.Array]:
        """Expose the prototypes, mask, and center to the read node."""
        return {
            "hopfield_memory": self.memory,
            "hopfield_active_mask": self.active_mask,
            "hopfield_center": self.center,
        }


def _place_like(
    fields: HopfieldDynamicState, state: HopfieldDynamicState
) -> HopfieldDynamicState:
    """Move host fields to the devices and dtypes of an existing state."""
    return HopfieldDynamicState(
        *(
            jax.device_put(np.asarray(new, old.dtype), old.sharding)
            for new, old in zip(fields, state, strict=True)
        )
    )


def initialize_hopfield_dynamic(
    config: HopfieldDynamicConfig, dim: int
) -> HopfieldDynamicState:
    """Allocate an empty float32 bank that waits for the warm-up to end."""
    _validate_positive_int(dim, "dim")
    slots = config.max_memories
    count = jnp.zeros((), jnp.int32)
    return HopfieldDynamicState(
        memory=jnp.zeros((slots, dim), jnp.float32),
        active_mask=jnp.zeros((slots,), jnp.bool_),
        velocity=jnp.zeros((slots, dim), jnp.float32),
        uncertainty=jnp.ones((slots,), jnp.float32),
        center=jnp.zeros((dim,), jnp.float32),
        variance_scale=jnp.ones((), jnp.float32),
        smoothed_mass=jnp.zeros((slots,), jnp.float32),
        smoothed_squared_mass=jnp.zeros((slots,), jnp.float32),
        has_history=jnp.zeros((slots,), jnp.bool_),
        starvation_streaks=jnp.zeros((slots,), jnp.int32),
        merge_streaks=jnp.zeros((slots, slots), jnp.int32),
        ready=jnp.zeros((), jnp.bool_),
        version=count,
        split_count=count,
        merge_count=count,
        prune_count=count,
    )
