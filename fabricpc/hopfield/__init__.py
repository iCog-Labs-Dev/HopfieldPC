"""JAX functions for modern Hopfield retrieval, energy, and adaptation."""

from ._validation import prepare_hopfield_bank, validate_hopfield_inputs
from .adaptation import (
    HopfieldEMAConfig,
    HopfieldEMAState,
    HopfieldHybridConfig,
    HopfieldHybridState,
    HopfieldKalmanConfig,
    HopfieldKalmanState,
    HopfieldMomentumConfig,
    HopfieldMomentumState,
    initialize_hopfield_ema,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    initialize_hopfield_momentum,
    update_hopfield_ema,
    update_hopfield_hybrid,
    update_hopfield_kalman,
    update_hopfield_momentum,
)
from .diagnostics import attention_entropy
from .energy import hopfield_energy
from .functional import hopfield_retrieve, multi_step_retrieve
from .pruning import (
    HopfieldPruningConfig,
    HopfieldPruningState,
    initialize_hopfield_pruning,
    prune_hopfield_bank,
)
from .spawning import HopfieldSpawningConfig, spawn_hopfield_bank

__all__ = [
    "HopfieldEMAConfig",
    "HopfieldEMAState",
    "HopfieldHybridConfig",
    "HopfieldHybridState",
    "HopfieldKalmanConfig",
    "HopfieldKalmanState",
    "HopfieldMomentumConfig",
    "HopfieldMomentumState",
    "HopfieldPruningConfig",
    "HopfieldPruningState",
    "HopfieldSpawningConfig",
    "attention_entropy",
    "hopfield_energy",
    "hopfield_retrieve",
    "initialize_hopfield_ema",
    "initialize_hopfield_hybrid",
    "initialize_hopfield_kalman",
    "initialize_hopfield_momentum",
    "initialize_hopfield_pruning",
    "multi_step_retrieve",
    "prepare_hopfield_bank",
    "prune_hopfield_bank",
    "spawn_hopfield_bank",
    "update_hopfield_ema",
    "update_hopfield_hybrid",
    "update_hopfield_kalman",
    "update_hopfield_momentum",
    "validate_hopfield_inputs",
]
