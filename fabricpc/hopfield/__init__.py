"""JAX functions for modern Hopfield retrieval, energy, and adaptation."""

from ._validation import prepare_hopfield_bank, validate_hopfield_inputs
from .adaptation import (
    HopfieldEMAConfig,
    HopfieldEMAState,
    initialize_hopfield_ema,
    update_hopfield_ema,
)
from .diagnostics import attention_entropy
from .energy import hopfield_energy
from .functional import hopfield_retrieve, multi_step_retrieve

__all__ = [
    "HopfieldEMAConfig",
    "HopfieldEMAState",
    "attention_entropy",
    "hopfield_energy",
    "hopfield_retrieve",
    "initialize_hopfield_ema",
    "multi_step_retrieve",
    "prepare_hopfield_bank",
    "update_hopfield_ema",
    "validate_hopfield_inputs",
]
