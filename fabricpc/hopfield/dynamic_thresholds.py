"""Automatic thresholds for the dynamic Hopfield bank.

These are Experiment 4's self-calibrating rules. The batch update calls the
temperature, noise, and bound rules under JIT. The remaining rules run on the
host at the end of an epoch and take Python numbers.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from .dynamic import HopfieldDynamicConfig

# Repulsion step size, relative to the mean squared centered prototype norm.
REPULSION_STRENGTH = 2e-4


def dynamic_betas(dim: int, active_count) -> tuple[jax.Array, jax.Array]:
    """Return the read and write inverse temperatures."""
    log_active = jnp.log(jnp.maximum(active_count, 2).astype(jnp.float32))
    return math.sqrt(dim) + log_active, 1.5 * math.sqrt(dim) + log_active


def dynamic_noises(config: HopfieldDynamicConfig, variance_scale, accuracy):
    """Return the process and observation noise for one accuracy in [0, 1]."""
    return (
        variance_scale * config.process_noise,
        (1.0 - accuracy) + config.eps_stab,
    )


def uncertainty_bounds(variance_scale):
    """Return the smallest and largest prototype uncertainty."""
    return 1e-4 * variance_scale, 10.0 * variance_scale


def repulsion_similarity(config: HopfieldDynamicConfig) -> float:
    """Similarity above which prototypes repel. It sits below the merge cutoff."""
    return max(0.0, config.tau_coal - 0.10)


def smoothing_factor(config: HopfieldDynamicConfig) -> float:
    """Weight of the previous epochs in the smoothed support."""
    return 1.0 - 1.0 / config.prune_patience


def support_thresholds(
    samples: int, active_count: int, dim: int
) -> tuple[float, float, float]:
    """Return the minimum mass, squared mass, and effective sample size.

    A slot below either mass threshold is starved. A slot needs the effective
    sample size to split.
    """
    fair_share = samples / max(active_count, 1)
    min_mass = 0.05 * fair_share
    min_squared_mass = min_mass * min(0.5, 2.0 / max(active_count, 2))
    min_effective = max(2.0, min(2.0 * math.sqrt(dim), 0.10 * fair_share))
    return min_mass, min_squared_mass, min_effective


def steady_state_uncertainty(process_noise: float, observation_noise: float) -> float:
    """Fixed point of the scalar uncertainty update under constant noise."""
    q = process_noise
    return 0.5 * (q + math.sqrt(q * q + 4.0 * q * observation_noise))


def split_uncertainty(
    config: HopfieldDynamicConfig, variance_scale: float, observation_noise: float
) -> float:
    """Uncertainty above which a prototype covers more than one mode."""
    q, relative_noise = config.process_noise, observation_noise / variance_scale
    steady = steady_state_uncertainty(q, relative_noise)
    spread = 1.4 * max(0.0, 1.0 - config.tau_coal)
    noise = relative_noise + config.lambda_disp * spread
    equilibrium = (
        noise / (steady + noise + 1e-12) * steady + q + config.lambda_disp * spread**2
    )
    return max(variance_scale * equilibrium, 1e-12)


def split_scale(
    config: HopfieldDynamicConfig, centered_norm: float, deviation: float
) -> float:
    """Displacement, in standard deviations, that separates two children."""
    similarity = min(0.999, repulsion_similarity(config))
    angle = math.sqrt((1.0 - similarity) / (1.0 + similarity))
    return max(0.1, min(2.0, centered_norm / (deviation + config.eps_stab) * angle))
