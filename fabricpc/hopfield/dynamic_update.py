"""Soft-weighted batch updates for the dynamic Hopfield bank.

Every function is pure and works on the full fixed-size arrays. Inactive slots
take no part in the arithmetic and keep their stored values.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .dynamic import HopfieldDynamicConfig, HopfieldDynamicState
from .dynamic_thresholds import (
    REPULSION_STRENGTH,
    dynamic_betas,
    dynamic_noises,
    repulsion_similarity,
    uncertainty_bounds,
)
from .functional import _centered_scores, _similarities


def _directions(offsets: jax.Array, eps: float) -> jax.Array:
    # Bound the squared norm, so a zero row has a zero gradient and not NaN.
    squared = jnp.sum(jnp.square(offsets), axis=-1, keepdims=True)
    return offsets / jnp.sqrt(jnp.maximum(squared, eps**2))


def _prototype_directions(memory, center, active_mask, eps):
    return _directions(jnp.where(active_mask[:, None], memory - center, 0), eps)


def assign_dynamic(
    latents: jax.Array,
    memory: jax.Array,
    center: jax.Array,
    active_mask: jax.Array,
    *,
    beta,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    """Return each latent's soft weights over the slots and its similarities.

    The similarity is the cosine between the latent and the prototype after
    subtracting the shared center from both.
    """
    similarities = _similarities(
        _directions(latents - center, eps),
        _prototype_directions(memory, center, active_mask, eps),
    )
    scores, _ = _centered_scores(similarities, active_mask, beta)
    return jax.nn.softmax(scores, axis=-1), similarities


def update_dynamic(
    latents: jax.Array,
    responsibilities: jax.Array,
    memory: jax.Array,
    velocity: jax.Array,
    uncertainty: jax.Array,
    active_mask: jax.Array,
    *,
    config: HopfieldDynamicConfig,
    process_noise,
    observation_noise,
    bounds,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Move each active prototype toward its weighted batch mean.

    A slot's support is the responsibility-weighted mean of its
    responsibilities. Low support raises the observation noise and keeps more
    of the old velocity, so a weakly assigned slot barely moves.
    """
    eps = config.eps_stab
    mass = jnp.sum(responsibilities, axis=0)
    support = jnp.sum(jnp.square(responsibilities), axis=0) / (mass + eps)
    support = jnp.clip(support, 0.0, 1.0)
    # Reducing the batch axis also combines latents across data shards.
    totals = jnp.sum(responsibilities[:, :, None] * latents[:, None, :], axis=0)
    means = totals / (mass + eps)[:, None]
    means = jnp.where((mass > eps)[:, None], means, memory)

    noise = observation_noise / (support + eps) ** config.gamma_john
    gain = uncertainty / (uncertainty + noise + eps)
    retain = (config.gamma_mom**support)[:, None]
    next_velocity = retain * velocity + (1.0 - retain) * (means - memory)
    next_memory = memory + gain[:, None] * next_velocity
    next_uncertainty = jnp.clip(
        (1.0 - gain) * uncertainty + support**config.gamma_john * process_noise,
        *bounds,
    )
    active = active_mask[:, None]
    return (
        jnp.where(active, next_memory, memory),
        jnp.where(active, next_velocity, velocity),
        jnp.where(active_mask, next_uncertainty, uncertainty),
    )


def repel_dynamic(
    memory: jax.Array,
    center: jax.Array,
    active_mask: jax.Array,
    *,
    similarity: float,
    eps: float,
) -> jax.Array:
    """Take one gradient step that pushes overlapping prototypes apart."""
    pairs = active_mask[:, None] & active_mask[None, :]
    pairs = pairs & ~jnp.eye(memory.shape[0], dtype=jnp.bool_)

    def overlap(values):
        keys = _prototype_directions(values, center, active_mask, eps)
        excess = jax.nn.relu(_similarities(keys, keys) - similarity)
        return 0.5 * jnp.sum(jnp.square(jnp.where(pairs, excess, 0)))

    offsets = jnp.where(active_mask[:, None], memory - center, 0)
    mean_square = jnp.sum(jnp.square(offsets)) / jnp.maximum(jnp.sum(active_mask), 1)
    step = REPULSION_STRENGTH * jnp.maximum(mean_square, eps)
    return jnp.where(
        active_mask[:, None], memory - step * jax.grad(overlap)(memory), memory
    )


def update_hopfield_dynamic(
    state: HopfieldDynamicState,
    latents: jax.Array,
    accuracy: jax.Array,
    *,
    config: HopfieldDynamicConfig,
) -> HopfieldDynamicState:
    """Write one batch of latents: assign, update, then repel.

    ``accuracy`` is the batch's forward prediction accuracy, measured before
    the label is applied. The observation noise is one minus this value.
    The state is unchanged before the warm-up ends, and when the latents, the
    accuracy, or any proposed value is not finite. Keep ``config`` static
    under JIT.
    """
    if latents.ndim != 2 or latents.shape[1] != state.memory.shape[1]:
        raise ValueError("latents must have shape [batch, bank width].")
    latents = jax.lax.stop_gradient(latents).astype(state.memory.dtype)
    accuracy = jnp.asarray(accuracy, state.memory.dtype)
    mask = state.active_mask
    _, beta = dynamic_betas(state.memory.shape[1], jnp.sum(mask))
    responsibilities, _ = assign_dynamic(
        latents, state.memory, state.center, mask, beta=beta, eps=config.eps_norm
    )
    process_noise, observation_noise = dynamic_noises(
        config, state.variance_scale, accuracy
    )
    memory, velocity, uncertainty = update_dynamic(
        latents,
        responsibilities,
        state.memory,
        state.velocity,
        state.uncertainty,
        mask,
        config=config,
        process_noise=process_noise,
        observation_noise=observation_noise,
        bounds=uncertainty_bounds(state.variance_scale),
    )
    memory = repel_dynamic(
        memory,
        state.center,
        mask,
        similarity=repulsion_similarity(config),
        eps=config.eps_norm,
    )

    finite = jnp.all(
        jnp.isfinite(memory) & jnp.isfinite(velocity), axis=1
    ) & jnp.isfinite(uncertainty)
    commit = (
        state.ready
        & jnp.all(jnp.isfinite(latents))
        & (accuracy >= 0)
        & (accuracy <= 1)
        & jnp.all(finite | ~mask)
    )
    return state._replace(
        memory=jnp.where(commit, memory, state.memory),
        velocity=jnp.where(commit, velocity, state.velocity),
        uncertainty=jnp.where(commit, uncertainty, state.uncertainty),
        version=state.version + commit.astype(jnp.int32),
    )
