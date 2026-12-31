"""Centered cosine read of the dynamic Hopfield bank."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .dynamic_thresholds import dynamic_betas
from .dynamic_update import assign_dynamic


def read_hopfield_dynamic(
    query: jax.Array,
    memory: jax.Array,
    center: jax.Array,
    active_mask: jax.Array,
    *,
    num_updates: int = 1,
    eps: float = 1e-8,
) -> tuple[jax.Array, jax.Array]:
    """Return a mix of the stored prototypes and the weights that produced it.

    Each pass scores the current vector against the prototypes by centered
    cosine similarity and replaces it with the weighted sum of the raw
    prototypes. The bank is only read. At least one slot must be active.
    """
    beta, _ = dynamic_betas(memory.shape[1], jnp.sum(active_mask))
    values = jnp.where(active_mask[:, None], memory, 0)
    for _ in range(num_updates):
        weights, _ = assign_dynamic(
            query, memory, center, active_mask, beta=beta, eps=eps
        )
        query = jnp.matmul(weights, values, precision=jax.lax.Precision.HIGHEST)
    return query, weights
