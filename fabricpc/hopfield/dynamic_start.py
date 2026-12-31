"""Seed the dynamic Hopfield bank from the latents of the warm-up's last epoch.

This runs once per training run, on the host and in float64.
"""

from __future__ import annotations

import math

import numpy as np

from .dynamic import HopfieldDynamicConfig, HopfieldDynamicState, _place_like

LLOYD_ITERATIONS = 25


def _squared_distances(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    squared = (
        np.square(points).sum(axis=1)[:, None]
        + np.square(centroids).sum(axis=1)[None, :]
        - 2.0 * points @ centroids.T
    )
    return np.maximum(squared, 0.0)


def draw_centroids(
    points: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Choose ``count`` points by k-means++, favoring points far from the rest."""
    chosen = [int(rng.integers(len(points)))]
    nearest = np.full(len(points), np.inf)
    while len(chosen) < count:
        latest = points[chosen[-1:]]
        nearest = np.minimum(nearest, _squared_distances(points, latest)[:, 0])
        total = nearest.sum()
        if total <= 0:
            raise ValueError("The latents have fewer distinct points than prototypes.")
        chosen.append(int(rng.choice(len(points), p=nearest / total)))
    return points[chosen]


def refine_centroids(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Run Lloyd's iterations. A centroid without members stays in place."""
    centroids = centroids.copy()
    for _ in range(LLOYD_ITERATIONS):
        nearest = _squared_distances(points, centroids).argmin(axis=1)
        for index in range(len(centroids)):
            members = points[nearest == index]
            if len(members):
                centroids[index] = members.mean(axis=0)
    return centroids


def start_hopfield_dynamic(
    config: HopfieldDynamicConfig,
    state: HopfieldDynamicState,
    latents: np.ndarray,
    *,
    seed: int,
    centroids: np.ndarray | None = None,
) -> HopfieldDynamicState:
    """Fix the shared center and variance scale, and activate the first slots.

    ``latents`` has shape ``[samples, dim]`` and holds the whole training set.
    ``centroids`` replaces the k-means++ draw with given starting points, for
    comparisons that must not depend on a random stream.
    """
    points = np.asarray(latents, dtype=np.float64)
    count = config.initial_memories
    if points.ndim != 2 or points.shape[1] != state.memory.shape[1]:
        raise ValueError("latents must have shape [samples, bank width].")
    if len(points) <= count:
        raise ValueError("The bank needs more latents than initial_memories.")
    if not np.isfinite(points).all():
        raise FloatingPointError("The warm-up produced nonfinite latents.")

    center = points.mean(axis=0)
    # Center first, so the distances keep their precision under a large offset.
    points = points - center
    variance = max(float(np.square(points).mean()), config.eps_stab)
    if centroids is None:
        offsets = draw_centroids(points, count, np.random.default_rng(seed))
    else:
        offsets = np.asarray(centroids, dtype=np.float64) - center
        if offsets.shape != (count, points.shape[1]):
            raise ValueError("centroids must have shape [initial_memories, dim].")
    offsets = refine_centroids(points, offsets)
    # A prototype on the center has no direction to compare.
    central = np.linalg.norm(offsets, axis=1) <= config.eps_norm
    offsets[central, 0] += math.sqrt(variance) * 1e-2

    memory = np.array(state.memory)
    memory[:count] = center + offsets
    started = state._replace(
        memory=memory,
        active_mask=np.arange(config.max_memories) < count,
        uncertainty=np.full(config.max_memories, variance),
        center=center,
        variance_scale=variance,
        ready=True,
        version=int(state.version) + 1,
    )
    return _place_like(started, state)
