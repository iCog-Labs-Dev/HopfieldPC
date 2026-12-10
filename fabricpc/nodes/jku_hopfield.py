"""A trainable, single-head JKU Hopfield attractor for linear PC nodes."""

from __future__ import annotations

import math
import numbers
from types import MappingProxyType
from typing import Any

import jax
import jax.numpy as jnp

from fabricpc.core.initializers import NormalInitializer, initialize
from fabricpc.core.types import NodeInfo, NodeParams, NodeState
from fabricpc.hopfield import multi_step_retrieve
from fabricpc.hopfield._validation import validate_beta
from fabricpc.nodes.linear import Linear


class JKUHopfieldLinear(Linear):
    """Use a trainable lookup table as a hidden-state attractor.

    This is the raw, tied-pattern configuration of JKU's HopfieldLayer.
    The lookup table supplies both keys and values. Each retrieval pass feeds
    the weighted sum of keys into the next pass. ``retrieval_steps`` is the
    total number of passes, including the initial read, and is independent of
    the PC solver's number of inference steps.

    The lookup table lives in NodeParams and is held fixed by the PC solver.
    After inference, the standard local parameter gradient differentiates the
    attractor energy through retrieval to train the table. The linear
    prediction continues to use the ordinary incoming projections.
    """

    pattern_parameter = "lookup_patterns"

    def __init__(
        self,
        shape: tuple[int, ...],
        name: str,
        *,
        num_patterns: int,
        retrieval_steps: int = 1,
        beta: float = 1.0,
        hopfield_strength: float = 1.0,
        **linear_options: Any,
    ):
        if len(shape) != 1 or shape[0] <= 0:
            raise ValueError("JKUHopfieldLinear requires a positive vector shape.")
        for option, value in (
            ("num_patterns", num_patterns),
            ("retrieval_steps", retrieval_steps),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{option} must be a positive integer.")
        if (
            isinstance(hopfield_strength, bool)
            or not isinstance(hopfield_strength, numbers.Real)
            or not math.isfinite(hopfield_strength)
            or hopfield_strength < 0
        ):
            raise ValueError("hopfield_strength must be a finite nonnegative real.")

        super().__init__(shape=shape, name=name, **linear_options)
        self._extra_config = MappingProxyType(
            {
                **self._extra_config,
                "num_patterns": num_patterns,
                "retrieval_steps": retrieval_steps,
                "beta": validate_beta(beta),
                "hopfield_strength": float(hopfield_strength),
            }
        )

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config=None):
        projection_key, pattern_key = jax.random.split(key)
        params = Linear.initialize_params(
            projection_key, node_shape, input_shapes, weight_init, config
        )
        patterns = initialize(
            pattern_key,
            (config["num_patterns"], *node_shape),
            NormalInitializer(std=0.02),
        )
        return JKUHopfieldLinear.with_patterns(params, patterns)

    @staticmethod
    def with_patterns(params: NodeParams, patterns: jax.Array) -> NodeParams:
        """Attach lookup patterns to new or checkpoint-supplied projections."""
        return NodeParams(
            weights={**params.weights, JKUHopfieldLinear.pattern_parameter: patterns},
            biases=params.biases,
        )

    @staticmethod
    def memory_energy(
        z: jax.Array, patterns: jax.Array, node_info: NodeInfo
    ) -> jax.Array:
        """Compute the per-sample local recall loss with a direct latent pull."""
        config = node_info.node_config
        dtype = jnp.result_type(z, patterns)
        # Freeze the query path for the latent gradient while allowing the
        # learning phase to differentiate the recall through the lookup table.
        recalled, _ = multi_step_retrieve(
            jax.lax.stop_gradient(z).astype(dtype),
            patterns.astype(dtype),
            beta=config["beta"],
            num_updates=config["retrieval_steps"],
        )
        return (0.5 * config["hopfield_strength"]) * jnp.sum(
            jnp.square(z - recalled), axis=-1
        )

    @staticmethod
    def energy(
        params: NodeParams,
        inputs: dict[str, jax.Array],
        state: NodeState,
        aux: Any,
        node_info: NodeInfo,
    ) -> jax.Array:
        baseline = Linear.energy(params, inputs, state, aux, node_info)
        if node_info.in_degree == 0 or node_info.node_config["hopfield_strength"] == 0:
            return baseline
        return baseline + JKUHopfieldLinear.memory_energy(
            state.z_latent,
            params.weights[JKUHopfieldLinear.pattern_parameter],
            node_info,
        )
