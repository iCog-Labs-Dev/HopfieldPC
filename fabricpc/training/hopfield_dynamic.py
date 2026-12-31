"""Observe a training run with one or more dynamic Hopfield banks.

The observer reads the run and never feeds anything back, so the weights do
not depend on which banks are attached.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import numpy as np

from fabricpc.core.inference import run_inference
from fabricpc.graph_initialization.state_initializer import (
    FeedforwardStateInit,
    initialize_graph_state,
)
from fabricpc.hopfield.dynamic import (
    HopfieldDynamicConfig,
    HopfieldDynamicState,
    initialize_hopfield_dynamic,
)
from fabricpc.hopfield.dynamic_start import start_hopfield_dynamic
from fabricpc.hopfield.dynamic_structure import adapt_hopfield_dynamic
from fabricpc.hopfield.dynamic_update import update_hopfield_dynamic
from fabricpc.training.metrics import accuracy
from fabricpc.training.trainer import batch_size_of, build_clamps, convert_batch


def _validate_bank(name, config, state, structure, start_epoch) -> None:
    if not isinstance(config, HopfieldDynamicConfig):
        raise ValueError(f"hopfield_dynamic[{name!r}] must be a HopfieldDynamicConfig.")
    if not isinstance(state, HopfieldDynamicState):
        raise ValueError(
            f"hopfield_dynamic_state[{name!r}] must be a HopfieldDynamicState."
        )
    node = structure.nodes.get(config.node_name)
    if (
        node is None
        or node.node_info.in_degree == 0
        or len(node.shape) != 1
        or config.node_name in structure.task_map.values()
    ):
        raise ValueError(
            f"Bank {name!r} requires an unclamped hidden node with a vector "
            f"shape: {config.node_name!r}."
        )
    expected = initialize_hopfield_dynamic(config, node.shape[0])
    for field, value, like in zip(state._fields, state, expected, strict=True):
        if value.shape != like.shape or value.dtype != like.dtype:
            raise ValueError(
                f"Bank {name!r} needs {field} with shape {like.shape} and dtype "
                f"{like.dtype}."
            )
    if not bool(state.ready):
        if start_epoch >= config.warmup_epochs:
            raise ValueError(f"Bank {name!r} was not started before its warm-up ended.")
        return
    active = np.asarray(state.active_mask)
    if not config.min_active_memories <= active.sum() <= config.max_memories:
        raise ValueError(f"Bank {name!r} has an active count outside its limits.")
    if not all(
        np.isfinite(np.asarray(values)[active]).all()
        for values in (state.memory, state.velocity, state.uncertainty)
    ):
        raise ValueError(f"Bank {name!r} has nonfinite active values.")


class DynamicObserver:
    """Hold the banks of one ``train`` call and apply their updates."""

    def __init__(
        self,
        structure,
        configs: Mapping[str, HopfieldDynamicConfig],
        states: Mapping[str, HopfieldDynamicState],
        loader: Any,
        *,
        start_epoch: int,
        total_epochs: int,
        node_buffers,
    ):
        if not configs or configs.keys() != states.keys():
            raise ValueError(
                "hopfield_dynamic and hopfield_dynamic_state must name the same banks."
            )
        if loader is None:
            raise ValueError("hopfield_dynamic requires hopfield_dynamic_loader.")
        for name, config in configs.items():
            _validate_bank(name, config, states[name], structure, start_epoch)
        self.configs, self.states = dict(configs), dict(states)
        self.loader, self.total_epochs = loader, total_epochs
        self.node_buffers = node_buffers
        self.needs_settled_state = any(
            config.write_source == "settled" for config in configs.values()
        )
        nodes = tuple({config.node_name: None for config in configs.values()})

        def forward(params, batch, key, node_buffers):
            """One label-free forward pass: latents and correct predictions."""
            state = initialize_graph_state(
                structure,
                batch_size_of(batch, structure),
                key,
                build_clamps(batch, structure, clamp_target=False),
                FeedforwardStateInit(),
                params,
                node_buffers=node_buffers,
            )
            correct, weight = accuracy.fn(state, batch, structure)
            latents = {name: state.nodes[name].z_latent for name in nodes}
            return latents, correct.sum(), weight.sum()

        def settle(params, batch, key, node_buffers):
            """Training inference with the input and the label clamped."""
            clamps = build_clamps(batch, structure, clamp_target=True)
            state = initialize_graph_state(
                structure,
                batch_size_of(batch, structure),
                key,
                clamps,
                params=params,
                node_buffers=node_buffers,
            )
            state = run_inference(params, state, clamps, structure)
            return {name: state.nodes[name].z_latent for name in nodes}

        self._forward, self._settle = jax.jit(forward), jax.jit(settle)
        self._update = jax.jit(update_hopfield_dynamic, static_argnames="config")
        self.begin_epoch()

    def begin_epoch(self) -> None:
        self._correct = self._weight = 0.0

    def before_step(self, params, batch, key) -> None:
        """Predict the batch with the weights that the step is about to use."""
        self._latents, self._batch_correct, self._batch_weight = self._forward(
            params, batch, key, self.node_buffers
        )
        self._correct = self._correct + self._batch_correct
        self._weight = self._weight + self._batch_weight

    def after_step(self, state) -> None:
        """Write the batch into every bank. ``state`` is the settled state."""
        batch_accuracy = self._batch_correct / self._batch_weight
        for name, config in self.configs.items():
            if config.write_source == "settled":
                latents = state.nodes[config.node_name].z_latent
            else:
                latents = self._latents[config.node_name]
            self.states[name] = self._update(
                self.states[name], latents, batch_accuracy, config=config
            )

    def _encode(self, params, source, epoch_key):
        """Collect the training set's latents under the epoch's final weights."""
        batches = []
        for index, batch in enumerate(self.loader):
            batch = convert_batch(batch)
            key = jax.random.fold_in(epoch_key, index)
            if source == "settled":
                latents = self._settle(params, batch, key, self.node_buffers)
            else:
                latents, _, _ = self._forward(params, batch, key, self.node_buffers)
            batches.append(jax.device_get(latents))
        if not batches:
            raise ValueError("hopfield_dynamic_loader yielded no batches.")
        return {
            name: np.concatenate([batch[name] for batch in batches])
            for name in batches[0]
        }

    def end_epoch(self, params, epoch_idx, epoch_key) -> None:
        """Start the banks after the warm-up, and adapt their structure later."""
        epoch, weight = epoch_idx + 1, float(self._weight)
        if weight == 0:
            return
        epoch_accuracy = float(self._correct) / weight
        encoded = {}
        for name, config in self.configs.items():
            state = self.states[name]
            ready = bool(state.ready)
            if not (config.adapt_structure if ready else epoch == config.warmup_epochs):
                continue
            source = config.write_source
            if source not in encoded:
                encoded[source] = self._encode(params, source, epoch_key)
            latents = encoded[source][config.node_name]
            if ready:
                self.states[name] = adapt_hopfield_dynamic(
                    config,
                    state,
                    latents,
                    epoch_accuracy,
                    allow_split=epoch < self.total_epochs,
                )
            else:
                self.states[name] = start_hopfield_dynamic(
                    config, state, latents, seed=config.seed
                )
