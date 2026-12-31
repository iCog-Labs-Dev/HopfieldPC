"""Test-time read of a dynamic Hopfield bank between an encoder and its head."""

from __future__ import annotations

from typing import Any

import jax

from fabricpc.core.topology import Edge
from fabricpc.core.types import (
    GraphParams,
    GraphStructure,
    NodeInfo,
    NodeParams,
    NodeState,
)
from fabricpc.hopfield.dynamic import HopfieldDynamicConfig, _validate_positive_int
from fabricpc.hopfield.dynamic_read import read_hopfield_dynamic
from fabricpc.nodes.base import NodeBase, SlotSpec

BUFFERS = ("hopfield_memory", "hopfield_active_mask", "hopfield_center")


class HopfieldRead(NodeBase):
    """Replace one input vector with its read from a dynamic Hopfield bank.

    The node has no parameters. Supply the bank through the node's runtime
    buffers, as returned by ``HopfieldDynamicState.node_buffers()``.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        name: str,
        *,
        num_updates: int = 1,
        eps_norm: float = 1e-8,
    ):
        if len(shape) != 1 or shape[0] <= 0:
            raise ValueError("HopfieldRead requires a positive vector shape (D,).")
        _validate_positive_int(num_updates, "num_updates")
        super().__init__(
            shape=shape, name=name, num_updates=num_updates, eps_norm=eps_norm
        )

    @staticmethod
    def get_slots() -> dict[str, SlotSpec]:
        return {"in": SlotSpec(name="in", is_multi_input=False, require_connected=True)}

    @staticmethod
    def initialize_params(
        key, node_shape, input_shapes, weight_init=None, config=None
    ) -> NodeParams:
        for edge_key, in_shape in input_shapes.items():
            if tuple(in_shape) != tuple(node_shape):
                raise ValueError(
                    f"HopfieldRead shape {node_shape} must match edge "
                    f"'{edge_key}' with shape {in_shape}."
                )
        return NodeParams(weights={}, biases={})

    @staticmethod
    def predict(
        params: NodeParams,
        inputs: dict[str, jax.Array],
        state: NodeState,
        node_info: NodeInfo,
    ) -> tuple[jax.Array, Any]:
        buffers = state.buffers
        if buffers is None or not set(BUFFERS) <= buffers.keys():
            raise ValueError(
                f"Node '{node_info.name}' requires the buffers of a "
                "HopfieldDynamicState."
            )
        memory, active_mask, center = (
            jax.lax.stop_gradient(buffers[name]) for name in BUFFERS
        )
        (query,) = inputs.values()
        retrieved, _ = read_hopfield_dynamic(
            query,
            memory,
            center,
            active_mask,
            num_updates=node_info.node_config["num_updates"],
            eps=node_info.node_config["eps_norm"],
        )
        return retrieved, None


def insert_hopfield_read(
    structure: GraphStructure,
    params: GraphParams,
    config: HopfieldDynamicConfig,
    *,
    name: str = "hopfield_read",
) -> tuple[GraphStructure, GraphParams]:
    """Return a test-time copy of a graph that reads the bank before its head.

    Every edge that leaves ``config.node_name`` starts from the new read node
    instead, and its trained weights move to the new edge name. The original
    graph and parameters stay as they are. Evaluate the copy with
    ``algorithm="backprop"``, which takes a single forward pass, and with
    ``node_buffers={name: state.node_buffers()}``.
    """
    # Imported here because the graph builder imports the node package.
    from fabricpc.graph_assembly import graph

    source = structure.nodes.get(config.node_name)
    if source is None or source.node_info.out_degree == 0:
        raise ValueError(
            f"The bank's node {config.node_name!r} must exist and feed a head."
        )
    if any(node.node_info.scaling_config for node in structure.nodes.values()):
        raise ValueError("insert_hopfield_read does not support muPC graphs.")

    read = HopfieldRead(
        source.shape, name, num_updates=config.num_updates, eps_norm=config.eps_norm
    )
    nodes = []
    for node in structure.nodes.values():
        nodes += [node, read] if node is source else [node]
    edges, renamed = [Edge(source=source, target=read.slot("in"))], {}
    for key, info in structure.edges.items():
        start = (
            read if info.source == config.node_name else structure.nodes[info.source]
        )
        edges.append(
            Edge(source=start, target=structure.nodes[info.target].slot(info.slot))
        )
        renamed[key] = f"{start.name}->{info.target}:{info.slot}"

    read_structure = graph(
        nodes=nodes,
        edges=edges,
        task_map=dict(structure.task_map),
        inference=structure.config["inference"],
        graph_state_initializer=structure.config["graph_state_initializer"],
        unroll=structure.config["unroll"],
    )
    moved = {
        node_name: NodeParams(
            weights={renamed.get(k, k): v for k, v in node.weights.items()},
            biases=node.biases,
        )
        for node_name, node in params.nodes.items()
    }
    moved[read.name] = NodeParams(weights={}, biases={})
    return read_structure, GraphParams(nodes=moved)
