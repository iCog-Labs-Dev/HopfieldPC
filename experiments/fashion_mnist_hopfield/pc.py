"""Build the plain predictive-coding (PC) classifier and the shared graph.

The baseline maps 784 flattened pixels through three 64-unit tanh Linear
layers to a ten-class softmax output. The EMA and Storkey modules reuse the
same graph and inference settings by supplying their own middle layer.
"""

from fabricpc.core.activations import SoftmaxActivation, TanhActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.initializers import XavierInitializer
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.nodes import IdentityNode, Linear
from fabricpc.training import train

IMAGE_SIZE = 784
CLASS_COUNT = 10
MEMORY_NODE = "hidden1"
WIDTH = 64
INFER_STEPS = 20
INFER_RATE = 0.05


def _linear_hidden(name):
    """Create a tanh hidden layer with Xavier-initialized weights."""
    return Linear(
        shape=(WIDTH,),
        name=name,
        activation=TanhActivation(),
        weight_init=XavierInitializer(),
    )


def make_classifier(middle):
    """Connect a supplied middle node to the shared input, hidden layers, and head."""
    pixels = IdentityNode(shape=(IMAGE_SIZE,), name="pixels")
    output = Linear(
        shape=(CLASS_COUNT,),
        name="class",
        activation=SoftmaxActivation(),
        energy=CrossEntropyEnergy(),
        weight_init=XavierInitializer(),
    )
    nodes = [
        pixels,
        _linear_hidden("hidden0"),
        middle,
        _linear_hidden("hidden2"),
        output,
    ]
    edges = [
        Edge(source=src, target=dst.slot("in")) for src, dst in zip(nodes, nodes[1:])
    ]
    return graph(
        nodes=nodes,
        edges=edges,
        task_map=TaskMap(x=pixels, y=output),
        inference=InferenceSGD(eta_infer=INFER_RATE, infer_steps=INFER_STEPS),
    )


def make_graph():
    """Build the baseline with a standard Linear node at every hidden layer."""
    return make_classifier(_linear_hidden(MEMORY_NODE))


def train_model(params, structure, loader, optimizer, epochs, key, **options):
    """Train a classifier with PC and pass optional Hopfield settings to FabricPC."""
    return train(
        params,
        structure,
        loader,
        optimizer,
        {"num_epochs": epochs},
        key,
        algorithm="pc",
        verbose=False,
        **options,
    )
