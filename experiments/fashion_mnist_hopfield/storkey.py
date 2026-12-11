"""Build the classifier with the StorkeyHopfield associative-memory layer.

The middle node uses a learned weight matrix to blend the upstream input
with its projection and adds a Hopfield attractor term during PC inference.
FabricPC trains the matrix with the rest of the graph through PC.
"""

from fabricpc.nodes import StorkeyHopfield

from .pc import MEMORY_NODE, WIDTH, make_classifier


def make_graph(hopfield_strength):
    """Build the shared classifier with a StorkeyHopfield middle layer."""
    middle = StorkeyHopfield(
        shape=(WIDTH,),
        name=MEMORY_NODE,
        hopfield_strength=hopfield_strength,
    )
    return make_classifier(middle)
