"""Build and train the classifier with a modern Hopfield prototype bank.

The middle HopfieldLinear layer retrieves prototypes during PC inference.
The EMA run updates the bank with settled training latents after each batch.
The frozen control uses the same graph and starting prototypes for retrieval
throughout training. Both runs use the final bank for evaluation.
"""

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.core.activations import TanhActivation
from fabricpc.core.initializers import XavierInitializer
from fabricpc.graph_initialization import initialize_graph_state
from fabricpc.hopfield import HopfieldEMAConfig, initialize_hopfield_ema
from fabricpc.nodes import HopfieldLinear

from .pc import IMAGE_SIZE, MEMORY_NODE, WIDTH, make_classifier, train_model


def make_graph(hopfield_strength, beta):
    """Build the shared classifier with prototype retrieval in its middle layer."""
    middle = HopfieldLinear(
        shape=(WIDTH,),
        name=MEMORY_NODE,
        activation=TanhActivation(),
        weight_init=XavierInitializer(),
        hopfield_strength=hopfield_strength,
        beta=beta,
    )
    return make_classifier(middle)


def initial_bank(structure, params, images, capacity, key):
    """Initialize prototypes from the plain graph's feedforward training latents.

    Sample distinct images without using labels and clamp their flattened
    pixels while initializing the graph. Use the resulting middle-layer
    latents as the starting bank for both modern Hopfield runs.
    """
    select_key, state_key = jax.random.split(key)
    indices = np.asarray(
        jax.random.choice(select_key, len(images), (capacity,), replace=False)
    )
    pixels = jnp.asarray(images[indices].reshape(capacity, IMAGE_SIZE))
    state = initialize_graph_state(
        structure,
        capacity,
        state_key,
        clamps={"pixels": pixels},
        params=params,
    )
    return initialize_hopfield_ema(state.nodes[MEMORY_NODE].z_latent)


def update_config(alpha):
    """Validate the EMA rate and configure updates for the middle layer."""
    return HopfieldEMAConfig(node_name=MEMORY_NODE, alpha=alpha)


def train_with_bank(
    params, structure, loader, optimizer, epochs, key, bank, *, adaptive, alpha
):
    """Return trained parameters and the bank to use for evaluation.

    With adaptation enabled, return the bank updated by FabricPC and check
    that it accepted at least one update. For the frozen control, supply the
    initial bank as a read-only node buffer and return it after training.
    """
    if adaptive:
        options = {"hopfield_ema": update_config(alpha), "hopfield_ema_state": bank}
    else:
        options = {"node_buffers": {MEMORY_NODE: bank.node_buffers()}}

    result = train_model(
        params, structure, loader, optimizer, epochs, key, **options
    )
    if not adaptive:
        return result.params, bank

    final_bank = result.hopfield_ema_state
    if int(final_bank.version) == 0:
        raise RuntimeError("The EMA bank accepted no training updates.")
    return result.params, final_bank


def bank_diagnostics(initial, final):
    """Return JSON-ready update counters and L2 movement for each prototype."""
    movement = np.linalg.norm(np.asarray(final.memory - initial.memory), axis=1)
    return {
        "version": int(final.version),
        "observation_counts": np.asarray(final.observation_counts).tolist(),
        "update_counts": np.asarray(final.update_counts).tolist(),
        "per_slot_l2_movement": movement.tolist(),
    }
