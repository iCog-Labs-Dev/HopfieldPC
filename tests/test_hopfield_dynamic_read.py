"""The centered cosine read and the test-time read node."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import make_classification_structure
from fabricpc.core.mupc import MuPCConfig
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield import (
    HopfieldDynamicConfig,
    initialize_hopfield_dynamic,
    read_hopfield_dynamic,
)
from fabricpc.nodes import HopfieldRead, IdentityNode, Linear, insert_hopfield_read
from fabricpc.training import evaluate

CASES = json.loads(
    (Path(__file__).parent / "reference" / "hopfield_dynamic.json").read_text(
        encoding="utf-8"
    )
)["read"]
CONFIG = HopfieldDynamicConfig(node_name="h", max_memories=4, initial_memories=2)


@pytest.fixture
def trained(rng_key):
    structure = make_classification_structure()
    return structure, initialize_params(structure, rng_key)


@pytest.fixture
def bank(rng_key):
    state = initialize_hopfield_dynamic(CONFIG, 8)
    return state._replace(
        memory=jax.random.normal(rng_key, (4, 8)),
        active_mask=jnp.asarray([True, False, True, True]),
        center=jnp.full((8,), 0.1),
        ready=jnp.asarray(True),
    )


@pytest.mark.parametrize("case", CASES)
def test_read_matches_reference(case):
    query, memory, center = (
        jnp.asarray(case[name], jnp.float32) for name in ("query", "memory", "center")
    )
    mask = jnp.asarray(case["active_mask"])
    # Unused storage must not reach the result.
    memory = jnp.where(mask[:, None], memory, jnp.nan)
    retrieved, weights = read_hopfield_dynamic(
        query, memory, center, mask, num_updates=case["num_updates"]
    )
    np.testing.assert_allclose(retrieved, case["retrieved"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(weights, case["weights"], rtol=1e-5, atol=1e-5)


def test_inserted_node_reads_between_the_encoder_and_the_head(trained, bank, rng_key):
    structure, params = trained
    read_structure, read_params = insert_hopfield_read(structure, params, CONFIG)
    x = jax.random.normal(rng_key, (5, 6))
    buffers = bank.node_buffers()
    state = initialize_graph_state(
        read_structure,
        5,
        rng_key,
        {"x": x},
        params=read_params,
        node_buffers={"hopfield_read": buffers},
    )
    direct = initialize_graph_state(structure, 5, rng_key, {"x": x}, params=params)

    latent = direct.nodes["h"].z_latent
    np.testing.assert_array_equal(state.nodes["h"].z_latent, latent)
    expected, _ = read_hopfield_dynamic(
        latent, bank.memory, bank.center, bank.active_mask
    )
    np.testing.assert_allclose(
        state.nodes["hopfield_read"].z_latent, expected, rtol=1e-5, atol=1e-6
    )
    head = params.nodes["y"]
    logits = expected @ head.weights["h->y:in"] + head.biases["b"]
    np.testing.assert_allclose(
        state.nodes["y"].z_mu, jax.nn.softmax(logits), rtol=1e-5, atol=1e-6
    )
    for name, value in buffers.items():
        np.testing.assert_array_equal(state.nodes["hopfield_read"].buffers[name], value)
    # The training graph and its parameters are not modified.
    assert "hopfield_read" not in structure.nodes
    assert set(params.nodes["y"].weights) == {"h->y:in"}


def test_evaluate_takes_one_forward_pass(trained, bank, rng_key):
    structure, params = trained
    read_structure, read_params = insert_hopfield_read(structure, params, CONFIG)
    x = jax.random.normal(rng_key, (12, 6))
    state = initialize_graph_state(
        read_structure,
        12,
        rng_key,
        {"x": x},
        params=read_params,
        node_buffers={"hopfield_read": bank.node_buffers()},
    )
    labels = state.nodes["y"].z_mu.argmax(axis=-1)
    metrics = evaluate(
        read_params,
        read_structure,
        [{"x": x, "y": labels}],
        {},
        rng_key,
        algorithm="backprop",
        node_buffers={"hopfield_read": bank.node_buffers()},
    )
    assert metrics["accuracy"] == 1.0


def test_missing_bank_is_reported(trained, rng_key):
    read_structure, read_params = insert_hopfield_read(*trained, CONFIG)
    with pytest.raises(ValueError, match="HopfieldDynamicState"):
        initialize_graph_state(
            read_structure, 2, rng_key, {"x": jnp.ones((2, 6))}, params=read_params
        )


@pytest.mark.parametrize("node_name", ["missing", "y"])
def test_node_must_feed_a_head(trained, node_name):
    with pytest.raises(ValueError, match="feed a head"):
        insert_hopfield_read(*trained, HopfieldDynamicConfig(node_name=node_name))


def test_mupc_graph_is_rejected(rng_key):
    x, h = IdentityNode(shape=(6,), name="x"), Linear(shape=(8,), name="h")
    y = Linear(shape=(3,), name="y")
    structure = graph(
        nodes=[x, h, y],
        edges=[
            Edge(source=x, target=h.slot("in")),
            Edge(source=h, target=y.slot("in")),
        ],
        task_map=TaskMap(x=x, y=y),
        inference=make_classification_structure().config["inference"],
        scaling=MuPCConfig(),
    )
    with pytest.raises(ValueError, match="muPC"):
        insert_hopfield_read(structure, initialize_params(structure, rng_key), CONFIG)


def test_invalid_read_node_settings_are_rejected():
    with pytest.raises(ValueError, match="vector shape"):
        HopfieldRead((2, 3), "read")
    with pytest.raises(ValueError, match="num_updates"):
        HopfieldRead((3,), "read", num_updates=0)
