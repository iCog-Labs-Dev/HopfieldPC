"""Check the JKU recurrence and the two gradient paths through the PC node."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from fabricpc.graph_initialization import initialize_params
from fabricpc.hopfield.benchmarks.frozen_energy import BenchmarkConfig, build_graph
from fabricpc.nodes import JKUHopfieldLinear
from fabricpc.training import make_train_step


@pytest.mark.parametrize("steps", [1, 3])
def test_recall_and_gradients_match_raw_tied_jku_recurrence(steps):
    hidden = JKUHopfieldLinear(
        (2,),
        "hidden",
        num_patterns=3,
        retrieval_steps=steps,
        beta=1.5,
        hopfield_strength=0.4,
    )
    config = BenchmarkConfig(hidden_widths=(2, 2))
    graph = build_graph(2, 2, config, hidden1=hidden)
    info = graph.nodes["hidden"].node_info
    query = jnp.array([[0.7, 0.2], [-0.2, 0.6]])
    patterns = jnp.array([[1.0, 0.25], [0.3, 0.6], [-0.5, 0.75]])

    def reference(bank):
        state = query
        for _ in range(steps):
            state = jax.nn.softmax(1.5 * (state @ bank.T), axis=-1) @ bank
        return state

    def loss(latents, bank):
        return JKUHopfieldLinear.memory_energy(latents, bank, info).sum()

    expected = reference(patterns)
    np.testing.assert_allclose(
        loss(query, patterns), 0.2 * ((query - expected) ** 2).sum(), atol=1e-7
    )
    query_grad, bank_grad = jax.jit(jax.grad(loss, argnums=(0, 1)))(query, patterns)
    np.testing.assert_allclose(query_grad, 0.4 * (query - expected), atol=1e-7)
    reference_grad = jax.grad(lambda bank: 0.2 * ((query - reference(bank)) ** 2).sum())
    np.testing.assert_allclose(bank_grad, reference_grad(patterns), atol=1e-7)


def test_standard_pc_train_step_updates_both_lookup_tables(rng_key):
    config = BenchmarkConfig(
        hidden_widths=(4, 3), infer_steps=2, prototypes_per_class=2
    )
    structure = build_graph(3, 2, config, arm="jku")
    params = initialize_params(structure, rng_key)
    optimizer = optax.sgd(0.1)
    step = make_train_step(structure, optimizer)
    batch = {"x": jnp.array([[0.2, 0.9, 0.5], [0.7, 0.1, 0.3]]), "y": jnp.eye(2)}

    updated, _, metrics, _ = step(params, optimizer.init(params), batch, rng_key)

    assert np.isfinite(metrics["energy"])
    key = JKUHopfieldLinear.pattern_parameter
    for layer, width in zip(config.memory_layers, config.hidden_widths, strict=True):
        before = params.nodes[layer].weights[key]
        after = updated.nodes[layer].weights[key]
        assert before.shape == after.shape == (4, width)
        assert np.isfinite(after).all()
        assert not np.array_equal(before, after)
