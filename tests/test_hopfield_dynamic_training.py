"""Dynamic banks attached to PC training runs."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from conftest import make_classification_structure
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield import (
    HopfieldDynamicConfig,
    HopfieldEMAConfig,
    initialize_hopfield_dynamic,
    initialize_hopfield_ema,
    update_hopfield_dynamic,
)
from fabricpc.training import DynamicTrainResult, TrainResult, train

OPTIMIZER = optax.adam(0.01)
OPTIONS = {"node_name": "h", "max_memories": 8, "initial_memories": 3}
CONFIGS = {
    "forward": HopfieldDynamicConfig(**OPTIONS),
    "settled": HopfieldDynamicConfig(**OPTIONS, write_source="settled"),
    "fixed": HopfieldDynamicConfig(**OPTIONS, adapt_structure=False),
}


@pytest.fixture(scope="module")
def setup():
    structure = make_classification_structure()
    rng = np.random.default_rng(0)
    labels = np.arange(96) % 3
    inputs = 2 * np.eye(3, 6)[labels] + 0.5 * rng.normal(size=(96, 6))
    batches = [
        {
            "x": jnp.asarray(inputs[i : i + 16], jnp.float32),
            "y": jax.nn.one_hot(labels[i : i + 16], 3),
        }
        for i in range(0, 96, 16)
    ]
    return structure, initialize_params(structure, jax.random.PRNGKey(1)), batches


def run(setup, configs=None, epochs=4, params=None, states=None, **options):
    structure, initial, batches = setup
    batches = options.pop("batches", batches)
    config = {"num_epochs": epochs, **options.pop("config", {})}
    if configs is not None:
        options = {
            "hopfield_dynamic": configs,
            "hopfield_dynamic_state": states
            or {n: initialize_hopfield_dynamic(c, 8) for n, c in configs.items()},
            "hopfield_dynamic_loader": batches,
            **options,
        }
    return train(
        initial if params is None else params,
        structure,
        batches,
        OPTIMIZER,
        config,
        jax.random.PRNGKey(2),
        verbose=False,
        **options,
    )


def assert_same(actual, expected):
    a, tree_a = jax.tree_util.tree_flatten(actual)
    b, tree_b = jax.tree_util.tree_flatten(expected)
    assert tree_a == tree_b
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("names", [("forward",), ("settled",), tuple(CONFIGS)])
def test_banks_do_not_change_the_weights(setup, names):
    plain = run(setup)
    observed = run(setup, {name: CONFIGS[name] for name in names})
    assert type(plain) is TrainResult
    assert type(observed) is DynamicTrainResult
    assert_same(observed.params, plain.params)
    assert_same(observed.opt_state, plain.opt_state)
    assert observed.iter_results == plain.iter_results


def test_banks_sharing_a_run_match_separate_runs(setup):
    shared = run(setup, CONFIGS).hopfield_dynamic_state
    for name, config in CONFIGS.items():
        alone = run(setup, {name: config}).hopfield_dynamic_state
        assert_same(shared[name], alone[name])
    assert not np.array_equal(shared["forward"].memory, shared["settled"].memory)
    assert int(shared["fixed"].active_mask.sum()) == 3
    assert int(shared["fixed"].version) == 1 + 3 * 6
    for state in shared.values():
        assert 2 <= int(state.active_mask.sum()) <= 8


@pytest.mark.parametrize("split_at", [1, 2, 3])
def test_resumed_run_matches_uninterrupted_run(setup, split_at):
    whole = run(setup, CONFIGS)
    first = run(setup, CONFIGS, epochs=split_at, config={"total_epochs": 4})
    rest = run(
        setup,
        CONFIGS,
        epochs=4 - split_at,
        params=first.params,
        states=first.hopfield_dynamic_state,
        opt_state=first.opt_state,
        start_epoch=split_at,
    )
    assert_same(rest.params, whole.params)
    assert_same(rest.opt_state, whole.opt_state)
    assert_same(rest.hopfield_dynamic_state, whole.hopfield_dynamic_state)


@pytest.mark.parametrize("source", ["forward", "settled"])
def test_batch_write_uses_the_selected_source_and_forward_accuracy(setup, source):
    structure, _, batches = setup
    config, seen = CONFIGS[source], []
    warm = run(setup, {source: config}, epochs=1, config={"total_epochs": 4})
    before = warm.hopfield_dynamic_state[source]
    run(
        setup,
        {source: config},
        epochs=1,
        params=warm.params,
        states=warm.hopfield_dynamic_state,
        opt_state=warm.opt_state,
        start_epoch=1,
        batches=batches[:1],
        iter_callback=lambda ctx: seen.append((ctx.state, ctx.hopfield_dynamic_state)),
    )
    state, banks = seen[0]
    batch = batches[0]
    direct = initialize_graph_state(
        structure,
        16,
        jax.random.PRNGKey(0),
        {"x": batch["x"]},
        params=warm.params,
    )
    predicted = direct.nodes["y"].z_mu.argmax(-1)
    accuracy = jnp.mean(predicted == batch["y"].argmax(-1))
    latents = (state if source == "settled" else direct).nodes["h"].z_latent
    expected = update_hopfield_dynamic(before, latents, accuracy, config=config)
    for name in ("memory", "velocity", "uncertainty"):
        np.testing.assert_allclose(
            getattr(banks[source], name),
            getattr(expected, name),
            rtol=1e-5,
            atol=1e-6,
        )
    assert int(banks[source].version) == int(before.version) + 1


def test_no_split_in_the_last_epoch(setup):
    def splits(total):
        result = run(
            setup, {"b": CONFIGS["forward"]}, epochs=2, config={"total_epochs": total}
        )
        return int(result.hopfield_dynamic_state["b"].split_count)

    assert splits(3) > 0
    assert splits(2) == 0


def test_partial_epoch_does_not_change_the_structure(setup):
    configs = {"b": CONFIGS["forward"]}
    partial = run(setup, configs, epochs=0.5).hopfield_dynamic_state["b"]
    assert not partial.ready
    result = run(setup, configs, epochs=1.5).hopfield_dynamic_state["b"]
    assert int(result.version) == 1 + 3
    assert int(result.active_mask.sum()) == 3


def test_nonfinite_batch_is_skipped(setup):
    _, _, batches = setup
    configs = {"b": CONFIGS["forward"]}
    warm = run(setup, configs, epochs=1)
    bad = {"x": batches[0]["x"].at[0, 0].set(jnp.nan), "y": batches[0]["y"]}
    after = run(
        setup,
        configs,
        epochs=1,
        params=warm.params,
        states=warm.hopfield_dynamic_state,
        start_epoch=1,
        batches=[bad],
    )
    assert_same(after.hopfield_dynamic_state, warm.hopfield_dynamic_state)


def test_invalid_requests_are_rejected(setup):
    configs = {"b": CONFIGS["forward"]}
    empty = {"b": initialize_hopfield_dynamic(configs["b"], 8)}
    with pytest.raises(ValueError, match="supplied together"):
        run(setup, hopfield_dynamic=configs)
    with pytest.raises(ValueError, match="hopfield_dynamic_loader"):
        run(setup, configs, hopfield_dynamic_loader=None)
    with pytest.raises(ValueError, match="same banks"):
        run(setup, configs, states={"other": empty["b"]})
    with pytest.raises(ValueError, match="algorithm='pc'"):
        run(setup, configs, algorithm="backprop")
    with pytest.raises(ValueError, match="no other Hopfield policy"):
        run(
            setup,
            configs,
            hopfield_ema=HopfieldEMAConfig(node_name="h", alpha=0.5),
            hopfield_ema_state=initialize_hopfield_ema(jnp.ones((2, 8))),
        )
    with pytest.raises(ValueError, match="warm-up"):
        run(setup, configs, start_epoch=1)
    with pytest.raises(ValueError, match="needs memory"):
        run(setup, configs, states={"b": initialize_hopfield_dynamic(configs["b"], 5)})
    with pytest.raises(ValueError, match="hidden node"):
        run(setup, {"b": HopfieldDynamicConfig(node_name="y")}, states=empty)


@pytest.mark.skipif(jax.device_count() < 2, reason="needs two devices")
def test_two_devices_match_one_device(setup):
    mesh = jax.make_mesh((2,), ("data",))
    plain, sharded = run(setup, mesh=mesh), run(setup, CONFIGS, mesh=mesh)
    assert_same(sharded.params, plain.params)
    single = run(setup, CONFIGS)
    for name, state in single.hopfield_dynamic_state.items():
        other = sharded.hopfield_dynamic_state[name]
        np.testing.assert_array_equal(other.active_mask, state.active_mask)
        np.testing.assert_allclose(other.memory, state.memory, rtol=1e-3, atol=1e-3)
