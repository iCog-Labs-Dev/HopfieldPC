"""Integration checks for fixed and adaptive Hopfield banks in the training API."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from conftest import ListLoader, max_param_diff
from fabricpc.core.inference import InferenceSGD, run_inference
from fabricpc.core.initializers import NormalInitializer
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.hopfield import (
    HopfieldEMAConfig,
    HopfieldHybridConfig,
    HopfieldKalmanConfig,
    HopfieldMomentumConfig,
    HopfieldPruningConfig,
    HopfieldSpawningConfig,
    initialize_hopfield_ema,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    initialize_hopfield_momentum,
    initialize_hopfield_pruning,
    prepare_hopfield_bank,
    spawn_hopfield_bank,
    update_hopfield_ema,
    update_hopfield_hybrid,
    update_hopfield_kalman,
    update_hopfield_momentum,
)
from fabricpc.nodes import HopfieldLinear, Linear
from fabricpc.training import (
    AdaptiveTrainResult,
    HybridTrainResult,
    KalmanTrainResult,
    MomentumTrainResult,
    PruningTrainResult,
    evaluate,
    make_train_step,
    train,
)


def test_train_spawns_using_the_full_epoch_and_reads_new_mask_next_epoch(
    structure, rng_key, batches, mesh
):
    initial = initialize_hopfield_hybrid(
        jnp.asarray([[0.5, 0.25], [0.0, 0.0]]), active_mask=[True, False]
    )
    policy = HopfieldSpawningConfig(0.0, 0.5, initial_uncertainty=0.7)
    events = []
    epochs = []
    result = train(
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 2},
        rng_key,
        verbose=False,
        mesh=mesh,
        hopfield_hybrid=HopfieldHybridConfig(
            "hidden", gamma=0.5, process_noise=0.25, noise_floor=1.0
        ),
        hopfield_hybrid_state=initial,
        hopfield_spawning=policy,
        iter_callback=events.append,
        epoch_callback=epochs.append,
    )
    before = events[1].hopfield_hybrid_state
    latents = np.concatenate(
        [np.asarray(ctx.state.nodes["hidden"].z_latent) for ctx in events[:2]]
    )
    expected, _ = spawn_hopfield_bank(
        before, latents, np.zeros(len(latents), dtype=int), policy=policy
    )
    spawned = epochs[0].hopfield_hybrid_state
    np.testing.assert_array_equal(spawned.active_mask, [True, True])
    np.testing.assert_array_equal(spawned.memory, expected.memory)
    np.testing.assert_array_equal(spawned.uncertainty, jnp.full((2,), 0.7))
    np.testing.assert_array_equal(spawned.velocity, np.zeros((2, 2)))
    assert int(spawned.version) == 2
    for ctx in events[:2]:
        np.testing.assert_array_equal(
            ctx.state.nodes["hidden"].buffers["hopfield_active_mask"], [True, False]
        )
    assert_bank_equal(
        events[2].state.nodes["hidden"].buffers, spawned.node_buffers(), mesh
    )
    np.testing.assert_array_equal(
        result.hopfield_hybrid_state.active_mask, [True, True]
    )


def test_train_prunes_first_and_spawning_reuses_slot_and_resets_streaks(
    structure, rng_key, batches
):
    initial = initialize_hopfield_hybrid(jnp.asarray([[0.5, 0.25], [-0.5, 0.75]]))
    result = train(
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 1},
        rng_key,
        verbose=False,
        hopfield_hybrid=HopfieldHybridConfig(
            "hidden", gamma=0.5, process_noise=0.25, noise_floor=1.0
        ),
        hopfield_hybrid_state=initial,
        hopfield_pruning=HopfieldPruningConfig(
            min_assignments=5, patience=1, min_active=1
        ),
        hopfield_pruning_state=initialize_hopfield_pruning(initial),
        hopfield_spawning=HopfieldSpawningConfig(0.0, 0.5, initial_uncertainty=0.6),
    )
    bank = result.hopfield_hybrid_state
    np.testing.assert_array_equal(bank.active_mask, [True, True])
    np.testing.assert_array_equal(bank.uncertainty, jnp.full((2,), 0.6))
    np.testing.assert_array_equal(bank.velocity, np.zeros((2, 2)))
    np.testing.assert_array_equal(
        result.hopfield_pruning_state.low_support_epochs, [0, 0]
    )
    assert int(bank.observation_counts.sum()) == 4


@pytest.mark.parametrize("reason", ["partial", "rejected"])
def test_train_spawning_ignores_partial_epochs_and_rejected_batches(
    structure, rng_key, batches, reason
):
    bank = initialize_hopfield_kalman(
        jnp.asarray([[0.5, 0.25], [-0.5, 0.75]]), active_mask=[True, False]
    )
    if reason == "rejected":
        bank = bank._replace(
            version=jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
        )
    result = train(
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 0.5 if reason == "partial" else 1},
        rng_key,
        verbose=False,
        hopfield_kalman=HopfieldKalmanConfig(
            "hidden", process_noise=0.25, noise_floor=1.0
        ),
        hopfield_kalman_state=bank,
        hopfield_spawning=HopfieldSpawningConfig(0.0, 0.5),
    )
    np.testing.assert_array_equal(
        result.hopfield_kalman_state.active_mask, [True, False]
    )


@pytest.fixture
def structure():
    source = Linear(shape=(2,), name="input")
    hidden = HopfieldLinear(
        shape=(2,),
        name="hidden",
        beta=2.0,
        hopfield_strength=0.75,
        weight_init=NormalInitializer(std=0.3),
    )
    output = Linear(shape=(2,), name="output", weight_init=NormalInitializer(std=0.3))
    return graph(
        nodes=[source, hidden, output],
        edges=[
            Edge(source=source, target=hidden.slot("in")),
            Edge(source=hidden, target=output.slot("in")),
        ],
        task_map=TaskMap(x=source, y=output),
        inference=InferenceSGD(eta_infer=0.1, infer_steps=3),
    )


@pytest.fixture
def banks():
    memory = jnp.asarray([[1.0, 0.25], [np.nan, np.inf], [-0.5, 0.75]])
    return (
        prepare_hopfield_bank(memory, active_mask=[True, False, False]),
        prepare_hopfield_bank(memory, active_mask=[False, False, True]),
    )


@pytest.fixture
def batches():
    return [
        {
            "x": jnp.asarray([[0.7, 0.25], [-0.5, 1.0]]),
            "y": jnp.asarray([[1.0, 0.0], [0.0, 1.0]]),
        },
        {
            "x": jnp.asarray([[-0.75, -0.3], [0.5, 0.6]]),
            "y": jnp.asarray([[0.0, 1.0], [1.0, 0.0]]),
        },
    ]


@pytest.fixture(
    params=[
        pytest.param(None, id="single-device"),
        pytest.param(
            2,
            id="two-device-mesh",
            marks=pytest.mark.skipif(
                jax.device_count() < 2, reason="needs two devices"
            ),
        ),
    ]
)
def mesh(request):
    if request.param is None:
        return None
    return jax.make_mesh((request.param,), ("data",))


def assert_bank_equal(actual, expected, mesh):
    assert set(actual) == set(expected)
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value)
        assert actual[key].dtype == value.dtype
        if mesh is not None:
            sharding = actual[key].sharding
            assert sharding.is_fully_replicated
            assert sharding.device_set == set(mesh.devices.flat)


def test_make_train_step_accepts_different_runtime_banks(
    structure, rng_key, batches, banks, mesh
):
    params = initialize_params(structure, rng_key)
    optimizer = optax.adamw(learning_rate=0.01, weight_decay=0.2)
    opt_state = optimizer.init(params)
    step = make_train_step(structure, optimizer, mesh=mesh)
    _, _, _, first = step(
        params, opt_state, batches[0], rng_key, node_buffers={"hidden": banks[0]}
    )
    _, _, _, second = step(
        params, opt_state, batches[0], rng_key, node_buffers={"hidden": banks[1]}
    )

    assert_bank_equal(first.nodes["hidden"].buffers, banks[0], mesh)
    assert_bank_equal(second.nodes["hidden"].buffers, banks[1], mesh)
    assert not np.allclose(
        first.nodes["hidden"].z_latent, second.nodes["hidden"].z_latent
    )


def test_train_keeps_bank_fixed_through_adamw_updates(
    structure, rng_key, batches, banks, mesh
):
    params = initialize_params(structure, rng_key)
    optimizer = optax.adamw(learning_rate=0.01, weight_decay=0.2)
    bank = banks[0]
    bank_snapshot = {key: np.array(value, copy=True) for key, value in bank.items()}
    hidden_weights = [
        np.array(next(iter(params.nodes["hidden"].weights.values())), copy=True)
    ]

    def check_step(ctx):
        assert_bank_equal(ctx.state.nodes["hidden"].buffers, bank_snapshot, mesh)
        np.testing.assert_array_equal(ctx.state.nodes["input"].z_latent, ctx.batch["x"])
        np.testing.assert_array_equal(
            ctx.state.nodes["output"].z_latent, ctx.batch["y"]
        )
        current = np.array(
            next(iter(ctx.params.nodes["hidden"].weights.values())), copy=True
        )
        assert not np.array_equal(current, hidden_weights[-1])
        hidden_weights.append(current)

    options = dict(mesh=mesh, verbose=False, node_buffers={"hidden": bank})
    args = (
        params,
        structure,
        ListLoader(batches),
        optimizer,
        {"num_epochs": 1},
        rng_key,
    )
    with_callbacks = train(*args, iter_callback=check_step, **options)
    assert with_callbacks.step == len(batches)
    assert len(hidden_weights) == len(batches) + 1
    assert_bank_equal(bank, bank_snapshot, None)

    without_callbacks = train(*args, **options)
    assert max_param_diff(without_callbacks.params, with_callbacks.params) < 1e-7
    assert_bank_equal(bank, bank_snapshot, None)


def test_evaluate_uses_fixed_bank_with_free_targets(
    structure, rng_key, batches, banks, mesh
):
    params = initialize_params(structure, rng_key)
    batches = [batches[0], {key: value[:1] for key, value in batches[1].items()}]
    buffers = {"hidden": banks[0]}

    def output_latent(state, batch, structure):
        value = state.nodes["output"].z_latent[:, 0]
        return value, jnp.ones_like(value)

    measured = evaluate(
        params,
        structure,
        ListLoader(batches),
        {},
        rng_key,
        mesh=mesh,
        metrics={"output_latent": output_latent},
        node_buffers=buffers,
    )

    expected = []
    for batch_idx, batch in enumerate(batches):
        clamps = {"input": batch["x"]}
        key = jax.random.fold_in(rng_key, batch_idx)
        initial = initialize_graph_state(
            structure, len(batch["x"]), key, clamps, params=params, node_buffers=buffers
        )
        final = run_inference(params, initial, clamps, structure)
        expected.append(final.nodes["output"].z_latent[:, 0])

    np.testing.assert_allclose(
        measured["output_latent"], jnp.concatenate(expected).mean(), atol=1e-6
    )


@pytest.mark.parametrize("method", ["ema", "momentum", "kalman", "hybrid"])
def test_adaptive_train_reads_one_snapshot_and_commits_once_per_batch(
    structure, rng_key, batches, banks, mesh, method
):
    params = initialize_params(structure, rng_key)
    optimizer = optax.adamw(learning_rate=0.01, weight_decay=0.2)
    if method == "ema":
        policy = HopfieldEMAConfig("hidden", alpha=0.25)
        initialize = initialize_hopfield_ema
        update_bank = partial(update_hopfield_ema, alpha=policy.alpha)
        result_type = AdaptiveTrainResult
    elif method == "momentum":
        policy = HopfieldMomentumConfig("hidden", gamma=0.5)
        initialize = initialize_hopfield_momentum
        update_bank = partial(update_hopfield_momentum, gamma=policy.gamma)
        result_type = MomentumTrainResult
    elif method == "kalman":
        policy = HopfieldKalmanConfig("hidden", process_noise=0.25, noise_floor=0.1)
        initialize = initialize_hopfield_kalman
        update_bank = partial(
            update_hopfield_kalman,
            process_noise=policy.process_noise,
            noise_floor=policy.noise_floor,
        )
        result_type = KalmanTrainResult
    else:
        policy = HopfieldHybridConfig(
            "hidden", gamma=0.5, process_noise=0.25, noise_floor=0.1
        )
        initialize = initialize_hopfield_hybrid
        update_bank = partial(
            update_hopfield_hybrid,
            gamma=policy.gamma,
            process_noise=policy.process_noise,
            noise_floor=policy.noise_floor,
        )
        result_type = HybridTrainResult
    # A single active slot forces both shards to contribute to the same mean
    # and variance. The reference below runs on the full host batch.
    active_mask = [True, False, method in ("ema", "momentum")]
    initial = initialize(banks[0]["hopfield_memory"], active_mask=active_mask)
    policy_arg = f"hopfield_{method}"
    state_arg = f"{policy_arg}_state"
    batches_seen = []
    epoch_banks = []

    def on_batch(ctx):
        saved_params = jax.tree_util.tree_map(jnp.copy, ctx.params)
        batches_seen.append((ctx.state, getattr(ctx, state_arg), saved_params))

    result = train(
        params,
        structure,
        ListLoader(batches),
        optimizer,
        {"num_epochs": 1},
        rng_key,
        mesh=mesh,
        verbose=False,
        iter_callback=on_batch,
        epoch_callback=lambda ctx: epoch_banks.append(getattr(ctx, state_arg)),
        **{policy_arg: policy, state_arg: initial},
    )

    # Reproduce the order with the ordinary fixed-bank step. The buffers
    # returned by each episode still hold that episode's original snapshot.
    step = make_train_step(structure, optimizer, mesh=mesh)
    opt_state = optimizer.init(params)
    epoch_key = jax.random.fold_in(rng_key, 0)
    bank = initial
    for batch_idx, (batch, event) in enumerate(zip(batches, batches_seen, strict=True)):
        episode, committed_bank, committed_params = event
        snapshot = bank.node_buffers()
        assert_bank_equal(episode.nodes["hidden"].buffers, snapshot, mesh)
        np.testing.assert_array_equal(episode.nodes["output"].z_latent, batch["y"])
        params, opt_state, _, fixed_episode = step(
            params,
            opt_state,
            batch,
            jax.random.fold_in(epoch_key, batch_idx),
            node_buffers={"hidden": snapshot},
        )
        np.testing.assert_allclose(
            episode.nodes["hidden"].z_latent,
            fixed_episode.nodes["hidden"].z_latent,
            atol=1e-7,
        )
        expected_bank = update_bank(
            jax.device_get(bank), jax.device_get(fixed_episode.nodes["hidden"].z_latent)
        )
        for actual, expected in zip(committed_bank, expected_bank, strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-7)
        assert max_param_diff(committed_params, params) < 1e-7
        # Check the next inference snapshot exactly against the committed
        # state. A separately compiled reference can round a blend differently.
        bank = committed_bank

    assert isinstance(result, result_type)
    assert max_param_diff(result.params, params) < 1e-7
    final = getattr(result, state_arg)
    (epoch_bank,) = epoch_banks
    for actual, expected in zip(epoch_bank, final, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(final, expected_bank, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        if mesh is not None:
            assert actual.sharding.is_fully_replicated
    assert int(final.version) == len(batches)
    assert int(final.observation_counts.sum()) == sum(len(b["x"]) for b in batches)
    assert int(final.update_counts[1]) == 0
    assert int(initial.version) == 0
    np.testing.assert_array_equal(initial.memory, banks[0]["hopfield_memory"])
    first_snapshot, second_snapshot = (
        np.asarray(episode.nodes["hidden"].buffers["hopfield_memory"])
        for episode, _, _ in batches_seen
    )
    active = np.asarray(initial.active_mask)
    assert not np.allclose(first_snapshot[active], second_snapshot[active])


def test_train_validates_both_parts_of_restored_hybrid_state(
    structure, rng_key, batches
):
    policy = HopfieldHybridConfig(
        "hidden", gamma=0.5, process_noise=0.25, noise_floor=0.1
    )
    bank = initialize_hopfield_hybrid(jnp.ones((2, 2)))
    args = (
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 1},
        rng_key,
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        train(*args, hopfield_hybrid=policy)
    with pytest.raises(ValueError, match="Choose one Hopfield adaptation policy"):
        train(
            *args,
            hopfield_kalman=HopfieldKalmanConfig(
                "hidden", process_noise=0.25, noise_floor=0.1
            ),
            hopfield_kalman_state=initialize_hopfield_kalman(bank.memory),
            hopfield_hybrid=policy,
            hopfield_hybrid_state=bank,
        )
    for field, invalid in (
        ("velocity", jnp.full((2, 2), np.nan)),
        ("uncertainty", jnp.asarray([1.0, -1.0])),
    ):
        with pytest.raises(ValueError, match=field):
            train(
                *args,
                hopfield_hybrid=policy,
                hopfield_hybrid_state=bank._replace(**{field: invalid}),
            )


@pytest.mark.parametrize("method", ["ema", "hybrid"])
def test_train_prunes_after_full_epoch_and_next_epoch_reads_its_mask(
    structure, rng_key, batches, banks, mesh, method
):
    memory = banks[0]["hopfield_memory"]
    mask = [True, False, True]
    if method == "ema":
        policy = HopfieldEMAConfig("hidden", alpha=0.25)
        bank = initialize_hopfield_ema(memory, active_mask=mask)
    else:
        policy = HopfieldHybridConfig(
            "hidden", gamma=0.5, process_noise=0.25, noise_floor=0.1
        )
        bank = initialize_hopfield_hybrid(memory, active_mask=mask)
    state_arg = f"hopfield_{method}_state"
    batch_events = []
    epoch_events = []
    result = train(
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 2},
        rng_key,
        mesh=mesh,
        verbose=False,
        iter_callback=batch_events.append,
        epoch_callback=epoch_events.append,
        hopfield_pruning=HopfieldPruningConfig(
            min_assignments=5, patience=1, min_active=1
        ),
        hopfield_pruning_state=initialize_hopfield_pruning(bank),
        **{f"hopfield_{method}": policy, state_arg: bank},
    )

    # No slot can reach five observations in this epoch. Compare the policy
    # decision with the least-used active slot, including a tie by index.
    first_epoch_bank = getattr(epoch_events[0], state_arg)
    first_support = np.asarray(first_epoch_bank.observation_counts)
    assert first_support.sum() == 4
    drop = min((0, 2), key=lambda slot: (first_support[slot], slot))
    next_mask = np.array(mask)
    next_mask[drop] = False
    np.testing.assert_array_equal(first_epoch_bank.active_mask, next_mask)
    for index, ctx in enumerate(batch_events):
        expected = mask if index < len(batches) else next_mask
        np.testing.assert_array_equal(
            ctx.state.nodes["hidden"].buffers["hopfield_active_mask"], expected
        )
        np.testing.assert_array_equal(getattr(ctx, state_arg).active_mask, expected)

    assert isinstance(result, PruningTrainResult)
    final_bank = getattr(result, state_arg)
    np.testing.assert_array_equal(final_bank.active_mask, next_mask)
    np.testing.assert_array_equal(
        final_bank.observation_counts, first_support + 4 * next_mask
    )
    assert int(final_bank.version) == 4
    np.testing.assert_array_equal(
        result.hopfield_pruning_state.low_support_epochs, next_mask
    )
    if mesh is not None:
        assert final_bank.active_mask.sharding.is_fully_replicated
        assert (
            result.hopfield_pruning_state.low_support_epochs.sharding.is_fully_replicated
        )


@pytest.mark.parametrize("reason", ["partial_epoch", "rejected_updates"])
def test_train_skips_pruning_without_a_supported_full_epoch(
    structure, rng_key, batches, reason
):
    bank = initialize_hopfield_ema(jnp.asarray([[1.0, 0.25], [-0.5, 0.75]]))
    epochs = 0.5 if reason == "partial_epoch" else 1
    if reason == "rejected_updates":
        bank = bank._replace(
            version=jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
        )
    result = train(
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": epochs},
        rng_key,
        verbose=False,
        hopfield_ema=HopfieldEMAConfig("hidden", alpha=0.25),
        hopfield_ema_state=bank,
        hopfield_pruning=HopfieldPruningConfig(
            min_assignments=5, patience=1, min_active=1
        ),
        hopfield_pruning_state=initialize_hopfield_pruning(bank),
    )
    assert result.step == (1 if reason == "partial_epoch" else 2)
    np.testing.assert_array_equal(result.hopfield_ema_state.active_mask, [True, True])
    np.testing.assert_array_equal(
        result.hopfield_pruning_state.low_support_epochs, [0, 0]
    )


def test_train_validates_pruning_policy_and_restored_streaks(
    structure, rng_key, batches
):
    bank = initialize_hopfield_ema(jnp.ones((2, 2)))
    state = initialize_hopfield_pruning(bank)
    policy = HopfieldPruningConfig(min_assignments=2, patience=1, min_active=1)
    args = (
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 1},
        rng_key,
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        train(*args, hopfield_pruning=policy)
    with pytest.raises(ValueError, match="requires an adaptive bank"):
        train(*args, hopfield_pruning=policy, hopfield_pruning_state=state)
    adaptive = {
        "hopfield_ema": HopfieldEMAConfig("hidden", alpha=0.25),
        "hopfield_ema_state": bank,
    }
    with pytest.raises(ValueError, match="min_active"):
        train(
            *args,
            **adaptive,
            hopfield_pruning=HopfieldPruningConfig(
                min_assignments=2, patience=1, min_active=3
            ),
            hopfield_pruning_state=state,
        )
    with pytest.raises(ValueError, match="low_support_epochs"):
        train(
            *args,
            **adaptive,
            hopfield_pruning=policy,
            hopfield_pruning_state=state._replace(
                low_support_epochs=jnp.asarray([-1, 0], dtype=jnp.int32)
            ),
        )


def test_train_rejects_invalid_restored_kalman_uncertainty(structure, rng_key, batches):
    policy = HopfieldKalmanConfig("hidden", process_noise=0.25, noise_floor=0.1)
    bank = initialize_hopfield_kalman(jnp.ones((2, 2)))
    args = (
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 1},
        rng_key,
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        train(*args, hopfield_kalman=policy)
    with pytest.raises(ValueError, match="Choose one Hopfield adaptation policy"):
        train(
            *args,
            hopfield_momentum=HopfieldMomentumConfig("hidden", gamma=0.5),
            hopfield_momentum_state=initialize_hopfield_momentum(bank.memory),
            hopfield_kalman=policy,
            hopfield_kalman_state=bank,
        )
    for uncertainty in (
        jnp.ones((2, 1)),
        jnp.ones((2,), dtype=jnp.int32),
        jnp.asarray([0.0, -1.0]),
        jnp.asarray([1.0, np.inf]),
    ):
        with pytest.raises(ValueError, match="uncertainty"):
            train(
                *args,
                hopfield_kalman=policy,
                hopfield_kalman_state=bank._replace(uncertainty=uncertainty),
            )


def test_adaptive_train_rejects_ambiguous_or_invalid_state(structure, rng_key, batches):
    policy = HopfieldEMAConfig("hidden", 0.25)
    bank = initialize_hopfield_ema(jnp.ones((2, 2)))
    args = (
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 1},
        rng_key,
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        train(*args, hopfield_ema=policy, verbose=False)
    with pytest.raises(ValueError, match="through hopfield_ema_state only"):
        train(
            *args,
            hopfield_ema=policy,
            hopfield_ema_state=bank,
            node_buffers={"hidden": bank.node_buffers()},
            verbose=False,
        )
    with pytest.raises(ValueError, match="bank width"):
        train(
            *args,
            hopfield_ema=policy,
            hopfield_ema_state=initialize_hopfield_ema(jnp.ones((2, 1))),
            verbose=False,
        )
    with pytest.raises(ValueError, match="update_counts"):
        train(
            *args,
            hopfield_ema=policy,
            hopfield_ema_state=bank._replace(update_counts=jnp.asarray([-1, 0])),
            verbose=False,
        )


def test_train_validates_momentum_policy_and_restored_velocity(
    structure, rng_key, batches
):
    policy = HopfieldMomentumConfig("hidden", gamma=0.5)
    bank = initialize_hopfield_momentum(jnp.ones((2, 2)))
    ema_policy = HopfieldEMAConfig("hidden", alpha=0.25)
    ema_bank = initialize_hopfield_ema(bank.memory)
    args = (
        initialize_params(structure, rng_key),
        structure,
        ListLoader(batches),
        optax.adamw(0.01),
        {"num_epochs": 1},
        rng_key,
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        train(*args, hopfield_momentum=policy)
    with pytest.raises(ValueError, match="Choose one Hopfield adaptation policy"):
        train(
            *args,
            hopfield_ema=ema_policy,
            hopfield_ema_state=ema_bank,
            hopfield_momentum=policy,
            hopfield_momentum_state=bank,
        )
    with pytest.raises(ValueError, match="through hopfield_momentum_state only"):
        train(
            *args,
            hopfield_momentum=policy,
            hopfield_momentum_state=bank,
            node_buffers={"hidden": bank.node_buffers()},
        )
    with pytest.raises(ValueError, match="requires algorithm='pc'"):
        train(
            *args,
            hopfield_momentum=policy,
            hopfield_momentum_state=bank,
            algorithm="backprop",
        )
    for velocity in (
        jnp.ones((2, 1)),
        jnp.full((2, 2), np.nan),
        jnp.ones((2, 2), dtype=jnp.int32),
    ):
        with pytest.raises(ValueError, match="velocity"):
            train(
                *args,
                hopfield_momentum=policy,
                hopfield_momentum_state=bank._replace(velocity=velocity),
            )
