"""Configuration and checkpointable state of the dynamic Hopfield bank."""

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest

from fabricpc.hopfield import HopfieldDynamicConfig, initialize_hopfield_dynamic


def test_defaults_match_experiment_4():
    config = HopfieldDynamicConfig(node_name="embedding")
    assert config.write_source == "forward"
    assert config.adapt_structure
    assert (
        config.max_memories,
        config.initial_memories,
        config.min_active_memories,
        config.warmup_epochs,
        config.num_updates,
    ) == (80, 10, 2, 1, 1)
    assert (config.gamma_mom, config.gamma_john, config.process_noise) == (
        0.9,
        1.0,
        0.01,
    )
    assert (config.tau_coal, config.coalescence_patience) == (0.95, 2)
    assert (config.prune_patience, config.lambda_disp, config.lambda_sharp) == (
        2,
        2.0,
        0.5,
    )
    assert (config.eps_stab, config.eps_norm) == (1e-8, 1e-8)


@pytest.mark.parametrize(
    "options",
    [
        {"write_source": "hidden"},
        {"adapt_structure": 1},
        {"seed": -1},
        {"seed": 0.5},
        {"max_memories": 0},
        {"max_memories": 5},
        {"initial_memories": 1},
        {"warmup_epochs": 0},
        {"num_updates": True},
        {"prune_patience": 1.5},
        {"gamma_mom": 1.1},
        {"gamma_mom": float("nan")},
        {"gamma_john": 0.0},
        {"process_noise": -0.1},
        {"tau_coal": 0.0},
        {"eps_stab": 0.0},
    ],
)
def test_invalid_settings_are_rejected(options):
    with pytest.raises(ValueError):
        HopfieldDynamicConfig(node_name="embedding", **options)


def test_initial_state_is_empty_with_fixed_shapes():
    config = HopfieldDynamicConfig(
        node_name="embedding", max_memories=6, initial_memories=3
    )
    state = initialize_hopfield_dynamic(config, 4)

    assert state.memory.shape == state.velocity.shape == (6, 4)
    assert state.center.shape == (4,)
    assert state.merge_streaks.shape == (6, 6)
    assert state.memory.dtype == state.uncertainty.dtype == jnp.float32
    assert state.active_mask.dtype == jnp.bool_
    assert not state.active_mask.any()
    assert not state.ready
    assert int(state.version) == 0
    buffers = state.node_buffers()
    assert buffers["hopfield_memory"] is state.memory
    assert buffers["hopfield_active_mask"] is state.active_mask
    assert buffers["hopfield_center"] is state.center

    with pytest.raises(ValueError, match="dim"):
        initialize_hopfield_dynamic(config, 0)


def test_state_survives_a_disk_checkpoint(tmp_path):
    config = HopfieldDynamicConfig(
        node_name="embedding", max_memories=4, initial_memories=2
    )
    empty = initialize_hopfield_dynamic(config, 3)
    leaves, tree = jax.tree_util.tree_flatten(empty)
    # Distinct values per field, so a swapped or dropped field cannot pass.
    state = jax.tree_util.tree_unflatten(
        tree,
        [
            (jnp.arange(leaf.size).reshape(leaf.shape) + index).astype(leaf.dtype)
            for index, leaf in enumerate(leaves)
        ],
    )
    path = (tmp_path / "bank").resolve()
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path, {"bank": state})
        restored = checkpointer.restore(
            path,
            item={"bank": empty},
            restore_args=ocp.checkpoint_utils.construct_restore_args({"bank": empty}),
        )["bank"]

    assert type(restored) is type(state)
    for name, actual, expected in zip(state._fields, restored, state, strict=True):
        np.testing.assert_array_equal(actual, expected, err_msg=name)
        assert actual.dtype == expected.dtype, name
