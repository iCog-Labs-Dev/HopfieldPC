"""Train, checkpoint, and resume the local EMA Hopfield bank on CPU.

Run ``python examples/hopfield_adaptive_bank.py`` from the repository root.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

from fabricpc import setup_jax
from fabricpc.graph_initialization import initialize_params
from fabricpc.hopfield import HopfieldEMAConfig, initialize_hopfield_ema
from fabricpc.training import evaluate, train
from hopfield_fixed_bank import SETTINGS, assert_same_tree, make_training_objects

EMA = HopfieldEMAConfig(node_name="hidden", alpha=0.25)


def initial_bank():
    return initialize_hopfield_ema(
        jnp.asarray([[1.0, 0.25], [4.0, -2.0], [-0.5, 0.75]]),
        active_mask=[True, False, True],
    )


def restore_checkpoint(directory: Path):
    """Restore into the example's known graph, optimizer, and bank layout."""
    graph, optimizer = make_training_objects(SETTINGS)
    params = initialize_params(graph, jax.random.PRNGKey(0))
    target = {
        "params": params,
        "opt_state": optimizer.init(params),
        "hopfield_ema": asdict(EMA),
        "hopfield_ema_state": jax.tree_util.tree_map(jnp.zeros_like, initial_bank()),
        "settings": dict(SETTINGS),
        "rng_key": jax.random.PRNGKey(0),
        "next_epoch": 0,
    }
    with ocp.PyTreeCheckpointer() as checkpointer:
        return checkpointer.restore(
            directory.resolve(),
            item=target,
            restore_args=ocp.checkpoint_utils.construct_restore_args(target),
        )


def run_example(directory: Path):
    """Compare the next EMA update after restore with uninterrupted training."""
    params_key, train_key = jax.random.split(jax.random.PRNGKey(42))
    graph, optimizer = make_training_objects(SETTINGS)
    params = initialize_params(graph, params_key)
    batches = [
        {
            "x": jnp.asarray([[0.7, 0.25], [-0.5, 1.0]]),
            "y": jnp.asarray([[1.0, 0.0], [0.0, 1.0]]),
        }
    ]
    bank = initial_bank()
    checkpoint = {}

    def save_epoch(ctx):
        checkpoint.update(
            params=ctx.params,
            opt_state=ctx.opt_state,
            hopfield_ema=asdict(EMA),
            hopfield_ema_state=ctx.hopfield_ema_state,
            settings=dict(SETTINGS),
            rng_key=ctx.rng_key,
            next_epoch=ctx.epoch_idx + 1,
        )
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(directory.resolve(), checkpoint)

    train(
        params,
        graph,
        batches,
        optimizer,
        {"num_epochs": 1},
        train_key,
        verbose=False,
        hopfield_ema=EMA,
        hopfield_ema_state=bank,
        epoch_callback=save_epoch,
    )
    restored = restore_checkpoint(directory)
    assert_same_tree(restored, checkpoint)

    resumed_graph, resumed_optimizer = make_training_objects(restored["settings"])
    policy = HopfieldEMAConfig(**restored["hopfield_ema"])
    resumed = train(
        restored["params"],
        resumed_graph,
        batches,
        resumed_optimizer,
        {"num_epochs": 1},
        restored["rng_key"],
        opt_state=restored["opt_state"],
        start_epoch=restored["next_epoch"],
        verbose=False,
        hopfield_ema=policy,
        hopfield_ema_state=restored["hopfield_ema_state"],
    )
    continuous = train(
        params,
        graph,
        batches,
        optimizer,
        {"num_epochs": 2},
        train_key,
        verbose=False,
        hopfield_ema=EMA,
        hopfield_ema_state=bank,
    )
    assert_same_tree(resumed.params, continuous.params)
    assert_same_tree(resumed.opt_state, continuous.opt_state)
    assert_same_tree(resumed.hopfield_ema_state, continuous.hopfield_ema_state)
    assert resumed.iter_results == continuous.iter_results[1:]

    metrics = evaluate(
        resumed.params,
        resumed_graph,
        batches,
        {},
        restored["rng_key"],
        node_buffers={policy.node_name: resumed.hopfield_ema_state.node_buffers()},
    )
    return resumed, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="New checkpoint path.")
    args = parser.parse_args()
    setup_jax(platform="cpu")
    if args.checkpoint_dir is None:
        with TemporaryDirectory(prefix="hopfield-ema-") as scratch:
            result, metrics = run_example(Path(scratch) / "checkpoint")
    else:
        result, metrics = run_example(args.checkpoint_dir)
        print(f"Checkpoint saved to {args.checkpoint_dir.resolve()}")

    bank = result.hopfield_ema_state
    print("Restored training and the next EMA update match the uninterrupted run.")
    print(
        f"Bank version {int(bank.version)}, observations per slot {bank.observation_counts.tolist()}"
    )
    print(f"Evaluation energy {metrics['energy']:.6f}")


if __name__ == "__main__":
    main()
