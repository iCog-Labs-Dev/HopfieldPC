"""Train, checkpoint, and resume an adaptive Hopfield bank on CPU.

Run ``python examples/hopfield_adaptive_bank.py`` from the repository root
for EMA. Pass ``--method momentum`` to verify velocity replay or
``--method kalman`` to verify uncertainty replay. ``--method hybrid``
verifies both fields together. Add ``--prune`` to replay an epoch-end pruning
decision from the restored streaks.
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
from fabricpc.hopfield import (
    HopfieldEMAConfig,
    HopfieldHybridConfig,
    HopfieldKalmanConfig,
    HopfieldMomentumConfig,
    HopfieldPruningConfig,
    initialize_hopfield_ema,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    initialize_hopfield_momentum,
    initialize_hopfield_pruning,
)
from fabricpc.training import evaluate, train
from hopfield_fixed_bank import SETTINGS, assert_same_tree, make_training_objects

POLICIES = {
    "ema": HopfieldEMAConfig(node_name="hidden", alpha=0.25),
    "momentum": HopfieldMomentumConfig(node_name="hidden", gamma=0.5),
    "kalman": HopfieldKalmanConfig(
        node_name="hidden", process_noise=0.25, noise_floor=1.0
    ),
    "hybrid": HopfieldHybridConfig(
        node_name="hidden", gamma=0.5, process_noise=0.25, noise_floor=1.0
    ),
}
PRUNING = HopfieldPruningConfig(min_assignments=3, patience=2, min_active=1)


def initial_bank(method="ema"):
    initialize = {
        "ema": initialize_hopfield_ema,
        "momentum": initialize_hopfield_momentum,
        "kalman": initialize_hopfield_kalman,
        "hybrid": initialize_hopfield_hybrid,
    }[method]
    return initialize(
        jnp.asarray([[1.0, 0.25], [4.0, -2.0], [-0.5, 0.75]]),
        active_mask=[True, False, True],
    )


def restore_checkpoint(directory: Path, *, method="ema", prune=False):
    """Restore into the example's known graph, optimizer, and bank layout."""
    graph, optimizer = make_training_objects(SETTINGS)
    params = initialize_params(graph, jax.random.PRNGKey(0))
    policy_arg = f"hopfield_{method}"
    state_arg = f"{policy_arg}_state"
    initial = initial_bank(method)
    target = {
        "params": params,
        "opt_state": optimizer.init(params),
        policy_arg: asdict(POLICIES[method]),
        state_arg: jax.tree_util.tree_map(jnp.zeros_like, initial),
        "settings": dict(SETTINGS),
        "rng_key": jax.random.PRNGKey(0),
        "next_epoch": 0,
    }
    if prune:
        target.update(
            hopfield_pruning=asdict(PRUNING),
            hopfield_pruning_state=initialize_hopfield_pruning(initial),
        )
    with ocp.PyTreeCheckpointer() as checkpointer:
        return checkpointer.restore(
            directory.resolve(),
            item=target,
            restore_args=ocp.checkpoint_utils.construct_restore_args(target),
        )


def run_example(directory: Path, *, method="ema", prune=False):
    """Compare the next prototype update after restore with continuous training."""
    params_key, train_key = jax.random.split(jax.random.PRNGKey(42))
    graph, optimizer = make_training_objects(SETTINGS)
    params = initialize_params(graph, params_key)
    batches = [
        {
            "x": jnp.asarray([[0.7, 0.25], [-0.5, 1.0]]),
            "y": jnp.asarray([[1.0, 0.0], [0.0, 1.0]]),
        }
    ]
    policy = POLICIES[method]
    policy_arg = f"hopfield_{method}"
    state_arg = f"{policy_arg}_state"
    initial = initial_bank(method)
    options = {policy_arg: policy, state_arg: initial}
    if prune:
        options.update(
            hopfield_pruning=PRUNING,
            hopfield_pruning_state=initialize_hopfield_pruning(initial),
        )
    checkpoint = {}

    def save_epoch(ctx):
        checkpoint.update(
            params=ctx.params,
            opt_state=ctx.opt_state,
            settings=dict(SETTINGS),
            rng_key=ctx.rng_key,
            next_epoch=ctx.epoch_idx + 1,
        )
        checkpoint[policy_arg] = asdict(policy)
        checkpoint[state_arg] = getattr(ctx, state_arg)
        if prune:
            checkpoint["hopfield_pruning"] = asdict(PRUNING)
            checkpoint["hopfield_pruning_state"] = ctx.hopfield_pruning_state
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
        epoch_callback=save_epoch,
        **options,
    )
    restored = restore_checkpoint(directory, method=method, prune=prune)
    assert_same_tree(restored, checkpoint)

    resumed_graph, resumed_optimizer = make_training_objects(restored["settings"])
    restored_policy = type(policy)(**restored[policy_arg])
    resume_options = {policy_arg: restored_policy, state_arg: restored[state_arg]}
    if prune:
        resume_options.update(
            hopfield_pruning=HopfieldPruningConfig(**restored["hopfield_pruning"]),
            hopfield_pruning_state=restored["hopfield_pruning_state"],
        )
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
        **resume_options,
    )
    continuous = train(
        params,
        graph,
        batches,
        optimizer,
        {"num_epochs": 2},
        train_key,
        verbose=False,
        **options,
    )
    assert_same_tree(resumed.params, continuous.params)
    assert_same_tree(resumed.opt_state, continuous.opt_state)
    final_bank = getattr(resumed, state_arg)
    assert_same_tree(final_bank, getattr(continuous, state_arg))
    if prune:
        assert_same_tree(
            resumed.hopfield_pruning_state, continuous.hopfield_pruning_state
        )
    assert resumed.iter_results == continuous.iter_results[1:]

    metrics = evaluate(
        resumed.params,
        resumed_graph,
        batches,
        {},
        restored["rng_key"],
        node_buffers={restored_policy.node_name: final_bank.node_buffers()},
    )
    return resumed, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, help="New checkpoint path.")
    parser.add_argument("--method", choices=POLICIES, default="ema")
    parser.add_argument(
        "--prune", action="store_true", help="Replay epoch-end pruning."
    )
    args = parser.parse_args()
    setup_jax(platform="cpu")
    if args.checkpoint_dir is None:
        with TemporaryDirectory(prefix=f"hopfield-{args.method}-") as scratch:
            result, metrics = run_example(
                Path(scratch) / "checkpoint", method=args.method, prune=args.prune
            )
    else:
        result, metrics = run_example(
            args.checkpoint_dir, method=args.method, prune=args.prune
        )
        print(f"Checkpoint saved to {args.checkpoint_dir.resolve()}")

    bank = getattr(result, f"hopfield_{args.method}_state")
    label = {
        "ema": "EMA",
        "momentum": "momentum",
        "kalman": "Kalman-inspired",
        "hybrid": "Kalman–momentum",
    }[args.method]
    print(f"Restored training and the next {label} update match the uninterrupted run.")
    print(
        f"Bank version {int(bank.version)}, observations per slot {bank.observation_counts.tolist()}"
    )
    if args.prune:
        print(f"Active prototype mask after replay {bank.active_mask.tolist()}")
    print(f"Evaluation energy {metrics['energy']:.6f}")


if __name__ == "__main__":
    main()
