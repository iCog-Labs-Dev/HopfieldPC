"""Compare FabricPC, Storkey, and JKU with 16 hidden layers on Fashion-MNIST.

FabricPC fits the shared backbone once. Storkey and JKU then train their
memories on that frozen backbone. Per-epoch checkpoints resume the same run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import asdict
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc.core.activations import SoftmaxActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD, gather_inputs
from fabricpc.core.initializers import XavierInitializer
from fabricpc.core.scaling import scale_inputs
from fabricpc.core.topology import Edge
from fabricpc.core.types import GraphParams
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_graph_state, initialize_params
from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json
from fabricpc.nodes import IdentityNode, JKUHopfieldLinear, Linear
from fabricpc.training import make_train_step

from fashion_mnist_jku_sweeps import read_datasets, save_csv

METHODS = ("fabricpc", "storkey", "jku")
HIDDEN_DEPTH = 16
COMPONENTS = ("pc", "memory", "total")
REFERENCE_RUNS = {
    "fabricpc": "controlled",
    "storkey": "tuned",
    "jku": "controlled",
}


class FitState(NamedTuple):
    params: GraphParams
    optimizer: optax.OptState | None
    memory: dict


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def reference_settings(run_root, config):
    checkpoint_dir = run_root / "benchmark"
    seeds = {}
    for method, mode in REFERENCE_RUNS.items():
        path = checkpoint_dir / mode / "methods" / method / "energy_by_epoch.csv"
        final = {
            int(row["seed"]): float(row["mean_energy"])
            for row in read_csv(path)
            if (row["phase"], row["layer"], row["component"], int(row["epoch"]))
            == ("probe", "graph", "pc", config.adaptation_epochs)
        }
        if set(final) != set(config.seeds) or not all(
            map(math.isfinite, final.values())
        ):
            raise ValueError(
                f"Missing finite final probe energies for the original seeds in {path}."
            )
        seeds[method] = min(final, key=lambda seed: (final[seed], seed))
    if len(set(seeds.values())) != 1:
        raise ValueError(
            f"The best-probe seeds differ across methods: {seeds}. A shared backbone needs one seed."
        )

    storkey_path = checkpoint_dir / "tuned" / "methods" / "storkey" / "settings.json"
    storkey = json.loads(storkey_path.read_text())["settings"]
    beta_path = run_root / "jku_sweeps" / "seed_3" / "jku_beta_sweep.csv"
    rows = read_csv(beta_path)
    if {(row["method"], int(row["seed"])) for row in rows} != {("jku", 3)}:
        raise ValueError(
            f"Expected the completed seed-3 JKU beta sweep in {beta_path}."
        )
    winner = min(
        rows,
        key=lambda row: (
            -float(row["validation_accuracy_pct"]),
            float(row["validation_cross_entropy"]),
            float(row["beta"]),
        ),
    )
    return seeds, {
        "fabricpc": {},
        "storkey": storkey,
        "jku": {"beta": float(winner["beta"])},
    }


def depth_graph(method, config, widths, input_width, classes):
    pixels = IdentityNode(shape=(input_width,), name="pixels")
    activation = benchmark.HIDDEN_ACTIVATIONS[config.hidden_activation]()
    weight_init = XavierInitializer() if method == "fabricpc" else None
    hidden = []
    for index, width in enumerate(widths, 1):
        options = dict(
            name=f"hidden{index}",
            shape=(width,),
            activation=activation,
            weight_init=weight_init,
        )
        if method == "jku":
            node = JKUHopfieldLinear(
                **options,
                num_patterns=classes * config.prototypes_per_class,
                beta=config.beta,
                hopfield_strength=config.memory_strength,
                retrieval_steps=1,
            )
        elif method == "storkey":
            node = benchmark.StorkeyMemoryLinear(
                **options,
                hopfield_strength=config.memory_strength,
            )
        else:
            node = Linear(**options)
        hidden.append(node)

    target = Linear(
        shape=(classes,),
        name="class",
        activation=SoftmaxActivation(),
        energy=CrossEntropyEnergy(),
        weight_init=weight_init,
    )
    nodes = [pixels, *hidden, target]
    structure = graph(
        nodes=nodes,
        edges=[Edge(source=a, target=b.slot("in")) for a, b in zip(nodes, nodes[1:])],
        task_map=TaskMap(x=pixels, y=target),
        inference=InferenceSGD(
            eta_infer=config.eta_infer, infer_steps=config.infer_steps
        ),
    )
    return structure, tuple(node.name for node in (*hidden, target))


def read_model(method, state):
    if method == "jku":
        return benchmark._bind_jku_patterns(state.params, state.memory), None
    return state.params, benchmark._buffers(state.memory)


def energy_programs(structure, layers):
    settle, _ = benchmark.inference_functions(structure)

    @jax.jit
    def measure(params, state):
        rows = []
        for name in layers:
            info = structure.nodes[name].node_info
            inputs = scale_inputs(
                gather_inputs(info, structure, state), info.scaling_config
            )
            node_params = params.nodes[name]
            refreshed = info.node_class.forward(
                node_params, inputs, state.nodes[name], info
            )
            pc = jnp.mean(Linear.energy(node_params, inputs, refreshed, None, info))
            total = jnp.mean(refreshed.energy)
            rows.append(jnp.stack((pc, total - pc, total)))
        values = jnp.stack(rows)
        return jnp.concatenate((values, values.sum(axis=0, keepdims=True)))

    @jax.jit
    def trace(params, batch, key, buffers):
        clamps = {"pixels": batch["x"], "class": batch["y"]}
        initial = initialize_graph_state(
            structure,
            batch["x"].shape[0],
            key,
            clamps,
            params=params,
            node_buffers=buffers,
        )
        solver = structure.config["inference"]

        def advance(state, _):
            state = type(solver).inference_step(
                params, state, clamps, structure, solver.config
            )
            return state, measure(params, state)

        _, trajectory = jax.lax.scan(
            advance, initial, None, length=solver.config["infer_steps"]
        )
        return jnp.concatenate((measure(params, initial)[None], trajectory))

    return settle, measure, trace


def initialize_fit(method, structure, layers, config, seed, backbone):
    key = jax.random.PRNGKey(seed)
    if method == "fabricpc":
        params = initialize_params(structure, key)
        optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
        return FitState(params, optimizer.init(params), {}), optimizer, {}

    memory, writes = {}, {}
    for index, layer in enumerate(layers[:-1], 1):
        if method == "storkey":
            memory[layer], writes[layer] = benchmark.initialize_storkey_memory(
                config,
                structure,
                jax.random.fold_in(key, index),
                layer=layer,
            )
        else:
            memory[layer], writes[layer] = benchmark.initialize_jku_memory(
                backbone.prototypes[layer],
                config,
                structure,
                layer=layer,
            )
    return FitState(backbone.params, None, memory), None, writes


def batch_function(method, structure, optimizer, writes, settle, measure):
    if method == "fabricpc":
        train_step = make_train_step(structure, optimizer)

        @jax.jit
        def backbone_step(state, batch, key):
            params, opt_state, _, settled = train_step(
                state.params, state.optimizer, batch, key
            )
            return state._replace(params=params, optimizer=opt_state), measure(
                state.params, settled
            )

        return backbone_step

    @jax.jit
    def memory_step(state, batch, key):
        params, buffers = read_model(method, state)
        settled = settle(params, batch, key, buffers)
        memory = {
            layer: write(state.memory[layer], state.params, settled)
            for layer, write in writes.items()
        }
        return state._replace(memory=memory), measure(params, settled)

    return memory_step


def finite_energy(values, label):
    result = np.asarray(values, dtype=np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError(f"Nonfinite energy in {label}.")
    return result


def probe_energy(method, state, probe, batch_size, seed, inspect):
    params, buffers = read_model(method, state)
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 6)
    total = None
    for index, indices in enumerate(
        benchmark._batches(np.arange(len(probe[0])), batch_size)
    ):
        batch = benchmark._device_batch(probe, indices)
        measured = finite_energy(
            inspect(params, batch, jax.random.fold_in(key, index), buffers),
            f"{method} fixed probe",
        ) * len(indices)
        total = measured if total is None else total + measured
    return total / len(probe[0])


def save_progress(path, state, train_history, probe_history, seconds):
    leaves = {
        f"state{index}": np.asarray(leaf)
        for index, leaf in enumerate(jax.tree_util.tree_leaves(state))
    }
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        np.savez(
            staged,
            **leaves,
            train=np.asarray(train_history),
            probe=np.asarray(probe_history),
            seconds=np.asarray(seconds),
        )
        staged.replace(path)


def restore_progress(path, template):
    leaves, tree = jax.tree_util.tree_flatten(template)
    with np.load(path, allow_pickle=False) as saved:
        restored = [saved[f"state{i}"] for i in range(len(leaves))]
        if any(
            a.shape != b.shape or a.dtype != b.dtype
            for a, b in zip(restored, leaves, strict=True)
        ):
            raise ValueError(f"Checkpoint parameter layout differs in {path}.")
        train = list(saved["train"])
        probe = list(saved["probe"])
        if len(probe) != len(train) + 1:
            raise ValueError(f"Incomplete epoch history in {path}.")
        state = tree.unflatten([jnp.asarray(value) for value in restored])
        return state, train, probe, float(saved["seconds"])


def fit_depth(method, config, widths, datasets, probe, seed, output, backbone=None):
    train = datasets["train"]
    structure, layers = depth_graph(
        method, config, widths, train[0].shape[1], train[1].shape[1]
    )
    settle, measure, trace = energy_programs(structure, layers)
    state, optimizer, writes = initialize_fit(
        method, structure, layers, config, seed, backbone
    )
    train_step = batch_function(method, structure, optimizer, writes, settle, measure)
    epochs = (
        config.pretrain_epochs if method == "fabricpc" else config.adaptation_epochs
    )
    path = output / f"{method}_checkpoint.npz"

    def settled_energy(params, batch, key, buffers):
        return measure(params, settle(params, batch, key, buffers))

    if path.is_file():
        state, train_history, probe_history, seconds = restore_progress(path, state)
        print(f"{method} | restored epoch {len(train_history)}/{epochs}", flush=True)
    else:
        print(f"{method} | measuring initialized model", flush=True)
        train_history = []
        probe_history = [
            probe_energy(
                method,
                state,
                probe,
                config.batch_size,
                seed,
                settled_energy,
            )
        ]
        seconds = 0.0

    for epoch in range(len(train_history) + 1, epochs + 1):
        started = perf_counter()
        aggregate = np.zeros((len(layers) + 1, len(COMPONENTS)))
        print(f"{method} | epoch {epoch}/{epochs} started", flush=True)
        for index, count, batch, key in benchmark._adaptation_batches(
            train, config, seed, epoch
        ):
            state, measured = train_step(state, batch, key)
            aggregate += count * finite_energy(
                measured, f"{method} epoch {epoch} batch {index + 1}"
            )
            if index == 0 or (index + 1) % 250 == 0:
                print(
                    f"{method} | epoch {epoch}/{epochs} | batch {index + 1}", flush=True
                )

        train_history.append(aggregate / len(train[0]))
        fixed_probe = probe_energy(
            method,
            state,
            probe,
            config.batch_size,
            seed,
            settled_energy,
        )
        probe_history.append(fixed_probe)
        seconds += perf_counter() - started
        save_progress(path, state, train_history, probe_history, seconds)
        print(
            f"{method} | epoch {epoch}/{epochs} | probe PC {fixed_probe[-1, 0]:.6g}"
            f" | probe total {fixed_probe[-1, 2]:.6g}",
            flush=True,
        )

    if backbone is not None:
        fingerprint = benchmark._fingerprint(jax.tree_util.tree_leaves(state.params))
        if fingerprint != backbone.fingerprint:
            raise RuntimeError(
                f"The frozen backbone changed during {method} adaptation."
            )

    params, _ = read_model(method, state)
    scores = {}
    for split in ("validation", "test"):
        result = benchmark.evaluate_memory(
            params, structure, state.memory, datasets[split], seed
        )
        for metric in ("accuracy", "cross_entropy"):
            value = float(result[metric])
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite {method} {split} {metric}.")
            name = "accuracy_pct" if metric == "accuracy" else metric
            scores[f"{split}_{name}"] = 100 * value if metric == "accuracy" else value

    within_inference = probe_energy(
        method, state, probe, config.batch_size, seed, trace
    )
    scheduled_writes = (
        epochs * math.ceil(len(train[0]) / config.batch_size) * len(state.memory)
    )
    accepted_writes = sum(int(memory.version) for memory in state.memory.values())
    scores["rejected_memory_writes"] = scheduled_writes - accepted_writes
    return (
        state.params,
        layers,
        np.asarray(train_history),
        np.asarray(probe_history),
        within_inference,
        scores,
        seconds,
    )


def shared_backbone(params, train, config, widths, seed):
    structure, layers = depth_graph(
        "fabricpc", config, widths, train[0].shape[1], train[1].shape[1]
    )
    settle, _ = benchmark.inference_functions(structure)
    indices = benchmark._select_per_class(
        train[1],
        config.prototypes_per_class,
        np.random.SeedSequence([seed, 3]),
    )
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 8)
    settled = settle(params, benchmark._device_batch(train, indices), key, None)
    prototypes = {layer: settled.nodes[layer].z_latent for layer in layers[:-1]}
    return benchmark.FrozenSeed(
        params, benchmark._fingerprint(jax.tree_util.tree_leaves(params)), prototypes
    )


def component_values(values):
    return {
        f"{name}_energy": float(value)
        for name, value in zip(COMPONENTS, values, strict=True)
    }


def run_experiment(output, config, settings, widths, datasets, probe, seed):
    epoch_rows, inference_rows, final_rows, stability_rows, summaries = (
        [],
        [],
        [],
        [],
        [],
    )
    backbone = None
    for method in METHODS:
        method_config = benchmark.memory_config(config, settings[method])
        params, layers, training, probes, trace, scores, seconds = fit_depth(
            method,
            method_config,
            widths,
            datasets,
            probe,
            seed,
            output,
            backbone,
        )
        if method == "fabricpc":
            backbone = shared_backbone(params, datasets["train"], config, widths, seed)
        identity = {"method": method, "seed": seed}
        names = (*layers, "graph")
        for phase, history, first in (("training", training, 1), ("probe", probes, 0)):
            for epoch, values in enumerate(history, first):
                for layer, row in zip(names, values, strict=True):
                    epoch_rows.append(
                        {
                            **identity,
                            "phase": phase,
                            "epoch": epoch,
                            "layer": layer,
                            **component_values(row),
                        }
                    )
        for step, values in enumerate(trace):
            for layer, row in zip(names, values, strict=True):
                inference_rows.append(
                    {
                        **identity,
                        "inference_step": step,
                        "layer": layer,
                        **component_values(row),
                    }
                )

        cumulative = np.cumsum(probes[-1][:-1], axis=0)
        class_width = datasets["train"][1].shape[1]
        for index, (layer, width) in enumerate(
            zip(layers, (*widths, class_width), strict=True), 1
        ):
            final_rows.append(
                {
                    **identity,
                    "layer": layer,
                    "layer_index": index,
                    "width": width,
                    **component_values(probes[-1, index - 1]),
                    **{
                        f"cumulative_{key}": value
                        for key, value in component_values(
                            cumulative[index - 1]
                        ).items()
                    },
                }
            )

        for layer_index, layer in enumerate(names):
            for component_index, component in enumerate(COMPONENTS):
                status = benchmark.stabilization(
                    probes[1:, layer_index, component_index], config
                )
                stability_rows.append(
                    {
                        **identity,
                        "layer": layer,
                        "component": component,
                        "status": status["status"],
                        "window_epochs": status["window_epochs"],
                        "relative_window_drift": status.get("relative_window_drift"),
                        "relative_fluctuation": status.get("relative_fluctuation"),
                    }
                )

        summaries.append(
            {
                **identity,
                "hidden_layers": len(widths),
                "epochs": len(training),
                **{
                    f"final_train_{key}": value
                    for key, value in component_values(training[-1, -1]).items()
                },
                **{
                    f"final_probe_{key}": value
                    for key, value in component_values(probes[-1, -1]).items()
                },
                "inference_start_probe_total_energy": float(trace[0, -1, 2]),
                "inference_end_probe_total_energy": float(trace[-1, -1, 2]),
                **scores,
                "training_and_probe_seconds": seconds,
            }
        )
        print(
            f"{method} | test {scores['test_accuracy_pct']:.2f}% | complete", flush=True
        )

    for filename, rows in (
        ("depth16_energy_by_epoch.csv", epoch_rows),
        ("depth16_inference_energy.csv", inference_rows),
        ("depth16_final_layer_energy.csv", final_rows),
        ("depth16_epoch_stability.csv", stability_rows),
        ("depth16_summary.csv", summaries),
    ):
        save_csv(output / filename, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        required=True,
        type=Path,
        help="Completed two-layer benchmark run.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("HOPFIELD_DATA_DIR", "data/fashion_mnist")),
    )
    parser.add_argument("--output-dir", type=Path, help="Defaults to RUN_ROOT/depth16.")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    device = jax.local_devices()[0]
    if args.require_gpu and device.platform not in {"gpu", "cuda", "rocm"}:
        parser.error(f"GPU requested, but JAX selected {device}.")

    source = json.loads((args.run_root / "benchmark" / "manifest.json").read_text())
    if source["dataset"] != "Fashion-MNIST" or source["config"]["smoke"]:
        parser.error("Use the completed Fashion-MNIST benchmark run.")
    config = benchmark.BenchmarkConfig(**source["config"])
    seeds, settings = reference_settings(args.run_root, config)
    seed = seeds["fabricpc"]
    widths = (config.hidden_widths[0],) + (config.hidden_widths[1],) * (
        HIDDEN_DEPTH - 1
    )
    datasets = read_datasets(args.data_dir)
    indices = np.sort(benchmark._select_per_class(datasets["test"][1], 100, 2026))
    probe = tuple(values[indices] for values in datasets["test"])
    fingerprints = {
        name: benchmark._fingerprint(data)
        for name, data in {**datasets, "probe": probe}.items()
    }
    for split in ("train", "validation", "probe"):
        if fingerprints[split] != source[f"{split}_sha256"]:
            raise ValueError(
                f"The reconstructed {split} split differs from the saved benchmark."
            )

    output = args.output_dir or args.run_root / "depth16"
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol": 1,
        "dataset": source["dataset"],
        "seeds": seeds,
        "hidden_widths": widths,
        "config": asdict(config),
        "method_settings": settings,
        "data_sha256": fingerprints,
        "jax_version": jax.__version__,
        "device": device.device_kind,
        "update_targets": {
            "fabricpc": "backbone",
            "storkey": "memory",
            "jku": "memory",
        },
    }
    identity = json.loads(json.dumps(identity))
    path = output / "depth16_manifest.json"
    with (output / ".depth16.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"A depth experiment is already running in {output}."
            ) from error
        if path.is_file():
            if json.loads(path.read_text()) != identity:
                raise ValueError(
                    f"Settings differ from the saved depth experiment in {output}. Use a fresh output directory."
                )
        else:
            _write_json(path, identity)
        print(
            f"16-hidden-layer Fashion-MNIST | seed {seed} | {device} | output {output}",
            flush=True,
        )
        print(
            f"Hidden widths: {list(widths)} | memory settings: {settings}", flush=True
        )
        run_experiment(output, config, settings, widths, datasets, probe, seed)


if __name__ == "__main__":
    main()
