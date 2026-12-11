"""Run the existing Fashion-MNIST sensitivity protocols for JKU Hopfield.

Copy this file into the HopfieldPC checkout on the GPU server. Use the
original run folder, which contains the frozen checkpoints and tuning CSV.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import struct
from dataclasses import asdict, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.hopfield.benchmarks import frozen_energy as benchmark
from fabricpc.hopfield.benchmarks.fabricpc_tuning import _write_json
from fabricpc.nodes import JKUHopfieldLinear

BETAS = (0.5, 2.0, 10.0, 20.0)
NOISE_LEVELS = (0.0, 0.1, 0.3, 0.5, 0.8)
RETRIEVAL_STEPS = (1, 2, 3)
SPLITS = ("validation", "test")
FILE_HASHES = {
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
}


def read_idx(directory, filename, header_format, expected_header):
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Set --data-dir to the Fashion-MNIST cache."
        )
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != FILE_HASHES[filename]:
        raise ValueError(f"SHA-256 mismatch for {path}.")
    payload = gzip.decompress(compressed)
    if struct.unpack_from(header_format, payload) != expected_header:
        raise ValueError(f"Unexpected IDX header in {path}.")
    return np.frombuffer(payload, np.uint8, offset=struct.calcsize(header_format))


def read_split(directory, prefix, count):
    images = read_idx(
        directory, f"{prefix}-images-idx3-ubyte.gz", ">IIII", (2051, count, 28, 28)
    ).reshape(count, 784)
    labels = read_idx(directory, f"{prefix}-labels-idx1-ubyte.gz", ">II", (2049, count))
    return images, labels


def read_datasets(directory):
    train_images, train_labels = read_split(directory, "train", 60_000)
    test_images, test_labels = read_split(directory, "t10k", 10_000)
    rng = np.random.default_rng(2025)
    validation = np.sort(
        np.concatenate(
            [
                rng.choice(
                    np.flatnonzero(train_labels == label), size=600, replace=False
                )
                for label in range(10)
            ]
        )
    )
    train = np.ones(len(train_labels), dtype=bool)
    train[validation] = False
    one_hot = np.eye(10, dtype=np.float32)
    return {
        name: (images.astype(np.float32) / np.float32(255), one_hot[labels])
        for name, images, labels in (
            ("train", train_images[train], train_labels[train]),
            ("validation", train_images[validation], train_labels[validation]),
            ("test", test_images, test_labels),
        )
    }


def validation_selected_seed(run_root, manifest, seeds):
    directory = run_root / "fabricpc_tuning"
    tuning = json.loads((directory / "tuning_summary.json").read_text())
    if tuning["best"] != manifest["tuning_winner"]:
        raise ValueError(
            "The saved FabricPC tuning winner and checkpoint manifest disagree."
        )
    with (directory / "tuning_trials.csv").open(newline="", encoding="utf-8") as stream:
        rows = {
            int(row["seed"]): (float(row["accuracy"]), float(row["cross_entropy"]))
            for row in csv.DictReader(stream)
            if row["status"] == "ok"
            and row["stage"] == tuning["stages"][-1]["name"]
            and int(row["candidate"]) == tuning["best"]["candidate"]
        }
    if rows.keys() != set(seeds):
        raise ValueError(
            "The winning FabricPC configuration needs a result for every seed."
        )
    return min(rows, key=lambda seed: (-rows[seed][0], rows[seed][1], seed))


def load_frozen(checkpoint_dir, fingerprint, config, train, seed):
    width, classes = train[0].shape[1], train[1].shape[1]
    backbone = benchmark.build_graph(width, classes, config)
    names, tree = benchmark._checkpoint_layout(backbone)
    path = checkpoint_dir / f"frozen_seed_{seed}.npz"
    params = benchmark._read_checkpoint(path, names, tree, fingerprint)
    indices = benchmark._select_per_class(
        train[1], config.prototypes_per_class, np.random.SeedSequence([seed, 3])
    )
    settle, _ = benchmark.inference_functions(backbone)
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 8)
    initial = settle(params, benchmark._device_batch(train, indices), key, None)
    prototypes = jax.block_until_ready(
        {layer: initial.nodes[layer].z_latent for layer in config.memory_layers}
    )
    return benchmark.FrozenSeed(params, fingerprint, prototypes)


def train_patterns(config, structure, frozen, data, seed):
    settle, _ = benchmark.inference_functions(structure)
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 4)
    memory, update = benchmark._initialize_layer_memories(
        "jku", frozen.prototypes, config, structure, key, None
    )
    for epoch in range(1, config.adaptation_epochs + 1):
        for _, _, batch, batch_key in benchmark._adaptation_batches(
            data, config, seed, epoch
        ):
            params = benchmark._bind_jku_patterns(frozen.params, memory)
            state = settle(params, batch, batch_key, None)
            memory = update(memory, frozen.params, state)
        jax.block_until_ready(memory)
        print(
            f"beta={config.beta:g} | training epoch {epoch}/{config.adaptation_epochs}",
            flush=True,
        )

    if (
        benchmark._fingerprint(jax.tree_util.tree_leaves(frozen.params))
        != frozen.fingerprint
    ):
        raise RuntimeError("Frozen weights or biases changed during JKU adaptation.")
    return {layer: snapshot.patterns for layer, snapshot in memory.items()}


def attach_patterns(params, patterns):
    nodes = params.nodes.copy()
    for layer, table in patterns.items():
        nodes[layer] = JKUHopfieldLinear.with_patterns(nodes[layer], table)
    return params._replace(nodes=nodes)


def evaluate(params, structure, datasets, seed, label):
    metrics = {}
    for split in SPLITS:
        scores = benchmark.evaluate_memory(params, structure, {}, datasets[split], seed)
        accuracy = float(scores["accuracy"])
        loss = float(scores["cross_entropy"])
        if not 0 <= accuracy <= 1 or not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {split} metrics for {label}.")
        metrics[f"{split}_accuracy_pct"] = 100 * accuracy
        metrics[f"{split}_cross_entropy"] = loss
    print(
        f"{label} | validation {metrics['validation_accuracy_pct']:.2f}%"
        f" | test {metrics['test_accuracy_pct']:.2f}%",
        flush=True,
    )
    return metrics


def comparison_row(seed, condition, scores, reference):
    row = {"method": "jku", "seed": seed, **condition, **scores}
    for split in SPLITS:
        key = f"{split}_accuracy_pct"
        row[f"{split}_delta_pp"] = scores[key] - reference[key]
    return row


def save_csv(path, rows):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)
    print(f"Wrote {path}", flush=True)


def run_studies(study, output, config, frozen, datasets, seed):
    train = datasets["train"]
    width, classes = train[0].shape[1], train[1].shape[1]
    clean_beta = config.beta

    @cache
    def graph_for(beta, reads):
        case_config = replace(config, beta=beta)
        if reads == 1:
            return benchmark.build_graph(
                width, classes, case_config, arm="jku", frozen=True
            )
        hidden = benchmark.build_hidden_nodes(
            case_config,
            partial(
                JKUHopfieldLinear,
                num_patterns=classes * config.prototypes_per_class,
                hopfield_strength=config.memory_strength,
                retrieval_steps=reads,
                beta=beta,
            ),
        )
        return benchmark.build_graph(width, classes, case_config, frozen=True, **hidden)

    @cache
    def adapted_params(beta):
        path = output / f"jku_bank_beta_{beta:g}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) != set(frozen.prototypes):
                    raise ValueError(f"Lookup-table layer names differ in {path}.")
                patterns = {}
                for layer, initial in frozen.prototypes.items():
                    table = saved[layer]
                    if (
                        table.shape != initial.shape
                        or table.dtype != initial.dtype
                        or not np.isfinite(table).all()
                    ):
                        raise ValueError(f"Invalid lookup table for {layer} in {path}.")
                    patterns[layer] = jnp.asarray(table)
            print(f"Reusing {path.name}", flush=True)
        else:
            patterns = train_patterns(
                replace(config, beta=beta), graph_for(beta, 1), frozen, train, seed
            )
            with TemporaryDirectory(dir=output) as directory:
                staged = Path(directory) / path.name
                np.savez(staged, **patterns)
                staged.replace(path)
            print(f"Saved {path.name}", flush=True)
        return attach_patterns(frozen.params, patterns)

    @cache
    def clean_scores(beta, reads):
        return evaluate(
            adapted_params(beta),
            graph_for(beta, reads),
            datasets,
            seed,
            f"beta={beta:g} | reads={reads} | clean",
        )

    reference = clean_scores(clean_beta, 1)
    if study in ("all", "beta"):
        rows = [
            comparison_row(
                seed,
                {"beta": beta, "reference_beta": clean_beta},
                clean_scores(beta, 1),
                reference,
            )
            for beta in BETAS
        ]
        save_csv(output / "jku_beta_sweep.csv", rows)

    if study in ("all", "noise"):
        directions = {
            split: np.random.default_rng(
                np.random.SeedSequence([seed, 701, index])
            ).standard_normal(datasets[split][0].shape, dtype=np.float32)
            for index, split in enumerate(SPLITS)
        }
        rows = []
        for sigma in NOISE_LEVELS:
            scores = reference
            if sigma:
                noisy = {
                    split: (
                        np.clip(
                            datasets[split][0] + np.float32(sigma) * directions[split],
                            0,
                            1,
                        ),
                        datasets[split][1],
                    )
                    for split in SPLITS
                }
                scores = evaluate(
                    adapted_params(clean_beta),
                    graph_for(clean_beta, 1),
                    noisy,
                    seed,
                    f"sigma={sigma:g}",
                )
            rows.append(
                comparison_row(
                    seed, {"sigma": sigma, "beta": clean_beta}, scores, reference
                )
            )
        save_csv(output / "jku_gaussian_noise.csv", rows)

    if study in ("all", "retrieval"):
        rows = [
            comparison_row(
                seed,
                {
                    "retrieval_steps": reads,
                    "inference_steps": config.infer_steps,
                    "beta": clean_beta,
                },
                clean_scores(clean_beta, reads),
                reference,
            )
            for reads in RETRIEVAL_STEPS
        ]
        save_csv(output / "jku_retrieval_steps.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Completed Fashion-MNIST run folder.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("HOPFIELD_DATA_DIR", "data/fashion_mnist")),
        help="Directory with the original four compressed Fashion-MNIST IDX files.",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Default: RUN_ROOT/jku_sweeps/seed_N."
    )
    parser.add_argument(
        "--seed", type=int, help="Default: seed selected by FabricPC validation."
    )
    parser.add_argument(
        "--study", choices=("all", "beta", "noise", "retrieval"), default="all"
    )
    parser.add_argument(
        "--require-gpu", action="store_true", help="Stop if JAX has selected a CPU."
    )
    args = parser.parse_args()

    device = jax.local_devices()[0]
    if args.require_gpu and device.platform not in {"gpu", "cuda", "rocm"}:
        parser.error(f"GPU requested. JAX selected {device}.")

    checkpoint_dir = args.run_root / "benchmark"
    manifest = json.loads((checkpoint_dir / "manifest.json").read_text())
    config = benchmark.BenchmarkConfig(**manifest["config"])
    if manifest["dataset"] != "Fashion-MNIST":
        parser.error("The checkpoint manifest must be for Fashion-MNIST.")
    seed = args.seed
    if seed is None:
        seed = validation_selected_seed(args.run_root, manifest, config.seeds)
    fingerprint = manifest["checkpoints"].get(str(seed))
    if fingerprint is None:
        parser.error(f"No saved FabricPC checkpoint for seed {seed}.")

    output = args.output_dir or args.run_root / "jku_sweeps" / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".jku_run.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another JKU sweep is writing to {output}.") from error

        datasets = read_datasets(args.data_dir)
        fingerprints = {
            name: benchmark._fingerprint(data) for name, data in datasets.items()
        }
        for split in ("train", "validation"):
            if fingerprints[split] != manifest.get(f"{split}_sha256"):
                raise ValueError(
                    f"The reconstructed {split} split differs from the saved run."
                )
        identity = {
            "protocol": 1,
            "seed": seed,
            "checkpoint_sha256": fingerprint,
            "config": asdict(config),
            "data_sha256": fingerprints,
        }
        identity = json.loads(json.dumps(identity))
        identity_path = output / "jku_sweep_manifest.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError(
                    f"Saved JKU sweep settings differ in {output}. Choose a fresh output directory."
                )
        else:
            _write_json(identity_path, identity)

        print(f"JKU | seed {seed} | {device} | results: {output}", flush=True)
        frozen = load_frozen(
            checkpoint_dir, fingerprint, config, datasets["train"], seed
        )
        run_studies(args.study, output, config, frozen, datasets, seed)


if __name__ == "__main__":
    main()
