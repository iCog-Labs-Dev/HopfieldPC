"""Controlled ablations and validation-only tuning of frozen memory methods."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, replace
from itertools import product

import jax
import numpy as np

from .fabricpc_tuning import _rank, _write_json
from .frozen_energy import (
    ARMS,
    EXPERIMENT_ARMS,
    _adaptation_batches,
    _buffers,
    _fingerprint,
    _initialize_layer_memories,
    _validate_data,
    build_graph,
    evaluate_memory,
    inference_functions,
    memory_config,
)

EXPERIMENTS = ("standard", "controlled", "tuned")
READ_RANGES = {
    "beta": (0.5, 1.0, 2.0, 4.0),
    "memory_strength": (0.05, 0.125, 0.25, 0.5),
}
KALMAN_RANGES = {
    "process_noise": (0.01, 0.05, 0.25, 1.0),
    "noise_floor": (0.1, 0.3, 1.0),
}
MOMENTUM_RANGE = {"gamma": (0.0, 0.25, 0.5, 0.75, 0.9)}
MEMORY_RANGES = {
    "ema": {**READ_RANGES, "ema_alpha": (0.05, 0.1, 0.25, 0.5, 1.0)},
    "momentum": {**READ_RANGES, **MOMENTUM_RANGE},
    "kalman": {**READ_RANGES, **KALMAN_RANGES},
    "hybrid": {**READ_RANGES, **MOMENTUM_RANGE, **KALMAN_RANGES},
    "storkey": {
        "memory_strength": READ_RANGES["memory_strength"],
        "storkey_learning_rate": (0.0001, 0.0003, 0.001, 0.003),
        "storkey_weight_decay": (0.0, 0.01, 0.1),
    },
}
CONTROLLED_SETTINGS = {
    "ema": {"ema_alpha": 1.0},
}


def experiment_arms(experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment {experiment!r}. Choose from {EXPERIMENTS}."
        )
    return ARMS if experiment == "standard" else EXPERIMENT_ARMS


def prepare_experiment(prepared, experiment):
    """Give each experiment a results directory while retaining the same seed weights."""
    experiment_arms(experiment)
    if experiment == "standard":
        return prepared
    output = prepared.output_dir / experiment
    (output / "methods").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((prepared.output_dir / "manifest.json").read_text())
    manifest["experiment"] = experiment
    _write_json(output / "manifest.json", manifest)
    return replace(prepared, output_dir=output)


def _candidate_settings(config, arm, count):
    ranges = MEMORY_RANGES[arm]
    baseline = {field: getattr(config, field) for field in ranges}
    candidates = [baseline]
    # Cover each value around the reference before sampling joint settings.
    for field, values in ranges.items():
        for value in values:
            trial = {**baseline, field: value}
            if trial not in candidates:
                candidates.append(trial)
    combinations = list(product(*ranges.values()))
    for index in np.random.default_rng(112).permutation(len(combinations)):
        candidate = dict(zip(ranges, combinations[index], strict=True))
        if candidate not in candidates:
            candidates.append(candidate)
        if len(candidates) >= count:
            break
    # In smoke mode test a different write rule or optimizer value as well.
    return [candidates[0], candidates[-1]] if count == 2 else candidates[:count]


def _schedule(config):
    if config.smoke:
        return 2, [dict(name="smoke", epochs=1, seeds=list(config.seeds), keep=1)]
    budget = config.adaptation_epochs
    return 20, [
        dict(
            name="screen", epochs=min(3, budget), seeds=list(config.seeds[:1]), keep=5
        ),
        dict(
            name="shortlist",
            epochs=min(8, budget),
            seeds=list(config.seeds[:2]),
            keep=2,
        ),
        dict(name="final", epochs=budget, seeds=list(config.seeds), keep=1),
    ]


def _validation_trial(prepared, arm, settings, seed, epochs, validation):
    frozen = prepared.frozen[seed]
    config = memory_config(prepared.config, settings)
    x, y = prepared.train_data
    structure = build_graph(x.shape[1], y.shape[1], config, arm=arm, frozen=True)
    settle, _ = inference_functions(structure)
    memory, update = _initialize_layer_memories(
        arm,
        frozen.prototypes,
        config,
        structure,
        jax.random.fold_in(jax.random.PRNGKey(seed), 4),
        None,
    )
    for epoch in range(1, epochs + 1):
        for _, _, batch, key in _adaptation_batches(
            prepared.train_data, config, seed, epoch
        ):
            settled = settle(frozen.params, batch, key, _buffers(memory))
            memory = update(memory, frozen.params, settled)
    scores = evaluate_memory(frozen.params, structure, memory, validation, seed)
    accuracy, loss = scores["accuracy"], scores["cross_entropy"]
    if not 0 <= accuracy <= 1 or not math.isfinite(loss):
        return {"status": "invalid", "accuracy": None, "cross_entropy": None}
    return {"status": "ok", "accuracy": accuracy, "cross_entropy": loss}


def tune_memory_method(prepared, arm, validation_data):
    """Tune a single memory method using paired seeds and read-only validation."""
    if arm not in MEMORY_RANGES:
        raise ValueError(f"{arm!r} is a control and has no memory tuning study.")
    _validate_data(validation_data)
    count, schedule = _schedule(prepared.config)
    candidates = _candidate_settings(prepared.config, arm, count)
    output = prepared.output_dir / "memory_tuning" / arm
    cache = output / "trial_cache"
    cache.mkdir(parents=True, exist_ok=True)
    identity = json.loads(
        json.dumps(
            {
                "protocol": 1,
                "arm": arm,
                "config": asdict(prepared.config),
                "checkpoints": {
                    str(seed): frozen.fingerprint
                    for seed, frozen in prepared.frozen.items()
                },
                "train_sha256": _fingerprint(prepared.train_data),
                "validation_sha256": _fingerprint(validation_data),
                "schedule": schedule,
                "candidates": candidates,
            }
        )
    )
    identity_path = cache / "study.json"
    if identity_path.is_file():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError(
                f"Saved tuning for {arm} has different inputs or settings."
            )
    else:
        _write_json(identity_path, identity)

    summary_path = output / "summary.json"
    if summary_path.is_file():
        prepared.progress(f"Reusing validation tuning for {arm}")
        return json.loads(summary_path.read_text())

    active = list(range(len(candidates)))
    all_trials, results = [], []
    for stage in schedule:
        measurements = {}
        for candidate in active:
            trials = []
            for seed in stage["seeds"]:
                cache_path = cache / f"{stage['name']}-{candidate}-{seed}.json"
                if cache_path.is_file():
                    trial = json.loads(cache_path.read_text())
                else:
                    trial = _validation_trial(
                        prepared,
                        arm,
                        candidates[candidate],
                        seed,
                        stage["epochs"],
                        validation_data,
                    )
                    _write_json(cache_path, trial)
                trials.append(trial)
                all_trials.append(
                    dict(
                        method=arm,
                        stage=stage["name"],
                        candidate=candidate,
                        seed=seed,
                        epochs=stage["epochs"],
                        **candidates[candidate],
                        **trial,
                    )
                )
                score = (
                    "invalid"
                    if trial["accuracy"] is None
                    else f"{trial['accuracy']:.2%}"
                )
                prepared.progress(
                    f"{arm} tuning | {stage['name']} | candidate {candidate + 1} | seed {seed} | validation {score}"
                )
            measurements[candidate] = trials
        ranking = _rank(active, measurements)
        if not ranking:
            raise RuntimeError(
                f"No finite {arm} trials finished the {stage['name']} stage."
            )
        results.append(
            {
                **stage,
                "evaluated": len(active),
                "ranking": [
                    {**row, "settings": candidates[row["candidate"]]} for row in ranking
                ],
            }
        )
        active = [row["candidate"] for row in ranking[: stage["keep"]]]
    with (output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_trials[0]))
        writer.writeheader()
        writer.writerows(all_trials)
    summary = {
        "method": arm,
        "ranges": MEMORY_RANGES[arm],
        "candidates": candidates,
        "stages": results,
        "best": results[-1]["ranking"][0],
    }
    _write_json(summary_path, summary)
    return summary


def factorial_accuracy(rows):
    """Return paired momentum, gain, and interaction contrasts by seed."""
    scores = {(int(row["seed"]), row["method"]): float(row["accuracy"]) for row in rows}
    comparisons = []
    for seed in sorted({seed for seed, _ in scores}):
        ema, momentum, kalman, hybrid = (
            scores[seed, method] for method in ("ema", "momentum", "kalman", "hybrid")
        )
        comparisons.append(
            {
                "seed": seed,
                "momentum_without_kalman": momentum - ema,
                "momentum_with_kalman": hybrid - kalman,
                "kalman_without_momentum": kalman - ema,
                "kalman_with_momentum": hybrid - momentum,
                "interaction": (hybrid - kalman) - (momentum - ema),
            }
        )
    return comparisons
