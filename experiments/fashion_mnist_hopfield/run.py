"""Run the Fashion-MNIST comparison of plain PC, EMA Hopfield, and Storkey.

Load balanced training subsets and the full test split, train each model on
the same minibatches per seed, and evaluate under matched pixel noise. Include
a frozen prototype-bank control and write per-seed metrics and paired summary
statistics as JSON. The model definitions live in pc.py, ema.py, and storkey.py.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
import optax
from scipy.stats import t

from fabricpc import setup_jax
from fabricpc.graph_initialization import initialize_params
from fabricpc.training import evaluate
from fabricpc.utils.data.dataloader import (
    FashionMnistLoader,
    FewShotLoader,
    NoisyTestLoader,
)

from . import ema, pc, storkey
from .ema import bank_diagnostics, initial_bank
from .pc import CLASS_COUNT, IMAGE_SIZE, INFER_RATE, INFER_STEPS, MEMORY_NODE, WIDTH

ARMS = ("plain", "frozen", "ema", "storkey")
CONTRASTS = (
    ("ema", "plain"),
    ("frozen", "plain"),
    ("ema", "frozen"),
    ("ema", "storkey"),
)
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.1


@dataclass(frozen=True)
class Settings:
    """Hold the data, training, memory, and backend settings for all trials."""

    shots_per_class: int = 500
    trials: int = 5
    seed_offset: int = 0
    epochs: int = 20
    batch_size: int = 64
    noise_levels: tuple[float, ...] = (0.0, 2.0)
    bank_capacity: int = 64
    hopfield_strength: float = 1.0
    storkey_strength: float = 2.0
    alpha: float = 0.25
    beta: float = 1.0
    backend: str = "auto"

    def validate(self):
        """Raise ValueError if the settings cannot form a valid comparison."""
        if not 1 <= self.shots_per_class <= 6000:
            raise ValueError("--shots-per-class must be between 1 and 6000.")
        if min(self.trials, self.epochs, self.batch_size) < 1:
            raise ValueError("--trials, --epochs, and --batch-size must be positive.")
        if self.seed_offset < 0 or self.seed_offset + self.trials > 2**32:
            raise ValueError("Trial seeds must fit in unsigned 32-bit integers.")
        if not 1 <= self.bank_capacity <= CLASS_COUNT * self.shots_per_class:
            raise ValueError("--bank-capacity must fit in the sampled training split.")
        unique_noise_levels = set(self.noise_levels)
        if not self.noise_levels or len(unique_noise_levels) < len(self.noise_levels):
            raise ValueError("--noise-levels must contain distinct values.")
        if any(not 0 <= n <= np.finfo(np.float32).max for n in self.noise_levels):
            raise ValueError("Noise levels must be nonnegative and fit in float32.")
        for name, value in (
            ("hopfield-strength", self.hopfield_strength),
            ("storkey-strength", self.storkey_strength),
            ("beta", self.beta),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"--{name} must be finite and positive.")
        ema.update_config(self.alpha)


def make_graph(arm, settings):
    """Build the architecture for a comparison arm with its configured strengths."""
    if arm in ("frozen", "ema"):
        return ema.make_graph(settings.hopfield_strength, settings.beta)
    if arm == "storkey":
        return storkey.make_graph(settings.storkey_strength)
    return pc.make_graph()


def train_loader(settings, seed):
    """Load a balanced, normalized training subset with reproducible shuffling."""
    train_seed = int(np.random.SeedSequence([seed, 0]).generate_state(1)[0])
    return FewShotLoader(
        dataset_name="fashion_mnist",
        split="train",
        k_per_class=settings.shots_per_class,
        batch_size=settings.batch_size,
        tensor_format="flat",
        shuffle=True,
        seed=train_seed,
        normalize_mean=0.2860,
        normalize_std=0.3530,
    )


def test_loader(base_loader, seed, noise):
    """Apply the same seeded pixel noise for every arm at a given noise level."""
    # Use the demo's seed derivation for its standard noise levels.
    noise_id = round(noise * 1_000_000)
    noise_seed = int(np.random.SeedSequence([seed, 1, noise_id]).generate_state(1)[0])
    return NoisyTestLoader(base_loader, noise_std=noise, seed=noise_seed)


def train_arm(arm, params, structure, loader, optimizer, settings, key, bank):
    """Train one arm and return its parameters and any prototype bank."""
    if arm in ("frozen", "ema"):
        return ema.train_with_bank(
            params,
            structure,
            loader,
            optimizer,
            settings.epochs,
            key,
            bank,
            adaptive=arm == "ema",
            alpha=settings.alpha,
        )
    result = pc.train_model(params, structure, loader, optimizer, settings.epochs, key)
    return result.params, None


def run_trial(settings, seed, structures, optimizer, base_test_loader):
    """Train and evaluate all arms for one seed with matched data and RNG keys."""
    key = jax.random.PRNGKey(seed)
    model_key, train_key, eval_key, bank_key = jax.random.split(key, 4)
    plain_loader = train_loader(settings, seed)
    plain_params = initialize_params(structures["plain"], model_key)
    bank = initial_bank(
        structures["plain"],
        plain_params,
        plain_loader.images,
        settings.bank_capacity,
        bank_key,
    )
    trial = {"seed": seed, "arms": {}}

    for arm in ARMS:
        structure = structures[arm]
        if arm == "plain":
            params, loader = plain_params, plain_loader
        else:
            params = initialize_params(structure, model_key)
            # A fresh loader starts the same shuffle sequence for each arm.
            loader = train_loader(settings, seed)
        params, final_bank = train_arm(
            arm, params, structure, loader, optimizer, settings, train_key, bank,
        )
        buffers = (
            None if final_bank is None else {MEMORY_NODE: final_bank.node_buffers()}
        )
        measurements = []
        for noise in settings.noise_levels:
            metrics = evaluate(
                params,
                structure,
                test_loader(base_test_loader, seed, noise),
                {},
                eval_key,
                algorithm="pc",
                node_buffers=buffers,
            )
            measurements.append(
                {
                    "noise_std": noise,
                    "accuracy": metrics["accuracy"],
                    "cross_entropy": metrics["cross_entropy"],
                }
            )
        arm_result = {"test_metrics": measurements}
        if final_bank is not None:
            arm_result["bank"] = bank_diagnostics(bank, final_bank)
        trial["arms"][arm] = arm_result
        scores = ", ".join(
            f"noise {m['noise_std']:g}: {m['accuracy']:.2%}" for m in measurements
        )
        print(f"Seed {seed}, {arm}: {scores}", flush=True)

    return trial


def summarize(trials, noise_levels):
    """Compute mean accuracies and paired 95% t intervals in percentage points."""
    summary = []
    for index, noise in enumerate(noise_levels):
        accuracies = {
            arm: 100 * np.array(
                [
                    trial["arms"][arm]["test_metrics"][index]["accuracy"]
                    for trial in trials
                ]
            )
            for arm in ARMS
        }
        contrasts = {}
        for left, right in CONTRASTS:
            delta = accuracies[left] - accuracies[right]
            mean = float(delta.mean())
            interval = None
            if len(delta) > 1:
                se = delta.std(ddof=1) / np.sqrt(len(delta))
                half_width = float(t.ppf(0.975, len(delta) - 1) * se)
                interval = [mean - half_width, mean + half_width]
            contrasts[f"{left}-{right}"] = {"mean_delta_pp": mean, "ci95_pp": interval}
        summary.append(
            {
                "noise_std": noise,
                "paired_trials": len(trials),
                "mean_accuracy_pct": {
                    arm: float(values.mean()) for arm, values in accuracies.items()
                },
                "contrasts": contrasts,
            }
        )
    return summary


def write_json(path, contents):
    """Write indented UTF-8 JSON, rejecting nonfinite metric values."""
    data = json.dumps(contents, indent=2, allow_nan=False)
    path.write_text(data + "\n", encoding="utf-8")


def run(settings, output_dir):
    """Load the test split, run paired trials, and save their results and metadata."""
    output_dir.mkdir(parents=True, exist_ok=False)
    base_test_loader = FashionMnistLoader(
        split="test",
        batch_size=settings.batch_size,
        tensor_format="flat",
        shuffle=False,
    )
    packages = (
        "fabricpc", "jax", "jaxlib", "numpy", "optax", "scipy", "tensorflow-datasets"
    )
    write_json(
        output_dir / "manifest.json",
        {
            "dataset": "fashion_mnist",
            "train_examples_per_trial": CLASS_COUNT * settings.shots_per_class,
            "test_examples": base_test_loader.num_examples,
            "settings": asdict(settings),
            "architecture": [IMAGE_SIZE, WIDTH, WIDTH, WIDTH, CLASS_COUNT],
            "memory_node": MEMORY_NODE,
            "inference": {"steps": INFER_STEPS, "learning_rate": INFER_RATE},
            "adamw": {"learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
            "python": platform.python_version(),
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()],
            "versions": {name: version(name) for name in packages},
        },
    )
    modern_graph = make_graph("ema", settings)
    structures = {
        "plain": make_graph("plain", settings),
        "frozen": modern_graph,
        "ema": modern_graph,
        "storkey": make_graph("storkey", settings),
    }
    optimizer = optax.adamw(LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    trials = []
    for seed in range(settings.seed_offset, settings.seed_offset + settings.trials):
        trial = run_trial(settings, seed, structures, optimizer, base_test_loader)
        write_json(output_dir / f"trial-{seed}.json", trial)
        trials.append(trial)
    write_json(output_dir / "summary.json", summarize(trials, settings.noise_levels))
    print(f"Results saved to {output_dir.resolve()}")


def main():
    """Parse and validate command-line settings, configure JAX, and start the run."""
    defaults = Settings()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    for name, description in (
        ("shots_per_class", "Training images per class"),
        ("trials", "Number of paired seeds"),
        ("seed_offset", "First trial seed"),
        ("epochs", "Training epochs per arm"),
        ("batch_size", "Training and test batch size"),
        ("bank_capacity", "Number of modern Hopfield prototypes"),
        ("hopfield_strength", "Modern Hopfield energy coupling"),
        ("storkey_strength", "Storkey node coupling"),
        ("alpha", "EMA update rate"),
        ("beta", "Modern Hopfield retrieval inverse temperature"),
    ):
        default = getattr(defaults, name)
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=type(default), default=default,
            help=description,
        )
    parser.add_argument(
        "--noise-levels", type=float, nargs="+", default=defaults.noise_levels,
        help="Test noise standard deviations in normalized pixel units",
    )
    parser.add_argument(
        "--backend", choices=("auto", "cpu", "cuda", "tpu"), default=defaults.backend,
        help="JAX backend",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/fashion_mnist_hopfield"),
        help="New directory for the manifest, trials, and summary",
    )
    args = vars(parser.parse_args())
    output_dir = args.pop("output_dir")
    args["noise_levels"] = tuple(args["noise_levels"])
    settings = Settings(**args)
    try:
        settings.validate()
    except ValueError as error:
        parser.error(str(error))
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")
    setup_jax(platform=None if settings.backend == "auto" else settings.backend)
    jax.config.update("jax_default_prng_impl", "threefry2x32")
    run(settings, output_dir)


if __name__ == "__main__":
    main()
