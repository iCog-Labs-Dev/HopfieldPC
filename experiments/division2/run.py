"""Run from the repository root with python -m experiments.division2.run."""

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.division2"

import jax
import jax.numpy as jnp
import numpy as np

from fabricpc.training import trainer
from fabricpc.utils.data.dataloader import NoisyTestLoader
from fabricpc.utils.experiment_checkpoint import EpochCheckpoint
from scripts.latent_convergence_checkpointed import DATA, METHODS, initialize_run

from . import stem
from .probe import FIELDS, graphs, make_probe

SCALES = (1.0, 0.0, 0.5, 2.0)
BUDGETS = (20, 10, 40)
NOISE = (0.0, 0.25, 0.5, 1.0, 1.5)


def plan(experiment, methods):
    for budget in BUDGETS if experiment != "A" else (20,):
        for scale in SCALES if budget == 20 and experiment != "B" else (1.0,):
            for method in methods:
                if method != "vanilla" or scale == 1:
                    yield method, scale, budget


def classifier(graph):
    # Same free-target inference and z_mu readout as trainer.evaluate.
    # Reuse one compilation across the five noise levels.
    @jax.jit
    def correct(params, batch, key, buffers):
        clamps = trainer.build_clamps(batch, graph, clamp_target=False)
        state = trainer.initialize_graph_state(
            graph,
            trainer.batch_size_of(batch, graph),
            key,
            clamps=clamps,
            params=params,
            node_buffers=buffers,
        )
        final = trainer.run_inference(params, state, clamps, graph)
        labels = jnp.argmax(batch["y"], -1)
        return jnp.sum(jnp.argmax(final.nodes["output"].z_mu, -1) == labels)

    return correct


def scores(test, classifiers, params, key, buffers, limit):
    result = []
    for sigma in NOISE:
        counts = [0] * len(classifiers)
        size = 0
        for i, raw in enumerate(
            islice(NoisyTestLoader(test, noise_std=sigma, seed=123), limit or None)
        ):
            batch = trainer.convert_batch(raw)
            for j, fn in enumerate(classifiers):
                counts[j] += fn(params, batch, jax.random.fold_in(key, i), buffers)
            size += len(batch["y"])
        result.append([100 * int(n) / size for n in counts])
    return np.array(result).T


def experiment(args, dataset, method, scale, budget, test):
    loader, dim = DATA[dataset]
    folder = args.out / dataset
    on, off = graphs(dim, method, scale, budget)
    probe = make_probe(on, off, method, scale, args.horizon)
    classifiers = [classifier(on)] if on is off else [classifier(on), classifier(off)]
    step = None
    for seed in args.seeds:
        name = f"{stem(method, scale, budget)}-seed{seed}"
        file = folder / f"{name}.npz"
        settings = {
            "version": 1,
            "dataset": dataset,
            "model": method,
            "scale": scale,
            "budget": budget,
            "seed": seed,
            "horizon": args.horizon,
            "batches": args.batches,
        }
        signature = json.dumps(dict(settings, epochs=args.epochs), sort_keys=True)
        if file.exists():
            with np.load(file) as saved:
                if str(saved["signature"]) == signature:
                    print(f"{dataset} {name} already evaluated", flush=True)
                    continue
        print(f"{dataset} {name}", flush=True)
        cp = EpochCheckpoint(folder / "checkpoints" / f"{name}.npz", settings)
        train = loader(
            "train", batch_size=200, tensor_format="flat", shuffle=True, seed=42 + seed
        )
        params, key, policy, bank, buffers, opt = initialize_run(on, method, seed)
        # Keep epochs extensible by storing the energy pair with each trace.
        params, state, bank = cp.restore(
            (params, opt.init(params), bank), args.epochs, train, traces=True
        )
        if step is None:
            step = trainer._make_step(
                on,
                opt,
                algorithm="pc",
                with_state=False,
                donate=False,
                bank_policy=policy,
            )
        for epoch in range(len(cp.history), args.epochs):
            epoch_key = jax.random.fold_in(key, epoch)
            metrics = []
            for i, raw in enumerate(islice(train, args.batches or None)):
                batch = trainer.convert_batch(raw)
                rng = jax.random.fold_in(epoch_key, i)
                if i == 0:
                    buf = buffers if bank is None else {"h3": bank.node_buffers()}
                    trace = np.asarray(probe(params, batch, rng, buf))
                params, state, values, *extra = step(
                    params, state, batch, rng, node_buffers=buffers, bank_state=bank
                )
                if extra:
                    (bank,) = extra
                metrics.append((values["energy"], values["target_energy"]))
            record = np.concatenate([trace.ravel(), np.asarray(metrics).mean(axis=0)])
            if not np.isfinite(record).all():
                raise FloatingPointError(
                    f"{name} epoch {epoch + 1} has nonfinite values"
                )
            cp.history.append(record)
            cp.save((params, state, bank), args.epochs, traces=True)
        buf = buffers if bank is None else {"h3": bank.node_buffers()}
        eval_key = jax.random.split(jax.random.PRNGKey(seed), 3)[2]
        accuracy = scores(test, classifiers, params, eval_key, buf, args.batches)
        history = np.stack(cp.history)
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                signature=signature,
                fields=FIELDS,
                noise=NOISE,
                accuracy=accuracy[[0, -1]],
                energy=history[:, -2:],
                traces=history[:, :-2].reshape(
                    args.epochs, 2, 3, len(FIELDS), args.horizon
                ),
            )
        tmp.replace(file)
        print(f"{name} clean accuracy {accuracy[0, 0]:.2f}%", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=["A", "B", "both"], default="both")
    p.add_argument("--datasets", nargs="+", choices=DATA, default=list(DATA))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument(
        "--batches", type=int, default=0, help="Smoke test cap for both train and test"
    )
    p.add_argument("--out", type=Path, default=Path("outputs/division2"))
    p.add_argument("--plots-only", action="store_true")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if (
        args.horizon < 40
        or args.epochs < 1
        or args.batches < 0
        or len(set(args.seeds)) != len(args.seeds)
    ):
        p.error(
            "Choose a horizon >=40, positive epochs, nonnegative batch cap and distinct seeds"
        )
    jobs = list(plan(args.experiment, args.methods))
    print(
        f"{len(jobs) * len(args.datasets) * len(args.seeds)} training runs before resume"
    )
    if args.plan:
        return
    from .plots import report

    for dataset in args.datasets:
        if not args.plots_only:
            test = DATA[dataset][0](
                "test", batch_size=200, tensor_format="flat", shuffle=False
            )
            for job in jobs:
                experiment(args, dataset, *job, test)
                jax.clear_caches()
        report(args, dataset, jobs)


if __name__ == "__main__":
    main()
