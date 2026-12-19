"""Run with python -m scripts.latent_convergence_checkpointed [--epochs 30 --seeds 0 1 2].

Probe the first training batch of each epoch before its update. Replay with
only the extra energy removed. The replay never updates weights or banks.
Settling means layer RMS update stays below tol through the observed horizon.
The RMS is over examples and units. Each model uses its own trained weights
for both traces, so steps saved measure the immediate effect of memory energy.
This does not measure accuracy or wall time. A blank step in the CSV means
the trace did not settle within the probe horizon.

For a short preview use --batches 20 --out outputs/latent_preview.
Rerun with the same --out to resume. Use a new directory for fresh runs.
The .npy arrays retain per-step measurements in the axis order in report().
"""
import argparse
import csv
import sys
from pathlib import Path

# Direct execution puts scripts/ ahead of the checkout on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

from fabricpc.utils.experiment_checkpoint import EpochCheckpoint
from fabricpc.training import trainer
from fabricpc.nodes.base import NodeBase
from fabricpc.utils.data.dataloader import Cifar10Loader, FashionMnistLoader
from fabricpc.nodes import HopfieldLinear, StorkeyHopfield, JKUHopfieldLinear
from fabricpc.core.types import GraphParams
from fabricpc.hopfield import (
    prepare_hopfield_bank,
    HopfieldEMAConfig, initialize_hopfield_ema,
    HopfieldMomentumConfig, initialize_hopfield_momentum,
    HopfieldKalmanConfig, initialize_hopfield_kalman,
    HopfieldHybridConfig, initialize_hopfield_hybrid,
)

from fabricpc.nodes import Linear, IdentityNode
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.core.activations import SigmoidActivation, SoftmaxActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.initializers import XavierInitializer


noise = dict(process_noise=0.25, noise_floor=1.0)
policies = {
    "ema": (HopfieldEMAConfig("h3", alpha=0.1), initialize_hopfield_ema),
    "momentum": (HopfieldMomentumConfig("h3", gamma=0.5), initialize_hopfield_momentum),
    "kalman": (HopfieldKalmanConfig("h3", **noise), initialize_hopfield_kalman),
    "hybrid": (HopfieldHybridConfig("h3", gamma=0.5, **noise), initialize_hopfield_hybrid),
}

DATA = {"fashion": (FashionMnistLoader, 784), "cifar10": (Cifar10Loader, 3072)}
METHODS = ["vanilla", "storkey", "fixed", *policies, "jku"]
LAYERS = ("h1", "h2", "h3")


class StorkeyPCOnly(StorkeyHopfield):
    # Keep the learned blend in predict(), removing only the energy bonus.
    energy = staticmethod(NodeBase.energy)


def build(dim, method, off=False, *, strength=0.1, budget=20, storkey=StorkeyHopfield):
    def dense(name, width, cls=Linear, **kwargs):
        return cls(name=name, shape=(width,), activation=SigmoidActivation(),
                   weight_init=XavierInitializer(), **kwargs)

    x = IdentityNode(shape=(dim,), name="pixels")
    y = Linear(name="output", shape=(10,), activation=SoftmaxActivation(),
               energy=CrossEntropyEnergy(), weight_init=XavierInitializer())
    strength = 0.0 if off else strength
    if method == "storkey":
        cls = StorkeyPCOnly if off else storkey
        last = cls(name="h3", shape=(128,))
    elif method == "vanilla":
        last = dense("h3", 128)
    elif method == "jku":
        last = dense("h3", 128, JKUHopfieldLinear, num_patterns=64,
                     retrieval_steps=1, beta=1., hopfield_strength=strength)
    else:
        last = dense("h3", 128, HopfieldLinear, beta=1., hopfield_strength=strength)
    nodes = [x, dense("h1", 256), dense("h2", 128), last, y]
    return graph(nodes=nodes, edges=[Edge(source=a, target=b.slot("in"))
                 for a, b in zip(nodes, nodes[1:])], task_map=TaskMap(x=x, y=y),
                 inference=InferenceSGD(eta_infer=.05, infer_steps=budget))


def make_probe(net, control, steps):
    @jax.jit
    def probe(params, batch, key, buffers):
        clamps = trainer.build_clamps(batch, net, clamp_target=True)
        start = trainer.initialize_graph_state(
            net, trainer.batch_size_of(batch, net), key, clamps=clamps,
            params=params, node_buffers=buffers)

        def trace(g):
            solver = g.config["inference"]

            def advance(state, _):
                new = solver.inference_step(params, state, clamps, g, solver.config)
                return new, tuple(new.nodes[k].z_latent for k in LAYERS)

            initial = solver.begin_segment(params, start, clamps, g)
            _, zs = jax.lax.scan(advance, initial, None, length=steps)
            return [jnp.concatenate([initial.nodes[k].z_latent[None], z])
                    for k, z in zip(LAYERS, zs)]

        def rms(z):
            return jnp.sqrt(jnp.mean(z**2, axis=(1, 2)))

        on = trace(net)
        off = trace(control) if control else on
        return jnp.stack([jnp.stack([rms(jnp.diff(a, axis=0)), rms(jnp.diff(b, axis=0)),
                                    rms(a[1:] - b[1:])]) for a, b in zip(on, off)])
    return probe


def initialize_run(net, method, seed):
    """Common initialization for the original experiment and both ablations."""
    master = jax.random.PRNGKey(seed)
    init, key, _ = jax.random.split(master, 3)
    params = initialize_params(net, init)
    patterns = .5 + .1 * jax.random.normal(jax.random.fold_in(master, 100), (64, 128))
    policy = bank = buffers = None
    if method in policies:
        policy, initialize = policies[method]
        bank = initialize(patterns, **({"initial_uncertainty": 1.} if method in ("hybrid", "kalman") else {}))
    elif method == "fixed":
        buffers = {"h3": prepare_hopfield_bank(patterns)}
    elif method == "jku":
        params = GraphParams(nodes={**params.nodes, "h3": JKUHopfieldLinear.with_patterns(params.nodes["h3"], patterns)})
    opt = optax.adamw(.001, weight_decay=.1)
    return params, key, policy, bank, buffers, opt


def run(dataset, method, seed, args):
    loader, dim = DATA[dataset]
    batches = loader("train", batch_size=200, tensor_format="flat", shuffle=True, seed=42+seed)
    net = build(dim, method)
    probe = make_probe(net, None if method == "vanilla" else build(dim, method, True), args.steps)
    params, key, policy, bank, buffers, opt = initialize_run(net, method, seed)
    checkpoint = EpochCheckpoint(
        args.out / "checkpoints" / f"{dataset}-{method}-seed{seed}.npz",
        dict(version=1, dataset=dataset, method=method, seed=seed,
             steps=args.steps, batches=args.batches))
    params, state, bank = checkpoint.restore(
        (params, opt.init(params), bank), args.epochs, batches, traces=True)
    yield from checkpoint.history
    step = trainer._make_step(net, opt, algorithm="pc", with_state=False,
                              donate=False, bank_policy=policy)
    for epoch in range(len(checkpoint.history), args.epochs):
        for i, raw in enumerate(batches):
            batch = trainer.convert_batch(raw)
            rng = jax.random.fold_in(jax.random.fold_in(key, epoch), i)
            if i == 0:
                buf = buffers if bank is None else {"h3": bank.node_buffers()}
                values = np.asarray(probe(params, batch, rng, buf))
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite trace: {dataset} {method} {epoch}")
            params, state, _, *extra = step(params, state, batch, rng,
                                             node_buffers=buffers, bank_state=bank)
            if extra:
                bank, = extra
            if args.batches and i + 1 >= args.batches:
                break
        checkpoint.history.append(values)
        checkpoint.save((params, state, bank), args.epochs, traces=True)
        yield values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATA, default=list(DATA))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batches", type=int, default=0, help="Cap batches per epoch (0 means full)")
    parser.add_argument("--steps", type=int, default=400, help="Probe only. Training always uses 20.")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--out", type=Path, default=Path("outputs/latent"))
    args = parser.parse_args()
    if args.steps < 20 or args.batches < 0 or args.epochs < 1 or not 0 < args.tol < np.inf:
        parser.error("Need >=20 steps, >=0 batches, positive epochs and finite positive tolerance")
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        results = []
        for method in METHODS:
            print(dataset, method, flush=True)
            traces = np.array([list(run(dataset, method, seed, args)) for seed in args.seeds])
            results.append(traces)
        data = np.array(results)
        np.save(args.out / f"{dataset}.npy", data)
        report(dataset, data, args)


def settling(updates, tol):
    """Return first sustained step, or horizon + 1 when unresolved."""
    return 1 + np.max(np.where(updates >= tol, np.arange(1, updates.shape[-1]+1), 0), axis=-1)


def report(dataset, data, args):
    # Axes: method, seed, epoch, layer, metric (on/off/gap), inference step.
    times = settling(data[..., :2, :], args.tol)
    with (args.out / f"{dataset}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "seed", "epoch", "layer", "on_step", "off_step",
                         "steps_saved", "gap_rms_at_20", "tol", "horizon", "batch_cap"])
        for i, s, e, h in np.ndindex(times.shape[:-1]):
            on, off = times[i, s, e, h]
            saved = off-on if max(on, off) <= args.steps else ""
            writer.writerow([METHODS[i], args.seeds[s], e+1, LAYERS[h],
                             on if on <= args.steps else "", off if off <= args.steps else "",
                             saved, data[i,s,e,h,2,19], args.tol, args.steps, args.batches])

    name = "Fashion-MNIST" if dataset == "fashion" else "CIFAR-10"
    scope = f"{args.batches} batches per epoch" if args.batches else "full epochs"
    caption = f"{name}   /   {args.epochs} epochs   /   {scope}   /   {len(args.seeds)} seed(s)"
    steps = np.arange(1, args.steps+1)
    colors = ["#344054", "#c2410c", "#0369a1", "#0d9488", "#8b5cf6", "#be185d", "#a16207", "#2563eb"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey="row")
    for h, title in enumerate(["Hidden 1 • 256", "Hidden 2 • 128", "Hidden 3 • 128 / memory"]):
        axes[0,h].set_title(title, pad=12)
        for row, label in enumerate(["RMS update · original", "RMS update · energy off", "RMS state gap · on vs off"]):
            ax = axes[row,h]
            if h == 0:
                ax.set_ylabel(label)
            if row == 2:
                ax.set_xlabel("Inference step")
            else:
                ax.axhline(args.tol, color="gray", ls=":")
            ax.axvline(20, color="gray", ls="--")
            ax.grid(alpha=.18)
            for i, method in enumerate(METHODS):
                if row == 2 and i == 0:
                    continue
                curve = data[i,:,:,h,row].mean(axis=(0,1))
                ax.semilogy(steps, np.ma.masked_less_equal(curve, 0), color=colors[i],
                            label=method.upper(), lw=1.7, ls=["-", "--", "-.", ":"][i%4])
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=8, loc="upper center",
               bbox_to_anchor=(.5,.945), frameon=False)
    fig.suptitle(caption, fontsize=16)
    fig.text(.5,.015,"Mean across first batches of each epoch and seeds. Dashed vertical = training limit. Dotted horizontal = settling tolerance. Zero gaps omitted.", ha="center")
    fig.tight_layout(rect=(0,.04,1,.90))
    fig.savefig(args.out / f"{dataset}_traces.png", dpi=150)
    plt.close(fig)

    # Capped means keep unresolved probes visible without claiming convergence.
    means = times.mean(axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(max(15, args.epochs*1.6), 6))
    limit = max(1, np.abs(means[...,1]-means[...,0]).max())
    for h, ax in enumerate(axes):
        saved = means[:,:,h,1] - means[:,:,h,0]
        ax.imshow(saved, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(args.epochs), range(1,args.epochs+1))
        ax.set_yticks(range(len(METHODS)), [m.upper() for m in METHODS])
        ax.set_title(f"Hidden {h+1}")
        ax.set_xlabel("Training epoch")
        for i, e in np.ndindex(saved.shape):
            pair = means[i,e,h]
            marker = "*" if np.any(times[i,:,e,h] > args.steps) else ""
            ax.text(e, i, f"{pair[0]:.1f} / {pair[1]:.1f}{marker}", ha="center", va="center",
                    color="white" if abs(saved[i,e]) > .55*limit else "black", fontsize=9)
    fig.suptitle(caption + f"\nMean settling step, ON / OFF    •    Blue = faster with memory energy    •    Red = slower", fontsize=14)
    fig.text(.5,.025,f"RMS update below {args.tol:g} through step {args.steps}.   * At least one unresolved probe, counted as {args.steps+1}.   Vanilla uses the same trace twice.", ha="center")
    fig.tight_layout(rect=(0,.06,1,.9))
    fig.savefig(args.out / f"{dataset}_settling.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
