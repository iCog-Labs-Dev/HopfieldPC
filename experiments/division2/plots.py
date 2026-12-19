"""Plot stored scalar trajectories without rerunning training."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.latent_convergence_checkpointed import settling

from .probe import FIELDS

COLORS = ["#1267a5", "#d56019", "#00836b"]
NAMES = {
    "vanilla": "Vanilla",
    "storkey": "Storkey",
    "fixed": "Fixed",
    "ema": "EMA",
    "momentum": "Momentum",
    "kalman": "Kalman",
    "hybrid": "Hybrid",
    "jku": "JKU",
}
TOL = 1e-5


def curves(folder, data, title, budget, kind):
    labels = {
        "relative": ["Hidden 1", "Hidden 2", "Hidden 3"],
        "gap": ["Hidden 1", "Hidden 2", "Hidden 3"],
        "update": ["Hidden 1", "Hidden 2", "Hidden 3"],
        "distance": ["Hidden 1", "Hidden 2", "Hidden 3"],
        "prediction": ["H1 prediction", "H2 prediction", "H3 prediction", "H3 recall"],
        "gradients": ["PC incl. feedback", "Memory (weighted)", "Total"],
        "alignment": ["Cosine of PC and memory gradients"],
    }[kind]
    heading = {
        "relative": "Fraction of initial distance remaining • stable endpoints only",
        "gap": "State displacement between trained and energy-OFF trajectories",
        "update": "Size of each latent update",
        "distance": "Distance to each layer’s own final state",
        "prediction": "Distance from z to the current prediction and recall",
        "gradients": "Hidden 3 gradient magnitudes at the same latent state",
        "alignment": "Hidden 3 gradient alignment",
    }[kind]
    cols = min(4, len(data))
    rows = (len(data) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(max(9, 4 * cols + 1), 3 * rows + 2.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    colors = COLORS + ["#7645a4"]
    handles = [Line2D([], [], color=c, label=l) for c, l in zip(colors, labels)]
    if kind in ("distance", "relative", "update"):
        handles.extend(
            [
                Line2D([], [], color="black", ls=l, label=n)
                for l, n in [("-", "Trained setting"), ("--", "Energy OFF")]
            ]
        )
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (m, (v, unresolved, relative)) in zip(axes.flat, data.items()):
        ax.set_visible(True)
        ax.set_title(NAMES[m], loc="left", weight="bold")
        ax.grid(alpha=0.15)
        ax.axvline(budget, color="#55667a", ls=":", lw=1)

        def draw(y, c, ls="-", ax=ax):
            ax.plot(np.ma.masked_less_equal(y, 0), color=colors[c], ls=ls, lw=1.7)

        if kind == "alignment":
            if np.any(v[0, 2, 5]):
                ax.plot(v[0, 2, 7], color=colors[0])
            else:
                ax.text(
                    0.5, 0.5, "No memory gradient", ha="center", transform=ax.transAxes
                )
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_ylim(-1.05, 1.05)
        else:
            ax.set_yscale("log")
            for h in range(3):
                if kind in ("distance", "relative", "update"):
                    values = (
                        relative
                        if kind == "relative"
                        else v[:, :, 0 if kind == "update" else 1]
                    )
                    draw(values[0, h], h)
                    if np.any(v[0, 2, 5]):
                        draw(values[1, h], h, "--")
                elif kind == "gap":
                    draw(v[0, h, 3], h)
                elif kind == "gradients":
                    draw(v[0, 2, 4 + h], h, "--" if h == 2 else "-")
                else:
                    draw(v[0, h, 2], h)
            if kind == "gap" and not np.any(v[0, :, 3]):
                ax.text(
                    0.5,
                    0.5,
                    "Identical trajectories",
                    ha="center",
                    transform=ax.transAxes,
                )
            if kind == "update":
                ax.axhline(TOL, color="gray", lw=0.8)
            if kind == "prediction" and m not in ("vanilla", "storkey"):
                draw(v[0, 2, 8], 3, "--")
            if kind in ("distance", "relative", "update"):
                if kind == "relative":
                    ax.axhline(0.05, color="#596876", lw=0.8, ls="-.")
                ax.text(
                    0.98,
                    0.94,
                    f"H3 unresolved {unresolved:.0%}",
                    transform=ax.transAxes,
                    va="top",
                    ha="right",
                    fontsize=9,
                )
    if kind == "relative":
        axes.flat[0].set_yscale("symlog", linthresh=0.01)
        axes.flat[0].set_ylim(bottom=0)
        axes.flat[0].set_yticks(
            [0, 0.01, 0.05, 0.1, 1], ["0", "1%", "5%", "10%", "100%"]
        )
    fig.suptitle(heading + "\n" + title, fontsize=14, y=0.985)
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.92 / fig.get_figheight()),
        frameon=False,
    )
    fig.supylabel(
        "Cosine"
        if kind == "alignment"
        else ("Fraction remaining" if kind == "relative" else "RMS per coordinate"),
        fontsize=11,
    )
    fig.supxlabel(
        "Inference step before update   •   Dotted line marks training budget",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.025, 0.045, 1, 1 - 1.03 / fig.get_figheight()))
    fig.savefig(folder / f"{kind}.png", dpi=145)
    plt.close(fig)


def relative_distance(x):
    # Retain matched pairs only when both late references pass a stability
    # check on this layer. z_T itself is excluded from the time series.
    dist = x[:, :, :, 1]
    stable = np.all(x[:, :, :, 0, -10:] < TOL, axis=-1)
    usable = np.all(stable & (dist[..., 0] > 0), axis=1, keepdims=True)
    relative = np.divide(
        dist, dist[..., :1], out=np.full_like(dist, np.nan), where=usable[..., None]
    )
    # Index 0 is z_0. A value of T would only reflect the forced endpoint.
    times = np.max(
        np.where(relative >= 0.05, np.arange(1, x.shape[-1] + 1), 0), axis=-1
    )
    return relative, np.where(usable & (times < x.shape[-1]), times, -1)


def report(args, dataset, jobs):
    from . import stem

    base = args.out / dataset
    dest = base / ("report_" + args.experiment)
    dest.mkdir(parents=True, exist_ok=True)
    groups = {}
    summary = {}
    by_epoch = {}
    with (
        (dest / "epochs.csv").open("w", newline="") as f,
        (dest / "accuracy.csv").open("w", newline="") as af,
    ):
        w, aw = csv.writer(f), csv.writer(af)
        w.writerow(
            [
                "model",
                "scale",
                "budget",
                "seed",
                "epoch",
                "layer",
                "trained_step",
                "off_step",
                "saved",
                "gap_at_budget",
                "distance_at_budget",
                "prediction_error_before_final_update",
                "trained_95_step",
                "off_95_step",
                "pc_rms",
                "memory_rms",
                "cosine",
                "effective_strength",
                "energy",
                "target_energy",
            ]
        )
        aw.writerow(
            [
                "model",
                "scale",
                "budget",
                "seed",
                "sigma",
                "trained_pct",
                "off_pct",
                "delta_pp",
            ]
        )
        for m, s, b in jobs:
            means, rates, scores, relative = [], [], [], []
            changes = []
            for seed in args.seeds:
                path = base / f"{stem(m, s, b)}-seed{seed}.npz"
                with np.load(path) as a:
                    cfg = json.loads(str(a["signature"]))
                    if any(
                        cfg[k] != getattr(args, k)
                        for k in ("epochs", "horizon", "batches")
                    ):
                        raise ValueError(f"Use matching run options for {path}")
                    assert tuple(a["fields"]) == FIELDS
                    x = a["traces"]
                    acc = a["accuracy"]
                    energy = a["energy"]
                    for sigma, (u, v) in zip(a["noise"], acc.T):
                        aw.writerow([m, s, b, seed, sigma, u, v, u - v])
                t = settling(x[:, :, :, 0], TOL)
                changes.append(t[:, 1] - t[:, 0])
                rel, t95 = relative_distance(x)
                relative.append(rel)
                rates.append(np.mean(t[:, 0, 2] > args.horizon))
                mean = x.mean(axis=0)
                valid = (x[:, :, :, 4] > 0) & (x[:, :, :, 5] > 0)
                mean[:, :, 7] = np.where(valid, x[:, :, :, 7], 0).sum(0) / np.maximum(
                    valid.sum(0), 1
                )
                means.append(mean)
                scores.append([*t[:, 0].mean(axis=0), acc[0, 0], acc[0, -1]])
                for e in range(len(x)):
                    for h in range(3):
                        on, off = t[e, :, h]
                        r = x[e, 0, h]
                        pc, mem = r[4:6, b - 1]
                        # State z_b is stored as the pre-update state at index b.
                        gap = r[3, b] if b < args.horizon else ""
                        w.writerow(
                            [
                                m,
                                s,
                                b,
                                seed,
                                e + 1,
                                h + 1,
                                on if on <= args.horizon else "",
                                off if off <= args.horizon else "",
                                off - on if max(on, off) <= args.horizon else "",
                                gap,
                                r[1, b] if b < args.horizon else "",
                                r[2, b - 1],
                                *(q if q >= 0 else "" for q in t95[e, :, h]),
                                pc,
                                mem,
                                r[7, b - 1] if pc * mem else "",
                                r[9, 0],
                                *energy[e],
                            ]
                        )
            rel = np.concatenate(relative)
            counts = np.isfinite(rel).sum(axis=0)
            avg = np.divide(
                np.nansum(rel, axis=0),
                counts,
                out=np.full_like(rel[0], np.nan),
                where=counts > 0,
            )
            groups.setdefault((s, b), {})[m] = (
                np.mean(means, axis=0),
                np.mean(rates),
                avg,
            )
            summary[m, s, b] = np.array(scores)
            by_epoch[m, s, b] = np.mean(changes, axis=0)
    name = {"fashion": "Fashion-MNIST", "cifar10": "CIFAR-10"}.get(dataset, dataset)
    label = f"{name}  /  Epochs {args.epochs}  /  Seeds {len(args.seeds)}"
    if args.batches:
        label += f"  /  Preview, batch cap {args.batches}"
    for (s, b), data in groups.items():
        if "vanilla" in groups.get((1.0, b), {}):
            data = {"vanilla": groups[1.0, b]["vanilla"], **data}
        folder = dest / f"x{s:g}_steps{b}"
        folder.mkdir(exist_ok=True)
        if args.epochs > 1:
            fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
            for h, ax in enumerate(axes):
                ax.axhline(0, color="gray", lw=0.7)
                for m in data:
                    vals = by_epoch[m, 1.0 if m == "vanilla" else s, b]
                    ax.plot(np.arange(1, args.epochs + 1), vals[:, h], label=NAMES[m])
                ax.set_title(f"Hidden {h + 1}")
                ax.set_xlabel("Epoch")
                ax.grid(alpha=0.2)
            axes[0].set_ylabel("Steps saved by memory energy")
            fig.legend(
                *axes[0].get_legend_handles_labels(),
                ncol=len(data),
                loc="lower center",
                frameon=False,
            )
            fig.suptitle(
                f"{label}  /  ×{s:g} strength  /  {b} steps\nMean OFF minus trained settling steps. Unresolved traces count as horizon + 1."
            )
            fig.tight_layout(rect=(0, 0.09, 1, 0.9))
            fig.savefig(folder / "epochs.png", dpi=145)
            plt.close(fig)
        for kind in (
            "distance",
            "relative",
            "prediction",
            "gradients",
            "alignment",
            "update",
            "gap",
        ):
            curves(folder, data, f"{label}  /  ×{s:g} strength  /  {b} steps", b, kind)
    for letter in ("A", "B"):
        if args.experiment in (letter, "both"):
            sweep(dest, summary, letter, label)


def sweep(dest, summary, letter, label):
    strength = letter == "A"
    levels = [0.0, 0.5, 1.0, 2.0] if strength else [10, 20, 40]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, (m, name) in enumerate(NAMES.items()):
        keys = [
            (m, 1.0 if m == "vanilla" else s, 20) if strength else (m, 1.0, s)
            for s in levels
        ]
        if not all(k in summary for k in keys):
            continue
        points = np.array([summary[k] for k in keys])
        for j, ax in enumerate(axes.flat[:5]):
            color = plt.get_cmap("tab10")(i)
            ax.plot(levels, points[:, :, j].mean(1), "o-", color=color, label=name)
            ax.scatter(
                np.repeat(levels, points.shape[1]),
                points[:, :, j].ravel(),
                s=9,
                color=color,
                alpha=0.35,
            )
    for ax, title in zip(
        axes.flat,
        [
            "H1 settling step",
            "H2 settling step",
            "H3 settling step",
            "Clean accuracy (%)",
            "Accuracy at σ = 1.5 (%)",
        ],
    ):
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.set_xticks(levels)
        ax.set_xlabel("Memory strength multiplier" if strength else "Inference budget")
    axes[1, 2].axis("off")
    axes[1, 2].legend(
        *axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False
    )
    fig.suptitle(
        f"Experiment {letter}  /  {label}\nLines show means, dots show seeds. Unresolved traces count as horizon + 1."
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(dest / f"{letter}_sweep.png", dpi=145)
    plt.close(fig)
