import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1]
models = ["Vanilla", "Storkey", "Fixed", "EMA", "Momentum", "Kalman", "Hybrid", "JKU"]
ds = ["Fashion-MNIST", "CIFAR-10"]
x = np.stack([np.load(out / "measurements" / f"{d}.npy") for d in ("fashion", "cifar10")])
assert np.isfinite(x).all() and x.shape == (2, 8, 3, 30, 3, 3, 400)


def times(tol):
    return 1 + np.max(np.where(x[..., :2, :] >= tol, np.arange(1, 401), 0), axis=-1)


t = times(1e-5)


def gain(t):
    return t[..., 1] - t[..., 0]


g = gain(t)


for i, d in enumerate(("fashion", "cifar10")):
    rows = list(csv.DictReader(io.StringIO((out / "measurements" / f"{d}.csv").read_text())))
    assert len(rows) == 2160
    for r in rows:
        k = (
            i,
            [m.lower() for m in models].index(r["model"]),
            int(r["seed"]),
            int(r["epoch"]) - 1,
            int(r["layer"][1]) - 1,
        )
        assert list(t[k]) == [int(r[p] or 401) for p in ("on_step", "off_step")]
with (out / "tables" / "paired.csv").open("w", newline="") as file:
    w = csv.writer(file, lineterminator="\n")
    w.writerow(
        [
            "dataset",
            "model",
            "layer",
            "tolerance",
            "mean_ON_capped",
            "mean_OFF_capped",
            "steps_saved",
            "percent_saved",
            "seed_SD",
            "seed0",
            "seed1",
            "seed2",
            "unresolved_ON_of_90",
            "unresolved_OFF_of_90",
            "mean_gap_step20",
        ]
    )
    for tol in [1e-5, 3e-5, 1e-4]:
        a = times(tol)
        for i, j, h in np.ndindex(2, 8, 3):
            b = a[i, j, :, :, h]
            r = gain(b).mean(1)
            on, off = b.mean((0, 1))
            w.writerow(
                [
                    ds[i],
                    models[j],
                    h + 1,
                    tol,
                    on,
                    off,
                    r.mean(),
                    100 * r.mean() / off,
                    r.std(ddof=1),
                    *r,
                    *np.sum(b > 400, (0, 1)),
                    x[i, j, :, :, h, 2, 19].mean(),
                ]
            )
fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
for i, ax in enumerate(axes):
    v = g[i].mean((1, 2))
    ax.imshow(v, cmap="RdBu", vmin=-80, vmax=80, aspect="auto")
    ax.set(
        xticks=range(3),
        xticklabels=["Hidden 1", "Hidden 2", "Hidden 3"],
        yticks=range(8),
        yticklabels=models,
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.set_title(ds[i], pad=14, weight="bold")
    for j, h in np.ndindex(8, 3):
        val = v[j, h]
        mark = "*" if (t[i, j, :, :, h] > 400).any() else ""
        ax.text(
            h,
            j,
            (f"{val:+.1f}" if val else "0") + mark,
            ha="center",
            va="center",
            color="white" if abs(val) > 46 else "#112238",
            weight="bold",
        )
fig.suptitle("Inference steps saved by memory energy", fontsize=18, weight="bold")
fig.text(
    0.5,
    0.90,
    "Blue means faster settling with memory. Red means slower. Vanilla is the zero reference.",
    ha="center",
)
fig.subplots_adjust(top=0.74, bottom=0.12, wspace=0.39, left=0.12, right=0.97)
fig.text(
    0.5,
    0.035,
    "Mean OFF − ON over 3 seeds × 30 epochs.  * At least one trace did not settle by step 400 and was scored as 401.",
    ha="center",
    fontsize=10,
)
fig.savefig(out / "figures" / "layers.png", dpi=170)
fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey=True)
for i, h in np.ndindex(2, 3):
    ax = axes[i, h]
    ax.axhline(0, color="gray", lw=1)
    for j, m in enumerate(models[1:], 1):
        ax.plot(
            np.arange(3, 29),
            np.convolve(g[i, j, :, :, h].mean(0), np.ones(5) / 5, "valid"),
            label=m,
            color=[
                "",
                "#555555",
                "#0072b2",
                "#e69f00",
                "#009e73",
                "#cc79a7",
                "#56b4e9",
                "#ba3313",
            ][j],
        )
    if not i:
        ax.set_title(f"Hidden {h + 1}")
    if not h:
        ax.set_ylabel(ds[i] + "\nSteps saved")
    ax.grid(alpha=0.15)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="upper center",
    bbox_to_anchor=(0.5, 0.944),
    ncol=7,
    frameon=False,
)
fig.suptitle("How the effect changes during training", fontsize=17, weight="bold")
fig.tight_layout(rect=[0, 0.07, 1, 0.885])
fig.text(
    0.5,
    0.025,
    "Epoch  •  Centered 5-epoch mean across seeds  •  Positive values favor memory  •  Unresolved traces scored as 401",
    ha="center",
)
fig.savefig(out / "figures" / "epochs.png", dpi=170)

# The stored RMS updates are the only direct trajectory measurement in D1.
for i, name in enumerate(ds):
    fig, axes = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(15, 7))
    for j, ax in enumerate(axes.flat):
        for h, color in enumerate(["#1267a5", "#d56019", "#00836b"]):
            for arm, ls in enumerate(["-", "--"] if j else ["-"]):
                y = x[i, j, :, :, h, arm].mean((0, 1))
                ax.semilogy(
                    np.arange(1, 401),
                    np.ma.masked_less_equal(y, 0),
                    color=color,
                    ls=ls,
                    label=f"Hidden {h + 1}" if arm == 0 else None,
                )
        ax.set_title(models[j], loc="left", weight="bold")
        ax.axhline(1e-5, color="grey", lw=0.8, ls=":")
        ax.axvline(20, color="grey", lw=0.8, ls=":")
        ax.grid(alpha=0.15)
    fig.suptitle(
        f"{name}    /    How quickly do the latent updates shrink?",
        fontsize=17,
        weight="bold",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
    )
    fig.supylabel("Mean RMS update")
    fig.supxlabel(
        "Inference step   •   Solid lines show trained settings, dashed lines turn memory energy off. Dotted lines mark 20 steps and the settling threshold.",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.02, 0.045, 1, 0.89))
    fig.savefig(out / "figures" / f"{name}_updates.png", dpi=140)
    plt.close(fig)
