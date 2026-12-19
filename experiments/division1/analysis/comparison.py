import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1]
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
with (out / "tables" / "comparison.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "dataset",
            "method",
            "clean_SD_pp",
            "clean_pct",
            "noise_0.25",
            "noise_0.5",
            "noise_1",
            "noise_1.5",
            "off_clean",
            "off_0.25",
            "off_0.5",
            "off_1",
            "off_1.5",
            "H1_saved",
            "H2_saved",
            "H3_saved_capped",
            "H3_unresolved_ON",
            "H3_unresolved_OFF",
        ]
    )
    for i, d in enumerate(["Fashion-MNIST", "CIFAR-10"]):
        nb = json.loads(
            (
                out / "notebooks" / ("Checkpointed_" + d.replace("-", "") + ".ipynb")
            ).read_text()
        )
        s = "\n".join(
            "".join(o.get("text", []))
            for c in nb["cells"]
            for o in c.get("outputs", [])
        )
        sd = dict(re.findall(r"(\w+) PC +[\d,]+ parameters .*?± ([\d.]+)%", s))
        data = {}
        for line in s.splitlines():
            if " PC standard (%) [" in line:
                name = line.split()[0]
                data[name] = [
                    np.fromstring(line.split("[")[1].split("]")[0], sep=" "),
                    [""] * 5,
                ]
            if "OFF (%) [" in line:
                data[name][1] = np.fromstring(line.split("[")[1].split("]")[0], sep=" ")
        assert len(data) == 8
        with (out / "tables" / "paired.csv").open() as file:
            rows = list(csv.DictReader(file))
        stats = []
        for m, (acc, off) in data.items():
            r = [
                v
                for v in rows
                if v["dataset"] == d
                and v["model"] == m
                and float(v["tolerance"]) == 1e-5
            ]
            saves = [float(v["steps_saved"]) for v in r]
            w.writerow(
                [
                    d,
                    m,
                    sd[m],
                    *acc,
                    *off,
                    *saves,
                    r[2]["unresolved_ON_of_90"],
                    r[2]["unresolved_OFF_of_90"],
                ]
            )
            stats.append([saves[-1], acc[0], acc[-1]])
        a = np.array(stats)
        for j, ax in enumerate(axes[i]):
            v = a[:, j] - a[0, j]
            ax.barh(
                range(8), v, color=np.where(v < 0, "#b34c32", "#117c79"), height=0.61
            )
            ax.axvline(0, color="#456", lw=0.7)
            ax.set_yticks(range(8), list(data) if j == 0 else [""] * 8)
            ax.set_ylim(7.6, -0.6)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            ax.set_xticks([])
            extent = max(abs(v))
            ax.set_xlim(min(v) - extent * 0.34, max(v) + extent * 0.34)
            for k, val in enumerate(v):
                ax.text(
                    val + (0.025 if val >= 0 else -0.025) * extent,
                    k,
                    ("reference" if j == 0 else f"{a[0, j]:.2f}%")
                    if k == 0
                    else (f"{val:+.1f}" if j == 0 else f"{val:+.2f}"),
                    va="center",
                    ha="left" if val >= 0 else "right",
                    fontsize=10,
                )
            if j == 0:
                ax.set_ylabel(d, weight="bold", fontsize=13, labelpad=14)
            if i == 0:
                ax.set_title(
                    [
                        "Hidden 3 steps saved\nEnergy OFF minus ON",
                        "Clean accuracy gain\nvs Vanilla (pp)",
                        "Noisy accuracy gain\nvs Vanilla (pp), σ = 1.5",
                    ][j],
                    weight="bold",
                    pad=12,
                )
fig.suptitle(
    "Settling speed and test accuracy across eight models", fontsize=18, weight="bold"
)
fig.text(
    0.5,
    0.035,
    "Three seeds per model. Settling uses the first batch of each epoch and an RMS threshold of 0.00001. Unresolved traces count as 401 steps.",
    ha="center",
)
fig.subplots_adjust(
    top=0.82, bottom=0.09, left=0.13, right=0.99, wspace=0.1, hspace=0.18
)
fig.savefig(out / "figures" / "comparison.png", dpi=180)
