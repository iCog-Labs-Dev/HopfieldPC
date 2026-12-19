# Division 1 · Does memory help latent states settle?

**The answer depended on the dataset and the layer.** The five prototype banks accelerated settling in hidden layer 3 on Fashion-MNIST and delayed it on CIFAR-10. All five gained accuracy over Vanilla on both datasets. Faster final settling did not reliably predict better classification.

## Design

The completed archive contains 48 convergence runs and 48 notebook training runs. Each family covers eight models, two datasets and three seeds (0, 1, 2), with 30 epochs per run. The notebooks and convergence script are separate runs. Their comparisons below are at the method level.

The network has 256, 128 and 128 hidden units. Training used batches of 200, 20 inference updates at step size 0.05 and AdamW at 0.001. The first minibatch of each epoch was replayed before learning with labels clamped. For each replay, the two arms shared parameters, starting states, input and memory snapshot. Only the explicit memory energy changed. Storkey kept its learned forward blend in both arms. Vanilla supplies a zero reference.

We measured the RMS of each latent update over examples and units. A layer settled at the first update after which this RMS stayed below 0.00001 through step 400. A positive difference of OFF minus ON means the extra energy saved steps. Each mean uses 30 repeated observations per seed. The three seeds are the replications. Epochs within a run are dependent.

## Where the effect appears

![Paired steps saved for all methods and layers](figures/layers.png)

Averaging equally across Fixed, EMA, Momentum, Kalman and Hybrid gives the following changes in steps.

| Dataset | Hidden 1 | Hidden 2 | Hidden 3 |
|---|---:|---:|---:|
| Fashion-MNIST | +5.2 | +12.2 | +39.2 |
| CIFAR-10 | +3.0 | −48.3 | −55.4 |

All 15 method–seed means in H3 favored memory on Fashion-MNIST. All 15 went in the opposite direction on CIFAR-10. H1 and H2 have no direct memory term. Differences there can reach them through the connected layers over multiple inference steps.

Momentum on Fashion-MNIST cut H3 settling from 248.2 to 198.1 steps (20.2%). In contrast, CIFAR-10 Momentum increased it from 220.8 to 277.7. These are diagnostic step counts. Actual training always took 20 updates.

![Evolution over epochs](figures/epochs.png)

The short pilot missed a change during training. EMA initially saved 6.3 H3 steps on CIFAR-10 over epochs 1–5. It cost 72.5 steps over epochs 26–30. On Fashion-MNIST the benefit grew from 16.1 to 53.9 steps. At step 20, however, the five banks reduced CIFAR-10 H3 update magnitude by about 11% on average. A small early update alone cannot establish rapid final settling.

[View Fashion-MNIST updates](figures/Fashion-MNIST_updates.png) · [View CIFAR-10 updates](figures/CIFAR-10_updates.png). These show means of update magnitudes. Settling times above were computed separately for each trace before averaging.

## Accuracy and robustness

![Comparison against Vanilla](figures/comparison.png)

Clean accuracy is the mean ± sample SD across seeds, in percent. Noisy columns show mean accuracy at the highest Gaussian noise level (σ = 1.5). All models used the same test noise seed, 123.

| Model | Fashion clean | Fashion noisy | CIFAR clean | CIFAR noisy |
|---|---:|---:|---:|---:|
| Vanilla | 88.19 ± 0.28 | 59.16 | 43.09 ± 0.42 | 32.87 |
| Storkey | 88.80 ± 0.24 | **66.24** | 44.60 ± 0.50 | 33.14 |
| Fixed | **89.05 ± 0.14** | 62.73 | 45.92 ± 0.47 | 34.75 |
| EMA | 88.78 ± 0.31 | 62.46 | **46.01 ± 0.22** | 34.70 |
| Momentum | 88.94 ± 0.08 | 62.81 | 45.64 ± 0.32 | 34.53 |
| Kalman | 88.64 ± 0.37 | 62.24 | 45.98 ± 0.38 | 34.58 |
| Hybrid | 88.80 ± 0.41 | 64.03 | 45.79 ± 0.44 | **34.91** |
| JKU | 88.29 ± 0.38 | 60.93 | 44.31 ± 0.48 | 33.72 |

Fixed had the highest observed Fashion clean accuracy (+0.86 percentage points over Vanilla). Storkey led at high noise (+7.08 points). On CIFAR-10, EMA led on clean inputs (+2.92 points) and Hybrid at high noise (+2.04 points). Small differences between leaders warrant caution given three seeds.

The notebooks switched memory energy off at test time for the five banks and JKU. The largest absolute reported mean clean change was 0.03 points on Fashion and 0.01 on CIFAR. The evaluation used free labels, unlike the clamped convergence probes. Storkey had no OFF classification score in Division 1. Its forward architecture also differs from Vanilla. These comparisons cannot isolate the causal effect of training with memory.

## Limits and sensitivity

- No layer met the sustained criterion by update 20. We cannot infer time savings in the actual fixed-budget trainer.
- Unresolved traces count as 401 for plotting. JKU H3 was unresolved with memory in 53/90 Fashion probes and 39/90 CIFAR probes. Both OFF counts were zero. Those delays are censored. The same rule applies to the other starred cells.
- At the looser threshold 0.0001, the five-bank H3 direction persisted (+6.8 Fashion, −20.0 CIFAR), but CIFAR H2 changed to +2.6. Layer-specific conclusions depend on tolerance.
- The archive stores RMS updates and ON/OFF gaps. It cannot recover the direction of individual updates, distance to the final state, or separate gradients. The separate Division 2 setup adds those measurements.


## Evidence and reproduction

The 15 source files below come from the completed upload. SHA256SUMS records their checksums. The original training checkpoints were not in the upload. The saved notebooks include outputs and serve as records of the runs.

| Folder | Contents |
|---|---|
| [notebooks](notebooks/) | Completed [Fashion-MNIST](notebooks/Checkpointed_FashionMNIST.ipynb) and [CIFAR-10](notebooks/Checkpointed_CIFAR10.ipynb) notebooks |
| [source](source/) | Original convergence runner and checkpoint helper as executed |
| [measurements](measurements/) | Paired per-epoch CSVs and raw RMS measurements in NumPy format |
| [logs](logs/) | Epoch completion logs for both notebooks and the convergence experiment |
| [tables](tables/) | [Per-layer paired results and sensitivity](tables/paired.csv) and [accuracy at five noise levels](tables/comparison.csv) |
| [figures](figures/) | Original plots and cross-dataset figures |
| [analysis](analysis/) | Reproduction scripts that only read saved measurements and notebook outputs |

Each raw array has shape (8, 3, 30, 3, 3, 400). The axes are method in table order, seed, epoch, layer, measurement and update. Measurements are RMS update ON, RMS update OFF and RMS state gap. These arrays contain no model weights. The Fashion notebook was run after the first analysis. Both convergence arrays and CSVs matched the earlier upload byte for byte.

To regenerate the tables and plots from this folder, use NumPy and Matplotlib. No training or GPU is needed.

```bash
python3 analysis/analyze.py
python3 analysis/comparison.py
```
