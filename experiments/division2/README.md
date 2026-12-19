# Division 2 · When does memory help the hidden states settle?

[Division 1](../division1/README.md) reports the completed experiments. Division 2 trains new matched models. Every run measures convergence and gradient alignment together, then tests clean accuracy and robustness. The old archive contains no per-step vectors, so these additional measurements cannot be reconstructed from it.

## Two sweeps, one shared baseline

| Experiment | Changes | Held fixed |
|---|---|---|
| A · Memory strength | 0×, 0.5×, 1×, 2× baseline energy | 20 inference updates |
| B · Inference budget | 10, 20, 40 updates during training and evaluation | 1× baseline energy |

For Fixed, EMA, Momentum, Kalman, Hybrid and JKU, A uses coefficients 0, 0.05, 0.10 and 0.20. The zero condition trains from initialization without explicit memory energy. Adaptive banks can still collect observations but cannot influence the state through that term. Vanilla has no memory. It runs once per budget and is the same reference at all four multipliers.

**Storkey control.** The predictor mixes the incoming probe with a projection through a learned symmetric matrix. Setting its shared strength to zero would bypass the projection. Here the predictor, activation, matrix and any configured bias remain intact. The original model has no additive bias by default. Only the explicit attractor energy is scaled. The coefficient is the multiplier times the learned positive strength. That strength still controls the forward blend at 0×. The effective coefficient is logged. OFF therefore tests the additional energy conditional on the learned predictor. It does not remove all memory-like behavior from the matrix. Numerical coefficients across architectures need not imply equal gradient sizes.

Each configuration also gets a paired OFF replay and OFF test with the same learned parameters. This asks a different question from training at 0×. B changes both training and test budget, so its accuracy reflects their combined effect. These separate sweeps do not estimate interactions between strength and budget.

## Run on JupyterHub

Open [Experiment A](Experiment_A.ipynb) or [Experiment B](Experiment_B.ipynb) inside this repository. Both notebooks are unexecuted. The first code cell only prints the plan. The second starts or resumes the selected experiment. Run A and B sequentially to reuse the baseline. The final cell displays saved figures. If using the setup ZIP, extract it at the HopfieldPC repository root, including the updated scripts/latent_convergence_checkpointed.py helper. Back up any local edits to that script first.

### Optional terminal commands

From the repository root in the same environment used for Division 1, use the following command. A terminal session under tmux can survive a browser disconnect while the server stays up.

```bash
python3 -m experiments.division2.run --experiment both
```

Defaults cover Fashion-MNIST and CIFAR-10, eight methods, 30 epochs, seeds 0, 1 and 2, and 400 diagnostic updates. A requires 29 runs per dataset and seed. B adds 16 new runs by sharing 20 steps at 1×. This gives 270 runs in total. Start with one seed to reduce the first pass to 90 runs, then run the default command to add the others. Already evaluated runs with matching settings are reused. To run separately use these commands sequentially with the same output root.

```bash
python3 -m experiments.division2.run --experiment A --seeds 0
python3 -m experiments.division2.run --experiment B --seeds 0
```

Use a separate directory for small tests. The batch limit affects training and testing. Preview scores are not research results.

```bash
python3 -m experiments.division2.run --epochs 1 --seeds 0 --batches 1 --out outputs/d2_preview
```

- Use --plan for run counts, --datasets fashion or --datasets cifar10 for one dataset and --methods vanilla storkey ema for a subset.
- Rerun the same command to resume. Each model and seed keeps the latest epoch checkpoint. A failed test can resume from the completed training state. Allow several GB of persistent storage for the full run. Avoid concurrent writers to the same folder.
- To monitor the currently running dataset use `tail -F outputs/division2/fashion/checkpoints/progress.log` or replace fashion with cifar10.
- Use --plots-only with the same options to regenerate the reports from completed results. The summary folder reflects the selected methods and seeds. Choose another --out if changing batch cap, horizon or code. Original Division 1 checkpoints are untouched.

## What equilibrium means

For a free hidden state the solver updates z by subtracting 0.05 times the total gradient. The PC gradient includes the layer's own prediction error and feedback from its successors. At H3 the weighted memory gradient adds to that PC gradient. Equilibrium means the **total** gradient is small. Two large opposing gradients can nearly cancel. Neither the prediction μ nor the recalled vector must equal z. H1 and H2 feel memory indirectly through their connections.

The probes replay the first training batch before the epoch's first optimizer update with targets clamped. The two arms use identical initial states, weights, memory and inputs. Neither replay updates the model. At every trained-arm state, an extra evaluation with energy OFF computes the PC gradient at that exact state. Subtracting it from the total gives the weighted memory gradient. Subtracting gradients along trajectories that have already diverged would confound memory with a changed input state.

## Read the graphs

Look under outputs/division2/{fashion,cifar10}/report_both/. Separate runs create report_A or report_B. The A and B sweep figures compare settling steps, clean accuracy and accuracy at σ = 1.5. Dots show seed values. Each setting has its own folder, for example x1_steps20.

| Figure | How to read it |
|---|---|
| relative.png | Start here. Compare H1, H2 and H3 by fraction of initial distance remaining. The horizontal line marks 5%. Only matched, stable endpoints are included. |
| distance.png | Absolute RMS distance from each layer to its own terminal state. A 400-step endpoint is a finite reference. A steep fall near the endpoint is partly mechanical. |
| prediction.png | RMS distance between each z and current μ. The dashed H3 line measures distance to the one-step retrieved pattern where defined. Storkey uses a quadratic energy and has no equivalent prototype target. |
| gradients.png | PC, weighted memory and total gradient RMS on H3. A small total alongside large components suggests cancellation. Vanilla and 0× have zero memory gradient, omitted on log axes. |
| alignment.png | Cosine over all batch and unit coordinates. Positive means reinforcement and negative means opposition. A zero-length component gives undefined alignment. |
| update.png and gap.png | Original update RMS and displacement between the two arms at a common step. |
| epochs.png | Steps saved through training, available for multiple epochs. Positive favors memory. |

For each arm and layer, distance at step t is RMS(z_t − z_T) with T the diagnostic horizon. The relative curve divides by RMS(z_0 − z_T) for that trace before averaging. Keep a pair only if both endpoints have positive initial displacement and each of the last ten RMS updates is below 0.00001. The 95% step is the first observed t from which the fraction stays below 5% through T−1. A blank means the endpoint was unsuitable or the trace did not qualify. The final forced zero is excluded. A stable late reference is still an approximation.

The original settling statistic remains the first update from which RMS movement stays below 0.00001 through T. Unresolved cases are blank in epochs.csv and count as T+1 in aggregate plots. Report unresolved rates alongside means. Differences between layers reflect their locations and dynamics as well as memory. The strongest isolation is ON versus OFF within the same layer.

## Data for later analysis

The per-run NPZ files directly under each dataset contain scalar traces indexed by epoch, arm (trained, OFF), layer, field, and pre-update time 0 through T−1. Read the fields array for names. The update field at index t measures z_(t+1) − z_t. Other fields refer to z_t. The gap is shared between arms. Undefined cosine and unavailable recall use zero placeholders. Accuracy is indexed by arm and Gaussian noise level, and energy stores epoch means of total and target energy. Full latent vectors are discarded after measurement.

The reports contain epochs.csv and accuracy.csv. The former records training energy, settling and 95% times, gap and distance after the training budget, and gradient summaries before the final budgeted update. Energy is repeated for each layer. Accuracy uses free targets on the test set, including Storkey ON/OFF, with matched noise seed 123 at σ = 0, 0.25, 0.5, 1 and 1.5. The OFF row is identical by construction for Vanilla and 0×. Share the reports and per-run NPZ files for analysis. Keep the larger checkpoints directories for recovery.
