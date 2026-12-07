# Step 7 — Hopfield prototype pruning

Step 7 deactivates active prototypes that receive too few training assignments over several completed epochs. The mask controls the effective bank size. The allocated rows, including the storage for each row’s prototype and adaptive state, are fixed-capacity. [Pruning policy](../../fabricpc/hopfield/pruning.py)

## Inference and assignment counting

At inference step 0, the trainer clamps the input and target and initializes the free hidden latent $z_0$. For the linear demo, the predictions are $\mu_h=xW_h+b_h$ and $\mu_{o,t}=z_tW_o+b_o$. Subtract each prediction from its current latent. The Gaussian energies are half the squared norms of those errors. The hidden node adds the Hopfield energy of the active rows to the graph energy.

```math
z_{t+1}=z_t-\eta\left[e_{h,t}-e_{o,t}W_o^\top+\lambda(z_t-r_t)\right].
```

The retrieved vector $r_t$ is the weighted average of the active prototypes. Step 0 produces $z_1$. Step 1 recomputes predictions, errors, energy, and retrieval from $z_1$ with the batch’s bank snapshot. After the last update, the configured adaptive rule assigns finite settled latents to active prototypes and commits the per-slot counts alongside the updated bank. The counts cover the full logical batch on a data mesh. [Inference derivation and batch update](step6.md)

## Decide which slots to deactivate

At the start of each full epoch, save the bank’s cumulative `observation_counts`. After its last batch, the support of slot $i$ is its end count minus its start count. These are assignments from committed bank updates during that epoch. A partial epoch or an epoch with no committed assignments skips pruning and the streak update. [Trainer epoch loop](../../fabricpc/training/trainer.py)

| Setting | Effect |
| --- | --- |
| `min_assignments` | An active slot has low support when its epoch count is strictly below this threshold. |
| `patience` | Consecutive low-support epochs needed before an active slot is eligible. |
| `min_active` | Minimum number of active prototypes to retain. The starting bank must have at least this many active rows. |

Let $h_i$ be the stored low-support streak and $s_i$ the epoch support. For an active row in an epoch with usable support, update the streak by

```math
h_i^{+} = \begin{cases}
\min(h_i+1,\text{patience}), & s_i < \text{min\_assignments},\\
0, & s_i \ge \text{min\_assignments}.
\end{cases}
```

Rank eligible slots by ascending epoch support. For equal support, the lower slot index goes first. Deactivate up to the number of slots the active floor allows. Reset the streak of each deactivated slot to zero. The next epoch starts at inference step 0 for each new batch and reads the resulting mask. The bank version continues to count accepted batch updates, and the separate pruning state stores the epoch streaks. [Mask and streak update](../../fabricpc/hopfield/pruning.py)

## Worked example across two epochs

Start with active slots 0, 1, and 2. Set `min_assignments=2`, `patience=2`, and `min_active=2`. A fourth allocated slot is inactive at the start.

| Epoch | Assignments by slot | Streaks before pruning | Decision |
| --- | --- | --- | --- |
| 1 | `[1, 0, 3, 0]` | `[1, 1, 0, 0]` | Slots 0 and 1 each record their first low-support epoch. |
| 2 | `[1, 0, 2, 0]` | `[2, 2, 0, 0]` | Both reach patience. Slot 1 has fewer assignments, so it is the one deactivated. |

The next epoch uses mask `[True, False, True, False]` and pruning streaks `[2, 0, 0, 0]`. Slot 0 can qualify again in a later epoch. The policy can deactivate it only when that leaves at least two active prototypes.

## Enable pruning and verify checkpoint replay

Pair pruning with an adaptive policy and its bank. The following example uses the hybrid. The same pruning policy also works with EMA, momentum, and Kalman-inspired adaptation. [Training API](../../fabricpc/training/trainer.py)

```python
from fabricpc.hopfield import HopfieldPruningConfig, initialize_hopfield_pruning
from fabricpc.training import evaluate, train

pruning = HopfieldPruningConfig(min_assignments=3, patience=2, min_active=1)
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 2}, train_key,
    hopfield_hybrid=hybrid, hopfield_hybrid_state=bank,
    hopfield_pruning=pruning,
    hopfield_pruning_state=initialize_hopfield_pruning(bank),
)
metrics = evaluate(
    result.params, structure, test_loader, {}, eval_key,
    node_buffers={hybrid.node_name: result.hopfield_hybrid_state.node_buffers()},
)
```

The epoch callback sees the mask and streaks committed at that boundary. Its metrics summarize the batches that just ran. Save the committed state when writing an epoch checkpoint. An iteration callback sees the latest completed pruning state and the mask used for that batch. Evaluation reads a frozen snapshot of the pruned bank. [Callback API](../user_guides/08_training_and_evaluation.md)

The example saves after the first epoch, when both active prototypes have a streak of one. It restores the model, optimizer, adaptive bank, pruning policy, streaks, base key, and next epoch. The restored second epoch repeats the same pruning decision and keeps one active prototype. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

```bash
python examples/hopfield_adaptive_bank.py --method hybrid --prune
```

## Verification

- **Support and patience.** Check epoch count deltas, streak resets at the threshold, and inactive slots. Check lower support and slot-index ordering when the active floor limits removals. [Policy tests](../../tests/test_hopfield_pruning.py)
- **Training.** Check the mask at both callbacks and in the next epoch’s inference on one and two CPU devices. Cover partial epochs and rejected batch updates. [Trainer tests](../../tests/test_hopfield_training.py)
- **Checkpoint.** Restore a streak of one with patience set to two. Verify that the resumed epoch deactivates the same slot as uninterrupted training, with exact agreement in the mask, adaptive state, streaks, parameters, optimizer state, and metrics. [Checkpoint test](../../tests/test_hopfield_adaptation.py)
