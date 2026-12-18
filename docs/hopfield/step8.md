# Step 8 — Hopfield prototype spawning

Step 8 lets a high-uncertainty prototype split into two children at an epoch boundary. One child occupies the parent’s row and the other activates a spare row. The allocated bank has shape `[N, D]`, with $N$ setting the maximum number of active slots. [Spawning policy](../../fabricpc/hopfield/spawning.py)

## From inference step 0 to epoch assignments

Each training batch clamps the input and target and initializes the free hidden latent $z_0$. The demo’s linear predictors give $\mu_h=xW_h+b_h$ and $\mu_{o,t}=z_tW_o+b_o$. Each error is the current latent minus its prediction. The per-sample energy sums the two Gaussian error terms and the scaled Hopfield term.

```math
z_{t+1}=z_t-\eta\left[e_{h,t}-e_{o,t}W_o^{\top}+\lambda(z_t-r_t)\right].
```

Here $r_t$ is the weighted average retrieved from the active prototypes. Step 0 produces $z_1$. Step 1 recomputes the predictions, errors, energy, and retrieval from $z_1$ against the batch’s bank snapshot. The last inference step supplies the settled training latents. The batch updater assigns each finite latent to its nearest active prototype in that same snapshot. [Inference derivation](step6.md#inference-from-step-0-to-the-settled-hidden-state)

When spawning is enabled, the trainer collects accepted observations and their original slot assignments from all data shards. An epoch cluster combines observations assigned to the same slot across its completed batches, even as the prototype moves between batches. The trainer retains those latents on the host until the full epoch ends. The memory used for collection grows with the number of accepted observations and the latent width. [Trainer](../../fabricpc/training/trainer.py)

## Choose parents and compute the split

Spawning works with the Kalman-inspired and hybrid policies, which supply one scalar uncertainty $P_i$ per slot. A candidate needs an active row, $P_i$ strictly above the configured threshold, a spare slot, and at least two assigned observations. If pruning is enabled, it runs first. The spawning policy considers surviving parents in descending uncertainty order, with ties resolved by lower slot index. Each successful split takes the lowest free slot. [Pruning](step7.md) · [Spawning policy](../../fabricpc/hopfield/spawning.py)

For a candidate, subtract the cluster mean from its assigned latents and take the SVD of the centered rows. Let $v_1$ be the leading right singular vector, $s_1$ its singular value, and $n_i$ the count. Orient $v_1$ so that its largest-magnitude coordinate is positive. The children are symmetric about the parent’s final epoch position $m_i$.

```math
\begin{aligned}
\sigma_1 &= \frac{s_1}{\sqrt{n_i-1}}, &\qquad \delta_i &= \alpha_{\mathrm{split}}\sigma_1 v_1,\\
m_{\mathrm{parent\ slot}}^{+} &= m_i+\delta_i, & m_{\mathrm{spare\ slot}}^{+} &= m_i-\delta_i.
\end{aligned}
```

The split follows the principal-component construction in *Dynamic Prototype Spawning and Pruning with Hybrid Kalman-Momentum Updates in Continuous Hopfield Networks*, §6.4. The policy skips a zero-spread cluster, a numerically tied leading direction, and a split whose children would be nonfinite or identical in the bank’s dtype. Each eligible parent can split once per epoch. A successful split resets both children’s uncertainty to the configured value, clears their hybrid velocity, and resets both pruning streaks when pruning is enabled. Observation and update counters measure the lifetime activity of the allocated slots. [Spawning tests](../../tests/test_hopfield_spawning.py)

## Worked example and the next epoch

Suppose the final parent is $(10,3)$ and its assigned latents are $(0,0)$, $(2,2)$, and $(4,4)$. Their mean is $(2,2)$. The principal standard deviation is $2\sqrt{2}$ along $(1,1)/\sqrt{2}$. With `split_scale=0.5`, the displacement is $(1,1)$, so the retained row becomes $(11,4)$ and the spare row becomes $(9,2)$.

The epoch callback receives the bank after the split. The next epoch begins at inference step 0 for each batch and reads the updated prototypes and mask. Partial epochs skip the split decision. [Trainer tests](../../tests/test_hopfield_training.py)

## Enable spawning and verify checkpoint replay

Pass `hopfield_spawning` with an initialized Kalman or hybrid bank. In this example, `bank` has at least one inactive slot. [Training API](../../fabricpc/training/trainer.py)

```python
from fabricpc.hopfield import HopfieldSpawningConfig
from fabricpc.training import evaluate, train

spawning = HopfieldSpawningConfig(
    uncertainty_threshold=0.35, split_scale=0.5, initial_uncertainty=0.5
)
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 2}, train_key,
    hopfield_hybrid=hybrid, hopfield_hybrid_state=bank, hopfield_spawning=spawning,
)
metrics = evaluate(
    result.params, structure, test_loader, {}, eval_key,
    node_buffers={hybrid.node_name: result.hopfield_hybrid_state.node_buffers()},
)
```

Save the post-epoch bank, model, optimizer, policy, base key, and next epoch. Restore the pruning streaks too when using pruning. The cluster observations are built afresh from the next epoch’s batches. In the demo, the first epoch ends with one active prototype and uncertainty $0.25$. Its restored second epoch crosses the $0.35$ threshold, activates a spare slot, and resets both children’s uncertainty to $0.5$. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

```bash
python examples/hopfield_adaptive_bank.py --method hybrid --spawn
```

## Verification

- **Split geometry and capacity.** Check the hand-calculated two-dimensional split, child state resets, threshold, deterministic ordering, and degenerate clusters. [Spawning tests](../../tests/test_hopfield_spawning.py)
- **Epoch flow.** Check that both device shards contribute, the next epoch receives the new mask, rejected and partial-epoch updates cannot trigger a split, and a pruned slot can be reused. [Trainer tests](../../tests/test_hopfield_training.py)
- **Replay.** Restore the first epoch and reproduce the second epoch’s split, child states, parameters, optimizer state, and metrics exactly on CPU. [Checkpoint test](../../tests/test_hopfield_adaptation.py)
