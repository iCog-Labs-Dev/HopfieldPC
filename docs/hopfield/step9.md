# Step 9 — Dynamic Hopfield memory

The dynamic bank stores prototypes of one hidden layer and adjusts their number during training. It uses no class-specific slots. It follows Experiment 4 of `hopfieldpc-memory-core` at commit `24ef028a3f1989124eb54d0fecc944d80856b208`. The network trains with FabricPC's PC inference and local weight updates. The bank only observes that run, so the weights are the same with or without it. [Observer](../../fabricpc/training/hopfield_dynamic.py)

The feature is off by default. Pass `hopfield_dynamic` to `train` to use it.

## What happens during training

For each batch:

1. A label-free forward pass gives the embedding and the prediction accuracy $A$.
2. The usual PC step runs. It has no access to the bank.
3. The bank writes the batch. Before the warm-up ends, this does nothing.

`write_source` selects what the bank writes. `"forward"` uses the embedding from step 1. `"settled"` uses the latent after inference with the label clamped, so **settled prototypes carry label information**. The epoch-end pass uses the same source.

At the end of each full epoch, the trainer encodes the training set with the epoch's final weights. After the warm-up epoch, this sets the shared center $\mu$, the variance scale $s$, and the first prototypes by k-means++. After later epochs, it updates the structure.

## Batch write

With centered unit vectors $\tilde z_i$ and $\tilde m_j$, embedding width $D$, and $K$ active slots, the soft weights are

```math
r_{ij}=\operatorname{softmax}_j\left(\beta_w\,\tilde z_i^\top\tilde m_j\right),\qquad \beta_w=1.5\sqrt D+\ln K .
```

Each slot has a weighted batch mean $\bar z_j$ and a support $\rho_j=\sum_i r_{ij}^2/\sum_i r_{ij}$. The observation noise is $R=1-A$ plus a small constant.

```math
\begin{aligned}
k_j&=\frac{P_j}{P_j+R/\rho_j}, & v_j&\leftarrow\gamma^{\rho_j}v_j+(1-\gamma^{\rho_j})(\bar z_j-m_j),\\
m_j&\leftarrow m_j+k_jv_j, & P_j&\leftarrow(1-k_j)P_j+\rho_j\,sQ .
\end{aligned}
```

The formulas omit the stabilizing constants and the limits on $P_j$. One small gradient step then pushes apart prototypes whose similarity exceeds 0.85. A batch with a nonfinite value leaves the whole state unchanged. [Batch update](../../fabricpc/hopfield/dynamic_update.py)

## Structure changes

These rules run in order at the end of an epoch. [Structure rules](../../fabricpc/hopfield/dynamic_structure.py)

1. **Uncertainty.** Raise $P_j$ for slots whose embeddings are widely spread.
2. **Prune.** Remove slots with too little support for two epochs.
3. **Merge.** Fuse pairs with similarity above 0.95 for two epochs.
4. **Split.** Divide uncertain, well-supported slots along their main axis. The run's last epoch does not split.

The active count stays between `min_active_memories` and `max_memories`. The remaining thresholds are computed from the data. [Thresholds](../../fabricpc/hopfield/dynamic_thresholds.py)

## Train and test

```python
from fabricpc.hopfield import HopfieldDynamicConfig, initialize_hopfield_dynamic
from fabricpc.nodes import insert_hopfield_read
from fabricpc.training import evaluate, train

config = HopfieldDynamicConfig(node_name="embedding")
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 10}, train_key,
    hopfield_dynamic={"bank": config},
    hopfield_dynamic_state={"bank": initialize_hopfield_dynamic(config, 64)},
    hopfield_dynamic_loader=fixed_order_loader,
)
bank = result.hopfield_dynamic_state["bank"]
read_structure, read_params = insert_hopfield_read(structure, result.params, config)
metrics = evaluate(
    read_params, read_structure, test_loader, {}, eval_key, algorithm="backprop",
    node_buffers={"hopfield_read": bank.node_buffers()},
)
```

- `algorithm="backprop"` makes `evaluate` take a single forward pass. It computes no gradients.
- `fixed_order_loader` must be separate from a shuffling `train_loader`. An extra pass would advance its shuffle and change later batches.
- Several banks can share one run. Give each one a name.
- To train in parts, set `config["total_epochs"]` to the length of the whole run. Pass back the parameters, the optimizer state, the bank, and `start_epoch`.
- `adapt_structure=False` gives Experiment 4's fixed-capacity control. It still applies the batch writes.

The read node replaces the embedding with a weighted sum of prototypes, using $\beta_r=\sqrt D+\ln K$. It never writes to the bank. muPC graphs are not supported. [Read node](../../fabricpc/nodes/hopfield_read.py)

## Warm-up length

The shared center never moves after the warm-up. If the embeddings are still changing quickly at that point, they move away from the center and the memory read fails.

**The default of 1 epoch can be too short.** In MNIST runs with five seeds, the memories of one seed collapsed to 9.74% test accuracy with a warm-up of 1. No Dynamic bank collapsed with 2 or 3 epochs. If the energy is still falling quickly after the first epoch, set `warmup_epochs` to 2 or more.

## Expected accuracy

On clean MNIST images, the read lowers accuracy: 97.24% against 98.84% without memory, with a warm-up of 2. It helps under strong corruption: 44.17% against 33.88% at Gaussian noise 0.5. Compare both on your own data before you use it.
