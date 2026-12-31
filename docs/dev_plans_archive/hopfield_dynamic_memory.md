# Dynamic Hopfield memory: design record

**Goal.** Add the Dynamic memory of Experiment 4 (`iCog-Labs-Dev/hopfieldpc-memory-core`, commit `24ef028a3f1989124eb54d0fecc944d80856b208`) to FabricPC. The network trains with predictive coding, and the memory only observes. Usage and equations are in [step9.md](../hopfield/step9.md).

## Decisions

| Decision | Alternative rejected | Reason |
|---|---|---|
| Observe the run from outside the jitted training step | Add a bank policy inside the step, like the EMA and hybrid policies | The step stays untouched, so the memory cannot affect training. Several banks can share one run. The cost is one extra forward pass per batch. |
| Insert the read node into a test-time copy of the graph | Keep a disabled read node in the training graph | An extra node would change PC inference during training. The cost is moving the head's weights to a new edge name. |
| Run epoch-end rules on the host in NumPy float64 | Write them in JAX | The reference accumulates in float64, and JAX defaults to float32. `spawning.py` already works on the host. |
| Require a separate fixed-order loader for the epoch-end pass | Iterate the training loader again | A shuffling loader would advance and change later batches. |
| New soft-weighted update, prune, and split functions | Reuse the hybrid update, pruning, and spawning | Those use nearest-slot assignment, raw counts, and a fixed child uncertainty. |

The state container, node buffers, masked softmax, `accuracy` metric, and scalar checks are reused.

## Differences from the reference

1. Training uses PC inference and local weight updates, not backprop.
2. Weights use FabricPC's Kaiming initializer and zero biases, not PyTorch's defaults.
3. Split membership, batch order, k-means++ draws, and noise draws come from other random generators. Split sizes and noise levels match.
4. Writing settled states is new. The labels are clamped during that inference.
5. A nonfinite batch or epoch leaves the memory unchanged. The reference raises an error.
6. Splits always use the covariance matrix. The reference uses an equivalent sample-space route when there are fewer samples than dimensions.
7. The sign of a split direction is fixed, so two children can swap slots.
8. A batch with one row uses the batch rule. The reference uses its sequential rule, which differs only through the stabilizing constant.
9. k-means runs on centered data in float64.
10. `warmup_epochs` must be at least 1.
11. Partial epochs do not change the structure.
12. k-means++ raises an error when there are fewer distinct embeddings than prototypes.
13. Left out: the sequential mode, custom similarities, manual thresholds, the noise fallback without an accuracy, and lifetime statistics.

## Known limitation

The shared center is fixed after the warm-up, and the default warm-up is the reference's 1 epoch. On MNIST with PC training, this was too early for one seed in five, and its memories collapsed. No Dynamic bank collapsed with 2 or 3 epochs. The default is unchanged, to match the reference. See [step9.md](../hopfield/step9.md#warm-up-length).

## Shared code touched

`trainer.py` gains three optional arguments, one result type, and one optional context field. All default to off, and no existing call site changes. The other edits to existing modules are exports.
