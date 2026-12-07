# Step 4 — Momentum-only Hopfield memory

Step 4 adds a velocity vector to each stored prototype. Velocity carries part of a prototype’s previous movement into the next supported batch, so a sequence of batch means can steer a prototype over time. The bank is fixed-capacity and is read during predictive-coding inference. [Step 3 batch flow](step3.md#overall-training-and-evaluation-flow)

## Bank state and initialization

| Field | Shape | Initial value and purpose |
| --- | --- | --- |
| `memory` | `[N, D]` | Caller-supplied prototypes in the hidden node’s dtype. `N` is the number of slots and `D` is the hidden width. |
| `active_mask` | `[N]` | Marks the slots eligible for retrieval and assignment. Omitting it activates every slot. |
| `velocity` | `[N, D]` | One zero vector per prototype. It uses the working dtype, at least float32, to carry movement across batches. |
| `version` | Scalar | Starts at zero and counts committed bank updates. |
| `observation_counts`, `update_counts` | `[N]` each | Start at zero and count assigned observations and supported updates per slot. |

`initialize_hopfield_momentum` validates the supplied bank. You can seed it with representative settled latents or class means from training examples. The bank and its velocities are stored in `HopfieldMomentumState`, and `node_buffers()` exposes the prototypes and mask to the receiving `HopfieldLinear` node. [Bank initialization](../../fabricpc/hopfield/adaptation.py)

## Momentum update

Assign each finite settled hidden vector to the nearest active prototype by squared Euclidean distance. Resolve ties by taking the lowest active row index. For each row with assignments, compute the mean of its assigned vectors across the full logical batch. Denote this mean by μᵢ, the current prototype by mᵢ, and its stored velocity by vᵢ.

$$
\begin{aligned}
v_i^{+} &= \gamma v_i + (1-\gamma)(\mu_i - m_i),\\
m_i^{+} &= m_i + v_i^{+}.
\end{aligned}
$$

The coefficient γ is in [0, 1). At zero, the supported prototype moves directly to its assigned mean whenever the new velocity is representable. A higher γ gives previous velocity more weight. A row resumes from its stored velocity the next time it receives observations. An update commits the new prototypes, velocities, and counters together. A batch with no usable observations, a nonfinite proposal for an active row, or an exhausted counter skips the update. [Momentum updater](../../fabricpc/hopfield/adaptation.py)

**Worked example.** One prototype starts at m = 0 and v = 0. Set γ = 0.5 and suppose two consecutive batches both have an assigned mean of 2.

| Batch | New velocity | New prototype |
| --- | --- | --- |
| First | 0.5 × 0 + 0.5 × (2 − 0) = 1 | 0 + 1 = 1 |
| Second | 0.5 × 1 + 0.5 × (2 − 1) = 1 | 1 + 1 = 2 |

## How one training batch uses the bank

1. **Read the current snapshot.** Insert the prototypes and mask into the hidden node. During settling, the hidden state follows the gradient of the combined predictive-coding and Hopfield energy. The Hopfield contribution is λ times the difference between the current hidden state and the retrieved vector. Each inference step reads the same bank snapshot. [Hidden-state derivation](step3.md#where-hopfield-enters-the-hidden-state-update)
2. **Capture settled latents.** Finish inference with inputs and training targets clamped. Take the settled hidden vectors from this episode and detach them before prototype assignment.
3. **Apply the two updates.** AdamW uses the predictive-coding weight gradients to update model parameters. The momentum rule uses the pre-AdamW settled hidden vectors to update the bank. On a data mesh, counts and means use the full batch and the committed bank and velocity are replicated.
4. **Publish the next snapshot.** `ctx.hopfield_momentum_state` holds the committed adaptive state paired with `ctx.params` and `ctx.opt_state`. The iteration callback’s `ctx.state` contains the bank used for that batch’s inference. [Trainer](../../fabricpc/training/trainer.py)

During evaluation, pass the committed `node_buffers()` to `evaluate`. Inputs are clamped and targets stay free. Each evaluation batch reads the frozen bank.

## Enable momentum and verify checkpoint replay

Supply the policy and its initial or restored state to `train` for one unclamped `HopfieldLinear` hidden node under `algorithm="pc"`.

```python
from fabricpc.hopfield import HopfieldMomentumConfig, initialize_hopfield_momentum
from fabricpc.training import evaluate, train

policy = HopfieldMomentumConfig(node_name="hidden", gamma=0.5)
bank = initialize_hopfield_momentum(memory, active_mask=active_mask)
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 1}, train_key,
    hopfield_momentum=policy, hopfield_momentum_state=bank,
)
metrics = evaluate(
    result.params, structure, test_loader, {}, eval_key,
    node_buffers={policy.node_name: result.hopfield_momentum_state.node_buffers()},
)
```

The runnable example saves the model, AdamW state, bank and velocity, counters, momentum policy, graph settings, base training key, and next epoch. After restore, it replays the next batch and compares its bank, velocity, counters, parameters, optimizer state, and metrics with uninterrupted CPU training. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

```bash
python examples/hopfield_adaptive_bank.py --method momentum
```

## Verification

- **Update equation and assignment.** Check the two-batch velocity carryover, the zero-γ result, deterministic ties, and skipped rows. Check detached inputs and the working dtype for velocity. [Momentum tests](../../tests/test_hopfield_momentum.py)
- **Atomic updates.** Check that an all-invalid batch, an exhausted counter, or an overflowing proposal skips the whole update. Check a large displacement whose smoothed velocity is representable. [Momentum tests](../../tests/test_hopfield_momentum.py)
- **Training integration.** Compare the trainer with explicit fixed-bank inference, AdamW, and momentum steps. Verify the snapshots seen by callbacks, the full-batch counts, and replication on two CPU devices. Reject conflicting policies and invalid restored velocities. [Trainer tests](../../tests/test_hopfield_training.py)
- **Checkpoint continuation.** Restore a nonzero velocity from disk and check exact CPU agreement with uninterrupted training. The example also runs evaluation with the restored run’s final bank. [Checkpoint tests](../../tests/test_hopfield_adaptation.py)
