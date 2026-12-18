# Step 4 — Momentum-only Hopfield memory

Step 4 adds a velocity vector to each stored prototype. Velocity carries part of a prototype’s previous movement into the next supported batch, so a sequence of batch means can steer a prototype over time. The bank is fixed-capacity and is read during predictive-coding inference. [Step 3 batch flow](step3.md#overall-training-and-evaluation-flow)

## Inference from step 0 to the final hidden state

In the demo’s input → hidden → output graph, batch $k$ starts with the current bank $M_k$ and model weights. Clamp the input to $x$ and the output to the training target $y$. Initialize the free hidden latent $z_0$ from a zero-mean normal distribution with standard deviation $0.2$. The demo uses identity activations, unit Gaussian precision, latent SGD with $\eta=0.1$, inverse temperature $\beta=2$, and Hopfield coupling $\lambda=0.75$. [Demo graph](../../examples/hopfield_fixed_bank.py)

**Predict and measure the errors.** At step $t$, use the current hidden latent $z_t$. The linear predictors produce $\mu_h$ and $\mu_{o,t}$, stored as `z_mu`. Subtract each prediction from its node’s current latent to get the errors.

$$
\begin{aligned}
\mu_h &= xW_h+b_h, &\qquad \mu_{o,t} &= z_tW_o+b_o,\\
e_{h,t} &= z_t-\mu_h, & e_{o,t} &= y-\mu_{o,t}.
\end{aligned}
$$

**Calculate energy.** For each active prototype $m_{i,k}$, score it with $s_{i,t}=\beta z_t m_{i,k}^{\top}$. The retrieved vector $R_t$ is the weighted average of those prototypes, using softmax of the active scores as weights. With active index set $A$ and coupling $\lambda$, the per-sample energy is

$$
\begin{aligned}
E_{\mathrm{PC},t} &= \tfrac12\lVert e_{h,t}\rVert^2+\tfrac12\lVert e_{o,t}\rVert^2,\\
E_H(z_t;M_k) &= \tfrac12\lVert z_t\rVert^2-\tfrac1\beta\log\!\sum_{i\in A}\exp(s_{i,t}),\\
E_t &= E_{\mathrm{PC},t}+\lambda E_H(z_t;M_k).
\end{aligned}
$$

**Update the hidden latent and repeat.** The hidden gradient includes its own error, the output error propagated through $W_o$, and the Hopfield pull toward $R_t$.

$$
z_{t+1}=z_t-\eta\bigl[e_{h,t}-e_{o,t}W_o^\top+\lambda(z_t-R_t)\bigr].
$$

The first update uses $z_0$ to produce $z_1$. Step 1 recomputes the prediction, errors, retrieval, and energy from $z_1$ using the same $M_k$. The last update produces $z_3$ in the demo. [Inference solver](../../fabricpc/core/inference.py) · [Hopfield energy](../../fabricpc/nodes/hopfield_linear.py)

**First training sample.** The step-0 predictions are $\mu_h\approx(-0.0523,-0.3688)$ and $\mu_{o,0}\approx(-0.0073,-0.0536)$. With $y=(1,0)$, the errors are approximately $(0.0265,0.2142)$ and $(1.0073,0.0536)$. Their Gaussian energy is $0.5321$. Adding $0.75\times(-0.2509)$ gives total energy $0.3439$.

| Step $t$ | Hidden latent before update | Energy $E_t$ | Hidden latent after update |
| --- | --- | ---: | --- |
| 0 | $z_0\approx(-0.0258,-0.1546)$ | 0.3439 | $z_1\approx(0.0355,-0.1279)$ |
| 1 | $z_1\approx(0.0355,-0.1279)$ | 0.3023 | $z_2\approx(0.0891,-0.1069)$ |
| 2 | $z_2\approx(0.0891,-0.1069)$ | 0.2715 | $z_3\approx(0.1359,-0.0905)$ |

## Bank state and initialization

| Field | Shape | Initial value and purpose |
| --- | --- | --- |
| `memory` | `[N, D]` | Caller-supplied prototypes in the hidden node’s dtype. `N` is the number of slots and `D` is the hidden width. |
| `active_mask` | `[N]` | Marks the slots eligible for retrieval and assignment. Omitting it activates every slot. |
| `velocity` | `[N, D]` | One zero vector per prototype. It uses the working dtype, at least float32, to carry movement across batches. |
| `version` | Scalar | Starts at zero and counts committed bank updates. |
| `observation_counts`, `update_counts` | `[N]` each | Start at zero and count assigned observations and supported updates per slot. |

`initialize_hopfield_momentum` validates the supplied bank. You can seed it with representative settled latents or class means from training examples. The bank and its velocities are stored in `HopfieldMomentumState`, and `node_buffers()` exposes the prototypes and mask to the receiving `HopfieldLinear` node. [Bank initialization](../../fabricpc/hopfield/adaptation.py)

## Where prototype momentum enters

Momentum first enters **after the final inference step**, at the batch boundary. Take the settled latents $z_3$ from all training samples in the demo, detach them, and assign each finite vector to the nearest active prototype by squared Euclidean distance. Resolve ties by taking the lowest active row index. For each row with assignments, compute their mean $\bar z_{i,k}$ across the full logical batch. Use this mean with the stored prototype $m_{i,k}$ and its previous velocity $v_{i,k}$.

$$
\begin{aligned}
v_{i,k+1} &= \gamma v_{i,k} + (1-\gamma)(\bar z_{i,k}-m_{i,k}),\\
m_{i,k+1} &= m_{i,k} + v_{i,k+1}.
\end{aligned}
$$

The coefficient $\gamma$ is in $[0,1)$. At zero, the supported prototype moves directly to its assigned mean whenever the new velocity is representable. A higher $\gamma$ gives previous velocity more weight. A row resumes from its stored velocity the next time it receives observations. An update commits the new prototypes, velocities, and counters together. A batch with no usable observations, a nonfinite proposal for an active row, or an exhausted counter skips the update. [Momentum updater](../../fabricpc/hopfield/adaptation.py)

**Worked example.** One prototype starts at m = 0 and v = 0. Set γ = 0.5 and suppose two consecutive batches both have an assigned mean of 2.

| Batch | New velocity | New prototype |
| --- | --- | --- |
| First | 0.5 × 0 + 0.5 × (2 − 0) = 1 | 0 + 1 = 1 |
| Second | 0.5 × 1 + 0.5 × (2 − 1) = 1 | 1 + 1 = 2 |

## What carries forward to the next batch

AdamW updates the model parameters at the batch boundary. Prototype momentum uses the settled hidden vectors from the inference episode before that parameter update. Batch $k+1$ initializes its **own $z_0$** from its batch RNG key and reads the committed bank $M_{k+1}$ with the updated model weights. At that batch’s end, momentum starts from the saved $v_{i,k+1}$. The committed bank and velocities are replicated on a data mesh. [Trainer](../../fabricpc/training/trainer.py)

`ctx.hopfield_momentum_state` holds the committed bank and velocities paired with `ctx.params` and `ctx.opt_state`. The iteration callback’s `ctx.state` contains the earlier snapshot used during inference. [Trainer](../../fabricpc/training/trainer.py)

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

During evaluation, each batch reads the frozen bank from `node_buffers()`. Inputs are clamped and targets stay free.

The runnable example saves the model, AdamW state, bank and velocity, counters, momentum policy, graph settings, base training key, and next epoch. It resumes at the saved epoch index, initializes that epoch’s first batch at inference step 0, and compares the next bank, velocity, counters, parameters, optimizer state, and metrics with uninterrupted CPU training. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

```bash
python examples/hopfield_adaptive_bank.py --method momentum
```

## Verification

- **Update equation and assignment.** Check the two-batch velocity carryover, the zero-γ result, deterministic ties, and skipped rows. Check detached inputs and the working dtype for velocity. [Momentum tests](../../tests/test_hopfield_momentum.py)
- **Atomic updates.** Check that an all-invalid batch, an exhausted counter, or an overflowing proposal skips the whole update. Check a large displacement whose smoothed velocity is representable. [Momentum tests](../../tests/test_hopfield_momentum.py)
- **Training integration.** Compare the trainer with explicit fixed-bank inference, AdamW, and momentum steps. Verify the snapshots seen by callbacks, the full-batch counts, and replication on two CPU devices. Reject conflicting policies and invalid restored velocities. [Trainer tests](../../tests/test_hopfield_training.py)
- **Checkpoint continuation.** Restore a nonzero velocity from disk and check exact CPU agreement with uninterrupted training. The example also runs evaluation with the restored run’s final bank. [Checkpoint tests](../../tests/test_hopfield_adaptation.py)
