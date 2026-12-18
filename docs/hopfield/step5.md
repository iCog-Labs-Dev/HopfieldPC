# Step 5 — Kalman-inspired Hopfield memory

Step 5 gives each prototype a scalar uncertainty. A supported prototype moves toward its assigned batch mean by a gain that depends on its stored uncertainty and the estimated noise in that mean. The updated prototype and uncertainty carry forward to the next batch. [Updater](../../fabricpc/hopfield/adaptation.py)

## Bank state and initialization

`HopfieldKalmanState` stores the caller’s `[N, D]` prototypes, active mask, version, per-slot counts, and an `[N]` uncertainty array. The caller chooses the initial uncertainty `initial_uncertainty` and the policy settings below. The initial uncertainty is shared across slots and defaults to `1.0`. During training, each supported slot updates its own uncertainty. [State and initializer](../../fabricpc/hopfield/adaptation.py)

| Setting | Meaning |
| --- | --- |
| $P_0$ (`initial_uncertainty`) | Initial uncertainty per prototype. Use a finite value at least zero. |
| $Q$ (`process_noise`) | Uncertainty added after each accepted update of a supported slot. Use a finite value at least zero. |
| $R_{\mathrm{floor}}$ (`noise_floor`) | Positive measurement noise included for every supported slot. It supplies the estimate when only one observation is assigned. |

Uncertainty and noise are in squared latent units per coordinate. Uncertainty uses the Hopfield working dtype, at least float32. Only the prototypes and active mask go into the node’s inference buffers. [Node energy hook](../../fabricpc/nodes/hopfield_linear.py)

## Inference from step 0 to the final hidden state

Batch $k$ begins with its own initial hidden latent $z_0$, model weights, and bank snapshot $M_k$. During training, clamp the inputs to $x$ and outputs to the targets $y$. In the demo’s linear graph with identity activations and unit Gaussian precision, compute predictions and errors at the current hidden state $z_t$.

```math
\begin{aligned}
\mu_h &= xW_h + b_h, &\qquad \mu_{o,t} &= z_tW_o + b_o,\\
e_{h,t} &= z_t-\mu_h, & e_{o,t} &= y-\mu_{o,t}.
\end{aligned}
```

Use masked softmax over prototype scores $s_{i,t}=\beta z_t m_{i,k}^{\top}$ to retrieve the weighted average $R_t$. Here $R_t$ is a vector used in inference. The graph energy per sample is the two Gaussian error terms plus the Hopfield energy scaled by $\lambda$.

```math
\begin{aligned}
E_H(z_t;M_k) &= \frac{1}{2}\lVert z_t\rVert^2 - \frac{1}{\beta}\log\left(\sum_{i\in A}\exp(s_{i,t})\right),\\
E_t &= \frac{1}{2}\lVert e_{h,t}\rVert^2 + \frac{1}{2}\lVert e_{o,t}\rVert^2 + \lambda E_H(z_t;M_k),\\
z_{t+1} &= z_t-\eta\bigl[e_{h,t}-e_{o,t}W_o^\top+\lambda(z_t-R_t)\bigr].
\end{aligned}
```

Step 0 uses $z_0$ to produce $z_1$. Each subsequent step recomputes the terms from the new latent against the same snapshot. The demo takes three updates and supplies $z_3$ as its settled hidden state. [Numerical inference trace](step4.md#inference-from-step-0-to-the-final-hidden-state)

## Estimate the noise and update each supported prototype

After the final inference step, assign each finite settled training latent $z_b^\star$ to its nearest active prototype by squared Euclidean distance. Ties go to the lowest active row index. For each supported slot $i$, let $S_i$ contain its assigned samples, $n_i$ be their count, $D$ be the hidden width, and $\bar z_i$ be their mean. With a data mesh, the counts, means, and spread use the full logical batch.

In the equations below, use $\mathcal{R}_{i,k}$ for scalar measurement noise. The spread term estimates the variance of the assigned mean, averaged over latent coordinates. Larger spread lowers the gain at a given uncertainty. The floor supplies a positive noise estimate for a singleton or identical observations.

```math
\mathcal{R}_{i,k} = R_{\mathrm{floor}} +
\begin{cases}
\dfrac{\sum_{b\in S_i}\lVert z_b^\star-\bar z_i\rVert^2}{D\,n_i(n_i-1)}, & n_i>1,\\
0, & n_i=1.
\end{cases}
```

Apply the gain to the displacement toward $\bar z_i$. The measurement contracts uncertainty and the process noise refreshes it for a future update. The implementation evaluates the same equations using scaled ratios to avoid overflow when adding or multiplying large variances. [Kalman-inspired updater](../../fabricpc/hopfield/adaptation.py)

```math
\begin{aligned}
K_{i,k} &= \frac{P_{i,k}}{P_{i,k}+\mathcal{R}_{i,k}},\\
m_{i,k+1} &= m_{i,k} + K_{i,k}(\bar z_i-m_{i,k}),\\
P_{i,k+1} &= (1-K_{i,k})P_{i,k}+Q.
\end{aligned}
```

**Worked example.** For one scalar prototype, take $m=0$, $P=2$, $Q=0.25$, and $R_{\mathrm{floor}}=1$. The first two observations are $[1,3]$ and the next two are $[2,2]$. Both batches have mean $2$.

| Batch | Measurement noise | Gain | New prototype | New uncertainty |
| --- | --- | --- | --- | --- |
| First | $1+1=2$ | $1/2$ | $1$ | $1.25$ |
| Second | $1+0=1$ | $5/9$ | $14/9$ | $29/36$ |

The gain and uncertainty recurrence follow the scalar rule in *Dynamic Prototype Learning via Online Hybrid Kalman-Momentum Updates in Continuous Hopfield Networks*, §6. Step 5 uses dispersion of assigned training latents to measure noise, so the policy also works with regression. Hard assignment and one scalar per slot make this a Kalman-inspired rule for learning prototypes.

## What the next batch starts with

AdamW updates the model parameters. The bank update uses the detached hidden latents from before that parameter update. Prototypes, uncertainties, and counters commit together. Any nonfinite proposal or exhausted counter rejects the bank update. A slot without assignments keeps its uncertainty until its next supported update. [Trainer](../../fabricpc/training/trainer.py)

Batch $k+1$ starts at inference step 0 with fresh latents, updated model weights, and the committed bank snapshot. The next prototype update starts from the uncertainty saved with that snapshot. Both training callbacks expose it as `ctx.hopfield_kalman_state`. The iteration callback’s `ctx.state` holds the bank snapshot used for the batch that just finished. [Callback API](../user_guides/08_training_and_evaluation.md)

## Enable and verify checkpoint replay

Select the policy for one unclamped `HopfieldLinear` hidden node under `algorithm="pc"`.

```python
from fabricpc.hopfield import HopfieldKalmanConfig, initialize_hopfield_kalman
from fabricpc.training import evaluate, train

policy = HopfieldKalmanConfig("hidden", process_noise=0.25, noise_floor=1.0)
bank = initialize_hopfield_kalman(memory, initial_uncertainty=1.0)
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 1}, train_key,
    hopfield_kalman=policy, hopfield_kalman_state=bank,
)
metrics = evaluate(
    result.params, structure, test_loader, {}, eval_key,
    node_buffers={policy.node_name: result.hopfield_kalman_state.node_buffers()},
)
```

Evaluation uses a frozen bank with targets free. The checkpoint example restores the model, AdamW state, bank, uncertainty, counters, policy, graph settings, base key, and next epoch. The first batch of that epoch starts at inference step 0. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

```bash
python examples/hopfield_adaptive_bank.py --method kalman
```

## Verification

- **Gain and uncertainty.** Check two hand-calculated batches, variance averaged over coordinates, singleton behavior, support masks, and process noise applied once per supported update. [Updater tests](../../tests/test_hopfield_kalman.py)
- **Numerics and atomicity.** Cover finite observations, invalid scalars, mixed precision, detached inputs, large variances, and rollback of the entire bank when noise or a counter overflows. [Updater tests](../../tests/test_hopfield_kalman.py)
- **Training integration.** Compare the trainer with explicit fixed-bank steps and a separate full-batch update. Check both callbacks and the replicated state on two CPU devices. [Trainer tests](../../tests/test_hopfield_training.py)
- **Checkpoint replay.** Restore uncertainty that changed during training and check exact CPU agreement in the next bank, uncertainty, counters, model parameters, optimizer state, and metrics. [Checkpoint test](../../tests/test_hopfield_adaptation.py)
