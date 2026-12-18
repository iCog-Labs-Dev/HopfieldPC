# Step 6 — Hybrid Kalman–momentum Hopfield memory

The hybrid uses momentum to smooth a prototype’s movement across training batches and a Kalman-inspired gain to scale that movement. Each supported prototype commits a new position, velocity, and scalar uncertainty after inference. [Hybrid updater](../../fabricpc/hopfield/adaptation.py)

## Bank state and initialization

`HopfieldHybridState` stores the prototype bank, active mask, version, and per-slot counters. It also stores one velocity vector of shape `[D]` and one scalar uncertainty per slot. Velocities start at zero. Uncertainty starts at the supplied $P_0$, which defaults to $1$. Both arrays use the Hopfield working dtype, at least float32. [State and initializer](../../fabricpc/hopfield/adaptation.py)

| Setting | What it controls |
| --- | --- |
| $\gamma$ (`gamma`) | Momentum coefficient in $[0,1)$. Higher values put more weight on the previous velocity. |
| $Q$ (`process_noise`) | Nonnegative uncertainty added per accepted update of a supported slot. |
| $R_{\mathrm{floor}}$ (`noise_floor`) | Positive noise added to the variance estimate of the assigned mean. |

## Inference from step 0 to the settled hidden state

Batch $k$ initializes its hidden latent $z_0$ and reads the prototypes and mask from bank $M_k$. During training, inputs $x$ and targets $y$ are clamped. In the demo’s linear, unit-precision Gaussian graph, the model makes the following predictions and errors from the current latent $z_t$.

```math
\begin{aligned}
\mu_h &= xW_h+b_h, &\qquad \mu_{o,t} &= z_tW_o+b_o,\\
e_{h,t} &= z_t-\mu_h, & e_{o,t} &= y-\mu_{o,t}.
\end{aligned}
```

The Hopfield adapter scores each active prototype with $s_{i,t}=\beta z_t m_{i,k}^{\top}$. It uses the softmax of those scores to retrieve their weighted average $r_t$. The Gaussian prediction errors and Hopfield term give the energy whose gradient updates the hidden state.

```math
\begin{aligned}
E_H(z_t;M_k) &= \frac{1}{2}\lVert z_t\rVert^2 - \frac{1}{\beta}\log\left(\sum_{i\in A}\exp(s_{i,t})\right),\\
E_t &= \frac{1}{2}\lVert e_{h,t}\rVert^2 + \frac{1}{2}\lVert e_{o,t}\rVert^2 + \lambda E_H(z_t;M_k),\\
z_{t+1} &= z_t - \eta\bigl[e_{h,t}-e_{o,t}W_o^\top+\lambda(z_t-r_t)\bigr].
\end{aligned}
```

Step 0 produces $z_1$ from $z_0$. Step 1 recomputes the predictions, errors, retrieval, and energy using $z_1$ and the same bank snapshot. The demo takes three updates, ending at $z_3$. The first demo sample moves from approximately $(-0.0258,-0.1546)$ to $(0.0355,-0.1279)$ on the first update and ends at $(0.1359,-0.0905)$. [Numerical inference trace](step4.md#inference-from-step-0-to-the-final-hidden-state)

## Where the hybrid update enters

At the batch boundary, assign each finite, detached settled latent $z_b^\star$ to its nearest active prototype by squared Euclidean distance. The lowest active index wins a tie. For slot $i$, the same assigned sample set $S_i$ supplies its count $n_i$, mean $\bar z_i$, and measurement noise. With $D$ latent coordinates, the noise is the floor plus the variance estimate of the assigned mean averaged across features. A singleton uses the floor. [Noise estimator](step5.md#estimate-the-noise-and-update-each-supported-prototype)

```math
\mathcal{R}_{i,k} = R_{\mathrm{floor}} +
\begin{cases}
\dfrac{\sum_{b\in S_i}\lVert z_b^\star-\bar z_i\rVert^2}{D\,n_i(n_i-1)}, & n_i>1,\\
0, & n_i=1.
\end{cases}
```

First smooth the current displacement into the velocity. Then compute the gain from the stored uncertainty and the noise estimate. Apply that gain to the position update and store the full smoothed velocity for the next supported update.

```math
\begin{aligned}
v_{i,k+1} &= \gamma v_{i,k} + (1-\gamma)(\bar z_i-m_{i,k}),\\
K_{i,k} &= \frac{P_{i,k}}{P_{i,k}+\mathcal{R}_{i,k}},\\
m_{i,k+1} &= m_{i,k} + K_{i,k}v_{i,k+1},\\
P_{i,k+1} &= (1-K_{i,k})P_{i,k}+Q.
\end{aligned}
```

**Worked example.** Start a scalar prototype with $m=0$, $v=0$, and $P=2$. Set $\gamma=0.5$, $Q=0.25$, and $R_{\mathrm{floor}}=1$. Both batches below have mean $2$.

| Assigned latents | Noise | Gain | New velocity | New prototype | New uncertainty |
| --- | --- | --- | --- | --- | --- |
| $[1,3]$ | $2$ | $1/2$ | $1$ | $1/2$ | $5/4$ |
| $[2,2]$ | $1$ | $5/9$ | $5/4$ | $43/36$ | $29/36$ |

With $\gamma=0$, the prototype and uncertainty updates match Kalman-only when the hybrid state is representable. For nonzero momentum, a gain that rounds to $1$ in the working dtype gives the momentum-only movement. A nonfinite proposal, an exhausted counter, or a batch without usable observations skips the bank update. [Hybrid tests](../../tests/test_hopfield_hybrid.py)

## What the next batch carries forward

AdamW updates model parameters. The hybrid uses latents settled before that update. Across a data mesh, all shards contribute to the same slot statistics and every device receives the committed state. Batch $k+1$ starts from fresh latents at step 0, the updated weights, and the committed bank. Its next bank update uses the saved velocity and uncertainty. [Trainer](../../fabricpc/training/trainer.py)

## Enable the hybrid and verify checkpoint replay

Select the policy for one unclamped `HopfieldLinear` hidden node under `algorithm="pc"`. Both training callbacks expose the committed bank as `ctx.hopfield_hybrid_state`.

```python
from fabricpc.hopfield import HopfieldHybridConfig, initialize_hopfield_hybrid
from fabricpc.training import evaluate, train

policy = HopfieldHybridConfig("hidden", gamma=0.5, process_noise=0.25, noise_floor=1.0)
bank = initialize_hopfield_hybrid(memory, initial_uncertainty=1.0)
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 1}, train_key,
    hopfield_hybrid=policy, hopfield_hybrid_state=bank,
)
metrics = evaluate(
    result.params, structure, test_loader, {}, eval_key,
    node_buffers={policy.node_name: result.hopfield_hybrid_state.node_buffers()},
)
```

Evaluation uses a frozen bank with targets free. The checkpoint example saves the committed bank, velocity, uncertainty, counters, policy, model parameters, AdamW state, graph settings, base key, and next epoch. The restored epoch’s first batch starts at inference step 0. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

```bash
python examples/hopfield_adaptive_bank.py --method hybrid
```

## Verification

- **Update equations.** Check two hand-calculated updates and the Kalman-only and momentum-only limits. Check unsupported slots, masks, detached inputs, mixed precision, and atomic rejection. [Updater tests](../../tests/test_hopfield_hybrid.py)
- **Trainer.** Compare the trainer with an explicit fixed-bank inference step and a full-batch reference update. Check on two CPU devices that both shards contribute to the same statistics, and that the next inference reads the exact committed snapshot. [Trainer tests](../../tests/test_hopfield_training.py)
- **Checkpoint.** Restore a nonzero velocity and adjusted uncertainty. Check exact CPU replay of the next bank, velocity, uncertainty, counters, model weights, optimizer state, and metrics. [Checkpoint test](../../tests/test_hopfield_adaptation.py)
