# Step 3 — Adaptive Hopfield memory with EMA

[Step 2](step2.md) gives a hidden node a bank of prototype vectors and keeps those vectors fixed throughout training and evaluation. Step 3 adds an opt-in **exponential moving average (EMA)** update between training batches. Each batch reads one bank snapshot for its entire inference episode. Once the hidden latents settle, the trainer uses them to update the prototypes for the next batch.

## Ordinary predictive coding

Consider one sample in the demo's input → hidden → output graph. Let $x$ be the clamped input, $z_t$ the current hidden latent, and $u_t$ the current output latent, written as row vectors. During training, $u_t$ is held at the target. The example uses identity activations, unit Gaussian precision, and `InferenceSGD` with zero latent decay. At the start of each batch its free latents are drawn from a zero-mean normal distribution with standard deviation $0.2$. [Demo graph](../../examples/hopfield_fixed_bank.py)

**1. Compute the predictions.** The hidden node inherits the `Linear` predictor. With weights $W_h,W_o$ and biases $b_h,b_o$, hidden and output predictions are

$$
\mu_h=xW_h+b_h,\qquad \mu_{o,t}=z_tW_o+b_o.
$$

The implementation stores predictions in `z_mu` and the variables being inferred in `z_latent`. [Linear predictor](../../fabricpc/nodes/linear.py)

**2. Form the prediction errors.** Subtract each prediction from that node's current latent. Predictions and errors are vectors.

$$
e_{h,t}=z_t-\mu_h,\qquad e_{o,t}=u_t-\mu_{o,t}.
$$

**3. Calculate the energy.** Each Gaussian predictive-coding energy is a scalar equal to half the squared norm of its error. The ordinary graph energy for this sample is

$$
E_{\mathrm{PC},t}=\tfrac12\lVert e_{h,t}\rVert^2+\tfrac12\lVert e_{o,t}\rVert^2.
$$

**4. Update the hidden state.** The hidden latent appears in its own error and in the output prediction. Differentiating both energy terms gives the ordinary hidden gradient. A free hidden latent takes an SGD step with inference rate $\eta$. A clamped latent keeps its assigned value.

$$
g_{\mathrm{PC},t}=e_{h,t}-e_{o,t}W_o^\top,\qquad
z_{t+1}=z_t-\eta g_{\mathrm{PC},t}.
$$

## Where Hopfield enters the hidden-state update

**Read the current bank.** Query the batch's bank $M_k$ with $z_t$. For each active row $m_i$ in $A$, compute a score $s_i$ and a softmax weight $p_i$. Masked rows have weight zero. The positive scalar $\beta$ controls retrieval sharpness.

$$
s_i=\beta z_t m_i^\top,\qquad
p_i=\frac{\exp(s_i)}{\sum_{j\in A}\exp(s_j)},\qquad
R_t=\sum_{i\in A}p_i m_i.
$$

**Hopfield energy.** Take half the squared norm of the hidden latent, then subtract the log-sum-exp of the active scores divided by $\beta$.

```math
E_H(z_t; M_k) = \frac{1}{2}\lVert z_t\rVert^2 - \frac{1}{\beta}\log\left(\sum_{i\in A}\exp(s_i)\right).
```

**Total graph energy per sample.** Add the scaled Hopfield energy to the hidden and output Gaussian energies, which together give the predictive-coding energy. The scale $\lambda$ is `hopfield_strength`.

```math
E_t = E_{\mathrm{PC},t} + \lambda E_H(z_t; M_k).
```

**Take the combined step.** Differentiating the added energy gives $\lambda(z_t-R_t)$. This is where Hopfield retrieval enters the hidden-state update.

$$
\begin{aligned}
z_{t+1}&=z_t-\eta\bigl[g_{\mathrm{PC},t}+\lambda(z_t-R_t)\bigr]\\
       &=z_t-\eta g_{\mathrm{PC},t}+\eta\lambda(R_t-z_t).
\end{aligned}
$$

The last term pulls the hidden vector toward the retrieved vector while the predictive-coding term accounts for the graph's prediction errors. The next inference step uses the new $z_{t+1}$ with the same $M_k$. Earlier EMA writes affect inference through the values in $M_k$. The next EMA write happens at the training batch boundary. [Hopfield energy hook](../../fabricpc/nodes/hopfield_linear.py) · [Inference solver](../../fabricpc/core/inference.py)

On the demo's first training sample, $z_0\approx(-0.0258,-0.1546)$ and $\mu_h\approx(-0.0523,-0.3688)$ give $e_{h,0}\approx(0.0265,0.2142)$. The bank returns $R_0\approx(0.2790,0.4903)$. After both gradient contributions, $z_1\approx(0.0355,-0.1279)$. The stored memory rows have the same values throughout all three inference steps.

## What EMA means

An **exponential moving average** gradually moves a stored prototype toward the mean of the settled training latents assigned to it. The scalar rate $\alpha$ controls the move. At $\alpha=0.25$, an eligible row keeps 75% of its old value and takes 25% of the new mean. Each later update of that row multiplies the influence of older means by $1-\alpha$. The inference rate $\eta$ moves the hidden latent within a batch. The EMA rate $\alpha$ moves the stored prototype between training batches.

## Where the patterns live

The bank $M_k$ is a matrix of $N$ rows, where each row $m_{i,k}$ is one $D$-component prototype. The boolean vector $a$ says which rows are active.

$$
M_k=\begin{bmatrix}m_{0,k}\\ \vdots\\ m_{N-1,k}\end{bmatrix}\in\mathbb{R}^{N\times D},
\qquad a\in\{0,1\}^N.
$$

| Field in `HopfieldEMAState` | What it holds |
| --- | --- |
| `memory` | The prototype matrix of shape `[N, D]`. Choose $N$ for the number of slots and $D$ to match the hidden width. |
| `active_mask` | The fixed boolean mask of shape `[N]`. Only active slots can be read or updated. |
| `version` | Number of accepted bank updates, at most one per training batch. |
| `observation_counts` | Cumulative accepted observations assigned to each slot. |
| `update_counts` | Number of accepted batches in which each slot received observations. |

A width of 1 gives a one-component vector. A capacity of 1 gives one slot. Each retrieval score and weight is a scalar, while the retrieved vector has $D$ components. EMA changes existing rows and keeps the capacity and mask fixed.

The trainer carries this state alongside the model parameters and optimizer state. At the start of each batch it passes `memory` and `active_mask` into the hidden node's `NodeState.buffers` using Step 2's buffer keys. All samples in the batch share these arrays. The node's `z_latent` has shape `[B, D]`, one query per sample. The counters stay in the trainer's EMA state. AdamW receives only the model parameters and their weight gradients. [Trainer integration](../../fabricpc/training/trainer.py)

### How the initial values are chosen

The caller supplies the initial prototypes. The demo starts with three hand-picked two-component rows and activates the first and third.

$$
M_0=\begin{bmatrix}
1.0 & 0.25\\
4.0 & -2.0\\
-0.5 & 0.75
\end{bmatrix},
\qquad a=(1,0,1).
$$

For a dataset, choose representative training-set hidden latents in the same feature space. For example, given a group $C_i$ of training latents $h_b$, you can initialize one row to their centroid, $m_{i,0}=\frac{1}{|C_i|}\sum_{b\in C_i}h_b$. `initialize_hopfield_ema` keeps the supplied values, validates the bank and mask on the host, and starts the version and per-slot counters at zero. Omitting the mask activates every row. [Demo bank](../../examples/hopfield_adaptive_bank.py) · [Bank initialization](../../fabricpc/hopfield/adaptation.py)

## How a stored pattern updates

The observations are the selected hidden node's **settled training latents** from the current batch. They were computed using the old model weights and old bank, with inputs and targets clamped. Assignment reads only the detached hidden vectors. A target can still influence those vectors through predictive-coding inference.

**1. Assign the observations.** Assign each finite settled hidden vector $z_b^\star$ to the nearest active row of the bank used for inference, $M_k$. If squared Euclidean distances tie, the lowest active row index wins. Let $S_i$ be the set of observation indices assigned to row $i$.

$$
i_b = \arg\min_{i\in A} \lVert z_b^\star-m_{i,k}\rVert_2^2,
\qquad
\bar z_i = \frac{1}{|S_i|}\sum_{b\in S_i} z_b^\star \quad (|S_i|>0).
$$

The implementation scales each observation–prototype difference before squaring and compares its exponent and fraction separately. This preserves comparisons across very small and very large distances and keeps an unrelated batch outlier from changing another observation's assignment.

**2. Propose the new rows.** Move each active row with observations toward its assigned mean. The rate `alpha` must be in $(0,1]$.

$$
m_{i,k+1}=
\begin{cases}
(1-\alpha)m_{i,k}+\alpha\bar z_i & i\in A,\ |S_i|>0,\\
m_{i,k} & \text{otherwise}.
\end{cases}
$$

For example, suppose two active rows start at $(0,0)$ and $(4,0)$ and the settled batch is $(2,0), (0,2), (5,0)$. The first observation ties and goes to row 0. The two assigned means are $(1,1)$ and $(5,0)$. With $\alpha=0.25$, the stored rows become $(0.25,0.25)$ and $(4.25,0)$. An active row that receives no observations keeps its old value. An inactive row keeps its stored value and stays masked.

**3. Validate and commit.** The updater ignores nonfinite observation rows. The bank and counters advance together when the batch has usable observations, the proposed active rows are finite, and the counters can represent the update. Otherwise $M_{k+1}=M_k$ and the counters stay unchanged. With a data mesh, assigned counts and means are computed over the full logical batch and each device carries the full bank. [EMA update](../../fabricpc/hopfield/adaptation.py)

| Scenario | What happens to the stored prototypes |
| --- | --- |
| Any inference step within a batch | The bank is read-only. The hidden latent and its retrieval weights can change. |
| End of a training batch with EMA enabled | One valid update moves the active rows that received observations. The next batch sees the new bank. Rows with no assignments keep their values. |
| No finite observations or a rejected proposal | The bank and counters stay as they were. |
| Fixed-bank training or evaluation | The supplied bank stays fixed throughout the run. |

At $\lambda=0$, the hidden update follows ordinary predictive coding. If the caller still enables the EMA policy, the settled training latents can update the bank at the batch boundary.

## Overall training and evaluation flow

~~~mermaid
flowchart TD
    A["Batch starts with model weights and the current bank"] --> B["Attach the bank and mask to the hidden node"]
    B --> C["Clamp inputs and targets and run predictive-coding inference"]
    C --> D["Capture settled hidden latents and compute model weight gradients"]
    D --> E["Apply AdamW to the model parameters"]
    E --> F["Use pre-AdamW latents to propose and validate the EMA bank"]
    F --> G["Return the new parameters and the accepted bank together"]
    G --> H["Next batch reads the new snapshot"]
~~~

The two updates use the same finished inference episode. AdamW updates the weights and biases. The EMA update uses the already-computed latents from before AdamW. The CPU example verifies that the two outputs resume together after a checkpoint.

The inference episode reads its bank snapshot using Step 2's masked dot-product softmax. EMA writes use Euclidean distance. The two rules can favor different prototypes when the prototype norms differ.

For evaluation, pass a snapshot of the final bank to the existing `evaluate` API. Inputs are clamped, targets stay free, and the bank and model weights stay fixed. Calling `train` with the Step 2 `node_buffers` argument gives the original fixed-bank behavior. [Training and evaluation APIs](../../fabricpc/training/trainer.py)

At a batch or epoch callback, `ctx.hopfield_ema_state` holds the committed bank and counters that go with `ctx.params` and `ctx.opt_state`. Use that state to save a checkpoint or obtain the current bank for evaluation. In a batch callback, `ctx.state` carries the earlier snapshot used during that batch's inference. [Callback API](../user_guides/08_training_and_evaluation.md)

## Enable Step 3 and run the checkpoint example

The current trainer enables EMA for one unclamped `HopfieldLinear` hidden node under `algorithm="pc"`. Use the finalized node name in the policy. Pass its bank as `hopfield_ema_state`. Runtime buffers for other nodes can still be supplied through `node_buffers`.

~~~python
from fabricpc.hopfield import HopfieldEMAConfig, initialize_hopfield_ema
from fabricpc.training import evaluate, train

policy = HopfieldEMAConfig(node_name="hidden", alpha=0.25)
bank = initialize_hopfield_ema(memory, active_mask=active_mask)
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 1}, train_key,
    hopfield_ema=policy, hopfield_ema_state=bank,
)
metrics = evaluate(
    result.params, structure, test_loader, {}, eval_key,
    node_buffers={policy.node_name: result.hopfield_ema_state.node_buffers()},
)
~~~

The example's epoch callback saves the parameters, optimizer state, committed `hopfield_ema_state`, policy and graph settings, base training key, and next epoch. Restore those values and replay the same batch order to match uninterrupted training. The example uses one batch per epoch and checks exact CPU equality for the next bank, counters, parameters, optimizer state, and metrics. [Checkpoint example](../../examples/hopfield_adaptive_bank.py)

~~~bash
python examples/hopfield_adaptive_bank.py
~~~

## Verification

- **Does the memory pull the hidden state as the equation predicts?** The Step 2 adapter tests measure the added gradient at known latents, compare zero coupling with ordinary `Linear`, and check that the solver respects clamps. This isolates the read from the EMA write. [Adapter tests](../../tests/test_hopfield_linear.py)
- **Do the intended rows move by the intended amount?** Hand-calculated means and a deliberate tie check the assignment, update rate, and determinism. Mixed-scale inputs check that outliers leave other assignments intact. The tests also cover inactive and unused rows, dtype, detached observations, nonfinite inputs, and exhausted counters. [EMA tests](../../tests/test_hopfield_adaptation.py)
- **Does each batch see the right snapshot?** The trainer test compares an adaptive run with explicit fixed-bank steps and EMA updates. It checks the snapshot read by inference and the committed bank visible to both callbacks. Two-device coverage checks that both shards contribute to the same replicated bank. [Training tests](../../tests/test_hopfield_training.py)
- **Does resuming preserve what was learned?** The checkpoint test saves and restores from disk, then compares the next bank, counters, parameters, optimizer state, and metrics with uninterrupted training. This catches missing state even when the restored prototypes look right. [Checkpoint tests](../../tests/test_hopfield_adaptation.py)

~~~bash
XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu \
    python -m pytest tests/test_hopfield_linear.py tests/test_hopfield_adaptation.py \
    tests/test_hopfield_training.py tests/test_hopfield_checkpoint.py -q
~~~
