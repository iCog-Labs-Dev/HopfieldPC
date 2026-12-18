# JKU Hopfield attractor in FabricPC

JKU refers to Johannes Kepler University Linz. Hubert Ramsauer and colleagues proposed the continuous modern Hopfield network in *Hopfield Networks is All You Need* (ICLR 2021). It retrieves a pattern by taking a softmax-weighted average of stored patterns. The authors released the reference implementation as `hopfield-layers`. [Paper](https://arxiv.org/html/2008.02217) · [Reference implementation](https://github.com/ml-jku/hopfield-layers)

## Inside a FabricPC training batch

**Initialize the batch.** FabricPC clamps the inputs and training targets and initializes the free hidden states at $z_0$. Each `JKUHopfieldLinear` node has its own trainable lookup table $M$ in its parameters. One retrieval head uses that table for both keys and values. [State initialization](../../fabricpc/graph_initialization/state_initializer.py#L380-L436) · [JKU node](../../fabricpc/nodes/jku_hopfield.py)

**Predict and compute the error.** At inference step $t$, the inherited linear prediction uses the preceding layer’s current state to compute $\mu_t=f(z_{\mathrm{prev},t}W+b)$. The hidden prediction error is $z_t-\mu_t$. [FabricPC forward pass](../../fabricpc/nodes/base.py#L488-L504)

**Retrieve and compute the energy.** JKU enters here, during the hidden node’s energy calculation. Start the retrieval at $q_0=\operatorname{sg}(z_t)$, where $\operatorname{sg}$ stops the gradient through the initial query. Each pass computes association weights $p_j$ and a new query $q_j$. The inverse temperature $\beta$ controls the sharpness of the weights. The final query $q_R$ is the recalled vector $a_t$. [Paper, Eq. (3)](https://arxiv.org/html/2008.02217) · [Node energy](../../fabricpc/nodes/jku_hopfield.py#L97-L130)

```math
p_j=\operatorname{softmax}(\beta q_{j-1}M^\top),\qquad
q_j=p_jM,\qquad a_t=q_R.
```

The node adds the recall loss $\ell_{\mathrm{recall}}=\tfrac{\lambda}{2}\lVert z_t-a_t\rVert^2$ to its prediction-error energy.

**Update the free latents and repeat.** FabricPC accumulates the ordinary PC gradient $g_{\mathrm{PC},t}$, including downstream errors, and the JKU contribution $\lambda(z_t-a_t)$. With inference SGD, the hidden-state update is

```math
z_{t+1}=z_t-\eta_{\mathrm{infer}}\big[g_{\mathrm{PC},t}+\lambda(z_t-a_t)\big].
```

Step 0 produces $z_1$. Step 1 recomputes the prediction, error, retrieval, and energy using $z_1$. Each step uses the same table $M$ until inference ends. [Inference loop](../../fabricpc/core/inference.py#L135-L226)

## Lookup-table update after inference

After the final PC step, hold the $B$ settled hidden states $z_b^\star$ fixed. FabricPC differentiates the mean recall loss through retrieval with respect to $M$, and AdamW applies that gradient to the lookup table.

```math
g_M=\nabla_M\frac{1}{B}\sum_{b=1}^{B}
  \ell_{\mathrm{recall}}(z_b^\star;M).
```

The next batch starts at inference step 0 with the updated table. AdamW carries its optimizer state to the next update. [Local parameter gradients](../../fabricpc/core/learning.py) · [AdamW update](../../fabricpc/hopfield/benchmarks/frozen_energy.py#L406-L426)
