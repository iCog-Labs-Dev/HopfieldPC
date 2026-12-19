"""Paired, target-clamped diagnostic trajectories. No learning inside a probe."""

import jax
import jax.numpy as jnp

from fabricpc.hopfield.functional import hopfield_retrieve
from fabricpc.nodes import JKUHopfieldLinear, StorkeyHopfield
from fabricpc.training import trainer
from scripts.latent_convergence_checkpointed import LAYERS, build

FIELDS = (
    "update",
    "distance",
    "prediction_error",
    "gap",
    "pc",
    "memory",
    "total",
    "cosine",
    "recall_error",
    "strength",
)


def graphs(dim, method, scale, budget):
    # Storkey uses the learned strength in its predictor. Vary ONLY its
    # explicit energy coefficient, including during parameter learning.
    class ScaledStorkey(StorkeyHopfield):
        @staticmethod
        def energy(params, inputs, state, aux, node_info):
            if aux is not None:
                w, strength = aux
                aux = w, scale * strength
            return StorkeyHopfield.energy(params, inputs, state, aux, node_info)

    off = build(dim, method, off=True, budget=budget)
    if scale == 0 or method == "vanilla":
        return off, off
    on = build(
        dim,
        method,
        strength=0.1 * scale,
        budget=budget,
        storkey=StorkeyHopfield if scale == 1 else ScaledStorkey,
    )
    return on, off


def rms(x):
    return jnp.sqrt(jnp.mean(jnp.square(x), axis=(-2, -1)))


def make_probe(on, off, method, scale, horizon):
    """Axes are arm, layer, field, step. At t, gradients and mu refer to z_t."""

    @jax.jit
    def probe(params, batch, key, buffers):
        clamps = trainer.build_clamps(batch, on, clamp_target=True)
        start = trainer.initialize_graph_state(
            on,
            trainer.batch_size_of(batch, on),
            key,
            clamps=clamps,
            params=params,
            node_buffers=buffers,
        )
        p = params.nodes["h3"]
        strength = 0.1 * scale
        if method == "storkey":
            strength = scale * jax.nn.softplus(p.biases["hopfield_strength"]).squeeze()
        elif method == "vanilla":
            strength = 0.0

        def trace(graph):
            solver = graph.config["inference"]
            initial = solver.begin_segment(params, start, clamps, graph)

            def advance(state, _):
                after = solver.inference_step(
                    params, state, clamps, graph, solver.config
                )
                # Compare vector fields at exactly the same z, not two
                # independently evolved trajectories.
                plain = after
                if graph is not off:
                    plain = solver.inference_step(
                        params, state, clamps, off, solver.config
                    )
                z = state.nodes["h3"].z_latent
                recall = 0.0
                if method == "jku":
                    recall = rms(
                        z
                        - hopfield_retrieve(
                            z, p.weights[JKUHopfieldLinear.pattern_parameter]
                        )[0]
                    )
                elif buffers is not None:
                    bank = buffers["h3"]
                    recall = rms(
                        z
                        - hopfield_retrieve(
                            z,
                            bank["hopfield_memory"],
                            active_mask=bank["hopfield_active_mask"],
                        )[0]
                    )

                def measure(k):
                    current = state.nodes[k].z_latent
                    node = after.nodes[k]
                    total = node.latent_grad
                    pc = plain.nodes[k].latent_grad
                    memory = total - pc
                    denom = rms(pc) * rms(memory)
                    cosine = jnp.clip(
                        jnp.mean(pc * memory) / jnp.maximum(denom, 1e-30), -1, 1
                    )
                    # Zero placeholders for undefined cosine and unavailable
                    # recall are excluded from reports.
                    return jnp.stack(
                        [
                            rms(node.z_latent - current),
                            rms(current - node.z_mu),
                            rms(pc),
                            rms(memory),
                            rms(total),
                            cosine,
                            recall if k == "h3" else 0.0,
                            strength if graph is not off and k == "h3" else 0.0,
                        ]
                    )

                return after, (
                    tuple(state.nodes[k].z_latent for k in LAYERS),
                    jnp.stack([measure(k) for k in LAYERS]),
                )

            end, (states, metrics) = jax.lax.scan(
                advance, initial, None, length=horizon
            )
            distances = jnp.stack(
                [rms(z - end.nodes[k].z_latent) for k, z in zip(LAYERS, states)]
            )
            return states, metrics.transpose(1, 2, 0), distances

        a = trace(on)
        b = trace(off) if on is not off else a
        gap = jnp.stack([rms(x - y) for x, y in zip(a[0], b[0])])

        def pack(result):
            _, m, d = result
            return jnp.concatenate(
                [m[:, :1], d[:, None], m[:, 1:2], gap[:, None], m[:, 2:]], axis=1
            )

        return jnp.stack([pack(a), pack(b)])

    return probe
