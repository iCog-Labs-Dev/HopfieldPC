"""Automatic thresholds against values saved from the Experiment 4 reference."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from fabricpc.hopfield import HopfieldDynamicConfig
from fabricpc.hopfield import dynamic_thresholds as rules

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "hopfield_dynamic.json").read_text(
        encoding="utf-8"
    )
)
CONFIG = HopfieldDynamicConfig(node_name="embedding")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-12)


def test_reference_commit_is_recorded():
    assert len(REFERENCE["reference"]["commit"]) == 40


@pytest.mark.parametrize("case", REFERENCE["thresholds"])
def test_thresholds_match_reference(case):
    scale, accuracy = case["variance_scale"], case["accuracy"]

    betas = jax.jit(rules.dynamic_betas, static_argnums=0)(case["dim"], case["active"])
    close(betas, (case["beta_read"], case["beta_write"]))

    # The batch update traces these two rules, so check them under JIT.
    noises = jax.jit(lambda s, a: rules.dynamic_noises(CONFIG, s, a))(scale, accuracy)
    np.testing.assert_allclose(
        noises, (case["process_noise"], case["observation_noise"]), rtol=1e-5, atol=1e-7
    )
    close(
        jax.jit(rules.uncertainty_bounds)(scale),
        (case["uncertainty_min"], case["uncertainty_max"]),
    )

    process, observation = rules.dynamic_noises(CONFIG, scale, accuracy)
    close((process, observation), (case["process_noise"], case["observation_noise"]))
    # Experiment 4 uses the epoch's observation noise as its structural noise.
    close(observation, case["structural_noise"])
    close(
        rules.support_thresholds(case["samples"], case["active"], case["dim"]),
        (case["min_mass"], case["min_squared_mass"], case["min_effective_samples"]),
    )
    close(rules.smoothing_factor(CONFIG), case["smoothing"])
    close(rules.repulsion_similarity(CONFIG), case["repulsion_similarity"])
    close(
        rules.split_uncertainty(CONFIG, scale, observation), case["split_uncertainty"]
    )
    for norm, deviation, expected in case["split_scales"]:
        close(rules.split_scale(CONFIG, norm, deviation), expected)


def test_steady_state_is_a_fixed_point():
    q, r = 0.01, 0.05
    p = rules.steady_state_uncertainty(q, r)
    close((1 - p / (p + r)) * p + q, p)


def test_repulsion_similarity_never_goes_negative():
    config = HopfieldDynamicConfig(node_name="embedding", tau_coal=0.05)
    assert rules.repulsion_similarity(config) == 0.0
