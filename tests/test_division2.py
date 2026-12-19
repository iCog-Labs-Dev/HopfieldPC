"""Small deterministic checks without network access or TFDS downloads."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import jax
import numpy as np

from experiments.division2.plots import relative_distance
from experiments.division2.probe import graphs, make_probe
from experiments.division2.run import classifier, experiment, plan
from scripts.latent_convergence_checkpointed import (
    DATA,
    METHODS,
    build,
    initialize_run,
    trainer,
)
from scripts.latent_convergence_checkpointed import make_probe as original_probe


class Tiny:
    def __init__(self, *args, **kwargs):
        self.ds = [(np.ones((4, 784), np.float32), np.eye(10, dtype=np.float32)[:4])]

    def __iter__(self):
        return iter(self.ds)

    def __len__(self):
        return 1


class DivisionTests(unittest.TestCase):
    def test_separate_sweeps(self):
        jobs = list(plan("both", METHODS))
        self.assertEqual(len(set(jobs)), 45)
        self.assertEqual(len(jobs), 45)
        self.assertTrue(all(s == 1 or b == 20 for _, s, b in jobs))

    def test_reference_requires_stability(self):
        x = np.zeros((1, 2, 3, 10, 40))
        x[:, :, :, 1, :10] = 1
        x[0, 1, 2, 0, -1] = 0.1
        _, t = relative_distance(x)
        np.testing.assert_array_equal(t[0], [[10, 10, -1], [10, 10, -1]])

    def test_solver_and_ablation(self):
        batch = trainer.convert_batch(Tiny().ds[0])
        for m in METHODS:
            with self.subTest(method=m):
                on, off = graphs(784, m, 1.0, 20)
                p, key, _, bank, buf, _ = initialize_run(on, m, 0)
                if bank is not None:
                    buf = {"h3": bank.node_buffers()}
                a = np.asarray(make_probe(on, off, m, 1.0, 24)(p, batch, key, buf))
                ref = np.asarray(
                    original_probe(build(784, m), build(784, m, True), 24)(
                        p, batch, key, buf
                    )
                )
                np.testing.assert_allclose(
                    a[:, :, 0], ref[:, :2].transpose(1, 0, 2), atol=1e-7
                )
                np.testing.assert_allclose(a[0, :, 3, 1:], ref[:, 2, :-1], atol=1e-7)
                np.testing.assert_allclose(a[:, :, 0], a[:, :, 6] * 0.05, atol=1e-7)
                np.testing.assert_allclose(a[:, :2, 5], 0, atol=1e-7)
                np.testing.assert_allclose(a[1, :, 5], 0)
                if m != "vanilla":
                    self.assertGreater(a[0, 2, 5].max(), 0)
                if m == "storkey":
                    # Same mu at the initial z and no loss of learned projection.
                    np.testing.assert_allclose(a[0, :, 2, 0], a[1, :, 2, 0])
                    self.assertAlmostEqual(float(a[0, 2, 9, 0]), 1.0, places=5)
                    for graph in (on, off):
                        correct = classifier(graph)(
                            p, batch, jax.random.fold_in(key, 0), buf
                        )
                        expected = trainer.evaluate(
                            p, graph, Tiny(), {}, key, node_buffers=buf
                        )
                        self.assertAlmostEqual(float(correct) / 4, expected["accuracy"])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(out=Path(tmp), epochs=1, batches=1, seeds=[0], horizon=40)
            DATA["tiny"] = (Tiny, 784)
            self.addCleanup(DATA.pop, "tiny")

            def train():
                experiment(args, "tiny", "ema", 0.5, 10, Tiny())
                with np.load(next((args.out / "tiny").glob("*.npz"))) as file:
                    return [file[k] for k in ["traces", "accuracy", "energy"]]

            train()
            args.epochs = 2
            resumed = train()
            args.out = Path(tmp) / "full"
            for a, b in zip(resumed, train()):
                np.testing.assert_allclose(a, b, atol=1e-7)
