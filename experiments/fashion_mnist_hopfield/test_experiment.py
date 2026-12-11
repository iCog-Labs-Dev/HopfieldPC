import jax
import numpy as np
import optax
from numpy.testing import assert_allclose, assert_array_equal

from experiments.fashion_mnist_hopfield import run
from fabricpc.graph_initialization import initialize_params
from fabricpc.training import evaluate


def test_paired_data(monkeypatch):
    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, (30, 28, 28, 1), dtype=np.uint8)
    labels = np.repeat(np.arange(10), 3)
    monkeypatch.setattr(
        run.FewShotLoader, "_load_raw_split", classmethod(lambda *_: (images, labels))
    )
    settings = run.Settings(shots_per_class=2, bank_capacity=4, batch_size=8)
    left = run.train_loader(settings, seed=3)
    right = run.train_loader(settings, seed=3)
    assert_array_equal(np.bincount(left.labels), np.full(10, 2))
    for _ in range(2):
        left_batches, right_batches = list(left), list(right)
        assert [len(x) for x, _ in left_batches] == [8, 8, 4]
        for (left_x, left_y), (right_x, right_y) in zip(left_batches, right_batches):
            assert_array_equal(left_x, right_x)
            assert_array_equal(left_y, right_y)

    first = next(iter(run.test_loader(left_batches, seed=3, noise=2.0)))
    second = next(iter(run.test_loader(left_batches, seed=3, noise=2.0)))
    clean = next(iter(run.test_loader(left_batches, seed=3, noise=0.0)))
    assert_array_equal(first[0], second[0])
    assert_array_equal(first[1], clean[1])
    assert not np.array_equal(first[0], clean[0])


def test_matched_graphs_and_ema_updates():
    settings = run.Settings(epochs=1, bank_capacity=3)
    rng = np.random.default_rng(9)
    images = rng.normal(size=(8, 784)).astype(np.float32)
    labels = np.eye(10, dtype=np.float32)[np.arange(8)]
    batches = [(images[:4], labels[:4]), (images[4:], labels[4:])]
    key = jax.random.PRNGKey(11)
    graphs = {arm: run.make_graph(arm, settings) for arm in run.ARMS}
    params = {arm: initialize_params(graph, key) for arm, graph in graphs.items()}
    for arm in run.ARMS:
        for name in params["plain"].nodes:
            if arm == "storkey" and name == run.MEMORY_NODE:
                continue
            baseline_leaves = jax.tree.leaves(params["plain"].nodes[name])
            paired_leaves = jax.tree.leaves(params[arm].nodes[name])
            for baseline, paired in zip(baseline_leaves, paired_leaves, strict=True):
                assert_array_equal(baseline, paired)

    bank = run.initial_bank(
        graphs["plain"], params["plain"], images, settings.bank_capacity, key
    )
    original = np.array(bank.memory)
    optimizer = optax.adamw(0.001)
    for arm in run.ARMS:
        trained, final_bank = run.train_arm(
            arm, params[arm], graphs[arm], batches, optimizer, settings, key, bank,
        )
        if arm == "ema":
            assert int(final_bank.version) == len(batches)
            assert int(final_bank.observation_counts.sum()) == len(images)
            assert not np.array_equal(final_bank.memory, original)
        elif arm == "frozen":
            assert int(final_bank.version) == 0
            assert_array_equal(final_bank.memory, original)
        else:
            assert final_bank is None

        buffers = (
            None if final_bank is None else {run.MEMORY_NODE: final_bank.node_buffers()}
        )
        snapshot = [np.array(leaf) for leaf in jax.tree.leaves(final_bank)]
        metrics = evaluate(trained, graphs[arm], batches, {}, key, node_buffers=buffers)
        assert 0 <= metrics["accuracy"] <= 1
        assert np.isfinite(metrics["cross_entropy"])
        for before, after in zip(snapshot, jax.tree.leaves(final_bank), strict=True):
            assert_array_equal(before, after)
        assert_array_equal(bank.memory, original)


def test_paired_summary():
    trials = [
        {"arms": {
            arm: {"test_metrics": [{"accuracy": accuracy}]}
            for arm, accuracy in zip(run.ARMS, scores, strict=True)
        }}
        for scores in ((0.5, 0.55, 0.6, 0.59), (0.7, 0.71, 0.74, 0.75))
    ]
    summary = run.summarize(trials, (0.0,))[0]
    contrast = summary["contrasts"]["ema-plain"]
    assert_allclose(summary["mean_accuracy_pct"]["ema"], 67)
    assert_allclose(contrast["mean_delta_pp"], 7)
    assert_allclose(contrast["ci95_pp"], [7 - 3 * 12.706204736, 7 + 3 * 12.706204736])
    single_seed = run.summarize(trials[:1], (0.0,))[0]["contrasts"]["ema-plain"]
    assert_allclose(single_seed["mean_delta_pp"], 10)
    assert single_seed["ci95_pp"] is None
