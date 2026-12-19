"""Epoch checkpoints for the eight-model TFDS comparisons."""

import json
import os
import tempfile
import time
from pathlib import Path

import jax
import numpy as np


class EpochCheckpoint:
    """Store arrays without pickle. Rebuild the pytree from a fresh run."""

    def __init__(self, path, settings):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = json.dumps(settings, sort_keys=True)
        self.history = []
        self.elapsed = 0.
        self.started = time.monotonic()

    def restore(self, template, epochs, loader, *, traces=False):
        if not self.path.exists():
            return template
        leaves, tree = jax.tree_util.tree_flatten(template)
        with np.load(self.path, allow_pickle=False) as saved:
            if str(saved["settings"]) != self.settings or str(saved["tree"]) != str(tree):
                raise ValueError(f"Incompatible {self.path}. Choose a fresh output directory.")
            arrays = [saved[f"leaf{i}"] for i in range(len(leaves))]
            for a, b in zip(arrays, leaves):
                if a.shape != np.shape(b) or a.dtype != np.asarray(b).dtype:
                    raise ValueError(f"State shape or dtype changed for {self.path}")
            self.history = (list(saved["traces"]) if traces
                            else json.loads(str(saved["metrics"])))
            self.elapsed = float(saved["seconds"])
        done = len(self.history)
        if done > epochs:
            raise ValueError(f"{self.path} already has {done} epochs. Choose a fresh directory.")
        print(f"{self.path.stem} | restored {done}/{epochs}", flush=True)
        if done < epochs:
            # Advance TFDS's seeded reshuffle stream without training or
            # converting images. Each new iterator consumes one epoch seed.
            for _ in range(done):
                next(iter(loader.ds))
        self.started = time.monotonic()
        return jax.device_put(tree.unflatten(arrays))

    def save(self, state, epochs, *, traces=False):
        leaves, tree = jax.tree_util.tree_flatten(jax.device_get(state))
        seconds = self.elapsed + time.monotonic() - self.started
        history = ({"traces": np.stack(self.history)} if traces
                   else {"metrics": json.dumps(self.history)})
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as file:
            tmp = Path(file.name)
        try:
            with tmp.open("wb") as file:
                np.savez(file, settings=self.settings, seconds=seconds, tree=str(tree),
                         **history, **{f"leaf{i}": a for i, a in enumerate(leaves)})
                file.flush()
                os.fsync(file.fileno())
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)
        message = f"{self.path.stem} | saved epoch {len(self.history)}/{epochs} | {seconds:.1f}s"
        print(message, flush=True)
        with (self.path.parent / "progress.log").open("a") as log:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), message, file=log)
        return seconds


def train_checkpointed(path, settings, *, params, structure, train_loader, optimizer,
                       config, rng_key, verbose, **memory):
    """Return parameters, adaptive bank, complete epoch metrics and training time."""
    from fabricpc.training import train

    epochs = config["num_epochs"]
    checkpoint = EpochCheckpoint(path, settings)
    bank_key = next((k for k in memory if k.endswith("_state")), None)
    params, opt_state, bank = checkpoint.restore(
        (params, optimizer.init(params), memory.get(bank_key)), epochs, train_loader)
    done = len(checkpoint.history)
    seconds = checkpoint.elapsed
    if done < epochs:
        if bank_key:
            memory[bank_key] = bank

        def save(ctx):
            nonlocal seconds
            checkpoint.history.append(ctx.metrics)
            current = getattr(ctx, bank_key) if bank_key else None
            seconds = checkpoint.save((ctx.params, ctx.opt_state, current), epochs)

        result = train(params=params, structure=structure, train_loader=train_loader,
                       optimizer=optimizer, config=dict(config, num_epochs=epochs-done),
                       rng_key=rng_key, verbose=verbose, opt_state=opt_state,
                       start_epoch=done, epoch_callback=save, **memory)
        params = result.params
        if bank_key:
            bank = getattr(result, bank_key)
    return params, bank, checkpoint.history, seconds
