"""Run the CIFAR-10 PC and BP MLP notebook experiments on NVIDIA CUDA."""

import argparse
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

BATCH_SIZE = 1024
EPOCHS = 15
SEED = 42
LEARNING_RATE = 0.1
MOMENTUM = 0.85
INFER_STEPS = 5
INFER_RATE = 0.01


class Result(NamedTuple):
    loss: float
    accuracy: float
    parameters: int
    seconds: float


def run_pc():
    os.environ["JAX_PLATFORMS"] = "cuda"

    import jax
    import optax

    from fabricpc.core.activations import GeluActivation, SoftmaxActivation
    from fabricpc.core.energy import CrossEntropyEnergy
    from fabricpc.core.inference import InferenceSGD
    from fabricpc.core.initializers import XavierInitializer
    from fabricpc.core.topology import Edge
    from fabricpc.graph_assembly import TaskMap, graph
    from fabricpc.graph_initialization import initialize_params
    from fabricpc.nodes import IdentityNode, Linear
    from fabricpc.training import evaluate, train
    from fabricpc.utils.data.dataloader import Cifar10Loader

    try:
        devices = jax.devices()
    except (RuntimeError, AssertionError) as exc:
        detail = f" ({exc})" if str(exc) else ""
        raise SystemExit(
            f"PC requires a CUDA-enabled JAX build and an NVIDIA GPU{detail}."
        ) from exc
    print(f"PC JAX devices: {devices}")

    train_loader = Cifar10Loader(
        "train", batch_size=BATCH_SIZE, tensor_format="flat",
        shuffle=True, seed=SEED,
    )
    test_loader = Cifar10Loader(
        "test", batch_size=BATCH_SIZE, tensor_format="flat",
        shuffle=False,
    )
    print(f"Train: {train_loader.num_examples:,}   Test: {test_loader.num_examples:,}")

    pixels = IdentityNode(shape=(32 * 32 * 3,), name="pixels")
    hidden1 = Linear(
        shape=(256,), activation=GeluActivation(),
        weight_init=XavierInitializer(), name="hidden1",
    )
    hidden2 = Linear(
        shape=(256,), activation=GeluActivation(),
        weight_init=XavierInitializer(), name="hidden2",
    )

    output = Linear(
        shape=(10,), activation=SoftmaxActivation(), energy=CrossEntropyEnergy(),
        weight_init=XavierInitializer(), name="class",
    )

    structure = graph(
        nodes=[pixels, hidden1, hidden2, output],
        edges=[
            Edge(source=pixels, target=hidden1.slot("in")),
            Edge(source=hidden1, target=hidden2.slot("in")),
            Edge(source=hidden2, target=output.slot("in")),
        ],
        task_map=TaskMap(x=pixels, y=output),
        inference=InferenceSGD(
            eta_infer=INFER_RATE, infer_steps=INFER_STEPS,
        ),
    )

    init_key, train_key, eval_key = jax.random.split(jax.random.PRNGKey(SEED), 3)
    params = initialize_params(structure, init_key)
    config = {"num_epochs": EPOCHS}

    start = perf_counter()
    training = train(
        params=params, structure=structure, train_loader=train_loader,
        optimizer=optax.sgd(LEARNING_RATE, momentum=MOMENTUM, nesterov=True),
        config=config, rng_key=train_key, verbose=True,
    )
    jax.block_until_ready(training.params)
    seconds = perf_counter() - start

    metrics = evaluate(training.params, structure, test_loader, config, eval_key)
    count = sum(param.size for param in jax.tree_util.tree_leaves(training.params))
    return Result(
        float(metrics["cross_entropy"]), float(metrics["accuracy"]), count, seconds
    )


def run_bp():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    if not torch.cuda.is_available():
        raise SystemExit("BP requires a CUDA-enabled PyTorch build and an NVIDIA GPU.")
    device = torch.device("cuda")
    print(f"BP PyTorch device: {torch.cuda.get_device_name(device)}")

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    data_dir = Path(__file__).resolve().parents[2] / "outputs" / "cifar10-data"
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = datasets.CIFAR10(
        data_dir, train=True, download=True, transform=transform,
    )
    test_dataset = datasets.CIFAR10(
        data_dir, train=False, download=True, transform=transform,
    )

    class CifarMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(32 * 32 * 3, 256)
            self.fc2 = nn.Linear(256, 256)
            self.fc3 = nn.Linear(256, 10)
            self.activation = nn.GELU(approximate="tanh")

        def forward(self, images):
            hidden1 = self.activation(self.fc1(images.flatten(1)))
            hidden2 = self.activation(self.fc2(hidden1))
            return self.fc3(hidden2)

    def train_model(model, train_loader):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(
            model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, nesterov=True,
        )

        for epoch in range(EPOCHS):
            model.train()
            total_loss = correct = total = 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

            print(
                f"Epoch {epoch + 1:2d} | Loss: {total_loss / total:.4f} | "
                f"Accuracy: {correct / total:.2%}",
                flush=True,
            )

    @torch.no_grad()
    def evaluate(model, test_loader):
        model.eval()
        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss = correct = total = 0

        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        return total_loss / total, correct / total

    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=train_generator,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    torch.manual_seed(SEED)
    model = CifarMLP().to(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    train_model(model, train_loader)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - start

    loss, accuracy = evaluate(model, test_loader)
    count = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return Result(loss, accuracy, count, seconds)


def run_model(model, results=None):
    print(f"\nRunning {model.upper()} MLP", flush=True)
    result = run_pc() if model == "pc" else run_bp()
    print(
        f"Test loss: {result.loss:.4f} | Accuracy: {result.accuracy:.2%} | "
        f"Parameters: {result.parameters:,} | Training time: {result.seconds:.2f}s",
        flush=True,
    )
    if results is not None:
        results.put(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("both", "pc", "bp"), default="both")
    args = parser.parse_args()

    if args.model != "both":
        run_model(args.model)
        return 0

    # Separate processes release each framework's CUDA memory before the next run.
    context = get_context("spawn")
    results = context.SimpleQueue()
    comparison = {}
    for model in ("pc", "bp"):
        process = context.Process(target=run_model, args=(model, results))
        process.start()
        process.join()
        if process.exitcode:
            return process.exitcode if process.exitcode > 0 else 128 - process.exitcode
        comparison[model] = results.get()

    print("\nCIFAR-10 test set comparison")
    print(
        f"{'Model':<8} {'Test loss':>10} {'Accuracy':>10} "
        f"{'Parameters':>12} {'Train time':>12}"
    )
    for model, result in comparison.items():
        print(
            f"{model.upper() + ' MLP':<8} {result.loss:>10.4f} "
            f"{result.accuracy:>10.2%} {result.parameters:>12,} {result.seconds:>10.2f} s"
        )
    pc = comparison["pc"]
    bp = comparison["bp"]
    print(
        f"PC minus BP: {(pc.accuracy - bp.accuracy) * 100:+.2f} percentage points "
        f"accuracy, {pc.loss - bp.loss:+.4f} test loss, "
        f"{pc.seconds - bp.seconds:+.2f} s training time"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
