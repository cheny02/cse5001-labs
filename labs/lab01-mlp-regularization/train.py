"""Compare an MLP with and without dropout on the scikit-learn Digits dataset."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

BATCH_SIZE = 64
LEARNING_RATE = 0.001
HIDDEN_SIZES = (128, 64)
SampleSplit = tuple[Tensor, Tensor]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New results directory. Defaults to a timestamped directory under runs/lab01.",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if not 0 < args.dropout < 1:
        parser.error("--dropout must be greater than 0 and less than 1.")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("The output directory already exists. Choose a new directory or omit --output-dir.")
    return args


def load_splits(seed: int) -> tuple[SampleSplit, SampleSplit, SampleSplit]:
    features, labels = load_digits(return_X_y=True)
    train_indices, heldout_indices = train_test_split(
        np.arange(len(labels)), test_size=0.30, random_state=seed, stratify=labels
    )
    val_indices, test_indices = train_test_split(
        heldout_indices, test_size=0.50, random_state=seed, stratify=labels[heldout_indices]
    )
    images = torch.as_tensor(features, dtype=torch.float32) / 16.0
    targets = torch.as_tensor(labels, dtype=torch.long)
    train = (images[train_indices], targets[train_indices])
    validation = (images[val_indices], targets[val_indices])
    test = (images[test_indices], targets[test_indices])
    return train, validation, test


def build_mlp(dropout: float) -> nn.Sequential:
    first, second = HIDDEN_SIZES
    return nn.Sequential(
        nn.Linear(64, first),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(first, second),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(second, 10),
    )


@torch.inference_mode()
def evaluate(model: nn.Module, split: SampleSplit) -> dict[str, float | int]:
    model.eval()
    features, targets = split
    logits = model(features)
    correct = int((logits.argmax(dim=1) == targets).sum().item())
    total = targets.numel()
    return {
        "loss": float(F.cross_entropy(logits, targets).item()),
        "accuracy": correct / total,
        "correct": correct,
        "total": total,
    }


def train_variant(
    model: nn.Module,
    variant: str,
    dropout: float,
    train: SampleSplit,
    validation: SampleSplit,
    epochs: int,
    seed: int,
) -> tuple[list[dict], int]:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*train), batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for features, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(features), targets)
            loss.backward()
            optimizer.step()

        training = evaluate(model, train)
        validation_metrics = evaluate(model, validation)
        history.append({
            "variant": variant,
            "dropout": dropout,
            "epoch": epoch,
            "train_loss": training["loss"],
            "train_accuracy": training["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
        })
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("No epoch produced a finite validation loss.")
    model.load_state_dict(best_state)
    return history, best_epoch


def plot_curves(history: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for variant, label, color in [
        ("baseline", "No dropout", "#2451A4"),
        ("dropout", "Dropout", "#B34B18"),
    ]:
        rows = [row for row in history if row["variant"] == variant]
        epochs = [row["epoch"] for row in rows]
        for split, linestyle in [("train", "--"), ("validation", "-")]:
            name = f"{label} · {split}"
            axes[0].plot(epochs, [row[f"{split}_loss"] for row in rows],
                         color=color, linestyle=linestyle, linewidth=1.8, label=name)
            axes[1].plot(epochs, [100 * row[f"{split}_accuracy"] for row in rows],
                         color=color, linestyle=linestyle, linewidth=1.8, label=name)
    for axis, label in zip(axes, ["Cross-entropy loss", "Accuracy (%)"]):
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Lab 1 · MLP regularization on Digits", fontsize=13, fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def write_results(output: Path, history: list[dict], summary: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lab01-", dir=output.parent) as temporary:
        stage = Path(temporary)
        with (stage / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        plot_curves(history, stage / "learning-curves.png")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main() -> None:
    args = parse_args()
    started_at = datetime.now(timezone.utc)
    start_time = perf_counter()
    output = args.output_dir or (
        Path("runs/lab01") / started_at.strftime(f"seed{args.seed}-%Y%m%dT%H%M%S%fZ")
    )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    initial_weights = build_mlp(dropout=0.0).state_dict()
    train, validation, test = load_splits(args.seed)

    history = []
    selected = {}
    for variant, probability in [("baseline", 0.0), ("dropout", args.dropout)]:
        model = build_mlp(probability)
        model.load_state_dict(initial_weights)
        rows, best_epoch = train_variant(
            model, variant, probability, train, validation, args.epochs, args.seed
        )
        history.extend(rows)
        selected[variant] = {
            "dropout": probability,
            "selected_epoch": best_epoch,
            "train": evaluate(model, train),
            "validation": evaluate(model, validation),
            "test": evaluate(model, test),
        }

    summary = {
        "dataset": "scikit-learn Digits",
        "split_counts": {"train": len(train[1]), "validation": len(validation[1]), "test": len(test[1])},
        "selection": "Minimum validation cross-entropy. Ties go to the earlier epoch.",
        "settings": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "hidden_sizes": HIDDEN_SIZES,
            "optimizer": "Adam",
            "device": "cpu",
            "threads": 1,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "architecture": platform.machine(),
            **{package: version(package) for package in ("torch", "scikit-learn", "numpy", "matplotlib")},
        },
        "started_at_utc": started_at.isoformat(),
        "training_and_evaluation_seconds": round(perf_counter() - start_time, 3),
        "variants": selected,
    }
    write_results(output, history, summary)

    for variant, result in selected.items():
        score = result["test"]
        print(f"{variant}: epoch {result['selected_epoch']}, "
              f"test accuracy {score['accuracy']:.2%} ({score['correct']}/{score['total']})")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
