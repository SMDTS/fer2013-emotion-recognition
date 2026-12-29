"""Train a model from a config file.

Run from the project root:  python -m src.train --config configs/baseline.yaml
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from tqdm import tqdm

from src.dataset import CLASS_NAMES, get_dataloaders
from src.losses import build_criterion
from src.models import build_model
from src.utils import get_device, load_config, set_seed


def build_optimizer(model, config):
    """Create the optimiser named in the config."""
    training = config["training"]
    options = {"lr": training["learning_rate"], "weight_decay": training["weight_decay"]}
    if training["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), **options)
    if training["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=0.9, **options)
    raise ValueError(f"Unknown optimizer: {training['optimizer']}")


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one pass over the data. Weights are updated only if an optimizer is given."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_training):
        for images, labels in tqdm(loader, desc="train" if is_training else "val", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train(config):
    """Train the model, saving the history and the best checkpoint."""
    set_seed(config["seed"])
    device = get_device()
    name = config["experiment_name"]

    train_loader, val_loader, _ = get_dataloaders(config)  # the test set is not used here
    model = build_model(config).to(device)
    criterion = build_criterion(config, train_loader.dataset, device)
    # Validation always uses the standard loss, so the validation loss of every
    # experiment can be compared with the baseline.
    val_criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)

    checkpoint_path = Path("checkpoints") / f"{name}.pt"
    history_path = Path("results/metrics") / f"{name}_history.csv"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    parameters = sum(p.numel() for p in model.parameters())
    print(f"Experiment: {name} | device: {device} | parameters: {parameters:,}")

    history, best_accuracy = [], -1.0
    epochs = config["training"]["epochs"]
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, val_criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })
        pd.DataFrame(history).to_csv(history_path, index=False)

        marker = ""
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            marker = "  <- best, saved"
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "class_names": CLASS_NAMES,
                "epoch": epoch,
                "val_accuracy": val_acc,
            }, checkpoint_path)

        print(f"Epoch {epoch:02d}/{epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"{time.time() - start:.0f}s{marker}")

    print(f"\nBest validation accuracy: {best_accuracy:.4f}")
    print(f"Checkpoint: {checkpoint_path}\nHistory: {history_path}")


def main():
    parser = argparse.ArgumentParser(description="Train a facial expression model.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--epochs", type=int, help="override the epochs, e.g. 1 for a quick check")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    train(config)


if __name__ == "__main__":
    main()
