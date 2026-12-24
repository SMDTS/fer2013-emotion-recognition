"""Evaluate a saved checkpoint: accuracy, precision, recall, F1 and confusion matrix.

Run from the project root:
    python -m src.evaluate --checkpoint checkpoints/baseline.pt              (validation set)
    python -m src.evaluate --checkpoint checkpoints/final.pt --split test    (final model only)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src.dataset import get_dataloaders
from src.models import build_model
from src.plots import plot_confusion_matrix
from src.utils import get_device, set_seed

METRICS_DIR = Path("results/metrics")
FIGURES_DIR = Path("results/figures")


def load_checkpoint(path, device):
    """Rebuild the model from a checkpoint saved by src.train."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def predict(model, loader, device):
    """Return the true labels and predicted labels for every image in the loader."""
    true_labels, predicted_labels = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        predicted_labels.append(outputs.argmax(dim=1).cpu().numpy())
        true_labels.append(labels.numpy())
    return np.concatenate(true_labels), np.concatenate(predicted_labels)


def compute_metrics(y_true, y_pred, class_names):
    """Overall metrics (macro averages treat every class equally) and a per-class table."""
    labels = list(range(len(class_names)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    summary = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.loc[class_names]
    per_class["support"] = per_class["support"].astype(int)
    return summary, per_class


def evaluate(checkpoint_path, split="val"):
    device = get_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    class_names = checkpoint["class_names"]
    name = config["experiment_name"]
    set_seed(config["seed"])

    # Rebuild the loaders from the checkpoint's own config, so the split is identical.
    _, val_loader, test_loader = get_dataloaders(config)
    loader = test_loader if split == "test" else val_loader

    y_true, y_pred = predict(model, loader, device)
    summary, per_class = compute_metrics(y_true, y_pred, class_names)
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    prefix = f"{name}_{split}"
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    summary_out = {"experiment": name, "split": split, "best_epoch": checkpoint["epoch"],
                   **{k: round(float(v), 4) for k, v in summary.items()}}
    (METRICS_DIR / f"{prefix}_summary.json").write_text(json.dumps(summary_out, indent=2))
    per_class.round(4).to_csv(METRICS_DIR / f"{prefix}_per_class.csv")
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        METRICS_DIR / f"{prefix}_confusion_matrix.csv")
    split_name = "test" if split == "test" else "validation"
    plot_confusion_matrix(matrix, class_names, f"Confusion matrix: {name} ({split_name} set)",
                          FIGURES_DIR / f"{prefix}_confusion_matrix.png")

    print(f"Experiment: {name} | split: {split_name} | best epoch: {checkpoint['epoch']}")
    for key, value in summary.items():
        print(f"  {key:16s} {value:.4f}")
    print("\nPer-class results:")
    print(per_class.round(3).to_string())

    # The most common mistakes, for the error discussion in the report.
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    print("\nMost common mistakes (true -> predicted):")
    for flat in np.argsort(errors, axis=None)[::-1][:5]:
        i, j = np.unravel_index(flat, errors.shape)
        if errors[i, j] == 0:
            break
        print(f"  {class_names[i]:9s} -> {class_names[j]:9s} {errors[i, j]}")
    print(f"\nSaved results to {METRICS_DIR}/{prefix}_* and {FIGURES_DIR}/")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/baseline.pt")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="use 'test' only for the final selected model")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.split)


if __name__ == "__main__":
    main()