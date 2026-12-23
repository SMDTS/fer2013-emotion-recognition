"""Plots for training curves and confusion matrices.

Run from the project root:  python -m src.plots --experiment baseline
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES_DIR = Path("results/figures")


def plot_training_curves(history_csv, title, output_path):
    """Plot loss and accuracy for the training and validation sets."""
    history = pd.read_csv(history_csv)
    best = history.loc[history["val_accuracy"].idxmax()]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_loss.plot(history["epoch"], history["train_loss"], label="Training")
    ax_loss.plot(history["epoch"], history["val_loss"], label="Validation")
    ax_loss.set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")

    ax_acc.plot(history["epoch"], history["train_accuracy"], label="Training")
    ax_acc.plot(history["epoch"], history["val_accuracy"], label="Validation")
    ax_acc.set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))

    for ax in (ax_loss, ax_acc):
        ax.axvline(best["epoch"], color="grey", linestyle="--", linewidth=1,
                   label=f"Best checkpoint (epoch {int(best['epoch'])})")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(matrix, class_names, title, output_path):
    """Plot a confusion matrix normalised by row, with the raw counts in brackets.

    Each row is a true class, so the diagonal shows the recall of each class.
    """
    matrix = np.asarray(matrix)
    normalised = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Proportion of true class")

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=45, ha="right")
    ax.set_yticks(ticks, class_names)
    ax.set(xlabel="Predicted expression", ylabel="True expression", title=title)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            colour = "white" if normalised[i, j] > 0.5 else "black"
            ax.text(j, i, f"{normalised[i, j]:.2f}\n({matrix[i, j]})",
                    ha="center", va="center", fontsize=8, color=colour)

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot training curves for an experiment.")
    parser.add_argument("--experiment", default="baseline")
    name = parser.parse_args().experiment

    output = FIGURES_DIR / f"{name}_training_curves.png"
    plot_training_curves(f"results/metrics/{name}_history.csv", f"Training curves: {name}", output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()