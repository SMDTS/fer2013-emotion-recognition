"""FER2013 loading, train/validation split and class distribution.

Run from the project root:  python -m src.dataset
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from src.transforms import get_eval_transform, get_train_transform
from src.utils import load_config, set_seed

# ImageFolder sorts folders alphabetically, so label 0 = angry ... 6 = surprise.
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def get_datasets(config):
    """Return the train, validation and test datasets.

    Validation images come only from the training folder, with the same class
    proportions. The test folder is never used for the split.
    """
    data = config["data"]
    size = data["image_size"]

    # Two views of the same folder: only the training view may be augmented.
    train_view = ImageFolder(data["train_dir"], get_train_transform(size, data["augment"]))
    val_view = ImageFolder(data["train_dir"], get_eval_transform(size))
    test_set = ImageFolder(data["test_dir"], get_eval_transform(size))

    for dataset in (train_view, test_set):
        if dataset.classes != CLASS_NAMES:
            raise ValueError(f"Unexpected class folders in {dataset.root}: {dataset.classes}")

    train_idx, val_idx = train_test_split(
        np.arange(len(train_view)),
        test_size=data["val_split"],
        stratify=train_view.targets,
        random_state=config["seed"],
    )
    return Subset(train_view, train_idx.tolist()), Subset(val_view, val_idx.tolist()), test_set


def get_dataloaders(config):
    """Return the train, validation and test data loaders."""
    train_set, val_set, test_set = get_datasets(config)
    options = {
        "batch_size": config["data"]["batch_size"],
        "num_workers": config["data"]["num_workers"],
        "pin_memory": torch.cuda.is_available(),
    }
    generator = torch.Generator().manual_seed(config["seed"])
    return (
        DataLoader(train_set, shuffle=True, generator=generator, **options),
        DataLoader(val_set, shuffle=False, **options),
        DataLoader(test_set, shuffle=False, **options),
    )


def get_class_counts(dataset):
    """Count the images per class, in CLASS_NAMES order."""
    if isinstance(dataset, Subset):
        labels = np.array(dataset.dataset.targets)[dataset.indices]
    else:
        labels = np.array(dataset.targets)
    return np.bincount(labels, minlength=len(CLASS_NAMES))


def save_class_distribution(train_set, val_set, test_set, output_dir="results"):
    """Save the class distribution as a CSV table and a bar chart."""
    table = pd.DataFrame(
        {
            "train": get_class_counts(train_set),
            "validation": get_class_counts(val_set),
            "test": get_class_counts(test_set),
        },
        index=pd.Index(CLASS_NAMES, name="class"),
    )
    metrics_dir = Path(output_dir) / "metrics"
    figures_dir = Path(output_dir) / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    table.to_csv(metrics_dir / "class_distribution.csv")
    ax = table.plot.bar(figsize=(9, 5), rot=0)
    ax.set(title="FER2013 class distribution", xlabel="Expression", ylabel="Number of images")
    plt.tight_layout()
    plt.savefig(figures_dir / "class_distribution.png", dpi=200)
    plt.close()
    return table


def main():
    parser = argparse.ArgumentParser(description="Check the FER2013 data pipeline.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    config = load_config(parser.parse_args().config)
    set_seed(config["seed"])

    table = save_class_distribution(*get_datasets(config))
    print(table)
    print("\nTotal images:")
    print(table.sum().to_string())

    train_loader, _, _ = get_dataloaders(config)
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {tuple(images.shape)}, labels: {tuple(labels.shape)}")
    print(f"Pixel range: {images.min().item():.2f} to {images.max().item():.2f}")


if __name__ == "__main__":
    main()