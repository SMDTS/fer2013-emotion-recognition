"""Loss functions, including class weighting for Experiment 3."""
import torch
from torch import nn

from src.dataset import get_class_counts


def get_class_weights(train_set):
    """Weight each class by the inverse of its frequency in the training set.

    weight = total images / (number of classes x images in that class)
    A perfectly balanced class gets 1.0; rare classes such as disgust get a
    larger weight, so their mistakes cost more during training.
    """
    counts = torch.tensor(get_class_counts(train_set), dtype=torch.float32)
    return counts.sum() / (len(counts) * counts)


def build_criterion(config, train_set, device):
    """Training loss: weighted cross-entropy if class_weights is on, else standard."""
    if not config["training"]["class_weights"]:
        return nn.CrossEntropyLoss()
    weights = get_class_weights(train_set)
    print("Class weights:", ", ".join(f"{w:.2f}" for w in weights.tolist()))
    return nn.CrossEntropyLoss(weight=weights.to(device))
