"""Deeper and wider CNN for Experiment 2.

Compared with the baseline, each block has two convolutional layers instead
of one, and twice as many filters (64-128-256 instead of 32-64-128). There is
still no batch normalisation or dropout, so only the network size changes.
"""
from torch import nn


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions with ReLU, then 2x2 max pooling (halves the size)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class DeeperCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 64),     # 1 x 48 x 48  -> 64 x 24 x 24
            conv_block(64, 128),   # 64 x 24 x 24 -> 128 x 12 x 12
            conv_block(128, 256),  # 128 x 12 x 12 -> 256 x 6 x 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
