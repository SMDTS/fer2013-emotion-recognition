"""Baseline CNN for 48x48 grayscale facial expression images."""
from torch import nn


class BaselineCNN(nn.Module):
    """Three convolutional blocks followed by two fully connected layers.

    There is deliberately no batch normalisation or dropout: those are tested
    separately in the ablation study.
    """

    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            # 1 x 48 x 48 -> 32 x 24 x 24
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 32 x 24 x 24 -> 64 x 12 x 12
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 64 x 12 x 12 -> 128 x 6 x 6
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),  # raw scores; the loss applies softmax
        )

    def forward(self, x):
        return self.classifier(self.features(x))
