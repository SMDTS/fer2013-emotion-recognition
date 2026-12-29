"""Baseline CNN with batch normalisation and dropout, for Experiment 4.

The layers and filter sizes are identical to the baseline. The only changes:
  * BatchNorm2d after each convolution: keeps activations at a stable scale,
    which speeds up and steadies training.
  * Dropout after each block (25%) and before the last layer (50%): randomly
    switches off units during training so the network cannot rely on
    memorising particular features, which reduces overfitting.
Dropout and batch norm behave differently in model.eval(), which evaluation
and the webcam app already use.
"""
from torch import nn


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
    )


class BNDropoutCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),     # 1 x 48 x 48  -> 32 x 24 x 24
            conv_block(32, 64),    # 32 x 24 x 24 -> 64 x 12 x 12
            conv_block(64, 128),   # 64 x 12 x 12 -> 128 x 6 x 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
