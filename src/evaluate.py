"""Evaluate a saved checkpoint: accuracy, precision, recall, F1 and confusion matrix.

Run from the project root:
    python -m src.evaluate --checkpoint checkpoints/baseline.pt              (validation set)
    python -m src.evaluate --checkpoint checkpoints/final.pt --split test    (final model only)
"""