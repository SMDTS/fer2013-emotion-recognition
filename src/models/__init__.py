"""Model registry: maps the name in a config file to a model class.

Models are imported only when used, so each member can add their own model
file without editing this registry again.
"""
from importlib import import_module

MODELS = {
    "baseline": ("src.models.baseline", "BaselineCNN"),      # Task 1 (M2)
    "deeper": ("src.models.deeper", "DeeperCNN"),            # Experiment 2 (M2)
    "bn_dropout": ("src.models.bn_dropout", "BNDropoutCNN"),  # Experiment 4 (M4)
}


def build_model(config):
    """Create the model named in config["model"]["name"]."""
    name = config["model"]["name"]
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    module_name, class_name = MODELS[name]
    model_class = getattr(import_module(module_name), class_name)
    return model_class(num_classes=config["model"]["num_classes"])
