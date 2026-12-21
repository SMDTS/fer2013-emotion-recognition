"""Model registry: maps the name in a config file to a model class."""
from src.models.baseline import BaselineCNN

MODELS = {
    "baseline": BaselineCNN,
}


def build_model(config):
    """Create the model named in config["model"]["name"]."""
    name = config["model"]["name"]
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    return MODELS[name](num_classes=config["model"]["num_classes"])
