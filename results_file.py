"""Save every measured result with what is needed to repeat it."""

import datetime
import json
import os
import platform
from importlib.metadata import version

import numpy as np

import config

PACKAGES = ["numpy", "pandas", "scikit-learn", "torch", "transformers"]
PREDICTIONS_DIR = os.path.join(config.RESULTS_DIR, "predictions")


def save_result(name, metrics, *, model, seed, settings):
    record = {
        "name": name,
        "model": model,
        "date": datetime.date.today().isoformat(),
        "seed": seed,
        "settings": settings,
        "versions": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
        "metrics": metrics,
    }
    path = os.path.join(config.RESULTS_DIR, f"{name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    return record


def load_result(name):
    with open(os.path.join(config.RESULTS_DIR, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def save_predictions(name, **answers):
    """Keep the answers of a run, so that models can be compared later without running them again."""
    path = os.path.join(PREDICTIONS_DIR, f"{name}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **answers)


def load_predictions(name):
    with np.load(os.path.join(PREDICTIONS_DIR, f"{name}.npz")) as saved:
        return dict(saved)
