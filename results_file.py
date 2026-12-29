"""Save every measured result with what is needed to repeat it."""

import datetime
import json
import os

import config


def save_result(name, metrics, *, model, seed, settings):
    record = {
        "name": name,
        "model": model,
        "date": datetime.date.today().isoformat(),
        "seed": seed,
        "settings": settings,
        "metrics": metrics,
    }
    path = os.path.join(config.RESULTS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    return record


def load_result(name):
    with open(os.path.join(config.RESULTS_DIR, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)
