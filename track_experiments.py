"""Copy every saved result into a local MLflow database, to compare runs side by side.

    pip install -r requirements-tracking.txt
    python track_experiments.py
    mlflow ui --backend-store-uri sqlite:///dist/experiments.db

The JSON files in results/ stay the source of every published number.
"""

import hashlib
import json
import os

import mlflow

import config

DATABASE = os.path.join(config.WORK_DIR, "dist", "experiments.db")
EXPERIMENT = "reviews"


def allowed(name):
    """MLflow accepts only some characters in names."""
    return "".join(c if c.isalnum() or c in "_-. /" else "_" for c in name)


def numbers(values, prefix=""):
    """Every number in nested results, with a path as its name."""
    for name, value in values.items():
        path = allowed(f"{prefix}{name}")
        if isinstance(value, dict):
            yield from numbers(value, f"{path}/")
        elif isinstance(value, (int, float)):
            yield path, float(value)


def result_files():
    for folder, _, names in os.walk(config.RESULTS_DIR):
        for name in sorted(names):
            if name.endswith(".json"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    result = json.load(f)
                if "metrics" in result:
                    yield os.path.relpath(os.path.join(folder, name), config.RESULTS_DIR), result


def main():
    os.makedirs(os.path.dirname(DATABASE), exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + DATABASE.replace(os.sep, "/"))
    mlflow.set_experiment(EXPERIMENT)
    known = {run.data.tags.get("content") for run in mlflow.search_runs(output_format="list")}
    added = 0
    for path, result in result_files():
        content = f"{path} {hash_of(result)}"
        if content in known:
            continue
        with mlflow.start_run(run_name=path.removesuffix(".json").replace(os.sep, "/")):
            settings = {"seed": result["seed"], **result["settings"]}
            mlflow.log_params({allowed(name): value for name, value in settings.items()})
            mlflow.log_metrics(dict(numbers(result["metrics"])))
            # The tag comes last, so a run that failed halfway is added again.
            mlflow.set_tags({"content": content, "model": result["model"], "date": result["date"]})
        added += 1
    print(f"Added {added} runs to {DATABASE}")


def hash_of(result):
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    main()
