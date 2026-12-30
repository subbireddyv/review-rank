"""Measure TF-IDF on the fixed reviews of the model check, and how much chance moves the metrics.

The numbers go into model_check.json by hand, so that changing a limit is always a visible decision.
"""

import json
import os

import joblib
import numpy as np

import config
from decision import decide
from evaluate import sentiment_metrics
from results_file import load_result, save_result


def main(repeats=500):
    with open(os.path.join(config.WORK_DIR, "dist", "check_sample.json"), encoding="utf-8") as f:
        sample = json.load(f)
    labels = np.array(sample["labels"])
    model = joblib.load(os.path.join(config.MODEL_DIR, "baseline_tfidf.joblib"))
    probabilities = model.predict_proba(sample["texts"])
    answers = decide(probabilities, np.array(load_result("baseline_tfidf")["settings"]["offsets"]))
    names = ("accuracy", "macro_f1", "auc")
    metrics = {name: sentiment_metrics(labels, probabilities, answers)[name] for name in names}
    rng = np.random.default_rng(config.RANDOM_SEED)
    draws = []
    for _ in range(repeats):
        rows = rng.integers(0, len(labels), len(labels))
        again = sentiment_metrics(labels[rows], probabilities[rows], answers[rows])
        draws.append([again[name] for name in names])
    metrics["standard_error"] = dict(zip(names, np.round(np.std(draws, axis=0), 4).tolist()))
    save_result("model_check_baseline", metrics, model="TF-IDF + logistic regression, with offsets",
                seed=config.RANDOM_SEED, settings={"reviews": len(labels), "repeats": repeats})
    print(metrics)


if __name__ == "__main__":
    main()
