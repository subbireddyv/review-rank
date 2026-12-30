"""Average the winning model over its seeds and check whether the LSTM made a real difference."""

import os

import numpy as np

import config
from data_loader import prepare_data
from decision import calibration_error, choose_offsets, choose_temperature, decide, macro_f1, softmax
from results_file import load_result, save_result

SEED_RUNS = {42: "distilbert_256", 43: "distilbert_256_seed43", 44: "distilbert_256_seed44"}
PLAIN, WITH_LSTM = "distilbert_256", "distilbert_256_lstm"


def average_seeds():
    tests = [load_result(f"{name}_test")["metrics"]["sentiment"] for name in SEED_RUNS.values()]
    versions = {"most_likely_class": tests, "with_offsets": [test["with_offsets"] for test in tests]}
    metrics = {}
    for version, runs in versions.items():
        metrics[version] = {}
        for name in ("accuracy", "macro_f1", "auc"):
            values = np.array([run[name] for run in runs])
            metrics[version][name] = {"mean": round(float(values.mean()), 4),
                                      "standard_deviation": round(float(values.std(ddof=1)), 4),
                                      "values": values.tolist()}
    save_result("distilbert_256_seeds", metrics, model="distilbert-base-uncased",
                seed=list(SEED_RUNS), settings={"runs": list(SEED_RUNS.values()), "measured_on": "test"})
    return metrics


def compare_lstm(repeats=1000):
    """Draw the validation reviews again many times to see how much the difference moves by chance."""
    labels = prepare_data()[1]["label"].to_numpy()
    answers, metrics = {}, {}
    for name in (PLAIN, WITH_LSTM):
        logits = np.load(os.path.join(config.MODEL_DIR, f"{name}_logits.npz"))["val_sentiment"]
        probabilities = softmax(logits / choose_temperature(logits, labels))
        answers[name] = decide(probabilities, choose_offsets(probabilities, labels))
        metrics[name] = {"macro_f1": round(macro_f1(labels, answers[name]), 4),
                         "calibration_error_before": round(calibration_error(softmax(logits), labels), 4),
                         "calibration_error_after": round(calibration_error(probabilities, labels), 4)}
    rng = np.random.default_rng(config.RANDOM_SEED)
    gains = []
    for _ in range(repeats):
        rows = rng.integers(0, len(labels), len(labels))
        plain, with_lstm = (macro_f1(labels[rows], answers[name][rows]) for name in (PLAIN, WITH_LSTM))
        gains.append(with_lstm - plain)
    metrics["gain_from_lstm"] = {"mean": round(float(np.mean(gains)), 4),
                                 "95_percent_range": np.round(np.percentile(gains, [2.5, 97.5]), 4).tolist()}
    save_result("lstm_comparison", metrics, model="distilbert-base-uncased", seed=config.RANDOM_SEED,
                settings={"measured_on": "validation", "max_tokens": 256, "repeats": repeats})
    return metrics


if __name__ == "__main__":
    print(compare_lstm())
    print(average_seeds())
