"""Average the best models over their seeds and check whether the LSTM made a real difference."""

import os

import numpy as np

import config
from data_loader import prepare_data
from decision import calibration_error, choose_offsets, choose_temperature, decide, macro_f1, softmax
from results_file import load_result, save_result

SEEDS = [42, 43, 44]
PLAIN, WITH_LSTM = "distilbert_256", "distilbert_256_lstm"


def spread(runs, names):
    """Mean and standard deviation of each metric over the runs."""
    result = {}
    for name in names:
        values = np.array([run[name] for run in runs])
        result[name] = {"mean": round(float(values.mean()), 4),
                        "standard_deviation": round(float(values.std(ddof=1)), 4),
                        "values": values.tolist()}
    return result


def average_seeds(model):
    """The first seed has the plain name of the model, the others end with their seed."""
    runs = [model] + [f"{model}_seed{seed}" for seed in SEEDS[1:]]
    tests = [load_result(f"{run}_test")["metrics"] for run in runs]
    metrics = {}
    if "sentiment" in tests[0]:
        sentiment = [test["sentiment"] for test in tests]
        names = ("accuracy", "macro_f1", "auc")
        metrics = {"most_likely_class": spread(sentiment, names),
                   "with_offsets": spread([run["with_offsets"] for run in sentiment], names)}
    if "helpfulness" in tests[0]:
        metrics["helpfulness"] = spread([test["helpfulness"] for test in tests],
                                        ("mean_absolute_error", "rank_correlation"))
    save_result(f"{model}_seeds", metrics, model="distilbert-base-uncased", seed=SEEDS,
                settings={"runs": runs, "measured_on": "test"})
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


def count_reviews():
    """Reviews and label shares in each part of the sentiment data."""
    metrics = {}
    for part, df in zip(("training", "validation", "test"), prepare_data()):
        shares = df["label"].value_counts(normalize=True).sort_index().round(4)
        metrics[part] = {"reviews": len(df), "negative_neutral_positive": shares.tolist()}
    save_result("dataset", metrics, model=None, seed=config.RANDOM_SEED,
                settings={"rows_read": config.MAX_SAMPLES})
    return metrics


if __name__ == "__main__":
    print(count_reviews())
    print(compare_lstm())
    for model in ("distilbert_256", "shared_256", "helpfulness_256", "helpfulness_256_stars"):
        print(model, average_seeds(model))
