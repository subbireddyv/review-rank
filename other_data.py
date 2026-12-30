"""Test the finished models, without more training, on reviews of other products and on Yelp.

Every model keeps the temperature and the offsets that were chosen on Electronics.
"""

import argparse
import os

import joblib
import numpy as np

import config
from decision import decide, softmax
from evaluate import sentiment_metrics
from finetune import TaskData, predict_logits
from results_file import load_result, save_predictions, save_result
from review_sets import load_splits, result_name
from scoring import load_finetuned
from significance import f1_draws, f1_range, summarise_draws
from train import get_device

# Every model with its training runs.
MODELS = {
    "distilbert_both_tasks": ["shared_256", "shared_256_seed43", "shared_256_seed44"],
    "small_browser_model": ["small_shared"],
}
TFIDF = "baseline_tfidf"
REPEATS = 10_000


def run_model(name, df):
    """Calibrated probabilities and final answers of a fine-tuned model."""
    model, tokenizer, _ = load_finetuned(name)
    fitted = load_result(f"{name}_test")["settings"]
    device = get_device()
    data = TaskData(df, "label", tokenizer, fitted["max_len"])
    logits = predict_logits(model.to(device), data, "sentiment", device)
    probabilities = softmax(logits / fitted["temperature"])
    return probabilities, decide(probabilities, np.array(fitted["offsets"]))


def run_tfidf(df):
    model = joblib.load(os.path.join(config.MODEL_DIR, f"{TFIDF}.joblib"))
    probabilities = model.predict_proba(df["text"])
    return probabilities, decide(probabilities, np.array(load_result(TFIDF)["settings"]["offsets"]))


def average(runs):
    return {name: round(float(np.mean([run[name] for run in runs])), 4)
            for name in ("accuracy", "macro_f1", "auc")}


def measure(dataset):
    """Results of every model on the test reviews of one dataset, and the answers behind them."""
    test_df = load_splits(dataset)[2]
    labels = test_df["label"].to_numpy()
    groups = {"tfidf": [run_tfidf(test_df)]}
    for model, runs in MODELS.items():
        groups[model] = [run_model(run, test_df) for run in runs]
    metrics, answers = {}, {"labels": labels.astype(np.int8)}
    for model, runs in groups.items():
        results = [sentiment_metrics(labels, probabilities, decided) for probabilities, decided in runs]
        for i, (_, decided) in enumerate(runs):
            answers[f"{model}_{i}"] = decided.astype(np.int8)
        neutral = np.mean([result["f1_per_class"]["Neutral"] for result in results])
        metrics[model] = {**average(results), "f1_neutral": round(float(neutral), 4),
                          **f1_range(labels, [decided for _, decided in runs]), "runs": len(runs)}
    save_predictions(result_name("other_data", dataset), **answers)
    return metrics, answers


def drop(home, away, model):
    """How much macro F1 falls. The two test sets are different reviews, so they are drawn separately."""
    draws, values = [], []
    for seed, answers in ((1, home), (2, away)):
        runs = [answers[name] for name in sorted(answers) if name.startswith(model)]
        draws.append(f1_draws(answers["labels"], runs, REPEATS, seed))
        values.append(draws[-1].mean())
    # The same training runs are tested twice, so they are drawn together.
    picked = np.random.default_rng(3).integers(0, draws[0].shape[1], draws[0].shape)
    fall = np.take_along_axis(draws[0] - draws[1], picked, axis=1).mean(axis=1)
    return summarise_draws(fall, values[0] - values[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["home", "toys", "yelp"])
    args = parser.parse_args(argv)
    home_metrics, home_answers = measure("electronics")
    results = {"electronics": home_metrics}
    for dataset in args.datasets:
        metrics, answers = measure(dataset)
        for model in metrics:
            metrics[model]["fall_from_electronics"] = drop(home_answers, answers, model)
        results[dataset] = metrics
    for dataset, metrics in results.items():
        settings = {"runs": {**MODELS, "tfidf": [TFIDF]}, "repeats": REPEATS, "measured_on": "test"}
        save_result(result_name("other_data", dataset), metrics, model="trained on Electronics only",
                    seed=config.RANDOM_SEED, settings=settings)
        for model, values in metrics.items():
            print(dataset, model, values)


if __name__ == "__main__":
    main()
