"""Measure the simple sentiment models that every larger model has to beat."""

import argparse
import os

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import config
from data_loader import prepare_data
from decision import choose_offsets, decide
from evaluate import sentiment_metrics
from results_file import save_result

TFIDF_SETTINGS = {"ngram_range": [1, 2], "min_df": 2, "max_features": 200_000, "sublinear_tf": True}


def always_positive(test_df):
    probabilities = np.tile([0.0, 0.0, 1.0], (len(test_df), 1))
    metrics = sentiment_metrics(test_df["label"].to_numpy(), probabilities)
    # A constant answer cannot put one review above another, so an AUC would mean nothing.
    metrics["auc"] = None
    save_result("baseline_always_positive", metrics, model="always positive", seed=None, settings={})


def fit_tfidf(train_df, class_weight):
    vectorizer = TfidfVectorizer(**{**TFIDF_SETTINGS, "ngram_range": (1, 2)})
    model = make_pipeline(vectorizer, LogisticRegression(max_iter=1000, class_weight=class_weight))
    return model.fit(train_df["text"], train_df["label"])


def measure_tfidf(name, train_df, val_df, test_df, class_weight):
    model = fit_tfidf(train_df, class_weight)
    test_probabilities = model.predict_proba(test_df["text"])
    offsets = choose_offsets(model.predict_proba(val_df["text"]), val_df["label"].to_numpy())
    labels = test_df["label"].to_numpy()
    metrics = sentiment_metrics(labels, test_probabilities)
    decisions = decide(test_probabilities, offsets)
    metrics["with_offsets"] = sentiment_metrics(labels, test_probabilities, decisions)
    save_result(name, metrics, model="TF-IDF + logistic regression", seed=config.RANDOM_SEED,
                settings={**TFIDF_SETTINGS, "class_weight": class_weight, "offsets": offsets.tolist()})
    joblib.dump(model, os.path.join(config.MODEL_DIR, f"{name}.joblib"))
    print(name, {k: metrics[k] for k in ("accuracy", "macro_f1", "auc")},
          "with offsets", metrics["with_offsets"]["macro_f1"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", choices=["balanced", "none", "both"], default="both")
    args = parser.parse_args(argv)
    train_df, val_df, test_df = prepare_data()
    always_positive(test_df)
    if args.weights in ("balanced", "both"):
        measure_tfidf("baseline_tfidf_weighted", train_df, val_df, test_df, "balanced")
    if args.weights in ("none", "both"):
        measure_tfidf("baseline_tfidf", train_df, val_df, test_df, None)


if __name__ == "__main__":
    main()
