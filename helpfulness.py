"""Reviews with enough votes to know how helpful they were, and how to measure a prediction."""

import os

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

import config
from data_loader import choose_users, drop_copies, first_products, preprocess, read_reviews
from results_file import save_result

MIN_VOTES = 5
MAX_REVIEWS = 60_000


def load_voted_reviews(max_reviews=MAX_REVIEWS, path=None):
    """Return train, validation and test reviews with at least 5 votes.

    Reviews that test the sentiment models or the ranking are left out.
    """
    saved = os.path.join(config.DATA_DIR, "voted.pkl")
    if os.path.exists(saved):
        df = pd.read_pickle(saved)
    else:
        products, users = first_products(path), choose_users(config.RANK_USERS, path=path)
        df = preprocess(read_reviews(path, keep=lambda r: (
            r["helpful"][1] >= MIN_VOTES and r["asin"] not in products and r["reviewerID"] not in users
        )))
        df = df.sample(min(max_reviews, len(df)), random_state=config.RANDOM_SEED).reset_index(drop=True)
        df.to_pickle(saved)
    train_df, rest = train_test_split(df, test_size=0.3, random_state=config.RANDOM_SEED)
    val_df, test_df = train_test_split(rest, test_size=0.5, random_state=config.RANDOM_SEED)
    train_df = drop_copies(train_df, pd.concat([val_df, test_df]))
    return train_df, val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def helpfulness_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    constant = np.ptp(predicted) == 0
    return {
        "reviews": len(actual),
        "mean_absolute_error": round(float(np.abs(actual - predicted).mean()), 4),
        "root_mean_squared_error": round(float(np.sqrt(((actual - predicted) ** 2).mean())), 4),
        "rank_correlation": None if constant else round(float(spearmanr(actual, predicted).statistic), 4),
    }


def measure_baselines():
    train_df, val_df, test_df = load_voted_reviews()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
    features = vectorizer.fit_transform(train_df["text"])
    ridge = Ridge(alpha=3.0, solver="sag", random_state=config.RANDOM_SEED)
    ridge.fit(features, train_df["helpful_ratio"])
    average = train_df["helpful_ratio"].mean()
    by_stars = train_df.groupby("rating")["helpful_ratio"].mean()
    encoder = OneHotEncoder().fit(train_df[["rating"]])
    ridge_with_stars = Ridge(alpha=3.0, solver="sag", random_state=config.RANDOM_SEED)
    ridge_with_stars.fit(hstack([features, encoder.transform(train_df[["rating"]])]).tocsr(),
                         train_df["helpful_ratio"])
    metrics = {}
    for split, df in (("validation", val_df), ("test", test_df)):
        words = vectorizer.transform(df["text"])
        predicted = np.clip(ridge.predict(words), 0, 1)
        both = hstack([words, encoder.transform(df[["rating"]])]).tocsr()
        predicted_with_stars = np.clip(ridge_with_stars.predict(both), 0, 1)
        metrics[split] = {
            "average": helpfulness_metrics(df["helpful_ratio"], np.full(len(df), average)),
            "average_for_these_stars": helpfulness_metrics(df["helpful_ratio"], df["rating"].map(by_stars)),
            "tfidf_ridge": helpfulness_metrics(df["helpful_ratio"], predicted),
            "tfidf_ridge_with_stars": helpfulness_metrics(df["helpful_ratio"], predicted_with_stars),
        }
    save_result("baseline_helpfulness", metrics, model="averages, TF-IDF + ridge", seed=config.RANDOM_SEED,
                settings={"min_votes": MIN_VOTES, "training_reviews": len(train_df), "alpha": 3.0})
    print(metrics)


if __name__ == "__main__":
    measure_baselines()
