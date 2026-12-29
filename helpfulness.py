"""Reviews with enough votes to know how helpful they were, and how to measure a prediction."""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

import config
from data_loader import drop_copies, preprocess, read_reviews

MIN_VOTES = 5
MAX_REVIEWS = 60_000


def load_voted_reviews(max_reviews=MAX_REVIEWS, path=None):
    """Return train, validation and test reviews with at least 5 votes.

    The first 100,000 rows are left out, because their reviews test the sentiment models.
    """
    saved = os.path.join(config.DATA_DIR, "voted.pkl")
    if os.path.exists(saved):
        df = pd.read_pickle(saved)
    else:
        first_products = set(read_reviews(path, max_rows=config.MAX_SAMPLES)["asin"])
        df = preprocess(read_reviews(
            path, keep=lambda r: r["helpful"][1] >= MIN_VOTES and r["asin"] not in first_products
        ))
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
