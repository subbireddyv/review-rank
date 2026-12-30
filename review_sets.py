"""The other review collections: Home and Kitchen, Toys and Games, and Yelp.

    python review_sets.py    downloads them, checks them and counts the labels

Stars become the same three labels everywhere: 1-2 negative, 3 neutral, 4-5 positive.
"""

import gzip
import os

import pandas as pd

import config
from data_loader import download, drop_copies, preprocess, read_reviews, split_data
from data_loader import prepare_data as electronics
from results_file import save_result

SNAP = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
YELP = "https://huggingface.co/datasets/Yelp/yelp_review_full/resolve/main/yelp_review_full/"
FILES = {
    "home": (SNAP + "reviews_Home_and_Kitchen_5.json.gz", "reviews_home.json.gz", 138_126_598),
    "toys": (SNAP + "reviews_Toys_and_Games_5.json.gz", "reviews_toys.json.gz", 42_057_555),
    "yelp_train": (YELP + "train-00000-of-00001.parquet", "yelp_train.parquet", 299_436_850),
    "yelp_test": (YELP + "test-00000-of-00001.parquet", "yelp_test.parquet", 23_515_519),
}
TITLES = {"electronics": "Electronics", "home": "Home and Kitchen", "toys": "Toys and Games", "yelp": "Yelp"}
# As many reviews as in the Electronics data, drawn at random from the whole file.
SAMPLE = 100_000
TEST_REVIEWS = 15_000


def result_name(kind, dataset):
    """Yelp results stay out of Git, because Yelp has to approve them before they are published (DATA.md)."""
    return f"yelp/{kind}" if dataset == "yelp" else f"{kind}_{dataset}"


def file_path(name):
    url, filename, size = FILES[name]
    path = os.path.join(config.DATA_DIR, filename)
    download(url, path, size)
    return path


def read_amazon(name):
    """A random sample of one Amazon category, with user, product, time and votes."""
    saved = os.path.join(config.DATA_DIR, f"{name}_sample.pkl")
    if os.path.exists(saved):
        return pd.read_pickle(saved)
    df = read_reviews(file_path(name))
    df = preprocess(df.sample(min(SAMPLE, len(df)), random_state=config.RANDOM_SEED))
    df.to_pickle(saved)
    return df


def read_yelp(part, rows):
    """A random sample. The file counts stars from 0 to 4."""
    df = pd.read_parquet(file_path(f"yelp_{part}"))
    df = df.sample(min(rows, len(df)), random_state=config.RANDOM_SEED)
    # Line breaks are stored as a backslash and an n.
    text = df["text"].str.replace(r"\\n", " ", regex=True)
    return preprocess(pd.DataFrame({"text": text, "rating": df["label"] + 1}))


def load_splits(name):
    """Train, validation and test reviews of one collection."""
    if name == "electronics":
        return electronics()
    if name == "yelp":
        # Yelp comes with its own test file, so that split is kept.
        train_df, val_df, _ = split_data(read_yelp("train", SAMPLE))
        test_df = read_yelp("test", TEST_REVIEWS)
    else:
        train_df, val_df, test_df = split_data(read_amazon(name))
    return drop_copies(train_df, pd.concat([val_df, test_df])), val_df, test_df


def label_shares(df):
    return df["label"].value_counts(normalize=True).sort_index().round(4).tolist()


def count_rows(path):
    if path.endswith(".parquet"):
        return len(pd.read_parquet(path, columns=["label"]))
    with gzip.open(path, "rb") as f:
        return sum(1 for _ in f)


def main():
    for name in ("home", "toys", "yelp"):
        metrics = {
            part: {"reviews": len(df), "negative_neutral_positive": label_shares(df),
                   "median_words": int(df["text"].str.split().str.len().median())}
            for part, df in zip(("training", "validation", "test"), load_splits(name))
        }
        files = {file: {"url": url, "bytes": size, "rows": count_rows(file_path(file))}
                 for file, (url, _, size) in FILES.items() if file.startswith(name)}
        save_result(result_name("dataset", name), metrics, model=None, seed=config.RANDOM_SEED,
                    settings={"files": files, "sample": SAMPLE})
        print(name, metrics)


if __name__ == "__main__":
    main()
