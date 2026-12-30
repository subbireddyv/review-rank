"""Download, read, clean and split the Amazon Electronics reviews."""

import gzip
import json
import logging
import os
import random
import shutil
import urllib.request

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

import config

logger = logging.getLogger(__name__)


def download_dataset():
    download(config.DATASET_URL, config.RAW_DATA_PATH, config.DATASET_BYTES)


def download(url, path, expected_bytes):
    """Download a file once. An incomplete file is never left under the final name."""
    if os.path.exists(path):
        size = os.path.getsize(path)
        if size == expected_bytes:
            return
        raise ValueError(
            f"{path} has {size:,} bytes, expected {expected_bytes:,}. "
            "Move it away and run again to download a complete copy."
        )

    partial = path + ".part"
    logger.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f, length=1 << 20)

    size = os.path.getsize(partial)
    if size != expected_bytes:
        os.remove(partial)
        raise ValueError(f"The download stopped at {size:,} of {expected_bytes:,} bytes.")
    os.replace(partial, path)


def helpful_ratio(helpful_votes, total_votes):
    """Share of voters who found the review helpful, or NaN when nobody voted."""
    if total_votes <= 0:
        return float("nan")
    return round(min(helpful_votes / total_votes, 1.0), 4)


def _to_record(review):
    text = review.get("reviewText", "").strip()
    rating = review.get("overall")
    if rating is None or len(text) < config.MIN_REVIEW_LEN:
        return None
    helpful, total = review.get("helpful", [0, 0])
    return {
        "text": text,
        "rating": int(rating),
        "helpful_votes": helpful,
        "total_votes": total,
        "helpful_ratio": helpful_ratio(helpful, total),
        "asin": review.get("asin", ""),
        "reviewer_id": review.get("reviewerID", ""),
        "timestamp": review.get("unixReviewTime", 0),
    }


def read_reviews(path=None, max_rows=None, keep=None):
    """Read reviews from the start of the file. `keep` decides from the raw review what to use."""
    records = []
    with gzip.open(path or config.RAW_DATA_PATH, "rb") as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            review = json.loads(line)
            if keep and not keep(review):
                continue
            record = _to_record(review)
            if record:
                records.append(record)
    logger.info("Read %s reviews", f"{len(records):,}")
    return pd.DataFrame(records)


def preprocess(df):
    """Clean the text and turn stars into a sentiment label."""
    df = df.copy()
    df["label"] = df["rating"].map(config.RATING_TO_LABEL).astype(int)
    df["text"] = clean_text(df["text"])
    return df[df["text"].str.len() >= config.MIN_REVIEW_LEN].reset_index(drop=True)


def clean_text(text):
    return (
        text.str.replace(r"<[^>]+>", " ", regex=True)
        .str.replace(r"[^\w\s\.\,\!\?]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def split_data(df):
    """Split into train, validation and test, with the same share of each label."""
    held_out = config.VAL_RATIO + config.TEST_RATIO
    train_df, rest = train_test_split(
        df, test_size=held_out, stratify=df["label"], random_state=config.RANDOM_SEED
    )
    val_df, test_df = train_test_split(
        rest,
        test_size=config.TEST_RATIO / held_out,
        stratify=rest["label"],
        random_state=config.RANDOM_SEED,
    )
    return tuple(part.reset_index(drop=True) for part in (train_df, val_df, test_df))


def prepare_data():
    """Return the original train, validation and test reviews for the sentiment models."""
    if os.path.exists(config.PROCESSED_PATH):
        df = pd.read_csv(config.PROCESSED_PATH, keep_default_na=False, na_values={"helpful_ratio": [""]})
    else:
        download_dataset()
        df = preprocess(read_reviews(max_rows=config.MAX_SAMPLES))
        df.to_csv(config.PROCESSED_PATH, index=False)
    train_df, val_df, test_df = split_data(df)
    return drop_copies(train_df, pd.concat([val_df, test_df])), val_df, test_df


def _start_of_text(text):
    """The first 120 letters and digits. Copies often differ only in case, punctuation or the ending."""
    return text.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip().str.slice(0, 120)


def drop_copies(train_df, held_out_df):
    """Remove repeated training reviews and those that also appear in the held-out reviews."""
    starts = _start_of_text(train_df["text"])
    copies = starts.duplicated() | starts.isin(set(_start_of_text(held_out_df["text"])))
    return train_df[~copies].reset_index(drop=True)


def first_products(path=None):
    """Products in the rows that the sentiment models are trained and tested on."""
    return set(read_reviews(path, max_rows=config.MAX_SAMPLES)["asin"])


def choose_users(n_users, seed=config.RANDOM_SEED, path=None):
    """Pick users at random from the whole file."""
    with gzip.open(path or config.RAW_DATA_PATH, "rb") as f:
        users = sorted({json.loads(line)["reviewerID"] for line in f})
    return set(random.Random(seed).sample(users, min(n_users, len(users))))


def load_user_sample(n_users=config.RANK_USERS, seed=config.RANDOM_SEED, path=None):
    """Return the full history of the chosen users.

    Products from the first rows are left out, because the sentiment models learned from their reviews.
    """
    saved = os.path.join(config.DATA_DIR, f"users_{n_users}_seed{seed}.pkl")
    if os.path.exists(saved):
        return pd.read_pickle(saved)
    users = choose_users(n_users, seed, path)
    used = first_products(path)
    df = preprocess(read_reviews(path, keep=lambda r: r["reviewerID"] in users and r["asin"] not in used))
    df.to_pickle(saved)
    return df


def load_likes(path=None):
    """Who rated which product well, for every user in the file. Reads no review text."""
    saved = os.path.join(config.DATA_DIR, "likes_with_time.pkl")
    if os.path.exists(saved):
        return pd.read_pickle(saved)
    with gzip.open(path or config.RAW_DATA_PATH, "rb") as f:
        reviews = (json.loads(line) for line in f)
        rows = [(r["reviewerID"], r["asin"], r["unixReviewTime"]) for r in reviews
                if r["overall"] >= config.RELEVANT_RATING]
    df = pd.DataFrame(rows, columns=["reviewer_id", "asin", "timestamp"])
    df.to_pickle(saved)
    return df


def split_by_time(df, test_fraction=config.RANK_TEST_FRACTION):
    """Hold out the latest reviews of each user: the last part for test, the part before for validation."""
    df = df.sort_values(["reviewer_id", "timestamp", "asin"]).reset_index(drop=True)
    by_user = df.groupby("reviewer_id")
    from_end = by_user.cumcount(ascending=False)
    held_out = np.maximum(1, (by_user["asin"].transform("size") * test_fraction).astype(int))
    test = from_end < held_out
    val = ~test & (from_end < 2 * held_out)
    return tuple(df[mask].reset_index(drop=True) for mask in (~(test | val), val, test))


def split_by_date(df, val_share=config.RANK_VAL_SHARE, test_share=config.RANK_DATE_TEST_SHARE):
    """Hold out everything after one date, so that nobody's later reviews are known.

    The last part is the test and the part before it is for validation. Both start at a full day.
    """
    df = df.sort_values(["timestamp", "reviewer_id", "asin"]).reset_index(drop=True)
    val_start, test_start = df["timestamp"].quantile([1 - val_share - test_share, 1 - test_share])
    time = df["timestamp"]
    parts = (time < val_start, (time >= val_start) & (time < test_start), time >= test_start)
    return tuple(df[mask].reset_index(drop=True) for mask in parts)


class ReviewDataset(Dataset):
    """Reviews tokenised once up front, because doing it per batch leaves the GPU waiting."""

    def __init__(self, texts, labels, tokenizer, max_len):
        self.tokens = tokenizer(list(texts), max_length=max_len, truncation=True)["input_ids"]
        self.labels = list(labels)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, i):
        return self.tokens[i], self.labels[i]


def pad_batch(rows):
    """Pad only to the longest review of the batch. Padding uses token 0 and is masked out."""
    longest = max(len(tokens) for tokens, _ in rows)
    input_ids = torch.zeros(len(rows), longest, dtype=torch.long)
    attention_mask = torch.zeros(len(rows), longest, dtype=torch.long)
    for i, (tokens, _) in enumerate(rows):
        input_ids[i, : len(tokens)] = torch.tensor(tokens)
        attention_mask[i, : len(tokens)] = 1
    labels = torch.tensor([label for _, label in rows])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "label": labels}


def make_loader(df, shuffle=False):
    tokenizer = AutoTokenizer.from_pretrained(config.BERT_MODEL_NAME)
    return DataLoader(
        ReviewDataset(df["text"], df["label"], tokenizer, config.BERT_MAX_LEN),
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=pad_batch,
        pin_memory=torch.cuda.is_available(),
    )
