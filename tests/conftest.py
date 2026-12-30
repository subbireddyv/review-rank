"""A tiny random model and made-up reviews, so the tests need no GPU, download or dataset."""

import gzip
import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# CI keeps the folder to build the demo from the tiny model.
WORK_DIR = Path(os.environ.get("FBL_TEST_DIR") or tempfile.mkdtemp(prefix="fbl_tests_")).resolve()
os.environ["FBL_WORK_DIR"] = str(WORK_DIR)
os.environ["FBL_BERT_MODEL"] = str(WORK_DIR / "tiny_bert")
os.environ["FBL_SEARCH_MODEL"] = str(WORK_DIR / "tiny_bert")
# The tests never use a graphics card. An empty value would be ignored on Windows.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# Many threads cost more than they save on a model this small.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import pytest

import config

WORDS = {
    5: "great love perfect excellent sharp".split(),
    3: "okay average fine decent plain".split(),
    1: "broken terrible waste refund dead".split(),
}
COMMON = "the camera battery sound cable screen works after two weeks and it was very not".split()
LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789.,!?"


def make_review(rng, user, product, time):
    stars = rng.choices([5, 3, 1], weights=[6, 2, 2])[0]
    words = rng.choices(COMMON, k=9) + rng.choices(WORDS[stars], k=4)
    rng.shuffle(words)
    votes = rng.choice([0, 0, 6, 10])
    return {
        "reviewerID": f"U{user:03d}",
        "asin": f"P{product:03d}",
        "reviewText": " ".join(words) + f". review {user} {product}",
        "overall": float(stars),
        "helpful": [round(votes * rng.random()), votes],
        "unixReviewTime": time,
    }


@pytest.fixture(scope="session")
def raw_reviews():
    rng = random.Random(1)
    reviews = []
    for user in range(60):
        for step, product in enumerate(rng.sample(range(40), 6)):
            reviews.append(make_review(rng, user, product, 1_000_000 + step * 1000))
    # The real file is sorted by product, which is what spreads a user over the whole file.
    return sorted(reviews, key=lambda review: review["asin"])


@pytest.fixture(scope="session")
def dataset(raw_reviews):
    path = Path(config.RAW_DATA_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(review) + "\n" for review in raw_reviews)
    config.DATASET_BYTES = path.stat().st_size
    return path


def _save_tokenizer(folder):
    from transformers import BertTokenizerFast

    folder.mkdir(parents=True, exist_ok=True)
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocabulary += list(LETTERS) + ["##" + c for c in LETTERS if c.isalnum()]
    vocabulary += sorted(set(COMMON + ["review"] + sum(WORDS.values(), [])) - set(vocabulary))
    (folder / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    BertTokenizerFast(vocab=str(folder / "vocab.txt")).save_pretrained(folder)
    return len(vocabulary)


@pytest.fixture(scope="session")
def tiny_bert():
    import torch
    from transformers import BertConfig, BertModel

    folder = WORK_DIR / "tiny_bert"
    size = _save_tokenizer(folder)
    torch.manual_seed(0)
    settings = BertConfig(vocab_size=size, hidden_size=32, num_hidden_layers=1,
                          num_attention_heads=2, intermediate_size=64)
    BertModel(settings).save_pretrained(folder)
    return folder
