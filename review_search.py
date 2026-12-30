"""Find reviews by meaning and compare that with a keyword search."""

import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

import config
from compare_fuzzy import load_products
from embeddings import embed
from results_file import save_predictions, save_result

QUESTIONS_PATH = os.path.join(config.BASE_DIR, "search", "questions.json")
COLLECTION_SIZE = 5000


def review_id(text):
    """Names a review without storing its text or its writer in the repository."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class KeywordSearch:
    """BM25 with the usual settings: rare words count more, long reviews count less."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.words = CountVectorizer(stop_words="english")
        counts = self.words.fit_transform(texts).tocsc().astype(float)
        n, containing = counts.shape[0], np.diff(counts.indptr)
        rarity = np.log(1 + (n - containing + 0.5) / (containing + 0.5))
        length = np.asarray(counts.sum(axis=1)).ravel()
        long = k1 * (1 - b + b * length / length.mean())
        counts.data = counts.data * (k1 + 1) / (counts.data + long[counts.indices])
        self.weights = counts.multiply(rarity).tocsr()

    def scores(self, questions):
        """One row per question, one column per review."""
        return (self.words.transform(questions) @ self.weights.T).toarray()


class MeaningSearch:
    def __init__(self, texts, cache=None):
        self.vectors = embed(texts, cache=cache)

    def scores(self, questions):
        return embed(questions) @ self.vectors.T


def rank_of(scores, target):
    """Position of the right review, counting ties against the search."""
    return int((scores >= scores[target]).sum())


def places(search, questions, positions):
    """Where each question finds its review, 1 being the best."""
    scores = search.scores([q["question"] for q in questions])
    return np.array([rank_of(row, positions[q["review"]]) for row, q in zip(scores, questions)])


def summary(ranks):
    return {
        "questions": len(ranks),
        "found_in_top_1": round(float((ranks <= 1).mean()), 4),
        "found_in_top_10": round(float((ranks <= 10).mean()), 4),
        "mean_reciprocal_rank": round(float((1 / ranks).mean()), 4),
    }


def load_collection(questions):
    """The reviews behind the questions, hidden among other reviews drawn at random."""
    texts = load_products()["text"].drop_duplicates()
    wanted = {q["review"] for q in questions}
    is_target = texts.map(review_id).isin(wanted)
    others = texts[~is_target]
    count = min(COLLECTION_SIZE - is_target.sum(), len(others))
    others = others.sample(count, random_state=config.RANDOM_SEED)
    collection = pd.concat([texts[is_target], others]).tolist()
    return collection, {review_id(text): i for i, text in enumerate(collection)}


def main():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        saved = json.load(f)
    questions = saved["questions"]
    texts, positions = load_collection(questions)
    ranks = {"keyword": places(KeywordSearch(texts), questions, positions),
             "meaning": places(MeaningSearch(texts, cache="collection"), questions, positions)}
    metrics = {name: summary(found) for name, found in ranks.items()}
    save_predictions("review_search", **ranks)
    save_result("review_search", metrics, model=config.SEARCH_MODEL, seed=config.RANDOM_SEED,
                settings={"collection": len(texts), "how_questions_were_made": saved["how_made"]})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
