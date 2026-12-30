"""Compare personal rankings with giving everybody the same list.

Every choice is made on validation reviews. The test reviews are used once, at the end.
"""

import argparse
import itertools

import numpy as np
import pandas as pd
import torch

import config
from data_loader import load_likes, load_user_sample, split_by_time
from embeddings import embed
from fuzzy_rules import load_learned_rules, score_reviews
from matrix_factorisation import MatrixFactorisation
from rank_products import best_prior
from recommender import RankingTest, popularity, product_scores
from results_file import save_result
from scoring import score_texts
from train import get_device

GRID = {"unseen_weight": [0.003, 0.01, 0.03], "regularisation": [0.01, 0.03, 0.1]}
WEIGHTS = [0.0, 0.1, 0.2, 0.4, 0.8]


def other_users_likes(products, sample_users):
    """Likes of everybody outside the test. Their reviews are never held out."""
    likes = load_likes()
    return likes[~likes["reviewer_id"].isin(sample_users) & likes["asin"].isin(products)]


class History:
    """What is known before the held-out reviews, for the test users and for everybody else."""

    def __init__(self, history, held_out, others):
        self.ranking = RankingTest(history, held_out)
        liked = history.loc[history["rating"] >= config.RELEVANT_RATING, ["reviewer_id", "asin"]]
        self.likes = pd.concat([liked, others[others["asin"].isin(self.ranking.index)]], ignore_index=True)
        names = pd.unique(np.concatenate([self.likes["reviewer_id"], self.ranking.users]))
        self.user_index = {user: i for i, user in enumerate(names)}
        self.history = history

    def factorise(self, **settings):
        model = MatrixFactorisation(seed=config.RANDOM_SEED, device=get_device(), **settings)
        return model.fit(
            self.likes["reviewer_id"].map(self.user_index).to_numpy(),
            self.likes["asin"].map(self.ranking.index).to_numpy(),
            len(self.user_index), len(self.ranking.products),
        )

    def factor_scores(self, model):
        return lambda users: model.scores(np.array([self.user_index[u] for u in users]))

    def text_scores(self, vectors):
        """How close each product's reviews are to the reviews of products the user liked."""
        product = self.history["asin"].map(self.ranking.index).to_numpy()
        products = np.zeros((len(self.ranking.products), vectors.shape[1]), dtype=np.float32)
        np.add.at(products, product, vectors)
        products /= np.maximum(np.linalg.norm(products, axis=1, keepdims=True), 1e-9)
        liked = self.history[self.history["rating"] >= config.RELEVANT_RATING]
        by_user = liked["asin"].map(self.ranking.index).groupby(liked["reviewer_id"]).apply(list).to_dict()
        centre = products.mean(axis=0)
        taste = {u: products[rows].mean(axis=0) - centre for u, rows in by_user.items()}
        nothing = np.zeros(vectors.shape[1], dtype=np.float32)
        columns = torch.tensor(products.T, device=get_device())
        return lambda users: torch.tensor(
            np.stack([taste.get(u, nothing) for u in users]), device=columns.device) @ columns


def standardise(scores):
    return (scores - scores.mean(dim=1, keepdim=True)) / (scores.std(dim=1, keepdim=True) + 1e-9)


def blend(personal, text, fuzzy, text_weight, fuzzy_weight):
    """Add the text match and the fuzzy score to the personal score, all on the same scale."""
    fuzzy_row = torch.tensor((fuzzy - fuzzy.mean()) / fuzzy.std(), dtype=torch.float, device=get_device())

    def scores(users):
        result = standardise(personal(users))
        if text_weight:
            result = result + text_weight * standardise(text(users))
        return result + fuzzy_weight * fuzzy_row
    return scores


def pick(ranking, options):
    """The option with the best NDCG@10. `options` maps a setting to a scoring function."""
    results = {setting: ranking.measure(scores, [10])["ndcg@10"] for setting, scores in options.items()}
    best = max(results, key=results.get)
    return best, {str(setting): value for setting, value in results.items()}


def fuzzy_column(df, sentiment_model, cache):
    positive = score_texts(df, sentiment_model, "sentiment", cache)[:, 2]
    return score_reviews(positive, df["helpful_ratio"], load_learned_rules()["votes"])


def tune_factorisation(known):
    options = {}
    for unseen_weight, regularisation in itertools.product(*GRID.values()):
        model = known.factorise(unseen_weight=unseen_weight, regularisation=regularisation)
        options[unseen_weight, regularisation] = known.factor_scores(model)
    return pick(known.ranking, options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentiment", required=True, help="name of the sentiment model")
    args = parser.parse_args(argv)

    train_df, val_df, test_df = split_by_time(load_user_sample())
    # Held-out reviews are only scored as history of the final test, after they stopped being held out.
    history = pd.concat([train_df, val_df], ignore_index=True)
    history["fuzzy"] = fuzzy_column(history, args.sentiment, "history")
    history["positive"] = score_texts(history, args.sentiment, "sentiment", "history")[:, 2]
    vectors = embed(history["text"], cache="history")
    train_df = history.iloc[: len(train_df)]
    train_vectors = vectors[: len(train_df)]
    others = other_users_likes(set(history["asin"]), set(history["reviewer_id"]))

    known = History(train_df, val_df, others)
    (unseen_weight, regularisation), tuning = tune_factorisation(known)
    settings = {"unseen_weight": unseen_weight, "regularisation": regularisation}
    prior = {column: best_prior(train_df, val_df, column) for column in ("rating", "positive", "fuzzy")}
    personal = known.factor_scores(known.factorise(**settings))
    text = known.text_scores(train_vectors)
    fuzzy = known.ranking.align(product_scores(train_df, "fuzzy", prior["fuzzy"]))
    (text_weight, _), text_tuning = pick(
        known.ranking, {(w, 0.0): blend(personal, text, fuzzy, w, 0.0) for w in WEIGHTS})
    (_, fuzzy_weight), fuzzy_tuning = pick(
        known.ranking, {(text_weight, w): blend(personal, text, fuzzy, text_weight, w) for w in WEIGHTS})

    known = History(history, test_df, others)
    ranking = known.ranking
    personal = known.factor_scores(known.factorise(**settings))
    text = known.text_scores(vectors)
    fuzzy = ranking.align(product_scores(history, "fuzzy", prior["fuzzy"]))
    everyone = known.likes.groupby("asin").size().astype(float).reindex(ranking.products, fill_value=0.0)
    metrics = {
        "most_popular_in_sample": ranking.measure_same_for_all(popularity(history)),
        "most_popular_all_users": ranking.measure_same_for_all(everyone),
        "average_stars": ranking.measure_same_for_all(product_scores(history, "rating", prior["rating"])),
        "average_sentiment": ranking.measure_same_for_all(
            product_scores(history, "positive", prior["positive"])),
        "fuzzy_score": ranking.measure_same_for_all(product_scores(history, "fuzzy", prior["fuzzy"])),
        "text_match": ranking.measure(text),
        "matrix_factorisation": ranking.measure(personal),
        "factorisation_and_text": ranking.measure(blend(personal, text, fuzzy, text_weight, 0.0)),
        "factorisation_text_and_fuzzy": ranking.measure(
            blend(personal, text, fuzzy, text_weight, fuzzy_weight)),
    }
    save_result("personal_ranking", metrics, model=f"implicit ALS, {config.SEARCH_MODEL}, {args.sentiment}",
                seed=config.RANDOM_SEED,
                settings={"users_sampled": config.RANK_USERS, **settings, "prior_reviews": prior,
                          "text_weight": text_weight, "fuzzy_weight": fuzzy_weight,
                          "fuzzy_rules": "learned, votes",
                          "validation_ndcg@10": {"factorisation": tuning, "text_weight": text_tuning,
                                                 "fuzzy_weight": fuzzy_tuning}})
    for name, values in metrics.items():
        print(name, values)


if __name__ == "__main__":
    main()
