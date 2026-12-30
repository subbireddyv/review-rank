"""Compare personal rankings with giving everybody the same list.

Every choice is made on validation reviews. The test reviews are used once, at the end. Every method gets
the same number of settings to choose from.

`latest` holds out the latest reviews of each user. `date` holds out everything after one date.
"""

import argparse
import itertools
import logging
import time

import numpy as np
import pandas as pd
import torch

import config
from data_loader import load_likes, load_user_sample, split_by_date, split_by_time
from embeddings import embed
from fuzzy_rules import load_learned_rules, score_reviews
from matrix_factorisation import MatrixFactorisation
from neighbours import NearestNeighbours
from rank_products import best_prior
from recommender import RankingTest, popularity, product_scores
from results_file import save_predictions, save_result
from scoring import score_texts
from train import get_device

GRIDS = {
    "matrix_factorisation": {"size": [64, 128], "unseen_weight": [0.001, 0.003, 0.01],
                             "regularisation": [0.01, 0.03, 0.1]},
    "similar_products": {"neighbours": [50, 200, 800], "shrink": [0, 10, 100], "rare_first": [False, True]},
    "similar_users": {"neighbours": [50, 200, 800], "shrink": [0, 10, 100], "rare_first": [False, True]},
}
SPLITS = {"latest": split_by_time, "date": split_by_date}
logger = logging.getLogger(__name__)
WEIGHTS = [0.0, 0.1, 0.2, 0.4, 0.8]


def other_users_likes(products, sample_users):
    """Likes of everybody outside the test."""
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

    def fit(self, method, settings):
        """Learn from the likes and return a function that scores all products for some users."""
        if method == "matrix_factorisation":
            model = MatrixFactorisation(seed=config.RANDOM_SEED, device=get_device(), **settings)
        else:
            model = NearestNeighbours(by=method.removeprefix("similar_").removesuffix("s"), **settings)
        model.fit(
            self.likes["reviewer_id"].map(self.user_index).to_numpy(),
            self.likes["asin"].map(self.ranking.index).to_numpy(),
            len(self.user_index), len(self.ranking.products),
        )
        return lambda users: model.scores(np.array([self.user_index[u] for u in users])).to(get_device())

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


def tune(known, method):
    """Try every setting of a method on the validation reviews."""
    grid = GRIDS[method]
    results = {}
    for values in itertools.product(*grid.values()):
        started = time.time()
        results[values] = known.ranking.measure(known.fit(method, dict(zip(grid, values))), [10])["ndcg@10"]
        logger.info("%s %s NDCG@10 %.5f, %.0f s", method, values, results[values], time.time() - started)
    best = max(results, key=results.get)
    return dict(zip(grid, best)), {str(values): value for values, value in results.items()}


def before(likes, held_out, split):
    """With one date for everybody, likes from after that date are not known yet."""
    return likes[likes["timestamp"] < held_out["timestamp"].min()] if split == "date" else likes


def choose(train_df, val_df, others, vectors):
    """Choose every setting on validation reviews."""
    known = History(train_df, val_df, others)
    methods, tuning = {}, {}
    for method in GRIDS:
        methods[method], tuning[method] = tune(known, method)
    best = max(tuning, key=lambda method: max(tuning[method].values()))
    prior = {column: best_prior(train_df, val_df, column) for column in ("rating", "positive", "fuzzy")}
    personal, text = known.fit(best, methods[best]), known.text_scores(vectors)
    fuzzy = known.ranking.align(product_scores(train_df, "fuzzy", prior["fuzzy"]))
    (text_weight, _), tuning["text_weight"] = pick(
        known.ranking, {(w, 0.0): blend(personal, text, fuzzy, w, 0.0) for w in WEIGHTS})
    (_, fuzzy_weight), tuning["fuzzy_weight"] = pick(
        known.ranking, {(text_weight, w): blend(personal, text, fuzzy, text_weight, w) for w in WEIGHTS})
    return {"methods": methods, "best_method": best, "prior_reviews": prior, "text_weight": text_weight,
            "fuzzy_weight": fuzzy_weight, "validation_ndcg@10": tuning}


def rank_everything(known, vectors, chosen):
    """The recommended products of every method, for every test user."""
    ranking, history, k = known.ranking, known.history, max(config.TOP_K)
    prior, best = chosen["prior_reviews"], chosen["best_method"]
    everyone = known.likes.groupby("asin").size().astype(float).reindex(ranking.products, fill_value=0.0)
    lists = {
        "most_popular_in_sample": ranking.recommend_same_for_all(popularity(history), k),
        "most_popular_all_users": ranking.recommend_same_for_all(everyone, k),
    }
    for name, column in (("average_stars", "rating"), ("average_sentiment", "positive"),
                         ("fuzzy_score", "fuzzy")):
        lists[name] = ranking.recommend_same_for_all(product_scores(history, column, prior[column]), k)
    text = known.text_scores(vectors)
    lists["text_match"] = ranking.recommend(text, k)
    personal = {method: known.fit(method, settings) for method, settings in chosen["methods"].items()}
    lists |= {method: ranking.recommend(scores, k) for method, scores in personal.items()}
    fuzzy = ranking.align(product_scores(history, "fuzzy", prior["fuzzy"]))
    for name, fuzzy_weight in (("best_and_text", 0.0), ("best_text_and_fuzzy", chosen["fuzzy_weight"])):
        lists[name] = ranking.recommend(
            blend(personal[best], text, fuzzy, chosen["text_weight"], fuzzy_weight), k)
    return lists


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentiment", required=True, help="name of the sentiment model")
    parser.add_argument("--split", choices=SPLITS, default="latest")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    train_df, val_df, test_df = SPLITS[args.split](load_user_sample())
    # Held-out reviews are only scored as history of the final test, after they stopped being held out.
    history = pd.concat([train_df, val_df], ignore_index=True)
    cache = f"history_{args.split}"
    history["fuzzy"] = fuzzy_column(history, args.sentiment, cache)
    history["positive"] = score_texts(history, args.sentiment, "sentiment", cache)[:, 2]
    vectors = embed(history["text"], cache=cache)
    train_df = history.iloc[: len(train_df)]
    others = other_users_likes(set(history["asin"]), set(history["reviewer_id"]))

    chosen = choose(train_df, val_df, before(others, val_df, args.split), vectors[: len(train_df)])
    known = History(history, test_df, before(others, test_df, args.split))
    lists = rank_everything(known, vectors, chosen)
    metrics = {name: known.ranking.measure_lists(recommended) for name, recommended in lists.items()}
    per_user = {name: known.ranking.ndcg_per_user(recommended) for name, recommended in lists.items()}
    save_predictions(f"ranking_{args.split}", **per_user)
    save_result(f"ranking_{args.split}", metrics,
                model=f"implicit ALS, nearest neighbours, {config.SEARCH_MODEL}, {args.sentiment}",
                seed=config.RANDOM_SEED,
                settings={"users_sampled": config.RANK_USERS, "split": args.split,
                          "history_reviews": len(history), "test_starts": int(test_df["timestamp"].min()),
                          "fuzzy_rules": "learned, votes", **chosen})
    for name, values in metrics.items():
        print(name, values["ndcg@10"], values["recall@10"], values["users"], values["products"])


if __name__ == "__main__":
    main()
