"""Rank products for each user and measure the ranking on reviews the ranker never saw."""

import itertools

import numpy as np

import config


def product_scores(train_df, column, prior_reviews=0):
    """Average a review score per product.

    `prior_reviews` adds that many average reviews to every product, so one enthusiastic review
    does not beat hundreds of good ones.
    """
    overall = train_df[column].mean()
    grouped = train_df.groupby("asin")[column].agg(["sum", "count"])
    return (grouped["sum"] + prior_reviews * overall) / (grouped["count"] + prior_reviews)


def popularity(train_df):
    return train_df.groupby("asin").size().astype(float)


def relevant_products(held_out_df, min_rating=config.RELEVANT_RATING):
    """Products each user went on to rate well. This is the only use of held-out stars."""
    good = held_out_df[held_out_df["rating"] >= min_rating]
    return good.groupby("reviewer_id")["asin"].apply(set).to_dict()


def precision_at_k(recommended, relevant, k):
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended, relevant, k):
    return len(set(recommended[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    gains = [1 / np.log2(i + 2) for i, product in enumerate(recommended[:k]) if product in relevant]
    best = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return sum(gains) / best


class RankingTest:
    """Holds one train and held-out split, so every ranker is measured on the same users."""

    def __init__(self, train_df, held_out_df):
        self.products = np.array(sorted(train_df["asin"].unique()))
        self.index = {product: i for i, product in enumerate(self.products)}
        self.seen = {
            user: [self.index[a] for a in asins] for user, asins in train_df.groupby("reviewer_id")["asin"]
        }
        relevant = relevant_products(held_out_df)
        self.users = [user for user in sorted(relevant) if user in self.seen]
        self.relevant = [relevant[user] for user in self.users]

    def align(self, scores):
        """Turn a Series by product into an array in the order of `self.products`."""
        return scores.reindex(self.products).to_numpy(dtype=np.float64)

    def recommend(self, scores_for, k, batch=256):
        """`scores_for(users)` returns one row of product scores per user."""
        k = min(k, len(self.products) - 1)
        lists = []
        for start in range(0, len(self.users), batch):
            users = self.users[start : start + batch]
            scores = np.array(scores_for(users), dtype=np.float64)
            for row, user in enumerate(users):
                scores[row, self.seen[user]] = -np.inf
            best = np.argpartition(-scores, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1, kind="stable")
            lists.extend(self.products[np.take_along_axis(best, order, axis=1)].tolist())
        return lists

    def measure(self, scores_for, ks=config.TOP_K):
        return self.measure_lists(self.recommend(scores_for, max(ks)), ks)

    def measure_lists(self, lists, ks=config.TOP_K):
        metrics = {"users": len(self.users), "products": len(self.products)}
        for k in ks:
            for name, metric in (
                ("precision", precision_at_k),
                ("recall", recall_at_k),
                ("ndcg", ndcg_at_k),
            ):
                values = [metric(r, rel, k) for r, rel in zip(lists, self.relevant)]
                metrics[f"{name}@{k}"] = round(float(np.mean(values)), 5)
        return metrics

    def measure_same_for_all(self, scores, ks=config.TOP_K):
        return self.measure_lists(self.recommend_same_for_all(scores, max(ks)), ks)

    def recommend_same_for_all(self, scores, k):
        """Walk down one sorted list, which is much faster than sorting it again for every user."""
        order = np.argsort(-self.align(scores), kind="stable")
        lists = []
        for user in self.users:
            seen = set(self.seen[user])
            unseen = (product for product in order if product not in seen)
            lists.append(self.products[list(itertools.islice(unseen, k))].tolist())
        return lists
