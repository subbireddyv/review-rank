"""Does a product score made from early reviews tell whether later buyers like the product?

Rules are learned on some products, chosen on others and tested on a third group.
"""

import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import config
from data_loader import choose_users, first_products, preprocess, read_reviews
from fuzzy_rules import HAND_WRITTEN, LearnedRules, save_learned_rules
from fuzzy_rules import score_reviews as score_with_rules
from fuzzy_system import FuzzyScorer
from results_file import save_result
from scoring import score_texts

MIN_REVIEWS = 10
MAX_PRODUCTS = 4000
EARLY_SHARE = 0.7
PRIOR_REVIEWS = 5


def load_products():
    """All reviews of some products that no sentiment model and no ranking test has seen."""
    saved = os.path.join(config.DATA_DIR, "products.pkl")
    if os.path.exists(saved):
        return pd.read_pickle(saved)
    used, users = first_products(), choose_users(config.RANK_USERS)
    rng = np.random.default_rng(config.RANDOM_SEED)
    chosen = {}

    def keep(review):
        product = review["asin"]
        if product not in chosen:
            # About 1 in 8 products gives enough reviews without scoring the whole file.
            chosen[product] = product not in used and rng.random() < 0.125
        return chosen[product] and review["reviewerID"] not in users

    df = preprocess(read_reviews(keep=keep))
    counts = df["asin"].value_counts()
    enough = sorted(counts[counts >= MIN_REVIEWS].index)
    products = rng.permutation(enough)[:MAX_PRODUCTS]
    df = df[df["asin"].isin(set(products))].sort_values(["asin", "timestamp", "reviewer_id"])
    df = df.reset_index(drop=True)
    df.to_pickle(saved)
    return df


def split_products(df):
    """Mark each review as early or later, and each product as train, val or test."""
    position = df.groupby("asin").cumcount()
    size = df.groupby("asin")["asin"].transform("size")
    df = df.assign(early=position < (size * EARLY_SHARE).astype(int))
    products = np.random.default_rng(config.RANDOM_SEED).permutation(sorted(df["asin"].unique()))
    limits = [int(0.6 * len(products)), int(0.8 * len(products))]
    parts = zip(("train", "val", "test"), np.split(products, limits))
    group = {product: name for name, part in parts for product in part}
    return df.assign(group=df["asin"].map(group), liked=(df["rating"] >= config.RELEVANT_RATING).astype(int))


def average_per_product(scores, product, n_products, overall):
    """Average with a few average reviews added, so that short histories stay near the middle."""
    total = torch.zeros(n_products).index_add(0, product, scores)
    count = torch.zeros(n_products).index_add(0, product, torch.ones_like(scores))
    return (total + PRIOR_REVIEWS * overall) / (count + PRIOR_REVIEWS)


class Outlook:
    """Early reviews and later ratings of one group of products."""

    def __init__(self, df):
        product = torch.tensor(pd.factorize(df["asin"], sort=True)[0])
        early = torch.tensor(df["early"].to_numpy())
        self.early = df["early"].to_numpy()
        self.product, self.later_product = product[early], product[~early]
        self.n_products = int(product.max()) + 1
        self.liked = torch.tensor(df["liked"].to_numpy()[~self.early]).float()
        self.later_mean = df[~self.early].groupby("asin", sort=True)["rating"].mean().to_numpy()

    def product_scores(self, scores):
        return average_per_product(scores, self.product, self.n_products, scores.mean())

    def measure(self, scores):
        products = self.product_scores(torch.as_tensor(np.asarray(scores), dtype=torch.float))
        return {
            "auc_later_buyer_likes_it": round(float(
                roc_auc_score(self.liked, products[self.later_product])), 4),
            "rank_correlation_with_later_stars": round(float(
                spearmanr(products, self.later_mean).statistic), 4),
        }


def gain_range(outlook, better, simpler, repeats=300):
    """How much AUC `better` gains over `simpler`, with whole products drawn again many times."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    first, second = (outlook.product_scores(torch.tensor(np.asarray(s), dtype=torch.float)).numpy()
                     for s in (better, simpler))
    product, liked = outlook.later_product.numpy(), outlook.liked.numpy()
    rows_of = [np.flatnonzero(product == p) for p in range(outlook.n_products)]
    gains = []
    for _ in range(repeats):
        rows = np.concatenate([rows_of[p] for p in rng.integers(0, len(rows_of), len(rows_of))])
        gains.append(roc_auc_score(liked[rows], first[product[rows]])
                     - roc_auc_score(liked[rows], second[product[rows]]))
    return {"mean": round(float(np.mean(gains)), 4),
            "95_percent_range": np.round(np.percentile(gains, [2.5, 97.5]), 4).tolist()}


def learn_rules(train_df, val_df, steps=400):
    """Fit the rules so that a product's score predicts whether later buyers like it."""
    torch.manual_seed(config.RANDOM_SEED)
    sets = []
    for df in (train_df, val_df):
        early = df[df["early"]]
        inputs = [torch.tensor(early[c].to_numpy()).float() for c in ("positive", "helpfulness")]
        sets.append((Outlook(df), *inputs))
    layer = LearnedRules()
    slope, shift = torch.ones(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([*layer.parameters(), slope, shift], lr=0.03)

    def loss_on(outlook, positive, helpfulness):
        products = outlook.product_scores(layer(positive, helpfulness))
        return F.binary_cross_entropy_with_logits(
            slope * (products[outlook.later_product] - 5) + shift, outlook.liked)

    best_loss, best = float("inf"), None
    for _ in range(steps):
        optimizer.zero_grad()
        loss_on(*sets[0]).backward()
        optimizer.step()
        with torch.no_grad():
            val_loss = float(loss_on(*sets[1]))
        if val_loss < best_loss:
            best_loss, best = val_loss, copy.deepcopy(layer)
    return best.readable()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentiment", required=True, help="name of the sentiment model")
    parser.add_argument("--helpfulness", required=True, help="name of the helpfulness model")
    args = parser.parse_args(argv)

    df = split_products(load_products())
    df["positive"] = score_texts(df, args.sentiment, "sentiment", "products")[:, 2]
    predicted = score_texts(df, args.helpfulness, "helpfulness", "products")
    filled = df["helpful_ratio"].fillna(pd.Series(predicted, index=df.index))
    versions = {"votes": df.assign(helpfulness=df["helpful_ratio"]),
                "votes_or_predicted": df.assign(helpfulness=filled)}

    metrics = {"validation": {}, "test": {}}
    gains = {}
    learned = {}
    for version, data in versions.items():
        groups = {name: part.reset_index(drop=True) for name, part in data.groupby("group")}
        learned[version] = learn_rules(groups["train"], groups["val"])
        for split, name in (("val", "validation"), ("test", "test")):
            outlook, early = Outlook(groups[split]), groups[split][groups[split]["early"]]
            pair = early["positive"].to_numpy(), early["helpfulness"].to_numpy()
            metrics[name].update({
                "average_stars": outlook.measure(early["rating"]),
                "average_positive": outlook.measure(pair[0]),
                f"original_rules_{version}": outlook.measure(FuzzyScorer().score_many(*pair)),
                f"hand_written_rules_{version}": outlook.measure(score_with_rules(*pair, HAND_WRITTEN)),
                f"learned_rules_{version}": outlook.measure(score_with_rules(*pair, learned[version])),
            })

            if split == "test":
                with_rules = score_with_rules(*pair, learned[version])
                gains[f"learned_over_hand_written_{version}"] = gain_range(
                    outlook, with_rules, score_with_rules(*pair, HAND_WRITTEN))
                gains[f"learned_over_average_stars_{version}"] = gain_range(
                    outlook, with_rules, early["rating"])

    metrics["auc_gain_on_test"] = gains
    save_learned_rules(learned)
    save_result("fuzzy_comparison", metrics, model=f"{args.sentiment}, {args.helpfulness}",
                seed=config.RANDOM_SEED,
                settings={"products": int(df["asin"].nunique()), "reviews": len(df),
                          "early_share": EARLY_SHARE, "prior_reviews": PRIOR_REVIEWS,
                          "min_reviews_per_product": MIN_REVIEWS})
    for split, rows in metrics.items():
        for name, values in rows.items():
            print(split, name, values)


if __name__ == "__main__":
    main()
