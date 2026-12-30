"""Does a product score made from early reviews tell whether later buyers like the product?

Rules are learned on some products, chosen on others and tested on a third group. Logistic regression gets
exactly the same inputs as the rules: how positive a review is, its helpful votes and whether it has any.
"""

import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

import config
from data_loader import choose_users, first_products, preprocess, read_reviews
from fuzzy_rules import HAND_WRITTEN, LearnedRules, save_learned_rules
from fuzzy_rules import score_reviews as score_with_rules
from fuzzy_system import FuzzyScorer
from results_file import save_predictions, save_result
from review_sets import file_path
from scoring import score_texts
from significance import summarise_draws

MIN_REVIEWS = 10
MAX_PRODUCTS = 4000
EARLY_SHARE = 0.7
PRIOR_REVIEWS = 5
# Share of the products to read. Enough for MAX_PRODUCTS without scoring the whole file.
PRODUCT_SHARE = {"electronics": 0.125, "home": 0.35}
REPEATS = 2000
PENALTIES = [0.01, 0.1, 1, 10, 100, 1000]


def load_products(dataset="electronics"):
    """All reviews of some products that no sentiment model and no ranking test has seen."""
    saved = os.path.join(config.DATA_DIR, f"products_{dataset}.pkl")
    if os.path.exists(saved):
        return pd.read_pickle(saved)
    used, users, path = set(), set(), None
    if dataset == "electronics":
        used, users = first_products(), choose_users(config.RANK_USERS)
    else:
        path = file_path(dataset)
    rng = np.random.default_rng(config.RANDOM_SEED)
    chosen = {}

    def keep(review):
        product = review["asin"]
        if product not in chosen:
            chosen[product] = product not in used and rng.random() < PRODUCT_SHARE[dataset]
        return chosen[product] and review["reviewerID"] not in users

    df = preprocess(read_reviews(path, keep=keep))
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
        scores = torch.as_tensor(np.asarray(scores), dtype=torch.float)
        return self.measure_products(self.product_scores(scores))

    def measure_products(self, products):
        return {
            "auc_later_buyer_likes_it": round(float(
                roc_auc_score(self.liked, np.asarray(products)[self.later_product])), 4),
            "rank_correlation_with_later_stars": round(float(
                spearmanr(products, self.later_mean).statistic), 4),
        }


def compare_auc(outlook, pairs, repeats=REPEATS):
    """AUC gained by the first over the second product score of each pair, drawing whole products again."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    product, liked = outlook.later_product.numpy(), outlook.liked.numpy()
    rows_of = [np.flatnonzero(product == p) for p in range(outlook.n_products)]
    needed = {name: scores for pair in pairs.values() for name, scores in pair}
    draws = {name: [] for name in needed}
    for _ in range(repeats):
        rows = np.concatenate([rows_of[p] for p in rng.integers(0, len(rows_of), len(rows_of))])
        for name, scores in needed.items():
            draws[name].append(roc_auc_score(liked[rows], scores[product[rows]]))
    result = {}
    for pair, ((first, one), (second, two)) in pairs.items():
        estimate = roc_auc_score(liked, one[product]) - roc_auc_score(liked, two[product])
        result[pair] = summarise_draws(np.array(draws[first]) - np.array(draws[second]), estimate)
    return result


class SimpleFormula:
    """Logistic regression on the averages per product of the same inputs that the rules get."""

    def __init__(self, multiply=False):
        self.multiply = multiply

    def inputs(self, outlook, early):
        positive, votes = early["positive"].to_numpy(), early["helpfulness"].to_numpy()
        columns = [positive, np.nan_to_num(votes), ~np.isnan(votes)]
        if self.multiply:
            columns.append(positive * np.nan_to_num(votes))
        return np.column_stack([
            outlook.product_scores(torch.tensor(np.asarray(c, dtype=np.float32))).numpy() for c in columns])

    def fit(self, train_df, val_df):
        sets = []
        for df in (train_df, val_df):
            outlook = Outlook(df)
            rows = self.inputs(outlook, df[df["early"]])[outlook.later_product]
            sets.append((rows, outlook.liked.numpy()))
        (rows, liked), (val_rows, val_liked) = sets
        self.centre, self.spread = rows.mean(axis=0), np.maximum(rows.std(axis=0), 1e-6)
        fitted = [LogisticRegression(alpha=penalty).fit((rows - self.centre) / self.spread, liked)
                  for penalty in PENALTIES]
        losses = [log_loss(val_liked, model.predict_proba((val_rows - self.centre) / self.spread)[:, 1])
                  for model in fitted]
        self.model = fitted[int(np.argmin(losses))]
        return self

    def product_scores(self, outlook, early):
        return self.model.decision_function((self.inputs(outlook, early) - self.centre) / self.spread)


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


def product_scores_of(groups, split, rules):
    """The score of every product by every method."""
    outlook, early = Outlook(groups[split]), groups[split][groups[split]["early"]]
    pair = early["positive"].to_numpy(), early["helpfulness"].to_numpy()
    by_review = {
        "average_stars": early["rating"].to_numpy(),
        "average_positive": pair[0],
        "original_rules": FuzzyScorer().score_many(*pair),
        "hand_written_rules": score_with_rules(*pair, HAND_WRITTEN),
        "learned_rules": score_with_rules(*pair, rules),
    }
    scores = {name: outlook.product_scores(torch.tensor(np.asarray(values), dtype=torch.float)).numpy()
              for name, values in by_review.items()}
    for name, multiply in (("logistic_regression", False), ("logistic_regression_with_product", True)):
        formula = SimpleFormula(multiply).fit(groups["train"], groups["val"])
        scores[name] = formula.product_scores(outlook, early)
    return outlook, scores


COMPARISONS = [("learned_rules", "logistic_regression"),
               ("learned_rules", "logistic_regression_with_product"),
               ("learned_rules", "hand_written_rules"), ("learned_rules", "average_stars"),
               ("logistic_regression", "average_stars")]


def compare(df, dataset, version, repeats=REPEATS):
    """Fit on the training products, choose on validation products, and measure both held-out groups."""
    groups = {name: part.reset_index(drop=True) for name, part in df.groupby("group")}
    rules = learn_rules(groups["train"], groups["val"])
    metrics = {}
    for split, name in (("val", "validation"), ("test", "test")):
        outlook, scores = product_scores_of(groups, split, rules)
        metrics[name] = {method: outlook.measure_products(values) for method, values in scores.items()}
    metrics["auc_gain_on_test"] = compare_auc(outlook, {
        f"{one}_over_{two}": ((one, scores[one]), (two, scores[two])) for one, two in COMPARISONS}, repeats)
    save_predictions(f"fuzzy_{dataset}_{version}", liked=outlook.liked.numpy().astype(np.int8),
                     later_product=outlook.later_product.numpy().astype(np.int16),
                     **{name: values.astype(np.float32) for name, values in scores.items()})
    return metrics, rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentiment", required=True, help="name of the sentiment model")
    parser.add_argument("--helpfulness", required=True, help="name of the helpfulness model")
    parser.add_argument("--dataset", choices=PRODUCT_SHARE, default="electronics")
    args = parser.parse_args(argv)

    df = split_products(load_products(args.dataset))
    cache = f"products_{args.dataset}"
    df["positive"] = score_texts(df, args.sentiment, "sentiment", cache)[:, 2]
    predicted = score_texts(df, args.helpfulness, "helpfulness", cache)
    filled = df["helpful_ratio"].fillna(pd.Series(predicted, index=df.index))
    metrics, rules = {}, {}
    for version, helpfulness in (("votes", df["helpful_ratio"]), ("votes_or_predicted", filled)):
        metrics[version], rules[version] = compare(
            df.assign(helpfulness=helpfulness), args.dataset, version)
    if args.dataset == "electronics":
        save_learned_rules(rules)
    save_result(f"fuzzy_{args.dataset}", metrics, model=f"{args.sentiment}, {args.helpfulness}",
                seed=config.RANDOM_SEED,
                settings={"products": int(df["asin"].nunique()), "reviews": len(df),
                          "reviews_with_votes": int(df["helpful_ratio"].notna().sum()),
                          "early_share": EARLY_SHARE, "prior_reviews": PRIOR_REVIEWS,
                          "min_reviews_per_product": MIN_REVIEWS, "repeats": REPEATS, "rules": rules})
    for version, parts in metrics.items():
        for part, rows in parts.items():
            for name, values in rows.items():
                print(version, part, name, values)


if __name__ == "__main__":
    main()
