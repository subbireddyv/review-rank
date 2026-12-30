import numpy as np
import pandas as pd
import pytest

from compare_fuzzy import Outlook, SimpleFormula, compare, split_products


@pytest.fixture(scope="module")
def products():
    """Products of different quality. Later buyers like the good ones."""
    rng = np.random.default_rng(0)
    rows = []
    for product in range(150):
        quality = rng.random()
        for time in range(12):
            liked = rng.random() < quality
            rows.append({
                "asin": f"P{product:03d}", "timestamp": time, "rating": 5 if liked else 1,
                "positive": np.clip(quality + rng.normal(0, 0.2), 0, 1),
                "helpfulness": rng.random() if time % 2 else np.nan,
            })
    return split_products(pd.DataFrame(rows))


def test_every_method_gets_the_same_products_and_finds_the_good_ones(products):
    metrics, rules = compare(products, "tiny", "votes", repeats=100)
    for method in ("learned_rules", "logistic_regression", "logistic_regression_with_product"):
        assert metrics["test"][method]["auc_later_buyer_likes_it"] > 0.7
    gain = metrics["auc_gain_on_test"]["learned_rules_over_logistic_regression"]
    assert gain["95_percent_range"][0] < gain["difference"] < gain["95_percent_range"][1]
    assert len(rules["scores_without_votes"]) == 3


def test_the_formula_never_reads_later_reviews(products):
    groups = {name: part.reset_index(drop=True) for name, part in products.groupby("group")}
    changed = groups["test"].copy()
    changed.loc[~changed["early"], ["positive", "helpfulness"]] = 0.0
    formula = SimpleFormula().fit(groups["train"], groups["val"])
    scores = [formula.product_scores(Outlook(df), df[df["early"]]) for df in (groups["test"], changed)]
    assert np.array_equal(*scores)
