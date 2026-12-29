import numpy as np
import pandas as pd

from fuzzy_system import FuzzyScorer
from recommender import RankingTest, ndcg_at_k, popularity, precision_at_k, product_scores, recall_at_k


def reviews(rows):
    return pd.DataFrame(rows, columns=["reviewer_id", "asin", "rating", "score"])


TRAIN = reviews([
    ("ann", "a", 5, 9.0), ("ann", "b", 4, 7.0),
    ("bob", "c", 5, 9.5), ("bob", "a", 5, 9.0),
    ("cat", "c", 5, 9.5), ("cat", "d", 1, 1.0), ("cat", "e", 3, 5.0),
])
HELD_OUT = reviews([("ann", "c", 5, 0.0), ("bob", "d", 1, 0.0), ("cat", "b", 4, 0.0)])


def test_later_purchases_can_be_found():
    ranking = RankingTest(TRAIN, HELD_OUT)
    metrics = ranking.measure_same_for_all(product_scores(TRAIN, "score"), ks=[2])
    assert ranking.users == ["ann", "cat"], "bob disliked the held-out product"
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 0.5


def test_products_the_user_already_reviewed_are_not_recommended():
    ranking = RankingTest(TRAIN, HELD_OUT)
    scores = product_scores(TRAIN, "score")
    row = ranking.align(scores)
    lists = ranking.recommend(lambda users: np.tile(row, (len(users), 1)), 2)
    assert "a" not in lists[0] and "b" not in lists[0]
    assert ranking.recommend_same_for_all(scores, 2) == lists


def test_held_out_scores_do_not_change_the_ranking():
    changed = HELD_OUT.assign(score=10.0)
    before = RankingTest(TRAIN, HELD_OUT).measure_same_for_all(product_scores(TRAIN, "score"), ks=[2])
    after = RankingTest(TRAIN, changed).measure_same_for_all(product_scores(TRAIN, "score"), ks=[2])
    assert before == after


def test_prior_pulls_products_with_few_reviews_to_the_average():
    df = reviews([("u", "one", 5, 10.0)] + [(f"u{i}", "many", 5, 9.0) for i in range(50)]
                 + [(f"v{i}", "bad", 1, 1.0) for i in range(50)])
    plain, careful = product_scores(df, "score"), product_scores(df, "score", prior_reviews=5)
    assert plain["one"] > plain["many"]
    assert careful["one"] < careful["many"]


def test_popularity_counts_reviews():
    assert popularity(TRAIN)["a"] == 2


def test_metrics_against_values_worked_out_by_hand():
    recommended, relevant = ["x", "a", "y", "b"], {"a", "b"}
    assert precision_at_k(recommended, relevant, 4) == 0.5
    assert recall_at_k(recommended, relevant, 2) == 0.5
    best = 1 + 1 / np.log2(3)
    assert np.isclose(ndcg_at_k(recommended, relevant, 4), (1 / np.log2(3) + 1 / np.log2(5)) / best)


def test_no_votes_is_scored_by_sentiment_alone():
    scorer = FuzzyScorer()
    unknown, unhelpful = scorer.score(0.95, np.nan), scorer.score(0.95, 0.0)
    assert unknown > unhelpful
    assert scorer.score(0.05, np.nan) < 3.5


def test_scoring_many_matches_scoring_one():
    scorer = FuzzyScorer()
    positive, helpfulness = np.array([0.9, 0.2, 0.9, 0.5]), np.array([1.0, np.nan, 1.0, 0.25])
    expected = [scorer.score(p, h) for p, h in zip(positive, helpfulness)]
    assert np.allclose(scorer.score_many(positive, helpfulness), expected)
