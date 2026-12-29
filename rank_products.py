"""Compare product rankings on the latest reviews of each user.

Settings are chosen by training on early reviews and testing on validation reviews. The final
numbers use early and validation reviews as history and the test reviews once.
"""

import pandas as pd

import config
from data_loader import load_user_sample, split_by_time
from recommender import RankingTest, popularity, product_scores
from results_file import save_result

PRIORS = [0, 1, 3, 10, 30, 100]


def best_prior(train_df, val_df, column):
    """How many average reviews to add to each product. Chosen on validation NDCG@10."""
    ranking = RankingTest(train_df, val_df)
    results = {p: ranking.measure_same_for_all(product_scores(train_df, column, p)) for p in PRIORS}
    return max(PRIORS, key=lambda p: results[p]["ndcg@10"])


def measure_baselines():
    train_df, val_df, test_df = split_by_time(load_user_sample())
    prior = best_prior(train_df, val_df, "rating")
    history = pd.concat([train_df, val_df], ignore_index=True)
    ranking = RankingTest(history, test_df)
    metrics = {
        "most_popular": ranking.measure_same_for_all(popularity(history)),
        "average_stars": ranking.measure_same_for_all(product_scores(history, "rating")),
        "average_stars_with_prior": ranking.measure_same_for_all(product_scores(history, "rating", prior)),
    }
    save_result("baseline_ranking", metrics, model="popularity and average stars",
                seed=config.RANDOM_SEED,
                settings={"users_sampled": config.RANK_USERS, "prior_reviews": prior,
                          "test_fraction": config.RANK_TEST_FRACTION})
    for name, values in metrics.items():
        print(name, values)


if __name__ == "__main__":
    measure_baselines()
