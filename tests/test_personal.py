import numpy as np
import pytest

import personal
from data_loader import preprocess, read_reviews, split_by_date
from fuzzy_rules import HAND_WRITTEN
from results_file import load_predictions, load_result


def test_one_date_splits_everybody(dataset):
    df = preprocess(read_reviews())
    train, val, test = split_by_date(df, 0.2, 0.2)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert len(train) + len(val) + len(test) == len(df)


@pytest.mark.parametrize("split", ["latest", "date"])
def test_all_rankers_run_and_save_one_value_per_user(dataset, split, monkeypatch):
    monkeypatch.setattr(personal, "load_user_sample", lambda: preprocess(read_reviews()))
    monkeypatch.setattr(personal, "score_texts",
                        lambda df, *names: np.tile([0.1, 0.2, 0.7], (len(df), 1)))
    monkeypatch.setattr(personal, "embed",
                        lambda texts, cache: np.random.default_rng(0).random((len(texts), 8)))
    monkeypatch.setattr(personal, "load_learned_rules", lambda: {"votes": HAND_WRITTEN})
    monkeypatch.setattr(personal, "GRIDS", {
        "matrix_factorisation": {"size": [4]}, "similar_products": {"neighbours": [5]},
        "similar_users": {"neighbours": [5]},
    })
    personal.main(["--sentiment", "tiny", "--split", split])
    metrics = load_result(f"ranking_{split}")["metrics"]
    values = load_predictions(f"ranking_{split}")
    for name in ("matrix_factorisation", "similar_products", "similar_users", "best_and_text"):
        assert len(values[name]) == metrics[name]["users"]
        assert values[name].mean() == pytest.approx(metrics[name]["ndcg@10"], abs=1e-4)
