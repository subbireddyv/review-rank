import numpy as np
import pytest

from decision import macro_f1
from significance import compare_f1, f1_draws, f1_range, holm


@pytest.fixture
def labels():
    return np.random.default_rng(0).choice(3, 1500, p=[0.2, 0.1, 0.7])


def with_mistakes(labels, share, seed):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(len(labels)) < share, rng.integers(0, 3, len(labels)), labels)


def test_draws_match_a_plain_bootstrap(labels):
    run = with_mistakes(labels, 0.3, 1)
    rng = np.random.default_rng(3)
    plain = [macro_f1(labels[rows], run[rows]) for rows in rng.integers(0, len(labels), (2000, len(labels)))]
    fast = f1_draws(labels, [run], 2000)[:, 0]
    assert fast.mean() == pytest.approx(np.mean(plain), abs=0.002)
    assert fast.std() == pytest.approx(np.std(plain), rel=0.1)


def test_a_better_model_is_found_and_equal_models_are_not(labels):
    good = [with_mistakes(labels, 0.2, seed) for seed in range(3)]
    also_good = [with_mistakes(labels, 0.2, seed) for seed in range(10, 13)]
    bad = [with_mistakes(labels, 0.5, seed) for seed in range(20, 23)]
    better = compare_f1(labels, good, bad, 2000)
    assert better["95_percent_range"][0] > 0 and better["p_value"] < 0.01
    low, high = compare_f1(labels, good, also_good, 2000)["95_percent_range"]
    assert low < 0 < high
    # The same answers never differ, whatever reviews are drawn.
    assert compare_f1(labels, good[:1], good[:1], 500)["95_percent_range"] == [0, 0]
    low, high = f1_range(labels, good, 500)["95_percent_range"]
    assert low < f1_range(labels, good, 500)["macro_f1"] < high


def test_holm_correction():
    result = holm({"a": {"p_value": 0.01}, "b": {"p_value": 0.04}, "c": {"p_value": 0.03}})
    assert [result[name]["corrected_p_value"] for name in "abc"] == [0.03, 0.06, 0.06]
    assert [result[name]["significant"] for name in "abc"] == [True, False, False]
