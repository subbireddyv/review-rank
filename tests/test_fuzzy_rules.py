import numpy as np
import pytest
import torch

from fuzzy_rules import HAND_WRITTEN, LearnedRules, fired_rules, score_reviews

GRID = np.linspace(0, 1, 21)


def test_shares_always_give_a_score_between_0_and_10():
    positive, helpfulness = np.meshgrid(GRID, np.append(GRID, np.nan))
    scores = score_reviews(positive, helpfulness)
    assert scores.min() >= 0 and scores.max() <= 10


@pytest.mark.parametrize("helpfulness", [0.0, 0.3, 1.0, np.nan])
def test_more_positive_always_scores_higher(helpfulness):
    scores = score_reviews(GRID, np.full_like(GRID, helpfulness))
    assert (np.diff(scores) > 0).all()


def test_0_25_and_50_percent_helpful_differ():
    scores = score_reviews(np.full(3, 0.95), np.array([0.0, 0.25, 0.5]))
    assert (np.diff(scores) > 0.5).all()


def test_no_votes_can_score_above_the_old_limit():
    assert score_reviews(0.99, np.nan) > 8


def test_fired_rules_add_up_to_the_score():
    for positive, helpfulness in ((0.8, 0.3), (0.2, 0.9), (0.6, np.nan)):
        fired = fired_rules(positive, helpfulness)
        assert np.isclose(sum(share for _, _, share, _ in fired), 1)
        assert np.isclose(sum(share * score for _, _, share, score in fired),
                          score_reviews(positive, helpfulness))


def test_learned_rules_start_as_the_hand_written_ones_and_can_be_read_back():
    positive = np.random.default_rng(0).random(50)
    helpfulness = np.where(positive > 0.7, np.nan, positive[::-1])
    layer = LearnedRules()
    learned = layer(torch.tensor(positive).float(), torch.tensor(helpfulness).float()).detach().numpy()
    assert np.allclose(learned, score_reviews(positive, helpfulness, layer.readable()), atol=0.01)
    assert np.allclose(learned, score_reviews(positive, helpfulness, HAND_WRITTEN), atol=0.25)
