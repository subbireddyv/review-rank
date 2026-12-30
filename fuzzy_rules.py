"""Readable fuzzy rules without flat areas, and a version of them that learns from data.

Each input belongs partly to its two nearest groups, and the shares always add up to 1. The score
is the average of the rule scores, weighted by those shares (a zero-order Sugeno system). Every
change of an input therefore changes the score, unlike in the original Mamdani rules.
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn

import config

LEARNED_PATH = os.path.join(config.RESULTS_DIR, "learned_rules.json")

SENTIMENT_GROUPS = ["negative", "mixed", "positive"]
HELPFULNESS_GROUPS = ["unhelpful", "disputed", "helpful"]

# Helpfulness says how far to trust a review. A review that readers trust moves the score further
# from the middle. Rows are sentiment groups, columns helpfulness groups.
HAND_WRITTEN = {
    "sentiment_peaks": [0.0, 0.5, 1.0],
    "helpfulness_peaks": [0.0, 0.5, 1.0],
    "scores": [[3.5, 2.0, 0.0], [5.0, 5.0, 5.0], [6.5, 8.0, 10.0]],
    "scores_without_votes": [1.5, 5.0, 8.5],
}


def memberships(values, peaks):
    """Share of each value in the three groups, falling in a straight line from one peak to the next."""
    values = np.asarray(values, dtype=float)
    return np.stack([np.interp(values, peaks, row) for row in np.eye(3)], axis=-1)


def score_reviews(positive, helpfulness, rules=HAND_WRITTEN):
    """Score reviews from 0 to 10. `helpfulness` is NaN when nobody voted."""
    helpfulness = np.asarray(helpfulness, dtype=float)
    sentiment = memberships(positive, rules["sentiment_peaks"])
    trust = memberships(np.nan_to_num(helpfulness), rules["helpfulness_peaks"])
    with_votes = np.einsum("...s,...h,sh->...", sentiment, trust, np.array(rules["scores"]))
    without_votes = sentiment @ np.array(rules["scores_without_votes"])
    return np.where(np.isnan(helpfulness), without_votes, with_votes)


def fired_rules(positive, helpfulness, rules=HAND_WRITTEN):
    """The rules behind one score, strongest first: (sentiment group, helpfulness group, share, score)."""
    sentiment = memberships(positive, rules["sentiment_peaks"])
    if helpfulness is None or np.isnan(helpfulness):
        fired = [(s, None, sentiment[i], rules["scores_without_votes"][i])
                 for i, s in enumerate(SENTIMENT_GROUPS)]
    else:
        trust = memberships(helpfulness, rules["helpfulness_peaks"])
        fired = [(s, h, sentiment[i] * trust[j], rules["scores"][i][j])
                 for i, s in enumerate(SENTIMENT_GROUPS) for j, h in enumerate(HELPFULNESS_GROUPS)]
    return sorted((rule for rule in fired if rule[2] > 0), key=lambda rule: -rule[2])


class LearnedRules(nn.Module):
    """The same rules with trainable peaks and scores, starting from the hand-written ones."""

    def __init__(self, start=HAND_WRITTEN):
        super().__init__()
        self.middles = nn.Parameter(self._inverse(
            [start["sentiment_peaks"][1], start["helpfulness_peaks"][1]], 1))
        self.scores = nn.Parameter(self._inverse(start["scores"], 10))
        self.scores_without_votes = nn.Parameter(self._inverse(start["scores_without_votes"], 10))

    @staticmethod
    def _inverse(values, top):
        # Scores at the very edge would need an infinite parameter.
        return torch.logit(torch.tensor(values, dtype=torch.float) / top, eps=0.02)

    @staticmethod
    def _shares(values, middle):
        low = (1 - values / middle).clamp(min=0)
        high = ((values - middle) / (1 - middle)).clamp(min=0)
        return torch.stack([low, 1 - low - high, high], dim=-1)

    def forward(self, positive, helpfulness):
        sentiment_middle, helpfulness_middle = torch.sigmoid(self.middles)
        sentiment = self._shares(positive, sentiment_middle)
        trust = self._shares(torch.nan_to_num(helpfulness), helpfulness_middle)
        with_votes = torch.einsum("ns,nh,sh->n", sentiment, trust, 10 * torch.sigmoid(self.scores))
        without_votes = sentiment @ (10 * torch.sigmoid(self.scores_without_votes))
        return torch.where(torch.isnan(helpfulness), without_votes, with_votes)

    def readable(self):
        """The learned rules in the same form as the hand-written ones."""
        sentiment_middle, helpfulness_middle = torch.sigmoid(self.middles).tolist()
        return {
            "sentiment_peaks": [0.0, round(sentiment_middle, 4), 1.0],
            "helpfulness_peaks": [0.0, round(helpfulness_middle, 4), 1.0],
            "scores": np.round(10 * torch.sigmoid(self.scores).detach().double().numpy(), 3).tolist(),
            "scores_without_votes": np.round(
                10 * torch.sigmoid(self.scores_without_votes).detach().double().numpy(), 3).tolist(),
        }


def load_learned_rules():
    """Rules learned by compare_fuzzy.py: `votes` uses real votes only."""
    with open(LEARNED_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_learned_rules(rules):
    with open(LEARNED_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rules, f, indent=2)
        f.write("\n")
