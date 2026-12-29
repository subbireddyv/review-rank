"""The original nine-rule Mamdani system: sentiment and helpfulness in, a 0-10 score out."""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

import config

# (sentiment, helpfulness) -> recommendation
RULES = {
    ("high", "high"): "excellent",
    ("high", "medium"): "good",
    ("high", "low"): "good",
    ("medium", "high"): "good",
    ("medium", "medium"): "fair",
    ("medium", "low"): "fair",
    ("low", "high"): "fair",
    ("low", "medium"): "poor",
    ("low", "low"): "poor",
}
# Used when nobody voted. Sentiment decides alone, because no votes says nothing about the review.
RULES_WITHOUT_VOTES = {"high": "excellent", "medium": "fair", "low": "poor"}


def _input_variable(name):
    variable = ctrl.Antecedent(np.linspace(0.0, 1.0, 200), name)
    variable["low"] = fuzz.trimf(variable.universe, [0.0, 0.0, 0.5])
    variable["medium"] = fuzz.trimf(variable.universe, [0.2, 0.5, 0.8])
    variable["high"] = fuzz.trimf(variable.universe, [0.5, 1.0, 1.0])
    return variable


def _output_variable():
    score = ctrl.Consequent(np.linspace(0.0, 10.0, 200), "score", defuzzify_method="centroid")
    score["poor"] = fuzz.trimf(score.universe, [0.0, 0.0, 3.5])
    score["fair"] = fuzz.trimf(score.universe, [2.0, 4.5, 6.5])
    score["good"] = fuzz.trimf(score.universe, [5.0, 7.0, 8.5])
    score["excellent"] = fuzz.trimf(score.universe, [7.5, 10.0, 10.0])
    return score


def _simulation(with_votes):
    sentiment, score = _input_variable("sentiment"), _output_variable()
    if with_votes:
        helpfulness = _input_variable("helpfulness")
        rules = [ctrl.Rule(sentiment[s] & helpfulness[h], score[out]) for (s, h), out in RULES.items()]
    else:
        rules = [ctrl.Rule(sentiment[s], score[out]) for s, out in RULES_WITHOUT_VOTES.items()]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


class FuzzyScorer:
    def __init__(self):
        self.with_votes = _simulation(with_votes=True)
        self.without_votes = _simulation(with_votes=False)

    def score(self, positive, helpfulness):
        """Score one review. `helpfulness` is NaN when nobody voted."""
        # At exactly 0 or 1 some triangles have no area, which skfuzzy cannot turn into a score.
        positive = float(np.clip(positive, 0.001, 0.999))
        if np.isnan(helpfulness):
            simulation = self.without_votes
        else:
            simulation = self.with_votes
            simulation.input["helpfulness"] = float(np.clip(helpfulness, 0.001, 0.999))
        simulation.input["sentiment"] = positive
        simulation.compute()
        return float(simulation.output["score"])

    def score_many(self, positive, helpfulness):
        """Score many reviews. Inputs are rounded to 0.01 so that equal pairs are computed once."""
        pairs = np.round(np.column_stack([positive, helpfulness]).astype(float), 2)
        # NaN is never equal to NaN, so the missing values need a number while grouping.
        unique, position = np.unique(np.nan_to_num(pairs, nan=-1.0), axis=0, return_inverse=True)
        scores = np.array([self.score(p, np.nan if h < 0 else h) for p, h in unique])
        return scores[position.ravel()]


def fuzzy_label(score):
    if score < config.FUZZY_LOW_THRESH:
        return "Not recommended"
    if score < config.FUZZY_MED_THRESH:
        return "Consider"
    return "Recommended"
