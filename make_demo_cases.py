"""Write answers of the Python code that the JavaScript code of the demo has to repeat."""

import json
import os

import numpy as np
import pandas as pd

import config
from data_loader import clean_text
from decision import decide
from evaluate import sentiment_metrics
from fuzzy_rules import HAND_WRITTEN, score_reviews

CASES_PATH = os.path.join(config.BASE_DIR, "demo", "tests", "cases.json")
TEXTS = ["It's <b>great</b>!  5/5", "Café, naïve & 100% ok?", "a_b -- c\n\nd", "½ price … «wow» 日本", "  "]


def cases():
    rng = np.random.default_rng(0)
    positive = np.round(rng.random(12), 3)
    helpfulness = [None if i % 3 == 0 else round(float(h), 3) for i, h in enumerate(rng.random(12))]
    scores = score_reviews(positive, [np.nan if h is None else h for h in helpfulness])
    probabilities = rng.dirichlet([1, 1, 2], 60)
    offsets = [0.4, 0.9, 0.0]
    labels = rng.integers(0, 3, 60)
    answers = decide(probabilities, np.array(offsets))
    metrics = sentiment_metrics(labels, probabilities, answers)
    rows = [[float(p), h, round(float(s), 6)] for p, h, s in zip(positive, helpfulness, scores)]
    return {
        "clean": [[text, cleaned] for text, cleaned in zip(TEXTS, clean_text(pd.Series(TEXTS)))],
        "fuzzy": {"rules": HAND_WRITTEN, "rows": rows},
        "decide": {"offsets": offsets, "probabilities": probabilities.tolist(), "answers": answers.tolist()},
        "measure": {"labels": labels.tolist(),
                    **{name: metrics[name] for name in ("accuracy", "macro_f1", "auc")}},
    }


def as_text():
    return json.dumps(cases(), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    with open(CASES_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(as_text())
