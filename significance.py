"""How sure a difference between two models is, measured on the same test reviews.

The reviews are drawn again many times (a paired bootstrap). With several training runs per model, the
runs are drawn again as well, so the range also covers the luck of a single training run.
"""

import numpy as np

import config
from decision import macro_f1

REPEATS = 10_000
# Many runs give many different answer patterns, and one row of counts per draw needs memory.
DRAWS_AT_ONCE = 500


def f1_draws(labels, runs, repeats=REPEATS, seed=config.RANDOM_SEED):
    """Macro F1 of every run on every new draw of the reviews: one row per draw, one column per run."""
    answers = np.column_stack([labels, *runs]).astype(np.int8)
    # Reviews with the same label and the same answers are interchangeable, so only their number is drawn.
    patterns, counts = np.unique(answers, axis=0, return_counts=True)
    rng, parts = np.random.default_rng(seed), []
    for start in range(0, repeats, DRAWS_AT_ONCE):
        drawn = rng.multinomial(len(labels), counts / len(labels), size=min(DRAWS_AT_ONCE, repeats - start))
        parts.append(np.column_stack([_f1(patterns, drawn, run) for run in range(1, patterns.shape[1])]))
    return np.concatenate(parts)


def _f1(patterns, drawn, run):
    """Macro F1 of one run for every row of `drawn`."""
    f1 = np.zeros(len(drawn))
    for label in range(config.NUM_CLASSES):
        actual, predicted = patterns[:, 0] == label, patterns[:, run] == label
        both = drawn[:, actual & predicted].sum(axis=1)
        f1 += 2 * both / np.maximum(drawn[:, actual].sum(axis=1) + drawn[:, predicted].sum(axis=1), 1)
    return f1 / config.NUM_CLASSES


def draw_runs(draws, seed):
    """Average over the runs of a model, after drawing the runs again for every row."""
    picked = np.random.default_rng(seed).integers(0, draws.shape[1], draws.shape)
    return np.take_along_axis(draws, picked, axis=1).mean(axis=1)


def summarise_draws(draws, estimate):
    """The 95% range of a value, and how easily chance alone would put it on the other side of zero."""
    low, high = np.percentile(draws, [2.5, 97.5])
    other_side = min((draws <= 0).sum(), (draws >= 0).sum())
    return {"difference": round(float(estimate), 5), "95_percent_range": [round(low, 5), round(high, 5)],
            "p_value": float(min(1.0, 2 * (other_side + 1) / (len(draws) + 1)))}


def compare_f1(labels, first, second, repeats=REPEATS, seed=config.RANDOM_SEED):
    """How much macro F1 `first` gains over `second`. Both are lists with the answers of each run.

    Runs with the same position share their seed when both models have the same number of runs.
    """
    draws = f1_draws(labels, [*first, *second], repeats, seed)
    values = f1_of(labels, first) - f1_of(labels, second)
    one, two = draws[:, : len(first)], draws[:, len(first) :]
    if len(first) == len(second):
        return summarise_draws(draw_runs(one - two, seed + 1), values)
    return summarise_draws(draw_runs(one, seed + 1) - draw_runs(two, seed + 2), values)


def f1_range(labels, runs, repeats=REPEATS, seed=config.RANDOM_SEED):
    """Average macro F1 of a model with its 95% range."""
    draws = draw_runs(f1_draws(labels, runs, repeats, seed), seed + 1)
    return {"macro_f1": round(f1_of(labels, runs), 4),
            "95_percent_range": np.percentile(draws, [2.5, 97.5]).round(4).tolist()}


def f1_of(labels, runs):
    labels = np.asarray(labels, dtype=int)
    return float(np.mean([macro_f1(labels, np.asarray(run, dtype=int)) for run in runs]))


def compare_means(first, second, repeats=REPEATS, seed=config.RANDOM_SEED):
    """How much the average of `first` is above that of `second`, for paired values such as one per user."""
    differences = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    values, counts = np.unique(differences, return_counts=True)
    drawn = np.random.default_rng(seed).multinomial(len(differences), counts / len(differences), size=repeats)
    return summarise_draws(drawn @ values / len(differences), differences.mean())


def holm(comparisons):
    """Correct for making many comparisons (Holm). Adds `corrected_p_value` and `significant`."""
    order = sorted(comparisons, key=lambda name: comparisons[name]["p_value"])
    largest = 0.0
    for position, name in enumerate(order):
        largest = max(largest, min(1.0, (len(order) - position) * comparisons[name]["p_value"]))
        comparisons[name]["corrected_p_value"] = round(largest, 4)
        comparisons[name]["significant"] = largest < 0.05
    return comparisons
