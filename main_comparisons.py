"""Every main comparison of the project with its size, its 95% range and a correction for making many.

Works only with saved answers, so no model runs again.

How the three questions are decided (written before the results were known):

1. The LSTM helps on a dataset if it beats the dense head, which has as many parameters, on average over
   the three training sizes.
2. It helps more with little data if its gain at 1,000 reviews is larger than at 20,000 reviews.
3. The rules beat the simple formula if their AUC on test products is higher.

In each case the difference must still be clear after the correction.
"""

import argparse

import numpy as np

import config
from heads import MODES, SEEDS, SIZES
from results_file import load_predictions, load_result, save_result
from review_sets import result_name
from significance import compare_means, draw_runs, f1_draws, f1_of, holm, summarise_draws

REPEATS = 10_000
SEED_NAMES = ("", "_seed43", "_seed44")


def head_runs(dataset, mode, size, head, seeds):
    folder = result_name("heads", dataset)
    return [load_predictions(f"{folder}/{mode}_{size}_{head}_seed{seed}")["answers"] for seed in seeds]


def gain(labels, first, second):
    """Draws and measured value of the macro F1 gain. Runs with the same position share their seed."""
    draws = f1_draws(labels, [*first, *second], REPEATS)
    difference = draws[:, : len(first)] - draws[:, len(first) :]
    return draw_runs(difference, config.RANDOM_SEED + 1), f1_of(labels, first) - f1_of(labels, second)


def lstm_comparisons(dataset, seeds):
    """Gains of the LSTM for one dataset, and how they change with the encoder and the training size."""
    labels = load_predictions(f"{result_name('heads', dataset)}/labels")["labels"]
    result, averages = {}, {}
    for mode in MODES:
        for other in ("dense", "linear"):
            gains = {}
            for size in SIZES:
                gains[size] = gain(labels, head_runs(dataset, mode, size, "lstm", seeds),
                                   head_runs(dataset, mode, size, other, seeds))
                result[f"{dataset}_{mode}_{size}_lstm_over_{other}"] = summarise_draws(*gains[size])
            averages[mode, other] = [np.mean([gains[size][part] for size in SIZES], axis=0)
                                     for part in (0, 1)]
            result[f"{dataset}_{mode}_all_sizes_lstm_over_{other}"] = summarise_draws(*averages[mode, other])
            result[f"{dataset}_{mode}_gain_over_{other}_with_1000_minus_20000"] = summarise_draws(
                *(gains[SIZES[0]][part] - gains[SIZES[-1]][part] for part in (0, 1)))
    frozen, tuned = averages["frozen", "dense"], averages["tuned", "dense"]
    result[f"{dataset}_gain_over_dense_frozen_minus_tuned"] = summarise_draws(
        *(one - two for one, two in zip(frozen, tuned)))
    return result


def sentiment_comparisons():
    """The finished sentiment models on the Electronics test reviews."""
    runs = {name: [load_predictions(f"{name}{seed}_test") for seed in SEED_NAMES]
            for name in ("shared_256", "distilbert_256")}
    labels = runs["shared_256"][0]["sentiment_labels"]
    both, single = ([run["sentiment"] for run in group] for group in runs.values())
    simple = load_predictions("other_data_electronics")
    result = {"sentiment_both_tasks_over_sentiment_only": summarise_draws(*gain(labels, both, single))}
    for name, model in (("tfidf", "tfidf_0"), ("small_model", "small_browser_model_0")):
        # The other model has a single run, so it is compared with each run of the tuned model.
        result[f"sentiment_both_tasks_over_{name}"] = summarise_draws(
            *gain(labels, both, [simple[model]] * len(both)))
    return result


def helpfulness_comparisons():
    """How much smaller the average error is. The errors of the runs of a model are averaged per review."""
    def errors(name, seeds=SEED_NAMES):
        runs = [load_predictions(f"{name}{seed}_test") for seed in seeds]
        return np.mean([np.abs(run["helpfulness"] - run["helpfulness_actual"]) for run in runs], axis=0)
    separate = errors("helpfulness_256")
    return {
        "helpfulness_error_removed_by_stars": compare_means(separate, errors("helpfulness_256_stars")),
        "helpfulness_error_removed_by_sharing": compare_means(separate, errors("shared_256")),
    }


def fuzzy_comparisons():
    """Already drawn per product by compare_fuzzy.py. The version with real votes is the main one."""
    gains = {dataset: load_result(f"fuzzy_{dataset}")["metrics"]["votes"]["auc_gain_on_test"]
             for dataset in ("electronics", "home")}
    return {f"fuzzy_{dataset}_{name}": values
            for dataset, found in gains.items() for name, values in found.items()}


def ranking_comparisons(split):
    """NDCG@10 per user."""
    users, chosen = load_predictions(f"ranking_{split}"), load_result(f"ranking_{split}")["settings"]
    best = chosen["best_method"]
    pairs = {f"{best}_over_most_popular": (best, "most_popular_all_users"),
             f"text_added_to_{best}": ("best_and_text", best),
             "fuzzy_score_added": ("best_text_and_fuzzy", "best_and_text")}
    if best != "matrix_factorisation":
        pairs[f"{best}_over_matrix_factorisation"] = (best, "matrix_factorisation")
    return {f"ranking_{split}_{name}": compare_means(users[one], users[two])
            for name, (one, two) in pairs.items()}


def reading_comparisons():
    """Search and highlighted words, with one yes or no per question or review."""
    found, changed = load_predictions("review_search"), load_predictions("explanations_shared_256")
    return {
        "search_top_10_by_meaning_over_keyword": compare_means(
            found["meaning"] <= 10, found["keyword"] <= 10),
        "answers_changed_by_highlighted_over_random_words": compare_means(
            changed["important_words"], changed["random_words"]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="seeds of the runs of heads.py")
    parser.add_argument("--yelp", action="store_true", help="only the Yelp runs, saved apart")
    args = parser.parse_args(argv)
    if args.yelp:
        comparisons = lstm_comparisons("yelp", args.seeds)
    else:
        comparisons = {**lstm_comparisons("electronics", args.seeds), **lstm_comparisons("home", args.seeds),
                       **fuzzy_comparisons(), **sentiment_comparisons(), **helpfulness_comparisons(),
                       **ranking_comparisons("latest"), **ranking_comparisons("date"),
                       **reading_comparisons()}
    save_result("yelp/main_comparisons" if args.yelp else "main_comparisons", holm(comparisons),
                model="see each comparison", seed=config.RANDOM_SEED,
                settings={"repeats": REPEATS, "head_seeds": args.seeds, "correction": "Holm",
                          "comparisons": len(comparisons)})
    for name, values in comparisons.items():
        print(name, values)


if __name__ == "__main__":
    main()
