"""Rebuild every comparison, table and chart from the saved results. No model runs again.

Writes docs/results.md and docs/charts/. With --yelp it also uses the Yelp runs of this computer and writes
to results/yelp/, which Git ignores (DATA.md says why).
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
import main_comparisons
from heads import HEADS, MODES, SEEDS, SIZES
from results_file import load_result
from review_sets import result_name

NAMES = {"electronics": "Electronics", "home": "Home and Kitchen", "toys": "Toys and Games", "yelp": "Yelp"}
ENCODERS = {"frozen": "frozen", "tuned": "fine-tuned"}
HEAD_NAMES = {"none": "First word vector + linear layer", "linear": "Average + linear layer",
              "dense": "Dense network", "lstm": "LSTM"}
MODEL_NAMES = {"tfidf": "TF-IDF", "small_browser_model": "Small browser model",
               "distilbert_both_tasks": "DistilBERT, both tasks"}
FUZZY_NAMES = {"average_stars": "Average stars", "average_positive": "Average positive probability",
               "original_rules": "First fuzzy rules", "hand_written_rules": "Hand-written rules",
               "learned_rules": "Learned rules", "logistic_regression": "Logistic regression",
               "logistic_regression_with_product": "Logistic regression with product term"}
RANKING_NAMES = {"text_match": "Text match", "average_sentiment": "Average sentiment",
                 "fuzzy_score": "Fuzzy score", "average_stars": "Average stars",
                 "most_popular_all_users": "Most popular", "similar_products": "Similar products",
                 "matrix_factorisation": "Matrix factorisation", "similar_users": "Similar users",
                 "best_and_text": "Similar users + text"}
BLUE, GREY, LIGHT, INK, MUTED = "#257de0", "#a8a8a8", "#8fbdf0", "#191919", "#666666"
HEAD_COLOURS = {"linear": GREY, "dense": LIGHT, "lstm": BLUE}
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
})


def metrics(name):
    return load_result(name)["metrics"]


def table(title, head, rows):
    """A Markdown table, with numbers to the right."""
    sides = ["---:" if str(cell)[:1].isdigit() and " to " not in str(cell) else "---" for cell in rows[-1]]
    lines = [f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "|".join(sides) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows]) + "\n"


def with_range(values, digits=3):
    low, high = values["95_percent_range"]
    return f"{low:.{digits}f} to {high:.{digits}f}"


def spread(values):
    return f"{values['mean']:.3f} ± {values['standard_deviation']:.3f}"


def head_scores(dataset, mode, size, head, seeds):
    """Macro F1 of every run."""
    folder = result_name("heads", dataset)
    return [metrics(f"{folder}/{mode}_{size}_{head}_seed{seed}")["with_offsets"]["macro_f1"]
            for seed in seeds]


def sentiment_table():
    rows = [("Always positive", "baseline_always_positive", None),
            ("Frozen BERT + LSTM, first version", "frozen_bert_lstm_cls", None),
            ("TF-IDF + logistic regression", "baseline_tfidf", "with_offsets"),
            ("Small browser model", "small_shared_test", "sentiment")]
    lines = []
    for label, name, part in rows:
        found = metrics(name)
        found = found["sentiment"]["with_offsets"] if part == "sentiment" else found.get(part, found)
        auc = "none" if found["auc"] is None else f"{found['auc']:.3f}"
        lines.append([label, 1, f"{found['accuracy']:.3f}", f"{found['macro_f1']:.3f}", auc])
    for label, name in (("DistilBERT, sentiment only", "distilbert_256_seeds"),
                        ("DistilBERT, both tasks", "shared_256_seeds")):
        found = metrics(name)["with_offsets"]
        lines.append([label, 3, *(spread(found[key]) for key in ("accuracy", "macro_f1", "auc"))])
    return table("Sentiment on 14,971 Electronics test reviews",
                 ["Model", "Runs", "Accuracy", "Macro F1", "AUC"], lines)


def dataset_table(datasets):
    rows = []
    for dataset in datasets:
        for model, found in metrics(result_name("other_data", dataset)).items():
            fall = found.get("fall_from_electronics")
            rows.append([NAMES[dataset], MODEL_NAMES[model], f"{found['macro_f1']:.3f}", with_range(found),
                         f"{fall['difference']:.3f}" if fall else "", with_range(fall) if fall else ""])
    return table("Models trained on Electronics, tested on other data without more training",
                 ["Data", "Model", "Macro F1", "95% range", "Fall from Electronics", "95% range"], rows)


def heads_table(datasets, seeds):
    rows = []
    for dataset in datasets:
        for mode in MODES:
            for size in SIZES:
                scores = [head_scores(dataset, mode, size, head, seeds) for head in HEADS]
                rows.append([NAMES[dataset], ENCODERS[mode], f"{size:,}", *(
                    f"{np.mean(s):.3f} ± {np.std(s, ddof=1):.3f}" for s in scores)])
    return table(f"Macro F1 of three heads on DistilBERT, {len(seeds)} runs each",
                 ["Data", "Encoder", "Training reviews", *(HEAD_NAMES[head] for head in HEADS)], rows)


def cost_table():
    found = load_result("head_costs")
    rows = [[HEAD_NAMES[head], f"{values['head_parameters']:,}", values["training_ms_per_review"],
             values["prediction_ms_per_review"]] for head, values in found["metrics"].items()]
    return table(f"Cost of each head on a fine-tuned encoder ({found['settings']['measured_on']})",
                 ["Head", "Parameters", "Training, ms per review", "Prediction, ms per review"], rows)


def fuzzy_table():
    found = {dataset: metrics(f"fuzzy_{dataset}")["votes"] for dataset in ("electronics", "home")}
    rows = [[label, *(f"{found[dataset][part][name]['auc_later_buyer_likes_it']:.3f}"
                      for dataset in found for part in ("validation", "test"))]
            for name, label in FUZZY_NAMES.items()]
    return table("Does a product score predict whether later buyers like the product? (AUC)",
                 ["Score", *(f"{NAMES[d]} {part}" for d in found for part in ("validation", "test"))], rows)


def helpfulness_table():
    simple, rows = metrics("baseline_helpfulness")["test"], []
    for name, label in (("average", "Always the average"),
                        ("average_for_these_stars", "Average for the same stars"),
                        ("tfidf_ridge", "TF-IDF + ridge regression"),
                        ("tfidf_ridge_with_stars", "TF-IDF + ridge regression, with stars")):
        rows.append([label, 1, f"{simple[name]['mean_absolute_error']:.3f}"])
    small = metrics("small_shared_test")["helpfulness"]
    rows.append(["Small browser model", 1, f"{small['mean_absolute_error']:.3f}"])
    for name, label in (("shared_256", "DistilBERT, both tasks"),
                        ("helpfulness_256", "DistilBERT, helpfulness only"),
                        ("helpfulness_256_stars", "DistilBERT, helpfulness only, with stars")):
        errors = metrics(f"{name}_seeds")["helpfulness"]["mean_absolute_error"]
        rows.append([label, len(errors["values"]), spread(errors)])
    return table("Average error of predicted helpfulness on 9,000 test reviews, lower is better",
                 ["Model", "Runs", "Average error"], rows)


def ranking_table():
    found = {split: metrics(f"ranking_{split}") for split in ("latest", "date")}
    rows = [[label, *(f"{found[split][name][key]:.4f}" for split in found
                      for key in ("ndcg@10", "recall@10"))] for name, label in RANKING_NAMES.items()]
    return table("Recommending products",
                 ["Method", "NDCG@10, latest reviews of each user", "Recall@10",
                  "NDCG@10, one date for everybody", "Recall@10"], rows)


def other_table():
    search, words = metrics("review_search"), metrics("explanations_shared_256")
    return table("Search and explanations", ["Measure", "Result", "Compared with"], [
        ["Right review in the top 10 (61 questions written after reading the reviews, not by shoppers)",
         f"{search['meaning']['found_in_top_10']:.1%} by meaning",
         f"{search['keyword']['found_in_top_10']:.1%} by keyword"],
        ["Answers changed when one word in ten is removed",
         f"{words['answers_changed_without_important_words']:.1%} for highlighted words",
         f"{words['answers_changed_without_random_words']:.1%} for random words"]])


def comparison_table(name):
    rows = [[key.replace("_", " "), f"{found['difference']:.4f}", with_range(found, 4),
             f"{found['corrected_p_value']:.4f}", "yes" if found["significant"] else "no"]
            for key, found in metrics(name).items()]
    return table("Every main comparison, corrected for making many (Holm)",
                 ["Comparison", "Difference", "95% range", "Corrected p", "Clear"], rows)


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, f"{name}.png"), bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def heads_chart(datasets, seeds, folder):
    """Macro F1 against the number of training reviews."""
    fig, grid = plt.subplots(len(datasets), 2, figsize=(7, 2.6 * len(datasets)), sharex=True, sharey="row",
                             squeeze=False)
    for row, dataset in zip(grid, datasets):
        for ax, mode in zip(row, MODES):
            for head in HEADS:
                runs = np.array([head_scores(dataset, mode, size, head, seeds) for size in SIZES])
                ax.errorbar(SIZES, runs.mean(axis=1), yerr=runs.std(axis=1, ddof=1), marker="o", ms=5, lw=2,
                            capsize=2.5, color=HEAD_COLOURS[head], label=HEAD_NAMES[head])
            ax.set_xscale("log")
            ax.set_xticks(SIZES, [f"{size:,}" for size in SIZES])
            ax.minorticks_off()
            ax.set_title(f"{NAMES[dataset]}, encoder {ENCODERS[mode]}",
                         fontsize=9, loc="left")
        row[0].set_ylabel("Macro F1")
    for ax in grid[-1]:
        ax.set_xlabel("Training reviews")
    grid[0][1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, folder, "heads")


def bar_chart(name, folder, rows, label):
    """Horizontal bars from zero. `rows` holds a name, a value and whether to highlight it."""
    fig, ax = plt.subplots(figsize=(5.6, 0.6 + 0.36 * len(rows)))
    places = np.arange(len(rows))[::-1]
    ax.barh(places, [row[1] for row in rows], height=0.56, color=[BLUE if row[2] else GREY for row in rows])
    for place, (_, value, _) in zip(places, rows):
        ax.text(value, place, f" {value:.4f}" if value < 0.1 else f" {value:.3f}", va="center")
    ax.set_yticks(places, [row[0] for row in rows])
    ax.set_xlim(0, 1.15 * max(row[1] for row in rows))
    ax.set_xlabel(label)
    ax.locator_params(axis="x", nbins=5)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    save(fig, folder, name)


def charts(datasets, seeds, folder):
    heads_chart(datasets, seeds, folder)
    tested = ["electronics", "home", "toys", *(["yelp"] if "yelp" in datasets else [])]
    bar_chart("datasets", folder, [
        (NAMES[d], metrics(result_name("other_data", d))["distilbert_both_tasks"]["macro_f1"],
         d == "electronics") for d in tested], "Macro F1, trained on Electronics only")
    for split in ("latest", "date"):
        found, best = metrics(f"ranking_{split}"), load_result(f"ranking_{split}")["settings"]["best_method"]
        bar_chart(f"ranking_{split}", folder, [
            (label, found[name]["ndcg@10"], name == best) for name, label in RANKING_NAMES.items()],
            "NDCG@10")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="seeds of the runs of heads.py")
    parser.add_argument("--yelp", action="store_true")
    args = parser.parse_args(argv)
    seeds = ["--seeds", *map(str, args.seeds)]
    main_comparisons.main(seeds)
    datasets, tested = ["electronics", "home"], ["electronics", "home", "toys"]
    folder, page = os.path.join(config.WORK_DIR, "docs", "charts"), os.path.join("docs", "results.md")
    comparisons = ["main_comparisons"]
    if args.yelp:
        main_comparisons.main([*seeds, "--yelp"])
        datasets, tested = [*datasets, "yelp"], [*tested, "yelp"]
        folder, page = os.path.join(config.RESULTS_DIR, "yelp"), os.path.join("results", "yelp", "results.md")
        comparisons.append("yelp/main_comparisons")
    charts(datasets, args.seeds, folder)
    parts = [sentiment_table(), dataset_table(tested), heads_table(datasets, args.seeds), cost_table(),
             fuzzy_table(), helpfulness_table(), ranking_table(), other_table(),
             *(comparison_table(name) for name in comparisons)]
    intro = "# Results\n\nWritten by `rebuild.py` from the files in `results/`. Do not edit by hand.\n"
    with open(os.path.join(config.WORK_DIR, page), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join([intro, *parts]))
    print("Written:", page, folder)


if __name__ == "__main__":
    main()
