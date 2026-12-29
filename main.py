"""Train and measure the frozen BERT and LSTM model, then rank products with its fuzzy scores."""

import argparse
import logging
import os

import torch

import config
from data_loader import download_dataset, load_user_sample, make_loader, prepare_data, split_by_time
from evaluate import plot_confusion_matrix, plot_training_history, sentiment_metrics
from fuzzy_system import FuzzyScorer
from lstm_model import predict
from recommender import RankingTest, popularity, product_scores
from results_file import save_result
from train import load_best_model, train

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "eval", "full"], default="full")
    parser.add_argument("--variant", choices=["cls", "token"], default="cls",
                        help="cls: LSTM over one summary vector, token: LSTM over every word piece")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--rank-users", type=int, default=3000, help="users in the ranking test")
    return parser.parse_args(argv)


def measure_sentiment(model, device, history, test_df, args):
    probabilities, labels = predict(model, make_loader(test_df), device)
    metrics = sentiment_metrics(labels, probabilities)
    name = f"frozen_bert_lstm_{args.variant}"
    settings = {
        "epochs_run": len(history["val_loss"]),
        "max_tokens": config.BERT_MAX_LEN,
        "learning_rate": config.LEARNING_RATE,
        "batch_size": config.BATCH_SIZE,
        "validation_loss": history["val_loss"],
    }
    save_result(name, metrics, model=f"{config.BERT_MODEL_NAME} frozen + LSTM ({args.variant})",
                seed=config.RANDOM_SEED, settings=settings)
    plot_training_history(history, f"{name}_training.png")
    plot_confusion_matrix(metrics["confusion_matrix"], "Frozen BERT + LSTM", f"{name}_confusion.png")
    logger.info("Accuracy %.4f, macro F1 %.4f, AUC %.4f",
                metrics["accuracy"], metrics["macro_f1"], metrics["auc"])


def measure_ranking(model, device, args):
    train_df, _, test_df = split_by_time(load_user_sample(args.rank_users))
    probabilities, _ = predict(model, make_loader(train_df), device)
    train_df["fuzzy"] = FuzzyScorer().score_many(probabilities[:, 2], train_df["helpful_ratio"])
    ranking = RankingTest(train_df, test_df)
    metrics = {
        "fuzzy_score": ranking.measure_same_for_all(product_scores(train_df, "fuzzy")),
        "most_popular": ranking.measure_same_for_all(popularity(train_df)),
    }
    save_result(f"ranking_frozen_{args.variant}", metrics,
                model=f"{config.BERT_MODEL_NAME} frozen + LSTM ({args.variant}) + fuzzy rules",
                seed=config.RANDOM_SEED, settings={"users_sampled": args.rank_users})
    logger.info("Ranking: %s", metrics)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(config.LOG_DIR, "run.log"))],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    torch.manual_seed(config.RANDOM_SEED)
    download_dataset()
    train_df, val_df, test_df = prepare_data()
    if args.mode in ("train", "full"):
        train(make_loader(train_df, shuffle=True), make_loader(val_df), train_df["label"],
              args.variant, args.epochs)
    if args.mode in ("eval", "full"):
        model, history, device = load_best_model(args.variant)
        measure_sentiment(model, device, history, test_df, args)
        measure_ranking(model, device, args)


if __name__ == "__main__":
    main()
