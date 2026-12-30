"""Which words moved the prediction, and does removing them really change it?

A word matters if the score drops when only that word is taken out (occlusion). To check the
method, the most important words are removed together and compared with removing random words.
"""

import argparse

import numpy as np
import pandas as pd

import config
from data_loader import prepare_data
from decision import softmax
from finetune import TaskData, predict_logits
from results_file import save_predictions, save_result
from scoring import load_finetuned
from train import get_device

REVIEWS = 400
MAX_WORDS = 60
SHARE_REMOVED = 0.1


def without(words, removed):
    removed = set(removed)
    return " ".join(word for i, word in enumerate(words) if i not in removed)


def word_importance(words, probabilities_of):
    """How much the probability of the predicted class drops without each word."""
    texts = [" ".join(words)] + [without(words, [i]) for i in range(len(words))]
    probabilities = probabilities_of(texts)
    predicted = int(probabilities[0].argmax())
    return predicted, probabilities[0, predicted] - probabilities[1:, predicted]


def check_explanations(texts, probabilities_of, seed=config.RANDOM_SEED):
    """Compare removing the important words with removing as many random words."""
    rng = np.random.default_rng(seed)
    original, top_removed, random_removed, predictions = [], [], [], []
    for text in texts:
        words = text.split()
        predicted, importance = word_importance(words, probabilities_of)
        count = max(1, round(SHARE_REMOVED * len(words)))
        predictions.append(predicted)
        original.append(text)
        top_removed.append(without(words, np.argsort(-importance)[:count]))
        random_removed.append(without(words, rng.permutation(len(words))[:count]))
    rows = np.arange(len(texts))
    before = probabilities_of(original)[rows, predictions]
    result, answers_changed = {"reviews": len(texts)}, {}
    for name, changed in (("important_words", top_removed), ("random_words", random_removed)):
        after = probabilities_of(changed)
        result[f"average_drop_without_{name}"] = round(float((before - after[rows, predictions]).mean()), 4)
        answers_changed[name] = after.argmax(axis=1) != predictions
        result[f"answers_changed_without_{name}"] = round(float(answers_changed[name].mean()), 4)
    return result, answers_changed


def model_probabilities(name):
    model, tokenizer, settings = load_finetuned(name)
    device = get_device()
    model.to(device)

    def probabilities_of(texts):
        data = TaskData(pd.DataFrame({"text": texts, "target": 0}), "target", tokenizer, settings["max_len"])
        return softmax(predict_logits(model, data, "sentiment", device) / settings["temperature"])
    return probabilities_of


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentiment", required=True, help="name of the sentiment model")
    args = parser.parse_args(argv)
    val_df = prepare_data()[1]
    short = val_df[val_df["text"].str.split().str.len().between(10, MAX_WORDS)]
    # As many of each label, because removing words rarely changes a clearly positive review.
    texts = short.groupby("label").sample(REVIEWS // 3, random_state=config.RANDOM_SEED)["text"].tolist()
    metrics, answers_changed = check_explanations(texts, model_probabilities(args.sentiment))
    save_predictions(f"explanations_{args.sentiment}", **answers_changed)
    save_result(f"explanations_{args.sentiment}", metrics, model=args.sentiment, seed=config.RANDOM_SEED,
                settings={"method": "remove one word at a time", "share_removed": SHARE_REMOVED,
                          "measured_on": "validation reviews of 10 to 60 words, equal labels"})
    print(metrics)


if __name__ == "__main__":
    main()
