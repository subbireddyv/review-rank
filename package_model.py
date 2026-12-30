"""Pack the small model, the search and everything else the demo needs into dist/model."""

import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
from transformers import AutoModel, AutoTokenizer

import config
from data_loader import prepare_data
from decision import decide
from embeddings import embed
from export_onnx import ClassifierForExport, SearchForExport, export
from fuzzy_rules import HAND_WRITTEN
from results_file import load_result
from review_search import load_collection, review_id
from scoring import load_finetuned, score_texts

PACKAGE_DIR = os.path.join(config.WORK_DIR, "dist", "model")
CHOICES_PATH = os.path.join(config.BASE_DIR, "demo", "choices.json")
SEARCHABLE_REVIEWS = 2000
LONGEST_SHOWN = 400


def write_json(name, content):
    with open(os.path.join(PACKAGE_DIR, name), "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False)


def save_tokenizer(tokenizer, name):
    folder = os.path.join(PACKAGE_DIR, "tokenizer")
    tokenizer.save_pretrained(folder)
    for file in ("tokenizer.json", "tokenizer_config.json"):
        shutil.move(os.path.join(folder, file), os.path.join(PACKAGE_DIR, f"{name}_{file}"))
    shutil.rmtree(folder)


def pack_classifier(name):
    model, tokenizer, settings = load_finetuned(name)
    path = os.path.join(PACKAGE_DIR, "classifier.onnx")
    export(ClassifierForExport(model), path, ["sentiment", "helpfulness"])
    save_tokenizer(tokenizer, "classifier")
    return settings, os.path.getsize(path)


def pack_search(reviews):
    """`reviews` needs the columns text and rating. No user names or product numbers are packed."""
    path = os.path.join(PACKAGE_DIR, "search.onnx")
    export(SearchForExport(AutoModel.from_pretrained(config.SEARCH_MODEL)), path, ["vector"])
    save_tokenizer(AutoTokenizer.from_pretrained(config.SEARCH_MODEL), "search")
    vectors = np.round(embed(reviews["text"].tolist()) * 127).astype(np.int8)
    vectors.tofile(os.path.join(PACKAGE_DIR, "vectors.bin"))
    write_json("reviews.json", [{"text": text, "stars": int(stars)}
                                for text, stars in zip(reviews["text"], reviews["rating"])])
    return os.path.getsize(path)


def searchable_reviews():
    texts, _ = load_collection([])
    products = pd.read_pickle(os.path.join(config.DATA_DIR, "products.pkl")).drop_duplicates("text")
    reviews = products.set_index("text").loc[texts].reset_index()
    return reviews[reviews["text"].str.len() <= LONGEST_SHOWN].head(SEARCHABLE_REVIEWS)


def real_mistakes(name, settings, choices):
    """The chosen wrong answers on test reviews. The repository holds only the ids of the texts."""
    test_df = prepare_data()[2]
    probabilities = score_texts(test_df, name, "sentiment", "test")
    predicted = decide(probabilities, settings["offsets"])
    labels = test_df["label"].to_numpy()
    row_of = {review_id(text): i for i, text in enumerate(test_df["text"])}
    mistakes = []
    for choice in choices:
        row = row_of[choice["review"]]
        if predicted[row] == labels[row]:
            raise ValueError(f"The model gets {choice['review']} right now. Choose another example.")
        mistakes.append({
            "kind": choice["kind"], "text": test_df["text"][row], "stars": int(test_df["rating"][row]),
            "label": int(labels[row]), "predicted": int(predicted[row]),
            "probability": round(float(probabilities[row, predicted[row]]), 4),
        })
    return {"reviews": len(test_df), "wrong": int((predicted != labels).sum()), "mistakes": mistakes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="name of the fine-tuned small model")
    args = parser.parse_args(argv)
    with open(CHOICES_PATH, encoding="utf-8") as f:
        choices = json.load(f)
    rules = HAND_WRITTEN
    if choices["rules"] != "hand_written":
        with open(os.path.join(config.RESULTS_DIR, "learned_rules.json"), encoding="utf-8") as f:
            rules = json.load(f)[choices["rules"]]

    os.makedirs(PACKAGE_DIR, exist_ok=True)
    settings, classifier_size = pack_classifier(args.model)
    write_json("mistakes.json", real_mistakes(args.model, settings, choices["mistakes"]))
    test = load_result(f"{args.model}_test")
    write_json("settings.json", {
        "model": args.model, "date": test["date"], "max_tokens": settings["max_len"],
        "temperature": settings["temperature"], "offsets": settings["offsets"], "rules": rules,
        "use_predicted_helpfulness": choices["use_predicted_helpfulness"],
        "sizes": {"classifier": classifier_size, "search": pack_search(searchable_reviews())},
        "results_note": choices["results_note"],
    })
    print("Packed", sorted(os.listdir(PACKAGE_DIR)))


if __name__ == "__main__":
    main()
