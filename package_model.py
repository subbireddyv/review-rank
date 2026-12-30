"""Pack the small model and everything else the demo needs into dist/model."""

import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd

import config
from data_loader import clean_text
from decision import decide
from export_onnx import ClassifierForExport, export
from fuzzy_rules import HAND_WRITTEN, load_learned_rules
from results_file import load_result
from scoring import load_finetuned, predict_texts

PACKAGE_DIR = os.path.join(config.WORK_DIR, "dist", "model")
CHOICES_PATH = os.path.join(config.BASE_DIR, "demo", "choices.json")


def write_json(name, content):
    with open(os.path.join(PACKAGE_DIR, name), "w", encoding="utf-8") as f:
        json.dump(content, f, ensure_ascii=False)


def save_tokenizer(tokenizer):
    folder = os.path.join(PACKAGE_DIR, "tokenizer")
    tokenizer.save_pretrained(folder)
    for file in ("tokenizer.json", "tokenizer_config.json"):
        shutil.move(os.path.join(folder, file), os.path.join(PACKAGE_DIR, f"classifier_{file}"))
    shutil.rmtree(folder)


def pack_classifier(name):
    model, tokenizer, settings = load_finetuned(name)
    path = os.path.join(PACKAGE_DIR, "classifier.onnx")
    export(ClassifierForExport(model), path, ["sentiment", "helpfulness"])
    save_tokenizer(tokenizer)
    return settings, os.path.getsize(path)


def made_up_mistakes(name, settings, examples):
    """Made-up reviews that the model gets wrong, and how many test reviews it got wrong.

    No real review is packed, because the dataset states no licence.
    """
    shown = pd.DataFrame(examples)
    probabilities = predict_texts(shown.assign(text=clean_text(shown["text"])), name, "sentiment")
    predicted = decide(probabilities, settings["offsets"])
    labels = shown["stars"].map(config.RATING_TO_LABEL)
    right = shown["text"][predicted == labels].tolist()
    if right:
        raise ValueError(f"The model gets these right. Choose others: {right}")
    table = np.array(load_result(f"{name}_test")["metrics"]["sentiment"]["with_offsets"]["confusion_matrix"])
    mistakes = [{**example, "label": int(label), "predicted": int(answer),
                 "probability": round(float(row[answer]), 4)}
                for example, label, answer, row in zip(examples, labels, predicted, probabilities)]
    return {"reviews": int(table.sum()), "wrong": int(table.sum() - np.trace(table)), "mistakes": mistakes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="name of the fine-tuned small model")
    args = parser.parse_args(argv)
    with open(CHOICES_PATH, encoding="utf-8") as f:
        choices = json.load(f)
    rules = HAND_WRITTEN
    if choices["rules"] != "hand_written":
        rules = load_learned_rules()[choices["rules"]]

    # Start empty, so that no file of an older package is published.
    shutil.rmtree(PACKAGE_DIR, ignore_errors=True)
    os.makedirs(PACKAGE_DIR)
    settings, classifier_size = pack_classifier(args.model)
    write_json("mistakes.json", made_up_mistakes(args.model, settings, choices["mistakes"]))
    test = load_result(f"{args.model}_test")
    write_json("settings.json", {
        "model": args.model, "date": test["date"], "max_tokens": settings["max_len"],
        "temperature": settings["temperature"], "offsets": settings["offsets"], "rules": rules,
        "use_predicted_helpfulness": choices["use_predicted_helpfulness"],
        "sizes": {"classifier": classifier_size},
        "results_note": choices["results_note"],
    })
    print("Packed", sorted(os.listdir(PACKAGE_DIR)))


if __name__ == "__main__":
    main()
