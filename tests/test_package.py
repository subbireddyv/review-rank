import json
import os

import numpy as np
import pytest

import config
import finetune
import package_model
from data_loader import prepare_data, preprocess, read_reviews
from decision import decide
from make_demo_cases import CASES_PATH, as_text
from review_search import review_id
from scoring import score_texts


def test_demo_cases_are_current():
    with open(CASES_PATH, encoding="utf-8") as f:
        assert f.read() == as_text(), "run make_demo_cases.py"


@pytest.fixture
def small_model(dataset, tiny_bert, monkeypatch):
    monkeypatch.setattr(config, "MAX_SAMPLES", 150)
    monkeypatch.setattr(config, "RANK_USERS", 10)
    monkeypatch.setattr(config, "PROCESSED_PATH", os.path.join(config.DATA_DIR, "processed_small.csv"))
    finetune.main(["--encoder", str(tiny_bert), "--name", "small", "--tasks", "sentiment", "helpfulness",
                   "--epochs", "1", "--max-len", "32", "--test"])
    preprocess(read_reviews(dataset)).to_pickle(os.path.join(config.DATA_DIR, "products_electronics.pkl"))
    return "small"


def wrong_answer(name):
    """The id of a test review that the tiny model gets wrong."""
    test_df = prepare_data()[2]
    settings = package_model.load_result(f"{name}_val")["settings"]
    predicted = decide(score_texts(test_df, name, "sentiment", "test"), settings["offsets"])
    return review_id(test_df["text"][np.flatnonzero(predicted != test_df["label"])[0]])


def test_package_has_everything_the_page_loads(small_model, monkeypatch, tmp_path):
    choices = {"rules": "hand_written", "use_predicted_helpfulness": True, "results_note": "Test",
               "mistakes": [{"review": wrong_answer(small_model), "kind": "Example"}]}
    path = tmp_path / "choices.json"
    path.write_text(json.dumps(choices), encoding="utf-8")
    monkeypatch.setattr(package_model, "CHOICES_PATH", str(path))
    package_model.main(["--model", small_model])

    packed = set(os.listdir(package_model.PACKAGE_DIR))
    assert packed == {
        "classifier.onnx", "classifier_tokenizer.json", "classifier_tokenizer_config.json",
        "search.onnx", "search_tokenizer.json", "search_tokenizer_config.json",
        "reviews.json", "vectors.bin", "settings.json", "mistakes.json",
    }
    with open(os.path.join(package_model.PACKAGE_DIR, "reviews.json"), encoding="utf-8") as f:
        reviews = json.load(f)
    assert set(reviews[0]) == {"text", "stars"}, "no user names or product numbers"
    vectors = os.path.getsize(os.path.join(package_model.PACKAGE_DIR, "vectors.bin"))
    assert vectors == len(reviews) * 32
