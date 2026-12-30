import json
import os

import pandas as pd
import pytest

import config
import finetune
import package_model
from data_loader import clean_text
from decision import decide
from make_demo_cases import CASES_PATH, as_text
from scoring import predict_texts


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
    return "small"


def examples(name, wrong):
    """Made-up reviews whose stars do or do not fit the answer of the tiny model."""
    texts = pd.Series(["The camera is great, but the cable is broken!", "Okay sound. It works."])
    probabilities = predict_texts(pd.DataFrame({"text": clean_text(texts)}), name, "sentiment")
    predicted = decide(probabilities, package_model.load_result(f"{name}_val")["settings"]["offsets"])
    stars = {0: 1, 1: 3, 2: 5}
    return [{"kind": "Example", "text": text, "stars": stars[(answer + wrong) % 3]}
            for text, answer in zip(texts, predicted)]


def pack(name, mistakes, monkeypatch, tmp_path):
    choices = {"rules": "hand_written", "use_predicted_helpfulness": True, "results_note": "Test",
               "mistakes": mistakes}
    path = tmp_path / "choices.json"
    path.write_text(json.dumps(choices), encoding="utf-8")
    monkeypatch.setattr(package_model, "CHOICES_PATH", str(path))
    package_model.main(["--model", name])


def test_package_has_what_the_page_loads_and_no_real_reviews(small_model, monkeypatch, tmp_path):
    os.makedirs(package_model.PACKAGE_DIR, exist_ok=True)
    old_file = os.path.join(package_model.PACKAGE_DIR, "reviews.json")
    with open(old_file, "w", encoding="utf-8") as f:
        f.write("[]")
    mistakes = examples(small_model, wrong=True)
    pack(small_model, mistakes, monkeypatch, tmp_path)

    assert set(os.listdir(package_model.PACKAGE_DIR)) == {
        "classifier.onnx", "classifier_tokenizer.json", "classifier_tokenizer_config.json",
        "settings.json", "mistakes.json",
    }
    with open(os.path.join(package_model.PACKAGE_DIR, "mistakes.json"), encoding="utf-8") as f:
        packed = json.load(f)
    assert [example["text"] for example in packed["mistakes"]] == [example["text"] for example in mistakes]
    assert all(example["label"] != example["predicted"] for example in packed["mistakes"])


def test_an_example_that_the_model_gets_right_is_refused(small_model):
    settings = package_model.load_result(f"{small_model}_val")["settings"]
    with pytest.raises(ValueError, match="gets these right"):
        package_model.made_up_mistakes(small_model, settings, examples(small_model, wrong=False))
