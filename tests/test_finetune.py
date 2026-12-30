import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

import config
import finetune
import helpfulness
from results_file import load_result
from review_model import ReviewModel


@pytest.fixture
def small_data(dataset, tiny_bert, monkeypatch):
    """Row 150 of the made-up file stands in for row 100,000 of the real one."""
    monkeypatch.setattr(config, "MAX_SAMPLES", 150)
    monkeypatch.setattr(config, "RANK_USERS", 10)
    monkeypatch.setattr(config, "PROCESSED_PATH", os.path.join(config.DATA_DIR, "processed_small.csv"))
    monkeypatch.setattr(finetune, "CHECKPOINT_EVERY", 2)
    return ["--encoder", str(tiny_bert), "--batch-size", "16", "--max-len", "32"]


def test_two_tasks_with_lstm_run_from_start_to_finish(small_data):
    finetune.main([*small_data, "--name", "both", "--tasks", "sentiment", "helpfulness", "--lstm", "--stars",
                   "--epochs", "1", "--test"])
    saved = load_result("both_test")
    assert set(saved["metrics"]) == {"sentiment", "helpfulness"}
    assert saved["settings"]["measured_on"] == "test"
    json.dumps(saved)


def test_stars_reach_only_the_helpfulness_output(tiny_bert):
    model = ReviewModel.from_pretrained(
        str(tiny_bert), tasks=("sentiment", "helpfulness"), use_stars=True).eval()
    words, mask = torch.randint(5, 20, (2, 8)), torch.ones(2, 8, dtype=torch.long)
    low, high = torch.tensor([1, 1]), torch.tensor([5, 5])
    with torch.no_grad():
        sentiment, helpfulness = ([model(words, mask, task, stars) for stars in (low, high)]
                                  for task in ("sentiment", "helpfulness"))
    assert torch.equal(*sentiment)
    assert not torch.equal(*helpfulness)


def test_stopped_run_gives_the_same_model_as_one_run(small_data, monkeypatch):
    options = [*small_data, "--epochs", "1"]
    finetune.main([*options, "--name", "whole"])

    save, saves = finetune.save_atomically, []

    def stop_after_first_save(state, path):
        save(state, path)
        saves.append(path)
        raise KeyboardInterrupt

    monkeypatch.setattr(finetune, "save_atomically", stop_after_first_save)
    with pytest.raises(KeyboardInterrupt):
        finetune.main([*options, "--name", "stopped"])
    monkeypatch.setattr(finetune, "save_atomically", save)
    finetune.main([*options, "--name", "stopped"])

    whole, stopped = (load_result(f"{name}_val")["settings"]["validation_loss"][0]["sentiment"]
                      for name in ("whole", "stopped"))
    # Dropout draws different numbers after a restart, so the results are close but not equal.
    assert whole == pytest.approx(stopped, abs=0.2)


def test_predictions_keep_the_order_of_the_reviews(tiny_bert, monkeypatch):
    tokenizer = finetune.AutoTokenizer.from_pretrained(tiny_bert)
    texts = ["the battery", "great camera and sound after two weeks", "broken", "screen was okay"]
    data = finetune.TaskData(pd.DataFrame({"text": texts, "target": 0}), "target", tokenizer, 32)
    model = ReviewModel.from_pretrained(str(tiny_bert)).eval()
    whole = finetune.predict_logits(model, data, "sentiment", torch.device("cpu"))
    monkeypatch.setattr(finetune, "PREDICT_TOKENS", 1)
    one_by_one = finetune.predict_logits(model, data, "sentiment", torch.device("cpu"))
    assert np.allclose(whole, one_by_one, atol=1e-5)


def test_epoch_plan_uses_every_review_once():
    class Data:
        lengths = np.arange(100) % 17

    plan = finetune.epoch_plan({"sentiment": Data}, 8, seed=1, epoch=0)
    assert sorted(np.concatenate([rows for _, rows in plan])) == list(range(100))
    again = finetune.epoch_plan({"sentiment": Data}, 8, seed=1, epoch=0)
    assert all((a[1] == b[1]).all() for a, b in zip(plan, again))


@pytest.mark.parametrize("use_lstm", [False, True])
def test_padding_does_not_change_the_answer(tiny_bert, use_lstm):
    torch.manual_seed(0)
    model = ReviewModel.from_pretrained(str(tiny_bert), use_lstm=use_lstm).eval()
    tokens = torch.tensor([[2, 10, 11, 12, 3]])
    padded = torch.cat([tokens, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    short = model(tokens, torch.ones_like(tokens))
    long = model(padded, (padded != 0).long())
    assert torch.allclose(short, long, atol=1e-5)


def test_helpfulness_uses_only_voted_reviews_of_other_products(small_data, dataset):
    ranking_users = helpfulness.choose_users(config.RANK_USERS, path=dataset)
    for part in helpfulness.load_voted_reviews(path=dataset):
        assert (part["total_votes"] >= 5).all()
        assert not set(part["asin"]) & helpfulness.first_products(dataset)
        assert not set(part["reviewer_id"]) & ranking_users
