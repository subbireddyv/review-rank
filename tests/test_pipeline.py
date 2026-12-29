import os
import shutil
import subprocess
import sys

import pytest
import torch
from conftest import ROOT

import config
import main
from results_file import load_result
from train import last_path, load_best_model


@pytest.fixture
def pipeline(dataset, tiny_bert, monkeypatch):
    monkeypatch.setattr(config, "TOP_K", [2, 5])
    monkeypatch.setattr(config, "MAX_SAMPLES", 200)
    return main.main


def test_starts_without_a_logs_folder(tmp_path):
    env = {**os.environ, "FBL_WORK_DIR": str(tmp_path / "clean")}
    result = subprocess.run([sys.executable, "main.py", "--help"], cwd=ROOT, env=env, capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
    assert (tmp_path / "clean" / "logs").is_dir()


def test_train_then_eval_alone_saves_results(pipeline):
    pipeline(["--mode", "train", "--epochs", "1"])
    pipeline(["--mode", "eval", "--rank-users", "40"])
    saved = load_result("frozen_bert_lstm_cls")
    assert saved["seed"] == config.RANDOM_SEED
    assert saved["settings"]["epochs_run"] == 1
    assert 0 <= saved["metrics"]["accuracy"] <= 1
    assert load_result("ranking_frozen_cls")["metrics"]["fuzzy_score"]["users"] > 0


def test_stopped_training_continues(pipeline):
    shutil.rmtree(config.MODEL_DIR)
    os.makedirs(config.MODEL_DIR)
    pipeline(["--mode", "train", "--variant", "token", "--epochs", "1"])
    pipeline(["--mode", "train", "--variant", "token", "--epochs", "2"])
    history = torch.load(last_path("token"), weights_only=True)["history"]
    assert len(history["val_loss"]) == 2
    assert load_best_model("token")[0].variant == "token"
