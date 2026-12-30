"""Use a fine-tuned model on new reviews."""

import os

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

import config
from decision import softmax
from finetune import TaskData, predict_logits
from results_file import load_result
from review_model import ReviewModel
from train import get_device


def load_finetuned(name):
    """Return the model, its tokenizer and the settings it was trained with."""
    settings = load_result(f"{name}_val")["settings"]
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(settings["encoder"]))
    model = ReviewModel(encoder, tasks=settings["tasks"], use_lstm=settings["lstm"],
                        use_stars=settings.get("stars", False))
    weights = torch.load(os.path.join(config.MODEL_DIR, f"{name}_best.pt"), map_location="cpu",
                         weights_only=True)
    model.load_state_dict(weights)
    return model.eval(), AutoTokenizer.from_pretrained(settings["encoder"]), settings


def predict_texts(df, name, task):
    """Calibrated sentiment probabilities, or a helpfulness between 0 and 1, for every review in df."""
    model, tokenizer, settings = load_finetuned(name)
    device = get_device()
    data = TaskData(df.assign(target=0), "target", tokenizer, settings["max_len"])
    logits = predict_logits(model.to(device), data, task, device)
    if task == "sentiment":
        return softmax(logits / settings["temperature"])
    return 1 / (1 + np.exp(-logits[:, 0]))


def score_texts(df, name, task, cache):
    """The same as predict_texts. `cache` names the file that keeps the answers, because many take minutes."""
    path = os.path.join(config.DATA_DIR, f"{cache}_{name}_{task}.npy")
    if os.path.exists(path):
        saved = np.load(path)
        if len(saved) == len(df):
            return saved
    answers = predict_texts(df, name, task)
    np.save(path, answers)
    return answers
