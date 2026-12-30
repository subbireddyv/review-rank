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


def score_texts(df, name, task, cache):
    """Calibrated sentiment probabilities, or a helpfulness between 0 and 1, for every review in df.

    `cache` names the file that keeps the answers, because scoring many reviews takes minutes.
    """
    path = os.path.join(config.DATA_DIR, f"{cache}_{name}_{task}.npy")
    if os.path.exists(path):
        saved = np.load(path)
        if len(saved) == len(df):
            return saved
    model, tokenizer, settings = load_finetuned(name)
    device = get_device()
    data = TaskData(df.assign(target=0), "target", tokenizer, settings["max_len"])
    logits = predict_logits(model.to(device), data, task, device)
    if task == "sentiment":
        answers = softmax(logits / settings["temperature"])
    else:
        answers = 1 / (1 + np.exp(-logits[:, 0]))
    np.save(path, answers)
    return answers
