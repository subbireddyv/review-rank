"""Turn reviews into vectors, so that reviews with a similar meaning are close together."""

import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import config
from data_loader import pad_batch
from train import get_device

MAX_TOKENS = 128


@torch.no_grad()
def embed(texts, cache=None, batch_size=128):
    """One vector of length 1 per text: the average of its word vectors."""
    path = os.path.join(config.DATA_DIR, f"{cache}_embeddings.npy")
    if cache and os.path.exists(path):
        saved = np.load(path)
        if len(saved) == len(texts):
            return saved
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(config.SEARCH_MODEL)
    model = AutoModel.from_pretrained(config.SEARCH_MODEL).to(device).eval()
    tokens = tokenizer(list(texts), max_length=MAX_TOKENS, truncation=True)["input_ids"]
    vectors = np.zeros((len(tokens), model.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(t) for t in tokens])
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        batch = pad_batch([(tokens[i], 0) for i in rows])
        ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            words = model(input_ids=ids, attention_mask=mask).last_hidden_state
        summed = (words.float() * mask.unsqueeze(-1)).sum(dim=1)
        vectors[rows] = torch.nn.functional.normalize(summed, dim=-1).cpu().numpy()
    if cache:
        np.save(path, vectors)
    return vectors
