"""Train the frozen BERT and LSTM model. A stopped run continues after its last full epoch."""

import logging
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from lstm_model import BertLSTM, trainable_parameters

logger = logging.getLogger(__name__)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def best_path(variant):
    return os.path.join(config.MODEL_DIR, f"best_model_{variant}.pt")


def last_path(variant):
    return os.path.join(config.MODEL_DIR, f"last_{variant}.pt")


def save_atomically(state, path):
    """Write next to the target first, so a crash while saving never destroys the last checkpoint."""
    torch.save(state, path + ".part")
    os.replace(path + ".part", path)


def class_weights(labels):
    weights = compute_class_weight("balanced", classes=np.arange(config.NUM_CLASSES), y=labels)
    return torch.tensor(weights, dtype=torch.float)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """Train for one epoch, or only measure when there is no optimizer. Returns loss and accuracy."""
    training = optimizer is not None
    model.train(training)
    total_loss = correct = seen = 0
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc="train" if training else "validate", leave=False, mininterval=10):
            labels = batch["label"].to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                loss = criterion(logits.float(), labels)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            seen += len(labels)
    return total_loss / seen, correct / seen


def train(train_loader, val_loader, train_labels, variant="cls", epochs=config.EPOCHS):
    device = get_device()
    torch.manual_seed(config.RANDOM_SEED)
    model = BertLSTM(variant).to(device)
    logger.info("Training on %s, %s trainable parameters", device, f"{trainable_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights(train_labels).to(device), label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    if os.path.exists(last_path(variant)):
        saved = torch.load(last_path(variant), map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        history = saved["history"]
        logger.info("Continuing after epoch %d", len(history["val_loss"]))

    while len(history["val_loss"]) < epochs and not _stalled(history["val_loss"]):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        improved = val_loss < min(history["val_loss"], default=float("inf"))
        for name, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[name].append(value)
        logger.info(
            "Epoch %d: train loss %.4f, validation loss %.4f, validation accuracy %.4f",
            len(history["val_loss"]), train_loss, val_loss, val_acc,
        )
        if improved:
            save_atomically({"model": model.state_dict(), "history": history}, best_path(variant))
        state = {name: part.state_dict() for name, part in parts.items()}
        save_atomically({**state, "history": history}, last_path(variant))
    return history


def _stalled(losses):
    """True when the best epoch is `PATIENCE` or more epochs ago."""
    return bool(losses) and len(losses) - 1 - int(np.argmin(losses)) >= config.PATIENCE


def load_best_model(variant="cls"):
    if not os.path.exists(best_path(variant)):
        raise FileNotFoundError(f"No trained model at {best_path(variant)}. Run with --mode train first.")
    device = get_device()
    model = BertLSTM(variant).to(device)
    saved = torch.load(best_path(variant), map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    return model, saved["history"], device
