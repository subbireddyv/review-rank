"""Metrics and plots for the sentiment models."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

import config


def sentiment_metrics(labels, probabilities, predictions=None):
    """Metrics for three-class probabilities. `predictions` replaces the most likely class if given."""
    if predictions is None:
        predictions = probabilities.argmax(axis=1)
    classes = range(config.NUM_CLASSES)
    per_class = f1_score(labels, predictions, average=None, labels=classes, zero_division=0)
    return {
        "reviews": len(labels),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_f1": round(float(per_class.mean()), 4),
        "f1_per_class": dict(zip(config.LABEL_NAMES, np.round(per_class, 4).tolist())),
        "auc": round(float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro")), 4),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
    }


def plot_confusion_matrix(matrix, title, path):
    shares = np.array(matrix) / np.sum(matrix, axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(shares, display_labels=config.LABEL_NAMES).plot(
        ax=ax, cmap="Blues", values_format=".2f"
    )
    ax.set_title(title)
    _save(fig, path)


def plot_training_history(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (loss, accuracy) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in ((loss, "loss"), (accuracy, "acc")):
        ax.plot(epochs, history[f"train_{name}"], marker="o", label="Train")
        ax.plot(epochs, history[f"val_{name}"], marker="o", label="Validation")
        ax.set_xlabel("Epoch")
        ax.legend()
    loss.set_title("Loss")
    accuracy.set_title("Accuracy")
    _save(fig, path)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, path), dpi=150)
    plt.close(fig)
