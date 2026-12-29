"""Turn class probabilities into calibrated probabilities and into one answer.

Both steps are fitted on validation reviews only.
"""

import numpy as np
from scipy.optimize import minimize_scalar

OFFSET_STEPS = np.arange(-1.0, 3.01, 0.1)


def decide(probabilities, offsets):
    """Pick a class after adding an offset to each log probability.

    Most reviews are positive, so the most likely class hides many neutral and negative ones.
    """
    return (np.log(np.clip(probabilities, 1e-9, 1)) + offsets).argmax(axis=1)


def macro_f1(labels, predictions, classes=3):
    """Same value as scikit-learn, but fast enough to try thousands of offsets."""
    table = np.bincount(labels * classes + predictions, minlength=classes**2).reshape(classes, classes)
    return float(np.mean(2 * np.diag(table) / np.maximum(table.sum(axis=0) + table.sum(axis=1), 1)))


def choose_offsets(probabilities, labels):
    """Find the offsets with the best macro F1. The positive class keeps offset 0."""
    logs = np.log(np.clip(probabilities, 1e-9, 1))
    best, best_f1 = np.zeros(3), -1.0
    for negative in OFFSET_STEPS:
        for neutral in OFFSET_STEPS:
            offsets = np.array([negative, neutral, 0.0])
            f1 = macro_f1(labels, (logs + offsets).argmax(axis=1))
            if f1 > best_f1:
                best, best_f1 = offsets, f1
    return np.round(best, 2)


def softmax(logits):
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def log_loss(probabilities, labels):
    return float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-9, 1)).mean())


def choose_temperature(logits, labels):
    """One number that makes the model as sure as it is right. Above 1 it was too sure."""
    result = minimize_scalar(
        lambda t: log_loss(softmax(logits / t), labels), bounds=(0.3, 5), method="bounded"
    )
    return round(float(result.x), 4)


def calibration_error(probabilities, labels, bins=15):
    """Average gap between how sure the model is and how often it is right."""
    confidence, correct = probabilities.max(axis=1), probabilities.argmax(axis=1) == labels
    groups = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = [abs(confidence[groups == g].mean() - correct[groups == g].mean()) * (groups == g).mean()
            for g in np.unique(groups)]
    return float(np.sum(gaps))
