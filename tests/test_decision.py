import numpy as np
from sklearn.metrics import f1_score

from decision import calibration_error, choose_offsets, choose_temperature, decide, macro_f1, softmax


def test_macro_f1_matches_scikit_learn():
    labels, predictions = np.random.default_rng(0).integers(0, 3, (2, 200))
    assert np.isclose(macro_f1(labels, predictions), f1_score(labels, predictions, average="macro"))


def test_offsets_recover_a_hidden_class():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1, 2], [50, 50, 400])
    logits = rng.normal(0, 0.3, (500, 3)) + np.eye(3)[labels] * 1.5 + [0, 0, 2.0]
    probabilities = softmax(logits)
    offsets = choose_offsets(probabilities, labels)
    assert offsets[0] > 0 and offsets[1] > 0
    before, after = probabilities.argmax(axis=1), decide(probabilities, offsets)
    assert (after == labels).mean() > (before == labels).mean()


def test_temperature_corrects_a_model_that_is_too_sure():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1, (5000, 3))
    labels = np.array([rng.choice(3, p=p) for p in softmax(logits)])
    temperature = choose_temperature(logits * 3, labels)
    assert 2.5 < temperature < 3.5
    fixed = calibration_error(softmax(logits * 3 / temperature), labels)
    assert fixed < calibration_error(softmax(logits * 3), labels)
