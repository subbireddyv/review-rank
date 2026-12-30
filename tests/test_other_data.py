import numpy as np

from other_data import drop


def test_the_fall_on_another_dataset_is_found():
    rng = np.random.default_rng(0)
    results = []
    for wrong in (0.1, 0.4):
        labels = rng.integers(0, 3, 2000)
        runs = [np.where(rng.random(2000) < wrong, (labels + 1) % 3, labels) for _ in range(3)]
        results.append({"labels": labels, **{f"model_{i}": run for i, run in enumerate(runs)}})
    fall = drop(*results, "model")
    assert 0.25 < fall["difference"] < 0.35
    assert fall["95_percent_range"][0] > 0.2
