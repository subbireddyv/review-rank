import numpy as np

import main_comparisons
from heads import SIZES


def test_lstm_gain_is_found_only_where_it_was_put(monkeypatch):
    """Made-up runs: the LSTM is better with a frozen encoder and few reviews, and equal elsewhere."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 1500)

    def answers(share_wrong):
        wrong = rng.random(len(labels)) < share_wrong
        return np.where(wrong, (labels + 1) % 3, labels).astype(np.int8)

    saved = {}
    for mode in ("frozen", "tuned"):
        for size in SIZES:
            for seed in (1, 2):
                usual = answers(0.3)
                better = answers(0.1) if mode == "frozen" and size == SIZES[0] else usual
                for head, run in (("linear", usual), ("dense", usual), ("lstm", better)):
                    saved[f"heads_home/{mode}_{size}_{head}_seed{seed}"] = {"answers": run}
    saved["heads_home/labels"] = {"labels": labels}
    monkeypatch.setattr(main_comparisons, "load_predictions", saved.__getitem__)
    monkeypatch.setattr(main_comparisons, "REPEATS", 400)
    result = main_comparisons.lstm_comparisons("home", (1, 2))

    assert result["home_frozen_1000_lstm_over_dense"]["95_percent_range"][0] > 0.1
    assert result["home_frozen_gain_over_dense_with_1000_minus_20000"]["95_percent_range"][0] > 0.1
    assert result["home_gain_over_dense_frozen_minus_tuned"]["95_percent_range"][0] > 0
    assert result["home_tuned_all_sizes_lstm_over_dense"]["difference"] == 0
    assert result["home_tuned_all_sizes_lstm_over_dense"]["p_value"] == 1
