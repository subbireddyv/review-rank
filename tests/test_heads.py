import numpy as np
import pytest
import torch

import heads
from data_loader import preprocess, read_reviews, split_data
from results_file import load_predictions, load_result


def test_dense_head_has_as_many_parameters_as_the_lstm():
    counts = {kind: sum(p.numel() for p in heads.Head(kind, 768).parameters()) for kind in heads.HEADS}
    assert counts["dense"] == pytest.approx(counts["lstm"], rel=0.01)
    assert counts["linear"] < 3000


@pytest.mark.parametrize("kind", heads.HEADS)
def test_only_the_lstm_reads_word_order_and_padding_is_ignored(kind):
    torch.manual_seed(0)
    head = heads.Head(kind, 16).eval()
    words, mask = torch.randn(1, 6, 16), torch.ones(1, 6, dtype=torch.long)
    with torch.no_grad():
        normal, turned = head(words, mask), head(words.flip(1), mask)
        padded = head(torch.cat([words, torch.randn(1, 3, 16)], 1), torch.cat([mask, mask[:, :3] * 0], 1))
    assert torch.allclose(normal, turned, atol=1e-5) == (kind != "lstm")
    assert torch.allclose(normal, padded, atol=1e-5)


@pytest.mark.parametrize("mode", ["frozen", "tuned"])
def test_runs_are_saved_and_not_repeated(dataset, tiny_bert, monkeypatch, mode):
    monkeypatch.setattr(heads, "ENCODER", str(tiny_bert))
    monkeypatch.setattr(heads, "load_splits", lambda name: split_data(preprocess(read_reviews())))
    monkeypatch.setattr(heads, "SIZES", [64])
    monkeypatch.setattr(heads, "MODES", {mode: {"rates": [1e-3, 1e-2], "epochs": {64: 1}}})
    options = ["--datasets", "electronics", "--modes", mode, "--seeds", "1"]
    heads.main(options)
    name = f"heads_electronics/{mode}_64_lstm_seed1"
    saved = load_result(name)
    assert saved["settings"]["head_rate"] in (1e-3, 1e-2)
    answers = load_predictions(name)["answers"]
    labels = load_predictions("heads_electronics/labels")["labels"]
    assert np.mean(answers == labels) == pytest.approx(saved["metrics"]["with_offsets"]["accuracy"], abs=1e-3)

    monkeypatch.setattr(heads.Experiment, "fit", None)
    heads.main(options)
