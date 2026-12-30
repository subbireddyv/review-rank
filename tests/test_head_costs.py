import head_costs
from data_loader import preprocess, read_reviews, split_data
from results_file import load_result


def test_every_head_gets_its_parameters_and_times(dataset, tiny_bert, monkeypatch):
    monkeypatch.setattr(head_costs, "ENCODER", str(tiny_bert))
    monkeypatch.setattr(head_costs, "load_splits", lambda name: split_data(preprocess(read_reviews())))
    head_costs.main(["--batches", "1", "--rounds", "1"])
    metrics = load_result("head_costs")["metrics"]
    assert list(metrics) == ["none", "linear", "dense", "lstm"]
    assert metrics["none"]["head_parameters"] == metrics["linear"]["head_parameters"]
    assert metrics["lstm"]["head_parameters"] > metrics["linear"]["head_parameters"]
    assert all(m["training_ms_per_review"] > 0 and m["prediction_ms_per_review"] > 0
               for m in metrics.values())
