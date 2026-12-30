import numpy as np

from results_file import load_predictions, load_result, save_predictions, save_result


def test_a_run_can_be_read_back_with_its_versions_and_answers():
    save_result("group/run", {"accuracy": 0.5}, model="tiny", seed=1, settings={"epochs": 1})
    save_predictions("group/run", test=np.array([0, 2, 1], dtype=np.int8))
    saved = load_result("group/run")
    assert saved["metrics"] == {"accuracy": 0.5}
    assert saved["versions"]["torch"]
    assert load_predictions("group/run")["test"].tolist() == [0, 2, 1]
