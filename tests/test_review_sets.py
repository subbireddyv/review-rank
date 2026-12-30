import pandas as pd
import pytest

import review_sets
from data_loader import download


def test_yelp_stars_and_line_breaks(tmp_path, monkeypatch):
    path = tmp_path / "yelp.parquet"
    texts = [r"Cold food,\nslow service and rude", "It was an okay lunch for me", "The best dinner in this town"]
    pd.DataFrame({"label": [0, 2, 4], "text": texts}).to_parquet(path)
    monkeypatch.setattr(review_sets, "file_path", lambda name: str(path))
    df = review_sets.read_yelp("test", 10).sort_values("rating")
    assert df["rating"].tolist() == [1, 3, 5]
    assert df["label"].tolist() == [0, 1, 2]
    assert df["text"].iloc[0] == "Cold food, slow service and rude"


def test_an_incomplete_file_is_refused(tmp_path):
    path = tmp_path / "part.gz"
    path.write_bytes(b"123")
    with pytest.raises(ValueError, match="3 bytes, expected 10"):
        download("https://example.org/part.gz", str(path), 10)


def test_yelp_results_go_to_the_ignored_folder():
    assert review_sets.result_name("heads", "yelp") == "yelp/heads"
    assert review_sets.result_name("heads", "home") == "heads_home"
