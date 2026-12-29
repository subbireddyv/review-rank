import io
import math
import os
import urllib.request
from urllib.error import HTTPError

import pandas as pd
import pytest

import config
import data_loader


def fake_server(body, status):
    def urlopen(url, timeout):
        if status != 200:
            raise HTTPError(url, status, "error", None, None)
        return io.BytesIO(body)

    return urlopen


@pytest.fixture
def download(monkeypatch, tmp_path):
    path = tmp_path / "reviews.json.gz"
    monkeypatch.setattr(config, "RAW_DATA_PATH", str(path))
    monkeypatch.setattr(config, "DATASET_BYTES", 10)

    def run(body, status=200):
        monkeypatch.setattr(urllib.request, "urlopen", fake_server(body, status))
        data_loader.download_dataset()

    return run, path


def test_complete_download_is_kept(download):
    run, path = download
    run(b"0123456789")
    assert path.read_bytes() == b"0123456789"


def test_server_error_is_reported_and_leaves_no_file(download):
    run, path = download
    with pytest.raises(HTTPError):
        run(b"not found", status=404)
    assert not path.exists()


def test_partial_download_is_rejected(download):
    run, path = download
    with pytest.raises(ValueError, match="stopped at"):
        run(b"01234")
    assert os.listdir(path.parent) == []


def test_partial_file_from_an_earlier_run_is_not_accepted(download):
    run, path = download
    path.write_bytes(b"012")
    with pytest.raises(ValueError, match="expected"):
        run(b"0123456789")
    assert path.read_bytes() == b"012"


def test_no_votes_is_unknown_not_zero():
    assert math.isnan(data_loader.helpful_ratio(0, 0))
    assert data_loader.helpful_ratio(0, 4) == 0.0
    assert data_loader.helpful_ratio(3, 4) == 0.75


def test_unknown_votes_survive_the_saved_file(dataset, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROCESSED_PATH", str(tmp_path / "processed.csv"))
    first = pd.concat(data_loader.prepare_data(), ignore_index=True)
    again = pd.concat(data_loader.prepare_data(), ignore_index=True)
    assert first["helpful_ratio"].isna().sum() > 0
    assert again["helpful_ratio"].isna().sum() == first["helpful_ratio"].isna().sum()
    assert again["text"].tolist() == first["text"].tolist()


def test_copies_of_held_out_reviews_are_not_trained_on():
    train = pd.DataFrame({"text": ["Great camera, works!", "A different review", "a different REVIEW."]})
    held_out = pd.DataFrame({"text": ["great camera works"]})
    assert data_loader.drop_copies(train, held_out)["text"].tolist() == ["A different review"]


def test_chosen_users_keep_all_their_reviews(dataset, raw_reviews, monkeypatch):
    monkeypatch.setattr(data_loader, "first_products", lambda path: {"P001"})
    sample = data_loader.load_user_sample(n_users=10, path=dataset)
    assert sample["reviewer_id"].nunique() == 10
    for user, count in sample["reviewer_id"].value_counts().items():
        assert count == sum(r["reviewerID"] == user and r["asin"] != "P001" for r in raw_reviews)


def test_time_split_never_trains_on_later_reviews(dataset):
    df = data_loader.preprocess(data_loader.read_reviews(dataset))
    train, val, test = data_loader.split_by_time(df)
    assert len(train) + len(val) + len(test) == len(df)
    for user in df["reviewer_id"].unique():
        times = [part.loc[part["reviewer_id"] == user, "timestamp"] for part in (train, val, test)]
        assert times[0].max() <= times[1].min() <= times[1].max() <= times[2].min()
