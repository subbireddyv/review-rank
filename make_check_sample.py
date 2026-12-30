"""Write the fixed reviews for the model check, read from the start of the public dataset file."""

import argparse
import gzip
import io
import json
import os
import urllib.request

import config
from data_loader import preprocess, read_reviews, split_data

# The first 100,000 rows end well before this point of the compressed file.
FIRST_BYTES = 40_000_000
SAMPLE_SIZE = 2000


def fetch_first_rows(path):
    """Download only the start of the file and save complete rows from it."""
    request = urllib.request.Request(config.DATASET_URL, headers={"Range": f"bytes=0-{FIRST_BYTES - 1}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        start = response.read(FIRST_BYTES)
    with gzip.open(io.BytesIO(start)) as packed, gzip.open(path, "wb", compresslevel=1) as out:
        for _ in range(config.MAX_SAMPLES):
            out.write(packed.readline())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=os.path.join(config.WORK_DIR, "dist", "check_sample.json"))
    args = parser.parse_args(argv)
    path = config.RAW_DATA_PATH
    if not os.path.exists(path):
        path = os.path.join(config.DATA_DIR, "first_rows.json.gz")
        if not os.path.exists(path):
            fetch_first_rows(path)
    test_df = split_data(preprocess(read_reviews(path, max_rows=config.MAX_SAMPLES)))[2]
    sample = test_df.sample(min(SAMPLE_SIZE, len(test_df)), random_state=config.RANDOM_SEED)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"texts": sample["text"].tolist(), "labels": sample["label"].tolist()}, f)
    print(f"Wrote {len(sample)} of {len(test_df)} test reviews")


if __name__ == "__main__":
    main()
