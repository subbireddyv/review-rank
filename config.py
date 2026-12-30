"""Paths and settings shared by every script."""

import os

# Transformers would otherwise download compiled code and ask Hugging Face about it on every model load.
os.environ["USE_HUB_KERNELS"] = "NO"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The tests point this at a temporary folder, so they never touch real data or results.
WORK_DIR = os.environ.get("FBL_WORK_DIR", BASE_DIR)
DATA_DIR = os.path.join(WORK_DIR, "data")
MODEL_DIR = os.path.join(WORK_DIR, "models")
RESULTS_DIR = os.path.join(WORK_DIR, "results")
LOG_DIR = os.path.join(WORK_DIR, "logs")

for folder in (DATA_DIR, MODEL_DIR, RESULTS_DIR, LOG_DIR):
    os.makedirs(folder, exist_ok=True)

DATASET_URL = (
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Electronics_5.json.gz"
)
DATASET_BYTES = 495_854_086
RAW_DATA_PATH = os.path.join(DATA_DIR, "reviews_electronics.json.gz")
PROCESSED_PATH = os.path.join(DATA_DIR, "processed.csv")

# The first 100,000 rows are kept only to compare sentiment models with the first saved run.
MAX_SAMPLES = 100_000
MIN_REVIEW_LEN = 20

# 1-2 stars are negative, 3 stars neutral, 4-5 stars positive.
RATING_TO_LABEL = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
LABEL_NAMES = ["Negative", "Neutral", "Positive"]
NUM_CLASSES = 3

BERT_MODEL_NAME = os.environ.get("FBL_BERT_MODEL", "bert-base-uncased")
BERT_MAX_LEN = 128
FREEZE_BERT = True
SEARCH_MODEL = os.environ.get("FBL_SEARCH_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

LSTM_HIDDEN_SIZE = 256
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3
LSTM_BIDIRECTIONAL = True

VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

EPOCHS = 10
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 64
PATIENCE = 3

FUZZY_LOW_THRESH = 3.5
FUZZY_MED_THRESH = 6.5

# Ranking uses whole users, because the first rows of the file hold few products and few repeat users.
RANK_USERS = 30_000
RANK_TEST_FRACTION = 0.2
# With one date for everybody, the last tenth of all reviews is the test.
RANK_VAL_SHARE = 0.1
RANK_DATE_TEST_SHARE = 0.1
RELEVANT_RATING = 4
TOP_K = [5, 10, 20]
