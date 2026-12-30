"""When does an LSTM on top of an encoder help?

Three heads read every word vector of DistilBERT and average over the words of a review:

linear  one linear layer
dense   a dense network applied to each word, with about as many parameters as the LSTM
lstm    an LSTM in both directions

Only the LSTM can use the order in which the encoder's word vectors come. The encoder is frozen or
fine-tuned, and the heads learn from 1,000, 5,000 or 20,000 reviews. Every head tries the same learning
rates on validation reviews. A finished run is skipped when the same command is started again.
"""

import argparse
import contextlib
import copy
import gc
import logging
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

import config
from decision import log_loss, softmax
from finetune import TaskData, autocast, batches, measure_sentiment
from results_file import load_result, save_predictions, save_result
from review_sets import load_splits, result_name
from train import get_device

logger = logging.getLogger(__name__)
ENCODER = os.environ.get("FBL_HEADS_ENCODER", "distilbert-base-uncased")
HEADS = ["linear", "dense", "lstm"]
SIZES = [1_000, 5_000, 20_000]
SEEDS = [42, 43, 44]
TUNING_SEED = 7
MAX_TOKENS = 256
BATCH_SIZE = 32
LSTM_SIZE = 256
# With 768 inputs this gives the dense head 2.10 million parameters, like the LSTM.
DENSE_SIZE = 1640
DROPOUT = 0.2
VAL_REVIEWS = 5_000
ENCODER_RATE = 3e-5
MODES = {
    # Small training sets get more rounds, so that every head has enough steps to settle.
    "frozen": {"rates": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], "epochs": {1_000: 20, 5_000: 10, 20_000: 5}},
    "tuned": {"rates": [1e-4, 6e-4, 3e-3], "epochs": {1_000: 5, 5_000: 3, 20_000: 2}},
}
PREDICT_TOKENS = {"frozen": 32_768, "tuned": 8_192}


class Head(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind == "dense":
            self.layers = nn.Sequential(
                nn.Linear(width, DENSE_SIZE), nn.ReLU(), nn.Linear(DENSE_SIZE, 2 * LSTM_SIZE))
        elif kind == "lstm":
            self.lstm = nn.LSTM(width, LSTM_SIZE, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.output = nn.Linear(width if kind == "linear" else 2 * LSTM_SIZE, config.NUM_CLASSES)

    def forward(self, words, mask):
        if self.kind == "dense":
            words = self.layers(words)
        elif self.kind == "lstm":
            packed = pack_padded_sequence(words, mask.sum(dim=1).cpu(), batch_first=True,
                                          enforce_sorted=False)
            words, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=mask.shape[1])
        mask = mask.unsqueeze(-1).to(words.dtype)
        return self.output(self.dropout((words * mask).sum(dim=1) / mask.sum(dim=1)))


class Classifier(nn.Module):
    """A head, with the encoder in front of it when the encoder is fine-tuned."""

    def __init__(self, kind, encoder=None, width=None):
        super().__init__()
        self.encoder = encoder
        self.head = Head(kind, width or encoder.config.hidden_size)

    def forward(self, batch):
        words = batch["words"] if self.encoder is None else self.encoder(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        return self.head(words, batch["attention_mask"])


class FrozenWords:
    """The word vectors of a frozen encoder, kept on disk, because they never change."""

    def __init__(self, data, encoder, device, path):
        self.targets, self.lengths = data.targets, data.lengths
        self.starts = np.concatenate([[0], np.cumsum(data.lengths)])
        shape = (int(self.starts[-1]), encoder.config.hidden_size)
        if not os.path.exists(path):
            self._write(data, encoder, device, path, shape)
        self.vectors = np.memmap(path, dtype=np.float16, mode="r", shape=shape)

    @torch.no_grad()
    def _write(self, data, encoder, device, path, shape):
        vectors = np.memmap(path + ".part", dtype=np.float16, mode="w+", shape=shape)
        for rows in by_length(self.lengths, PREDICT_TOKENS["frozen"]):
            batch = data.batch(rows, device)
            with autocast(device):
                words = encoder(input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"]).last_hidden_state
            words = words.to(torch.float16).cpu().numpy()
            for row, review in zip(rows, words):
                vectors[self.starts[row] : self.starts[row + 1]] = review[: self.lengths[row]]
        vectors.flush()
        del vectors
        os.replace(path + ".part", path)

    def batch(self, rows, device):
        longest = int(self.lengths[rows].max())
        words = np.zeros((len(rows), longest, self.vectors.shape[1]), dtype=np.float16)
        for i, row in enumerate(rows):
            words[i, : self.lengths[row]] = self.vectors[self.starts[row] : self.starts[row + 1]]
        mask = np.arange(longest) < self.lengths[rows][:, None]
        return {"words": torch.from_numpy(words).to(device).float(),
                "attention_mask": torch.from_numpy(mask).to(device).long(),
                "label": torch.tensor(self.targets[rows], device=device)}


def by_length(lengths, max_tokens):
    """Batches of similar length with at most `max_tokens` tokens, longest reviews first."""
    order, start = np.argsort(-lengths, kind="stable"), 0
    while start < len(order):
        rows = order[start : start + max(1, max_tokens // lengths[order[start]])]
        start += len(rows)
        yield rows


def mixed_precision(mode, device):
    """The heads are small enough for full precision. Only the encoder needs to save memory."""
    return autocast(device) if mode == "tuned" else contextlib.nullcontext()


@torch.no_grad()
def predict(model, data, device, mode):
    model.eval()
    logits = np.zeros((len(data.targets), config.NUM_CLASSES), dtype=np.float32)
    for rows in by_length(data.lengths, PREDICT_TOKENS[mode]):
        batch = data.batch(rows, device)
        with mixed_precision(mode, device):
            logits[rows] = model(batch).float().cpu().numpy()
    return logits


def train(model, data, chosen_rows, val_data, mode, rate, epochs, seed, device):
    """Train and go back to the epoch with the lowest validation loss."""
    groups = [{"params": model.head.parameters(), "lr": rate}]
    if model.encoder is not None:
        groups.append({"params": model.encoder.parameters(), "lr": ENCODER_RATE})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = epochs * -(-len(chosen_rows) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best_loss, best, best_logits, seconds = float("inf"), None, None, 0.0
    for epoch in range(epochs):
        model.train()
        started = time.time()
        rng = np.random.default_rng([seed, epoch])
        for rows in batches(data.lengths[chosen_rows], BATCH_SIZE, rng):
            batch = data.batch(chosen_rows[rows], device)
            with mixed_precision(mode, device):
                outputs = model(batch)
            loss = F.cross_entropy(outputs.float(), batch["label"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        seconds += time.time() - started
        logits = predict(model, val_data, device, mode)
        val_loss = log_loss(softmax(logits), val_data.targets)
        if val_loss < best_loss:
            best_loss, best_logits = val_loss, logits
            best = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    return {"validation_loss": best_loss, "validation_logits": best_logits, "training_seconds": seconds}


class Experiment:
    """All runs on one dataset with a frozen or a fine-tuned encoder."""

    def __init__(self, dataset, mode, device):
        self.dataset, self.mode, self.device = dataset, mode, device
        self.folder = result_name("heads", dataset)
        train_df, val_df, test_df = load_splits(dataset)
        pool = train_df.sample(min(max(SIZES), len(train_df)), random_state=config.RANDOM_SEED)
        val_df = val_df.sample(min(VAL_REVIEWS, len(val_df)), random_state=config.RANDOM_SEED)
        tokenizer = AutoTokenizer.from_pretrained(ENCODER)
        self.sets = {part: TaskData(df, "label", tokenizer, MAX_TOKENS)
                     for part, df in (("train", pool), ("val", val_df), ("test", test_df))}
        self.encoder, self.width = AutoModel.from_pretrained(ENCODER), None
        self.cache = os.path.join(config.DATA_DIR, f"words_{dataset}")
        if mode == "frozen":
            os.makedirs(self.cache, exist_ok=True)
            self.encoder.to(device).eval()
            self.width = self.encoder.config.hidden_size
            self.sets = {
                part: FrozenWords(data, self.encoder, device, os.path.join(self.cache, f"{part}.bin"))
                for part, data in self.sets.items()}
            self.encoder.cpu()

    def fit(self, head, size, rate, seed):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(seed)
        encoder = copy.deepcopy(self.encoder) if self.mode == "tuned" else None
        model = Classifier(head, encoder, self.width).to(self.device)
        # Smaller training sets are drawn again for every seed.
        rows = np.random.default_rng(seed).permutation(len(self.sets["train"].targets))[:size]
        return model, train(model, self.sets["train"], rows, self.sets["val"], self.mode, rate,
                            MODES[self.mode]["epochs"][size], seed, self.device)

    def tune(self, head, size):
        """The learning rate with the lowest validation loss, tried with a seed that is not used later."""
        name = f"{self.folder}/tuning_{self.mode}_{size}_{head}"
        if finished(name):
            return load_result(name)["settings"]["best_rate"]
        started = time.time()
        losses = {rate: self.fit(head, size, rate, TUNING_SEED)[1]["validation_loss"]
                  for rate in MODES[self.mode]["rates"]}
        best = min(losses, key=losses.get)
        save_result(name, {"validation_loss": {str(rate): loss for rate, loss in losses.items()}},
                    model=f"{ENCODER} {self.mode} + {head}", seed=TUNING_SEED,
                    settings={"dataset": self.dataset, "training_reviews": size, "best_rate": best})
        logger.info("%s best rate %s %s, %.0f s", name, best, losses, time.time() - started)
        return best

    def run(self, head, size, seed):
        name = f"{self.folder}/{self.mode}_{size}_{head}_seed{seed}"
        if finished(name):
            return
        rate, started = self.tune(head, size), time.time()
        model, trained = self.fit(head, size, rate, seed)
        test, val = self.sets["test"], self.sets["val"]
        predicting = time.time()
        logits = predict(model, test, self.device, self.mode)
        predicting = time.time() - predicting
        metrics, fitted = measure_sentiment(trained["validation_logits"], val.targets, logits, test.targets)
        settings = {
            "dataset": self.dataset, "encoder": self.mode, "head": head, "training_reviews": size,
            "head_rate": rate, "encoder_rate": ENCODER_RATE if self.mode == "tuned" else 0,
            "epochs": MODES[self.mode]["epochs"][size], "batch_size": BATCH_SIZE, "max_tokens": MAX_TOKENS,
            "head_parameters": sum(p.numel() for p in model.head.parameters()), **fitted,
            "validation_loss": round(trained["validation_loss"], 5),
            "training_seconds": round(trained["training_seconds"], 1),
            "prediction_seconds": round(predicting, 1), "measured_on": "test",
        }
        decided = np.log(np.clip(softmax(logits / fitted["temperature"]), 1e-9, 1)) + fitted["offsets"]
        save_predictions(name, answers=decided.argmax(axis=1).astype(np.int8))
        save_predictions(f"{self.folder}/labels", labels=test.targets.astype(np.int8))
        # The result comes last: a run counts as finished only when this file exists.
        save_result(name, metrics, model=f"{ENCODER} {self.mode} + {head}", seed=seed, settings=settings)
        logger.info("%s macro F1 %.4f, %.0f s", name, metrics["with_offsets"]["macro_f1"],
                    time.time() - started)


def finished(name):
    """Judge a run by its saved result, whatever happened to the program afterwards."""
    return os.path.exists(os.path.join(config.RESULTS_DIR, f"{name}.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["electronics", "home", "yelp"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for library in ("httpx", "transformers"):
        logging.getLogger(library).setLevel(logging.ERROR)
    device = get_device()
    for dataset in args.datasets:
        for mode in args.modes:
            experiment = Experiment(dataset, mode, device)
            for seed in args.seeds:
                for size in SIZES:
                    for head in HEADS:
                        experiment.run(head, size, seed)
            cache = experiment.cache
            del experiment
            gc.collect()
            # The word vectors of one dataset take several GB.
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
