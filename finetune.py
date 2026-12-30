"""Fine-tune an encoder for sentiment, helpfulness or both.

A stopped run continues from its last checkpoint when it is started again with the same settings.
Validation reviews decide everything. The test reviews are only used with --test.
"""

import argparse
import logging
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import config
from data_loader import pad_batch, prepare_data
from decision import choose_offsets, choose_temperature, decide, softmax
from evaluate import sentiment_metrics
from helpfulness import helpfulness_metrics, load_voted_reviews
from results_file import save_predictions, save_result
from review_model import ReviewModel
from train import get_device, save_atomically

logger = logging.getLogger(__name__)
CHECKPOINT_EVERY = 500
SEARCH_WINDOW = 50
# Long reviews get smaller batches, because 128 reviews of 256 tokens do not fit into 4 GB.
PREDICT_TOKENS = 8192


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="name of the saved model and its results")
    parser.add_argument("--encoder", default="distilbert-base-uncased")
    parser.add_argument("--tasks", nargs="+", choices=["sentiment", "helpfulness"], default=["sentiment"])
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--lstm", action="store_true", help="read every word with an LSTM")
    parser.add_argument("--stars", action="store_true", help="show the stars to the helpfulness output")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--test", action="store_true", help="also measure on the test reviews")
    return parser.parse_args(argv)


class TaskData:
    """The reviews of one task as token lists, with their targets."""

    def __init__(self, df, target, tokenizer, max_len):
        self.tokens = tokenizer(df["text"].tolist(), max_length=max_len, truncation=True)["input_ids"]
        self.targets = df[target].to_numpy()
        self.stars = df["rating"].to_numpy() if "rating" in df else None
        self.lengths = np.array([len(tokens) for tokens in self.tokens])

    def batch(self, rows, device):
        batch = pad_batch([(self.tokens[i], self.targets[i]) for i in rows])
        batch["stars"] = None if self.stars is None else torch.tensor(self.stars[rows])
        return {name: values if values is None else values.to(device, non_blocking=True)
                for name, values in batch.items()}


def load_task(task):
    if task == "sentiment":
        return prepare_data(), "label"
    return load_voted_reviews(), "helpful_ratio"


def batches(lengths, batch_size, rng):
    """Random batches of reviews with similar length, so little time is spent on padding."""
    order = rng.permutation(len(lengths))
    window = batch_size * SEARCH_WINDOW
    result = []
    for start in range(0, len(order), window):
        part = order[start : start + window]
        part = part[np.argsort(lengths[part], kind="stable")]
        result += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    return [result[i] for i in rng.permutation(len(result))]


def epoch_plan(train_sets, batch_size, seed, epoch):
    """The batches of one epoch. The same seed and epoch always give the same plan."""
    rng = np.random.default_rng([seed, epoch])
    plan = [
        (task, rows) for task, data in train_sets.items() for rows in batches(data.lengths, batch_size, rng)
    ]
    return [plan[i] for i in rng.permutation(len(plan))]


def loss_for(task, outputs, targets):
    if task == "sentiment":
        return F.cross_entropy(outputs.float(), targets)
    return F.binary_cross_entropy_with_logits(outputs.float().squeeze(-1), targets.float())


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def predict_logits(model, data, task, device):
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    outputs = np.zeros((len(data.tokens), model.heads[task].out_features), dtype=np.float32)
    order = np.argsort(-data.lengths)
    start = 0
    while start < len(order):
        rows = order[start : start + max(1, PREDICT_TOKENS // data.lengths[order[start]])]
        start += len(rows)
        batch = data.batch(rows, device)
        with autocast(device):
            logits = model(batch["input_ids"], batch["attention_mask"], task, batch["stars"])
        outputs[rows] = logits.float().cpu().numpy()
    return outputs


def validation_loss(logits, task, targets):
    return float(loss_for(task, torch.tensor(logits), torch.tensor(targets)))


def make_optimizer(model, learning_rate):
    """New layers start from random values, so they learn faster than the pretrained encoder."""
    encoder = list(model.encoder.parameters())
    known = {id(p) for p in encoder}
    new = [p for p in model.parameters() if id(p) not in known]
    return torch.optim.AdamW(
        [{"params": encoder, "lr": learning_rate}, {"params": new, "lr": 20 * learning_rate}],
        weight_decay=0.01,
    )


def train(model, train_sets, val_sets, args, device):
    paths = {kind: os.path.join(config.MODEL_DIR, f"{args.name}_{kind}.pt") for kind in ("last", "best")}
    steps = len(epoch_plan(train_sets, args.batch_size, args.seed, 0))
    optimizer = make_optimizer(model, args.learning_rate)
    total = steps * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, total // 10, total)
    parts = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
    progress = {"epoch": 0, "step": 0, "history": [], "seconds": 0.0}
    if os.path.exists(paths["last"]):
        saved = torch.load(paths["last"], map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(saved[name])
        progress = saved["progress"]
        logger.info("Continuing %s at epoch %d, step %d", args.name, progress["epoch"], progress["step"])

    def checkpoint():
        state = {name: part.state_dict() for name, part in parts.items()}
        save_atomically({**state, "progress": progress}, paths["last"])

    while progress["epoch"] < args.epochs:
        plan = epoch_plan(train_sets, args.batch_size, args.seed, progress["epoch"])
        torch.manual_seed(args.seed * 1000 + progress["epoch"])
        model.train()
        started = time.time()
        for step in range(progress["step"], len(plan)):
            task, rows = plan[step]
            batch = train_sets[task].batch(rows, device)
            with autocast(device):
                outputs = model(batch["input_ids"], batch["attention_mask"], task, batch["stars"])
            loss = loss_for(task, outputs, batch["label"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if (step + 1) % CHECKPOINT_EVERY == 0:
                progress["step"] = step + 1
                progress["seconds"] += time.time() - started
                started = time.time()
                logger.info("%s epoch %d step %d/%d loss %.3f, %.0f s so far", args.name,
                            progress["epoch"] + 1, step + 1, len(plan), loss.item(), progress["seconds"])
                checkpoint()

        progress["seconds"] += time.time() - started
        losses = {task: validation_loss(predict_logits(model, data, task, device), task, data.targets)
                  for task, data in val_sets.items()}
        logger.info("%s epoch %d validation loss %s", args.name, progress["epoch"] + 1, losses)
        best = min((sum(h.values()) for h in progress["history"]), default=float("inf"))
        progress["history"].append(losses)
        if sum(losses.values()) < best:
            save_atomically(model.state_dict(), paths["best"])
        progress["epoch"] += 1
        progress["step"] = 0
        checkpoint()

    model.load_state_dict(torch.load(paths["best"], map_location=device, weights_only=True))
    return progress


def measure_sentiment(val_logits, val_labels, logits, labels):
    """Temperature and offsets come from validation reviews, whatever set is measured."""
    temperature = choose_temperature(val_logits, val_labels)
    offsets = choose_offsets(softmax(val_logits / temperature), val_labels)
    probabilities = softmax(logits / temperature)
    metrics = sentiment_metrics(labels, probabilities)
    metrics["with_offsets"] = sentiment_metrics(labels, probabilities, decide(probabilities, offsets))
    return metrics, {"temperature": temperature, "offsets": offsets.tolist()}


def test_answers(test_sets, logits, fitted):
    """The final answers on the test reviews in a compact form, next to the right ones."""
    answers = {}
    for task, data in test_sets.items():
        values = logits[f"test_{task}"]
        if task == "sentiment":
            probabilities = softmax(values / fitted["temperature"])
            answers["sentiment"] = decide(probabilities, np.array(fitted["offsets"])).astype(np.int8)
            answers["sentiment_labels"] = data.targets.astype(np.int8)
        else:
            answers["helpfulness"] = (1 / (1 + np.exp(-values[:, 0]))).astype(np.float32)
            answers["helpfulness_actual"] = data.targets.astype(np.float32)
    return answers


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for library in ("httpx", "transformers"):
        logging.getLogger(library).setLevel(logging.WARNING)
    device = get_device()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    sets = {"train": {}, "val": {}, "test": {}}
    for task in args.tasks:
        frames, target = load_task(task)
        for split, df in zip(sets, frames):
            if split != "test" or args.test:
                sets[split][task] = TaskData(df, target, tokenizer, args.max_len)

    model = ReviewModel.from_pretrained(args.encoder, tasks=args.tasks, use_lstm=args.lstm,
                                        use_stars=args.stars).to(device)
    progress = train(model, sets["train"], sets["val"], args, device)

    fitted, logits_to_save = {}, {}
    for split in ("val", "test") if args.test else ("val",):
        metrics = {}
        for task, data in sets[split].items():
            logits = predict_logits(model, data, task, device)
            logits_to_save[f"{split}_{task}"] = logits
            if task == "sentiment":
                val = sets["val"][task]
                metrics[task], fitted = measure_sentiment(
                    logits_to_save["val_sentiment"], val.targets, logits, data.targets
                )
            else:
                metrics[task] = helpfulness_metrics(data.targets, 1 / (1 + np.exp(-logits[:, 0])))
        settings = {**vars(args), **fitted, "validation_loss": progress["history"],
                    "training_seconds": round(progress["seconds"]), "measured_on": split}
        settings.pop("seed")
        save_result(f"{args.name}_{split}", metrics, model=args.encoder, seed=args.seed, settings=settings)
        logger.info("%s %s %s", args.name, split, metrics)
    if args.test:
        save_predictions(f"{args.name}_test", **test_answers(sets["test"], logits_to_save, fitted))
    np.savez(os.path.join(config.MODEL_DIR, f"{args.name}_logits.npz"), **logits_to_save)


if __name__ == "__main__":
    main()
