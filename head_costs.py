"""Parameters, training time and prediction time of every head on top of the fine-tuned encoder.

Run it while nothing else uses the computer. "none" is the encoder alone, so the rest is what a head adds.
"""

import argparse
import copy
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import config
from finetune import TaskData, autocast
from heads import BATCH_SIZE, ENCODER, HEADS, MAX_TOKENS, Classifier
from results_file import save_result
from review_sets import load_splits
from train import get_device

WARM_UP = 3


class EncoderAlone(nn.Module):
    """The first word vector and one linear layer, the usual way to classify with an encoder."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, config.NUM_CLASSES)

    def forward(self, batch):
        words = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        return self.head(words.last_hidden_state[:, 0])


def seconds_per_round(step, rounds, device):
    """Median time, so that a short interruption by another program does not count."""
    times = []
    for _ in range(rounds + WARM_UP):
        started = time.perf_counter()
        step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    return statistics.median(times[WARM_UP:])


def measure(model, batches, device, rounds):
    """Milliseconds per review for training and for prediction, over the same reviews for every head."""
    model = model.to(device)
    batches = [{name: values.to(device) for name, values in batch.items() if values is not None}
               for batch in batches]
    reviews = sum(len(batch["label"]) for batch in batches)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)

    def train():
        for batch in batches:
            with autocast(device):
                outputs = model(batch)
            loss = F.cross_entropy(outputs.float(), batch["label"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict():
        for batch in batches:
            with autocast(device):
                model(batch)

    model.train()
    training = seconds_per_round(train, rounds, device)
    model.eval()
    return {"training_ms_per_review": round(1000 * training / reviews, 3),
            "prediction_ms_per_review": round(1000 * seconds_per_round(predict, rounds, device) / reviews, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args(argv)
    device = get_device()
    val_df = load_splits("electronics")[1]
    reviews = val_df.sample(args.batches * BATCH_SIZE, random_state=config.RANDOM_SEED)
    data = TaskData(reviews, "label", AutoTokenizer.from_pretrained(ENCODER), MAX_TOKENS)
    order = data.lengths.argsort()
    batches = [data.batch(order[start : start + BATCH_SIZE], device)
               for start in range(0, len(order), BATCH_SIZE)]
    encoder = AutoModel.from_pretrained(ENCODER)
    metrics = {}
    for head in ("none", *HEADS):
        torch.manual_seed(config.RANDOM_SEED)
        own = copy.deepcopy(encoder)
        model = EncoderAlone(own) if head == "none" else Classifier(head, own)
        metrics[head] = {"head_parameters": sum(p.numel() for p in model.head.parameters()),
                         "encoder_parameters": sum(p.numel() for p in own.parameters()),
                         **measure(model, batches, device, args.rounds)}
        print(head, metrics[head])
    where = torch.cuda.get_device_name() if device.type == "cuda" else "processor"
    save_result("head_costs", metrics, model=ENCODER, seed=config.RANDOM_SEED,
                settings={"reviews": len(reviews), "batch_size": BATCH_SIZE, "max_tokens": MAX_TOKENS,
                          "average_tokens": round(float(data.lengths.mean()), 1), "rounds": args.rounds,
                          "measured_on": where})


if __name__ == "__main__":
    main()
