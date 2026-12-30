"""An encoder with an optional LSTM and one output per task."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel

OUTPUTS = {"sentiment": 3, "helpfulness": 1}
STARS = 5


class ReviewModel(nn.Module):
    def __init__(self, encoder, tasks=("sentiment",), use_lstm=False, use_stars=False, lstm_size=256,
                 dropout=0.2):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.lstm = nn.LSTM(width, lstm_size, batch_first=True, bidirectional=True) if use_lstm else None
        self.dropout = nn.Dropout(dropout)
        summary_size = 2 * lstm_size if use_lstm else width
        # The stars decide the sentiment label, so only the helpfulness output may see them.
        self.use_stars = use_stars
        extra = {"helpfulness": STARS if use_stars else 0}
        self.heads = nn.ModuleDict({
            task: nn.Linear(summary_size + extra.get(task, 0), OUTPUTS[task]) for task in tasks})

    @classmethod
    def from_pretrained(cls, name, **options):
        return cls(AutoModel.from_pretrained(name), **options)

    def summarise(self, input_ids, attention_mask):
        words = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.lstm is None:
            return words[:, 0]
        lengths = attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(words, lengths, batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True)
        mask = attention_mask[:, : states.shape[1]].unsqueeze(-1)
        return (states * mask).sum(dim=1) / mask.sum(dim=1)

    def forward(self, input_ids, attention_mask, task="sentiment", stars=None):
        summary = self.dropout(self.summarise(input_ids, attention_mask))
        if self.use_stars and task == "helpfulness":
            summary = torch.cat([summary, F.one_hot(stars - 1, STARS).to(summary.dtype)], dim=-1)
        return self.heads[task](summary)
