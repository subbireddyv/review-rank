"""The first version of the classifier: a frozen BERT followed by an LSTM."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

import config


class BertLSTM(nn.Module):
    """`cls` gives the LSTM one summary vector per review, `token` gives it every word piece."""

    def __init__(self, variant="cls", model_name=None):
        super().__init__()
        if variant not in ("cls", "token"):
            raise ValueError(f"Unknown variant '{variant}'. Choose 'cls' or 'token'.")
        self.variant = variant
        self.bert = AutoModel.from_pretrained(model_name or config.BERT_MODEL_NAME)
        if config.FREEZE_BERT:
            self.bert.requires_grad_(False)

        self.lstm = nn.LSTM(
            input_size=self.bert.config.hidden_size,
            hidden_size=config.LSTM_HIDDEN_SIZE,
            num_layers=config.LSTM_NUM_LAYERS,
            batch_first=True,
            bidirectional=config.LSTM_BIDIRECTIONAL,
            dropout=config.LSTM_DROPOUT,
        )
        width = config.LSTM_HIDDEN_SIZE * (2 if config.LSTM_BIDIRECTIONAL else 1)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.LSTM_DROPOUT)
        if variant == "cls":
            self.fc1 = nn.Linear(width, 128)
            self.fc2 = nn.Linear(128, config.NUM_CLASSES)
            for layer in (self.fc1, self.fc2):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        else:
            self.attention = nn.Linear(width, 1)
            self.fc = nn.Linear(width, config.NUM_CLASSES)

    def forward(self, input_ids, attention_mask):
        words = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.variant == "cls":
            summary = self.lstm(words[:, :1, :])[0][:, -1, :]
            hidden = F.relu(self.fc1(self.dropout(self.norm(summary))))
            return self.fc2(self.dropout(hidden))

        states = self.lstm(words)[0]
        weights = self.attention(states).squeeze(-1).masked_fill(attention_mask == 0, float("-inf"))
        summary = (states * F.softmax(weights, dim=-1).unsqueeze(-1)).sum(dim=1)
        return self.fc(self.dropout(self.norm(summary)))


def trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict(model, loader, device):
    """Return class probabilities and labels for every review in the loader."""
    model.eval()
    probabilities, labels = [], []
    for batch in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        probabilities.append(F.softmax(logits.float(), dim=-1).cpu())
        labels.append(batch["label"])
    return torch.cat(probabilities).numpy(), torch.cat(labels).numpy()
