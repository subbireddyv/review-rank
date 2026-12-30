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

        width = config.LSTM_HIDDEN_SIZE * (2 if config.LSTM_BIDIRECTIONAL else 1)
        # One module per layer. The dropout built into nn.LSTM makes Python crash on exit after it has
        # run on an NVIDIA card under Windows.
        self.lstm = nn.ModuleList(
            nn.LSTM(self.bert.config.hidden_size if layer == 0 else width, config.LSTM_HIDDEN_SIZE,
                    batch_first=True, bidirectional=config.LSTM_BIDIRECTIONAL)
            for layer in range(config.LSTM_NUM_LAYERS)
        )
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

    def read(self, words):
        for i, layer in enumerate(self.lstm):
            words = layer(self.dropout(words) if i else words)[0]
        return words

    def forward(self, input_ids, attention_mask):
        words = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.variant == "cls":
            summary = self.read(words[:, :1, :])[:, -1, :]
            hidden = F.relu(self.fc1(self.dropout(self.norm(summary))))
            return self.fc2(self.dropout(hidden))

        states = self.read(words)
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
