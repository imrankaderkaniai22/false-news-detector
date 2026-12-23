"""A small convolutional neural network (CNN) that reads text."""
import json
from pathlib import Path

import torch
from torch import nn

from .text import MAX_WORDS, encode, words

FOLDER = Path(__file__).resolve().parent.parent / "model"
MIN_WORDS = 8


class TextCNN(nn.Module):
    """Slides filters over 3, 4 and 5 words at a time and keeps the strongest signals."""

    def __init__(self, vocabulary_size, embedding=64, filters=64, widths=(3, 4, 5)):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(embedding, filters, w) for w in widths)
        self.word_dropout = nn.Dropout(0.2)
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Linear(filters * len(widths), 1)

    def forward(self, ids):
        x = self.word_dropout(self.embedding(ids)).transpose(1, 2)
        strongest = [torch.relu(conv(x)).amax(dim=2) for conv in self.filters]
        return self.output(self.dropout(torch.cat(strongest, dim=1))).squeeze(1)


class NewsChecker:
    def __init__(self, folder=FOLDER):
        self.vocabulary = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
        self.model = TextCNN(len(self.vocabulary) + 2)
        self.model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
        self.model.eval()

    def fake_score(self, text):
        """0 = written like the real news in the data, 1 = like the fake news.

        Returns None if there is too little text to judge.
        """
        found = words(text)
        known = sum(w in self.vocabulary for w in found[:MAX_WORDS])
        if known < MIN_WORDS or known < len(found[:MAX_WORDS]) / 2:
            return None
        with torch.inference_mode():
            return torch.sigmoid(self.model(torch.tensor([encode(found, self.vocabulary)]))).item()
