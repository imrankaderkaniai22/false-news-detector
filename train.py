"""Train the CNN on the WELFake dataset.

python train.py path/to/WELFake_Dataset.csv
Dataset: https://zenodo.org/records/4561253 (CC BY 4.0)
"""
import json
import random
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from newscheck.model import FOLDER, TextCNN
from newscheck.text import MAX_WORDS, encode, words

VOCABULARY = 20_000
EPOCHS = 8
BATCH = 128
SEED = 7


def load(path):
    data = pd.read_csv(path)[["title", "text", "label"]].fillna("")
    print("rows in file:", len(data))
    reuters = data["text"].str.contains("(Reuters)", regex=False)
    print("label counts of Reuters articles:", data[reuters]["label"].value_counts().to_dict())
    data["title_words"] = data["title"].map(words)
    data["body_words"] = data["text"].map(words)
    data = data[data["body_words"].map(len) >= 30].copy()
    # Drop repeats, so no article is in both the training and the test part.
    data["title_key"] = data["title_words"].map(" ".join)
    data["body_key"] = data["body_words"].map(lambda w: " ".join(w[:60]))
    data = data.drop_duplicates("body_key")
    data = data[(data["title_key"] == "") | ~data["title_key"].duplicated()]
    print("rows after cleaning:", len(data), data["label"].value_counts().to_dict())
    return data.sample(frac=1, random_state=SEED).reset_index(drop=True)


def crop(word_list, rng):
    """Sometimes train on a short piece, because people paste short pieces."""
    if rng.random() < 0.5 or len(word_list) < 40:
        return word_list
    size = rng.randint(20, min(MAX_WORDS, len(word_list)))
    start = rng.randint(0, len(word_list) - size)
    return word_list[start:start + size]


def scores(model, rows, vocabulary):
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(rows), 512):
            out.append(torch.sigmoid(model(torch.tensor([encode(r, vocabulary) for r in rows[i:i + 512]]))))
    return torch.cat(out).numpy()


def report(score, truth):
    guess = score >= 0.5
    fake, real = truth == 1, truth == 0
    return {
        "accuracy": round(float((guess == fake).mean()), 4),
        "fake_found": round(float(guess[fake].mean()), 4),
        "real_wrongly_flagged": round(float(guess[real].mean()), 4),
        "articles": int(len(truth)),
    }


def main(path):
    random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    data = load(path)
    full = [t + b for t, b in zip(data["title_words"], data["body_words"])]
    labels = data["label"].to_numpy()  # in this file 1 = fake, 0 = real
    a, b = int(len(data) * 0.8), int(len(data) * 0.9)

    counts = Counter(w for row in full[:a] for w in row)
    vocabulary = {w: i + 2 for i, (w, _) in enumerate(counts.most_common(VOCABULARY))}
    model = TextCNN(len(vocabulary) + 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_of = nn.BCEWithLogitsLoss()

    best, best_state = 0.0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order, started, total = rng.sample(range(a), a), time.time(), 0.0
        for i in range(0, a, BATCH):
            pick = order[i:i + BATCH]
            ids = torch.tensor([encode(crop(full[j], rng), vocabulary) for j in pick])
            loss = loss_of(model(ids), torch.tensor(labels[pick], dtype=torch.float32))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(pick)
        check = report(scores(model, full[a:b], vocabulary), labels[a:b])
        print(f"epoch {epoch}: loss {total / a:.3f}, validation {check}, {time.time() - started:.0f}s", flush=True)
        if check["accuracy"] > best:
            best = check["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # The test part is used once, here, after the best epoch has been chosen.
    truth = labels[b:]
    titles = [(t, y) for t, y in zip(data["title_words"][b:], truth) if len(t) >= 8]
    result = {
        "full_article": report(scores(model, full[b:], vocabulary), truth),
        "headline_only": report(scores(model, [t for t, _ in titles], vocabulary), np.array([y for _, y in titles])),
        "trained_on": a,
    }
    print(json.dumps(result, indent=2))
    FOLDER.mkdir(exist_ok=True)
    torch.save(best_state, FOLDER / "model.pt")
    (FOLDER / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")
    (FOLDER / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
