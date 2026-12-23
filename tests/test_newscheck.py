import json

import torch

from newscheck.model import FOLDER, NewsChecker, TextCNN
from newscheck.text import MAX_WORDS, PAD, UNKNOWN, encode, words


def test_source_names_are_removed():
    assert words("WASHINGTON (Reuters) - The senate voted on Monday") == ["the", "senate", "voted", "on", "monday"]
    assert words("Read more: https://example.com/a @someone Senate votes [VIDEO]") == ["senate", "votes"]


def test_quotes_do_not_matter():
    assert words("Obama's plan") == words("Obama\u2019s plan") == words("Obama s plan")


def test_encode_has_fixed_length():
    ids = encode(["a", "b", "zzz"], {"a": 2, "b": 3})
    assert ids[:4] == [2, 3, UNKNOWN, PAD] and len(ids) == MAX_WORDS
    assert len(encode(["a"] * 999, {"a": 2})) == MAX_WORDS


def test_model_gives_one_score_per_article():
    assert TextCNN(50)(torch.zeros((3, MAX_WORDS), dtype=torch.long)).shape == (3,)


def test_too_little_text_gives_no_score():
    check = NewsChecker()
    for text in ("", "Hello", "!!! 123 456", "இது ஒரு செய்தி " * 20, "xqzt wvvk " * 40):
        assert check.fake_score(text) is None


def test_score_is_steady_and_in_range():
    check = NewsChecker()
    text = "The committee said on Tuesday that it would vote on the budget bill next week, according to two officials."
    assert 0 <= check.fake_score(text) <= 1
    assert check.fake_score(text) == check.fake_score(text)


def test_saved_results_are_complete():
    saved = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))
    for part in ("full_article", "headline_only"):
        assert 0 < saved[part]["accuracy"] <= 1 and saved[part]["articles"] > 1000
