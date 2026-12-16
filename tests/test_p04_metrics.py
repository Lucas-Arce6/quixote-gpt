"""Tests de la vara: cuántas letras adivina un modelo y cuánto se sorprende."""

import math

import pytest
import torch

from minigpt.bigram import CountedBigram
from minigpt.metrics import Score, evaluate, uniform_score


def test_uniform_score():
    score = uniform_score(vocab_size=100, letters=500)
    assert score.accuracy == pytest.approx(0.01)
    assert score.loss == pytest.approx(math.log(100))
    assert score.letters == 500
    assert score.per_100 == 1


def test_per_100_rounds():
    assert Score(accuracy=0.3016, loss=2.3, letters=10).per_100 == 30
    assert Score(accuracy=0.186, loss=3.0, letters=10).per_100 == 19


@pytest.mark.parametrize(("batch_size", "block_size"), [(4, 7), (1, 1000), (64, 3), (3, 2000)])
def test_evaluate_counts_every_letter_once(batch_size, block_size):
    # "abcabc...": cada letra tiene una sola siguiente posible, así que un bigrama que contó bien
    # acierta todas... siempre que a cada letra se la juzgue por la que vino justo antes.
    data = torch.arange(1000) % 3
    model = CountedBigram.from_ids(data, vocab_size=3, smoothing=0.01)
    score = evaluate(model, data, batch_size=batch_size, block_size=block_size, device="cpu")
    assert score.letters == 999
    assert score.accuracy == 1.0


def test_evaluate_matches_hand_count():
    data = torch.arange(101) % 2  # "abab...a": 50 veces a→b y 50 veces b→a
    model = CountedBigram.from_ids(data, vocab_size=2, smoothing=1.0)
    score = evaluate(model, data, batch_size=3, block_size=7, device="cpu")
    # Contando, cada letra tiene una sola siguiente: (50 + 1) de (50 + 2) veces.
    assert score.accuracy == 1.0
    assert score.loss == pytest.approx(-math.log(51 / 52), rel=1e-5)  # float32
    assert score.letters == 100


def test_evaluate_restores_training_mode():
    data = torch.arange(50) % 3
    model = CountedBigram.from_ids(data, vocab_size=3, smoothing=1.0)
    model.train()
    evaluate(model, data, batch_size=2, block_size=8, device="cpu")
    assert model.training
