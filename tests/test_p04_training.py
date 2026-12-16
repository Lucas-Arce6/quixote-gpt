"""Tests del bigrama que aprende corrigiendo y del lazo de entrenamiento (en la CPU)."""

import math
from dataclasses import replace

import pytest
from torch import nn

from minigpt.bigram import CountedBigram, LearnedBigram
from minigpt.config import TrainConfig
from minigpt.metrics import evaluate
from minigpt.text import Vocab, split_three
from minigpt.training import EvalPoint, train

# Unas 3.000 letras de Quijote: alcanza para aprender las parejas sin tardar.
SMALL_TEXT = (
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que "
    "vivía un hidalgo de los de lanza en astillero, adarga antigua, rocín flaco y galgo "
    "corredor. "
) * 18
FAST = TrainConfig(steps=300, batch_size=16, lr=0.1, eval_every=50, device="cpu")
BLOCK = 32  # el largo de los pedazos


@pytest.fixture
def small():
    vocab = Vocab.from_text(SMALL_TEXT)
    return vocab, split_three(vocab.encode(SMALL_TEXT), chunk=50)


def test_learned_starts_at_random_guess(small):
    vocab, splits = small
    model = LearnedBigram(vocab.size)
    score = evaluate(model, splits.val, batch_size=8, block_size=32, device="cpu")
    assert score.loss == pytest.approx(math.log(vocab.size), rel=1e-6)
    assert model.probs.shape == (vocab.size, vocab.size)


def test_learned_reaches_counted(small):
    vocab, splits = small
    model = LearnedBigram(vocab.size)
    train(model, splits, FAST, block_size=BLOCK)
    learned = evaluate(model, splits.train, batch_size=64, block_size=32, device="cpu")
    counted_model = CountedBigram.from_ids(splits.train, vocab.size, smoothing=1e-3)
    counted = evaluate(counted_model, splits.train, batch_size=64, block_size=32, device="cpu")
    # Contar es lo mejor que puede hacer un bigrama con el estudio: aprender llega casi ahí.
    assert learned.loss < counted.loss + 0.02
    assert learned.loss > counted.loss - 0.001


def test_train_history_steps(small):
    vocab, splits = small
    seen = []
    history = train(
        LearnedBigram(vocab.size),
        splits,
        replace(FAST, steps=120),
        block_size=BLOCK,
        on_eval=seen.append,
    )
    assert [point.step for point in history] == [0, 50, 100, 120]
    assert seen == history
    assert history[0].train_loss is None
    assert all(point.train_loss is not None for point in history[1:])
    assert all(isinstance(point, EvalPoint) for point in history)
    assert history[-1].val.loss < history[0].val.loss  # aprendió algo
    assert history[-1].seconds >= history[0].seconds >= 0


def test_same_seed_same_history(small):
    vocab, splits = small
    cfg = replace(FAST, steps=60)
    first = train(LearnedBigram(vocab.size), splits, cfg, block_size=BLOCK)
    again = train(LearnedBigram(vocab.size), splits, cfg, block_size=BLOCK)
    other = train(LearnedBigram(vocab.size), splits, replace(cfg, seed=1), block_size=BLOCK)
    assert [p.val.loss for p in first] == [p.val.loss for p in again]
    assert [p.train_loss for p in first] == [p.train_loss for p in again]
    assert [p.train_loss for p in first] != [p.train_loss for p in other]


class DroppyBigram(LearnedBigram):
    """El bigrama que aprende, con dropout: en cada tanda tapa al azar la mitad de sus apuestas."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__(vocab_size)
        self.drop = nn.Dropout(0.5)

    def forward(self, idx):
        return self.drop(super().forward(idx))


def test_same_seed_same_history_with_dropout(small):
    """La semilla fija también lo que se sortea adentro del modelo (el GPT de la etapa 2 lo usa)."""
    vocab, splits = small
    cfg = replace(FAST, steps=30, eval_every=10)
    first = train(DroppyBigram(vocab.size), splits, cfg, block_size=BLOCK)
    again = train(DroppyBigram(vocab.size), splits, cfg, block_size=BLOCK)
    assert [p.train_loss for p in first] == [p.train_loss for p in again]
