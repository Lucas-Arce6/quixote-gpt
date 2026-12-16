"""Tests de cómo escribe un modelo: una letra por vez, sorteando según sus apuestas."""

import pytest
import torch
from torch import nn

from minigpt.bigram import CountedBigram
from minigpt.sampling import generate


def uniform_bigram(vocab_size: int) -> CountedBigram:
    """Un bigrama que apuesta parejo a todas las letras (como si nunca hubiera leído nada)."""
    return CountedBigram.from_ids(torch.tensor([0]), vocab_size, smoothing=1.0)


def test_generate_length_and_vocab():
    out = generate(
        uniform_bigram(5),
        torch.tensor([0]),
        200,
        context=1,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.dtype == torch.long and out.shape == (200,)
    assert int(out.min()) >= 0 and int(out.max()) <= 4
    assert len(set(out.tolist())) == 5  # parejo: salen todas


def test_generate_same_seed_same_text():
    model = uniform_bigram(5)

    def write(seed):
        return generate(
            model,
            torch.tensor([1, 2]),
            50,
            context=1,
            generator=torch.Generator().manual_seed(seed),
        )

    assert torch.equal(write(3), write(3))
    assert not torch.equal(write(3), write(4))


@pytest.mark.parametrize("temperature", [0.0, -1.0])
def test_generate_bad_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        generate(
            uniform_bigram(3),
            torch.tensor([0]),
            5,
            context=1,
            temperature=temperature,
            generator=torch.Generator(),
        )


def test_low_temperature_picks_favorite():
    # Después de 0 casi siempre vino 1, después de 1 casi siempre 2, después de 2 casi siempre 0.
    ids = torch.tensor([0, 1, 2] * 30 + [0, 2, 1, 0])
    model = CountedBigram.from_ids(ids, vocab_size=3, smoothing=1.0)
    for seed in range(5):
        out = generate(
            model,
            torch.tensor([0]),
            9,
            context=1,
            temperature=1e-3,
            generator=torch.Generator().manual_seed(seed),
        )
        assert out.tolist() == [1, 2, 0] * 3


class SpyModel(nn.Module):
    """Un modelo que anota cuántas letras le mostraron cada vez y apuesta siempre parejo."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seen: list[int] = []
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, idx):
        self.seen.append(idx.shape[1])
        return torch.zeros(*idx.shape, self.vocab_size)


def test_generate_looks_back_only_context():
    spy = SpyModel(4)
    generate(spy, torch.tensor([0, 1, 2]), 10, context=4, generator=torch.Generator())
    assert spy.seen == [3, 4, 4, 4, 4, 4, 4, 4, 4, 4]


def test_generate_restores_training_mode():
    spy = SpyModel(4)
    spy.train()
    generate(spy, torch.tensor([0]), 2, context=1, generator=torch.Generator())
    assert spy.training
