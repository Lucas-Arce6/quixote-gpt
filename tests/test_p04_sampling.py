"""Tests de cómo escribe un modelo: una letra por vez, sorteando según sus apuestas."""

import pytest
import torch
from torch import nn

from minigpt.bigram import CountedBigram
from minigpt.sampling import chances, generate, letter_chances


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


# --- Etapa 4: la temperatura y top_k, mirando las chances después del sorteo ---


def test_chances_temperature_one_is_softmax():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    assert torch.allclose(chances(logits), torch.softmax(logits, dim=-1))


def test_chances_low_temperature_sharpens_high_flattens():
    logits = torch.tensor([2.0, 1.0, 0.0])
    favorite = {t: chances(logits, temperature=t)[0].item() for t in (0.5, 1.0, 2.0)}
    assert favorite[0.5] > favorite[1.0] > favorite[2.0] > 1 / 3


def test_chances_top_k_keeps_only_the_best():
    logits = torch.tensor([0.5, 3.0, -1.0, 2.0, 1.0])
    out = chances(logits, top_k=2)
    assert out[[0, 2, 4]].tolist() == [0.0, 0.0, 0.0]  # las que no están entre las 2 mejores
    assert torch.allclose(out[[1, 3]], torch.softmax(torch.tensor([3.0, 2.0]), dim=-1))
    assert torch.allclose(out.sum(), torch.tensor(1.0))


def test_chances_top_k_one_is_always_the_favorite():
    logits = torch.tensor([0.5, 3.0, -1.0])
    assert chances(logits, temperature=5.0, top_k=1).tolist() == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("top_k", [0, 3, 50])
def test_chances_top_k_zero_or_too_big_keeps_all(top_k):
    logits = torch.tensor([0.5, 3.0, -1.0])
    assert torch.allclose(chances(logits, top_k=top_k), torch.softmax(logits, dim=-1))


def test_chances_works_on_a_batch_of_rows():
    logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    out = chances(logits, top_k=1)
    assert out.tolist() == [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]


@pytest.mark.parametrize("top_k", [-1, 1.5])
def test_chances_bad_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        chances(torch.tensor([1.0, 2.0]), top_k=top_k)


def test_letter_chances_of_a_counted_bigram():
    ids = torch.tensor([0, 1, 2] * 30)
    model = CountedBigram.from_ids(ids, vocab_size=3, smoothing=1.0)
    out = letter_chances(model, torch.tensor([2, 0]), context=1)
    assert out.shape == (3,)
    assert torch.allclose(out, model.probs[0])  # mira solo la última letra (0)
    assert int(out.argmax()) == 1


def test_letter_chances_looks_back_only_context():
    spy = SpyModel(4)
    letter_chances(spy, torch.tensor([0, 1, 2, 3, 0, 1]), context=4)
    assert spy.seen == [4]


def test_generate_top_k_one_never_leaves_the_favorite():
    # Después de cada letra hay una favorita clara: con top_k=1 sale siempre, aunque el dado esté
    # muy caliente.
    ids = torch.tensor([0, 1, 2] * 30 + [0, 2, 1, 0])
    model = CountedBigram.from_ids(ids, vocab_size=3, smoothing=1.0)
    out = generate(
        model,
        torch.tensor([0]),
        9,
        context=1,
        temperature=10.0,
        top_k=1,
        generator=torch.Generator().manual_seed(0),
    )
    assert out.tolist() == [1, 2, 0] * 3


def test_generate_top_k_only_draws_among_the_best():
    model = uniform_bigram(6)  # todas parejas: el empate se rompe igual, siempre k letras
    out = generate(
        model,
        torch.tensor([0]),
        300,
        context=1,
        top_k=2,
        generator=torch.Generator().manual_seed(0),
    )
    assert len(set(out.tolist())) == 2
