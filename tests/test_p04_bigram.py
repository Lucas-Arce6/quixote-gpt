"""Tests de los modelos que cuentan: la letra más común y el bigrama contado."""

import pytest
import torch

from minigpt.bigram import CountedBigram, Unigram, count_pairs, pair_shares


def test_count_pairs():
    ids = torch.tensor([0, 1, 1, 2, 0])
    counts = count_pairs(ids, vocab_size=3)
    assert counts.tolist() == [
        [0, 1, 0],  # después de la 0 vino una vez la 1
        [0, 1, 1],  # después de la 1 vino la 1 y la 2
        [1, 0, 0],  # después de la 2 vino la 0
    ]


def test_counted_bigram_rows_sum_to_one():
    ids = torch.randint(5, (500,), generator=torch.Generator().manual_seed(0))
    model = CountedBigram.from_ids(ids, vocab_size=5, smoothing=1.0)
    assert model.probs.shape == (5, 5)
    assert torch.allclose(model.probs.sum(dim=1), torch.ones(5))


def test_counted_bigram_looks_only_at_last_letter():
    ids = torch.tensor([0, 1, 0, 1, 0, 2])
    model = CountedBigram.from_ids(ids, vocab_size=3, smoothing=1.0)
    out = model(torch.tensor([[2, 0], [1, 0]]))
    assert out.shape == (2, 2, 3)
    assert torch.equal(out[0, 1], out[1, 1])  # las dos terminan en 0: misma apuesta
    assert torch.allclose(out[0, 1].exp(), model.probs[0])


def test_counted_bigram_never_nan():
    # La letra 2 aparece solo al final: nunca vino nada después de ella.
    ids = torch.tensor([0, 1, 0, 1, 2])
    model = CountedBigram.from_ids(ids, vocab_size=3, smoothing=1.0)
    assert not torch.isnan(model.probs).any()
    assert torch.allclose(model.probs[2], torch.full((3,), 1 / 3))
    assert not torch.isnan(model(torch.tensor([[2]]))).any()


def test_unigram_ignores_context():
    ids = torch.tensor([0, 0, 0, 1])
    model = Unigram.from_ids(ids, vocab_size=3, smoothing=1.0)
    out = model(torch.tensor([[0, 1, 2], [2, 2, 2]]))
    assert out.shape == (2, 3, 3)
    expected = torch.tensor([4 / 7, 2 / 7, 1 / 7])  # (3+1, 1+1, 0+1) de 7
    for row in out.reshape(-1, 3):
        assert torch.allclose(row.exp(), expected)


@pytest.mark.parametrize("kind", [Unigram, CountedBigram])
@pytest.mark.parametrize("smoothing", [0.0, -1.0])
def test_smoothing_must_be_positive(kind, smoothing):
    with pytest.raises(ValueError, match="smoothing"):
        kind.from_ids(torch.tensor([0, 1]), vocab_size=2, smoothing=smoothing)


def test_pair_shares_are_what_came_after():
    """Lo que dibuja la planilla: de lo que vino después de cada letra, qué parte fue cada una.

    Sin suavizar: la vara usa el bigrama suavizado, pero el dibujo muestra el libro tal cual.
    """
    shares = pair_shares(torch.tensor([0, 1, 0, 1, 0, 2]), 3)
    assert shares[0].tolist() == pytest.approx([0, 2 / 3, 1 / 3])
    assert shares[1].tolist() == [1.0, 0.0, 0.0]
    assert torch.isnan(shares[2]).all()  # la "2" nunca tuvo siguiente: su fila queda en blanco
