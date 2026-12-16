"""Tests de letras a números, las tres pilas y las tandas."""

import pytest
import torch

from minigpt.text import SPLIT_CHUNK, SPLIT_EVERY, Vocab, get_batch, split_three

QUIJOTE = "¿Qué?—dijo Sancho. En un lugar de la Mancha, de cuyo nombre no quiero acordarme."


def test_encode_decode_round_trip():
    vocab = Vocab.from_text(QUIJOTE)
    ids = vocab.encode("¿Qué?—dijo Sancho")
    assert ids.dtype == torch.long and ids.dim() == 1
    assert len(ids) == len("¿Qué?—dijo Sancho")
    assert vocab.decode(ids) == "¿Qué?—dijo Sancho"
    assert vocab.decode(ids.tolist()) == "¿Qué?—dijo Sancho"


def test_vocab_is_sorted_and_unique():
    vocab = Vocab.from_text("banana ñandú")
    assert vocab.chars == " abdnñú"
    assert vocab.size == 7
    assert vocab.encode("a").item() == 1  # el espacio es el 0, la "a" el 1


def test_encode_unknown_letter_names_it():
    vocab = Vocab.from_text(QUIJOTE)
    with pytest.raises(ValueError) as err:
        vocab.encode("Sancho ж ж 😀")
    message = str(err.value)
    assert '"ж"' in message and '"😀"' in message
    assert message.count("ж") == 1  # cada letra nombrada una sola vez


def test_splits_cover_the_book_without_overlap():
    ids = torch.arange(1000)
    splits = split_three(ids, chunk=10, every=20)
    together = torch.cat([splits.train, splits.val, splits.test])
    assert len(together) == 1000
    assert torch.equal(together.sort().values, ids)
    # Cada pila conserva el orden del libro.
    for part in (splits.train, splits.val, splits.test):
        assert torch.equal(part, part.sort().values)
    # El simulacro y el examen salen de todo el libro, no solo del final.
    assert splits.val[0] == 180 and splits.test[0] == 190
    assert splits.val[-1] == 989 and splits.test[-1] == 999


def test_split_proportions():
    ids = torch.zeros(2_055_000, dtype=torch.long)
    splits = split_three(ids)
    total = len(ids)
    assert abs(len(splits.train) - 0.90 * total) <= SPLIT_CHUNK
    assert abs(len(splits.val) - 0.05 * total) <= SPLIT_CHUNK
    assert abs(len(splits.test) - 0.05 * total) <= SPLIT_CHUNK
    assert (SPLIT_CHUNK, SPLIT_EVERY) == (10_000, 20)


def test_short_text_refuses_split():
    with pytest.raises(ValueError, match="muy corto"):
        split_three(torch.arange(15), chunk=10, every=20)


def test_batch_targets_are_next_letter():
    data = torch.arange(100)
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(data, batch_size=8, block_size=16, generator=generator)
    assert x.shape == y.shape == (8, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y, x + 1)  # en arange, "la letra que sigue" es el número que sigue
    assert int(y.max()) <= 99


def test_batch_same_seed_same_batch():
    data = torch.arange(1000)
    first = get_batch(data, 4, 8, torch.Generator().manual_seed(7))
    again = get_batch(data, 4, 8, torch.Generator().manual_seed(7))
    other = get_batch(data, 4, 8, torch.Generator().manual_seed(8))
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    assert not torch.equal(first[0], other[0])


def test_batch_uses_the_whole_text():
    data = torch.arange(20)
    x, y = get_batch(data, batch_size=500, block_size=4, generator=torch.Generator())
    assert int(x.min()) == 0 and int(y.max()) == 19


def test_batch_needs_enough_text():
    with pytest.raises(ValueError, match="block_size"):
        get_batch(torch.arange(16), 2, 16, torch.Generator())
