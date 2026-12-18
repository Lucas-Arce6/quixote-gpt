"""Tests de letras a números, las tres pilas y las tandas."""

import pytest
import torch

from minigpt.text import (
    SPLIT_CHUNK,
    SPLIT_EVERY,
    Vocab,
    get_batch,
    split_chunk,
    split_stretches,
    split_three,
    study_sample,
)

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


def test_split_chunk_shrinks_for_a_short_book():
    """El Martín Fierro (unas 188.000 letras) no llega a 20 bloques de 10.000: el bloque se achica."""
    assert split_chunk(2_066_108) == SPLIT_CHUNK  # un Quijote: igual que siempre
    assert split_chunk(188_000) == 1_880  # cinco vueltas de 20 bloques
    splits = split_three(torch.arange(188_000))
    for part in (splits.val, splits.test):
        assert 0.04 * 188_000 < len(part) < 0.06 * 188_000


def test_split_of_a_quixote_is_unchanged():
    ids = torch.arange(2_066_108)
    assert torch.equal(split_three(ids).val, split_three(ids, chunk=SPLIT_CHUNK).val)


def test_study_sample_spreads_over_the_book():
    """Un pedazo fijo del estudio, repartido en pedazos seguidos a lo largo de todo el libro."""
    data = torch.arange(100_000)
    sample = study_sample(data, 5_000, pieces=10)
    assert len(sample) == 5_000
    assert torch.equal(study_sample(data, 5_000, pieces=10), sample)  # siempre el mismo
    assert sample[0] == 0 and sample[-1] > 90_000  # del principio y del final
    pieces = sample.split(500)
    assert all(torch.equal(p, torch.arange(p[0], p[0] + 500)) for p in pieces)  # seguidos
    assert torch.equal(study_sample(data, 200_000), data)  # si pide más de lo que hay, todo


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


def test_stretches_never_glue_text_that_is_apart_in_the_book():
    ids = torch.arange(1000)
    train, val, test = split_stretches(ids, chunk=10, every=20)
    # Cada tramo es texto seguido del libro: 18 bloques de estudio juntos, y los otros sueltos.
    for stretch in [*train, *val, *test]:
        assert torch.equal(stretch, torch.arange(int(stretch[0]), int(stretch[0]) + len(stretch)))
    assert [len(s) for s in train] == [180] * 5 and [len(s) for s in test] == [10] * 5
    splits = split_three(ids, chunk=10, every=20)
    for stretches, pile in zip((train, val, test), (splits.train, splits.val, splits.test)):
        assert torch.equal(torch.cat(stretches), pile)  # las pilas son los tramos pegados
