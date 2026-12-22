"""Tests de los cuadernos de apuntes: contestan lo mismo que releer todo, leyendo mucho menos."""

import random
import threading

import pytest
import torch

from minigpt.config import GPTConfig
from minigpt.model import GPT
from minigpt.notebooks import THINKING, Notebooks

TOY = GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
VOCAB = 12


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(VOCAB, TOY).eval()


@pytest.fixture
def read(model):
    """Cuántas letras leyó el modelo en cada pasada."""
    lengths = []
    hook = model.register_forward_hook(lambda _, args, __: lengths.append(args[0].shape[1]))
    yield lengths
    hook.remove()


def from_scratch(model, ids):
    """Lo mismo, releyendo todo."""
    with torch.no_grad():
        logits, maps = model(torch.tensor([ids]), return_attention=True)
    return logits[0, -1], maps[0, :, :, -1]


def assert_same_answer(answer, expected):
    for mine, real in zip(answer, expected):
        assert mine.shape == real.shape
        assert torch.allclose(mine, real, atol=1e-5)


def test_the_answer_does_not_change(model):
    notebooks = Notebooks(model, keep=2)
    dice = random.Random(0)
    ids = (3, 1, 4)
    for _ in range(60):
        move = dice.random()
        if move < 0.6:  # agrega letras
            ids += tuple(dice.randrange(VOCAB) for _ in range(dice.randint(1, 4)))
        elif move < 0.8:  # borra algunas
            ids = ids[: max(1, len(ids) - dice.randint(1, 6))]
        else:  # empieza otra cosa
            ids = tuple(dice.randrange(VOCAB) for _ in range(dice.randint(1, 9)))
        ids = ids[: TOY.block_size]
        assert_same_answer(notebooks.read(ids), from_scratch(model, ids))


def test_adding_letters_reads_only_the_new_ones(model, read):
    notebooks = Notebooks(model, keep=1)
    notebooks.read((1, 2, 3, 4, 5))
    notebooks.read((1, 2, 3, 4, 5, 6))
    notebooks.read((1, 2, 3, 4, 5, 6, 7, 8))
    assert read == [5, 1, 2]


def test_deleting_letters_keeps_what_is_still_there(model, read):
    notebooks = Notebooks(model, keep=2)
    notebooks.read((1, 2, 3, 4, 5, 6))
    notebooks.read((1, 2, 3))  # las apuestas de la última letra no están en los apuntes: se lee
    assert read == [6, 1]


def test_two_visitors_who_start_the_same_do_not_step_on_each_other(model, read):
    notebooks = Notebooks(model, keep=2)
    start = (1, 2, 3, 4)
    notebooks.read(start)
    answers = []
    for length in range(1, 6):  # escriben a la vez, cada uno su texto
        for ids in (start + (5,) * length, start + (6,) * length):
            answers.append((ids, notebooks.read(ids)))
    assert read == [4] + [1] * 10  # ninguno hizo releer al otro
    for ids, answer in answers:
        assert_same_answer(answer, from_scratch(model, ids))


def test_only_keeps_the_last_ones(model):
    notebooks = Notebooks(model, keep=3)
    for first in range(8):
        notebooks.read((first, 1, 2))
    assert [book.ids[0] for book in notebooks._shelf] == [5, 6, 7]


def test_a_failed_reading_is_not_kept(model):
    notebooks = Notebooks(model, keep=2)
    notebooks.read((1, 2, 3))
    with pytest.raises(ValueError, match="block_size"):
        notebooks.read((1, 2, 3) + (4,) * TOY.block_size)
    assert_same_answer(notebooks.read((1, 2, 3, 5)), from_scratch(model, (1, 2, 3, 5)))


def test_many_readers_at_once_get_their_own_answer(model):
    notebooks = Notebooks(model, keep=2)
    errors = []

    def visitor(seed):
        dice = random.Random(seed)
        ids = (1, 2, 3)  # todos arrancan con la misma frase
        try:
            for _ in range(25):
                ids += (dice.randrange(VOCAB),)
                assert_same_answer(notebooks.read(ids), from_scratch(model, ids))
        except BaseException as error:  # noqa: BLE001 (en un hilo, pytest no se enteraría)
            errors.append(error)

    threads = [threading.Thread(target=visitor, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert len(notebooks._shelf) <= 2


def test_only_one_reads_at_a_time(model):
    # Con la décima de procesador del servidor gratis, dos lecturas a la vez se estorban: van en fila.
    books = Notebooks(model, keep=2)
    done = threading.Event()
    with THINKING:  # alguien está pensando
        reader = threading.Thread(target=lambda: (books.read((1, 2, 3)), done.set()))
        reader.start()
        assert not done.wait(0.3)  # espera su turno
    assert done.wait(5)  # y lee apenas se libera
    reader.join()
