"""Tests de guardar y cargar un modelo con su ficha (en la CPU)."""

import pytest
import torch

from minigpt.books import fingerprint
from minigpt.config import GPTConfig
from minigpt.model import GPT
from minigpt.storage import (
    ModelFileError,
    book_split,
    load_model,
    load_model_and_book,
    save_model,
)
from minigpt.text import Vocab

TOY = GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=16, dropout=0.1)
VOCAB = Vocab.from_text("abc de la Mancha, ¿qué?")
CARD = {"book": "quijote-es", "best_step": 10, "val": {"loss": 1.5, "per_100": 55}}


def toy() -> GPT:
    torch.manual_seed(0)
    return GPT(VOCAB.size, TOY)


def bets(model: GPT) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return model(VOCAB.encode("de la Man")[None])


def test_round_trip_gives_the_same_bets(tmp_path):
    model = toy()
    path = save_model(tmp_path / "modelo.pt", model, VOCAB, CARD)
    loaded = load_model(path)
    assert loaded.vocab == VOCAB
    assert loaded.gpt_cfg == TOY
    assert loaded.card == CARD
    assert not loaded.model.training  # listo para escribir: en modo examen
    assert torch.equal(bets(loaded.model), bets(model))


def test_half_weighs_half_and_bets_almost_the_same(tmp_path):
    # Un poco más ancho que el de juguete: si no, lo que pesa es la etiqueta y no los números.
    torch.manual_seed(0)
    model = GPT(VOCAB.size, GPTConfig(n_layer=1, n_head=2, n_embd=64, block_size=16))
    full = save_model(tmp_path / "entero.pt", model, VOCAB, CARD)
    half = save_model(tmp_path / "medio.pt", model, VOCAB, CARD, half=True)
    assert half.stat().st_size < 0.6 * full.stat().st_size
    # Guardar en fp16 no toca el modelo que sigue en uso.
    assert next(model.parameters()).dtype == torch.float32
    loaded = load_model(half)
    assert next(loaded.model.parameters()).dtype == torch.float32  # se carga en fp32
    assert torch.allclose(bets(loaded.model), bets(model), atol=1e-2)


def test_save_keeps_the_mode(tmp_path):
    model = toy().train()
    save_model(tmp_path / "modelo.pt", model, VOCAB, CARD)
    assert model.training


def test_missing_file_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_gpt.py"):
        load_model(tmp_path / "no-esta.pt")


def test_other_file_explains(tmp_path):
    other = tmp_path / "otra-cosa.pt"
    torch.save({"weights": [1, 2, 3]}, other)
    with pytest.raises(ModelFileError, match="no es un modelo"):
        load_model(other)
    text = tmp_path / "texto.pt"
    text.write_text("hola", encoding="utf-8")
    with pytest.raises(ModelFileError, match="no es un modelo"):
        load_model(text)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="hace falta la GPU")
def test_saved_from_the_gpu_loads_on_the_cpu(tmp_path):
    model = toy().cuda()
    path = save_model(tmp_path / "modelo.pt", model, VOCAB, CARD, half=True)
    loaded = load_model(path)
    assert next(loaded.model.parameters()).device == torch.device("cpu")
    assert next(model.parameters()).device.type == "cuda"  # el original sigue en la GPU


def test_load_model_and_book_checks_the_fingerprint(tmp_path):
    books = tmp_path / "books"
    books.mkdir()
    text = "abc de la Mancha, ¿qué? " * 10
    (books / "quijote_es.txt").write_text(text, encoding="utf-8")
    card = {**CARD, "fingerprint": fingerprint(text)}
    path = save_model(tmp_path / "bien.pt", toy(), VOCAB, card)
    loaded, book = load_model_and_book(path, books)
    assert book == text and loaded.card["book"] == "quijote-es"

    path = save_model(tmp_path / "otro.pt", toy(), VOCAB, {**CARD, "fingerprint": "otra"})
    with pytest.raises(ModelFileError, match="huella"):
        load_model_and_book(path, books)
    path = save_model(tmp_path / "sin.pt", toy(), VOCAB, {"best_step": 1})
    with pytest.raises(ModelFileError, match="de qué libro"):
        load_model_and_book(path, books)


def test_load_model_and_book_checks_the_split(tmp_path):
    books = tmp_path / "books"
    books.mkdir()
    text = "abc de la Mancha, ¿qué? " * 10
    (books / "quijote_es.txt").write_text(text, encoding="utf-8")
    card = {**CARD, "fingerprint": fingerprint(text), "split": book_split(text)}
    load_model_and_book(save_model(tmp_path / "bien.pt", toy(), VOCAB, card), books)
    card["split"] = {**card["split"], "chunk": 7}
    with pytest.raises(ModelFileError, match="reparto"):
        load_model_and_book(save_model(tmp_path / "otro.pt", toy(), VOCAB, card), books)
