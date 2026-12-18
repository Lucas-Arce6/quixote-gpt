"""Tests del examen final: las cuatro varas en el simulacro y en el examen (GPT de juguete)."""

import json

import pytest
import torch

import final_exam
from minigpt.books import fingerprint, load_book
from minigpt.config import GPTConfig
from minigpt.metrics import evaluate
from minigpt.model import GPT
from minigpt.storage import load_model, save_model
from minigpt.text import Vocab, split_three

TOY = GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=32, dropout=0)
NAMES = ["al azar", "la letra más común", "bigrama contado", "GPT (paso 7)"]


@pytest.fixture
def books_dir(tmp_path):
    folder = tmp_path / "books"
    folder.mkdir()
    (folder / "quijote_es.txt").write_text("En un lugar de la Mancha, dijo. " * 1300, "utf-8")
    (folder / "quixote_en.txt").write_text("In a village of La Mancha, he said. " * 1200, "utf-8")
    return folder


def save_toy(folder, books_dir, key, **card):
    text = load_book(key, books_dir)
    vocab = Vocab.from_text(text)
    torch.manual_seed(0)
    card = {"book": key, "fingerprint": fingerprint(text), "best_step": 7, **card}
    return save_model(folder / f"{key}.pt", GPT(vocab.size, TOY), vocab, card)


@pytest.fixture
def models_dir(tmp_path, books_dir):
    folder = tmp_path / "models"
    for key in ("quixote-en", "quijote-es"):
        save_toy(folder, books_dir, key)
    return folder


def run(books_dir, models_dir, *extra):
    args = ["--books-dir", str(books_dir), "--models-dir", str(models_dir), "--out", "examen"]
    return final_exam.main([*args, "--device", "cpu", *extra])


def test_exam_book_scores_the_four_models_on_both_piles(books_dir, models_dir):
    result = final_exam.exam_book(models_dir / "quijote-es.pt", books_dir, torch.device("cpu"))
    assert list(result.rows) == NAMES
    text = load_book("quijote-es", books_dir)
    loaded = load_model(models_dir / "quijote-es.pt")
    splits = split_three(loaded.vocab.encode(text))
    val, test = result.rows["GPT (paso 7)"]
    assert val == evaluate(loaded.model, splits.val, 64, 32, "cpu")
    assert test == evaluate(loaded.model, splits.test, 64, 32, "cpu")
    assert test.letters == len(splits.test) - 1  # todo el examen, cada letra una vez
    random_val, random_test = result.rows["al azar"]
    assert random_val.loss == random_test.loss  # el azar no depende del texto


def test_writes_the_table_for_both_books(books_dir, models_dir, capsys):
    assert run(books_dir, models_dir) == 0
    out = capsys.readouterr().out
    assert "Don Quixote (inglés)" in out and "Don Quijote (castellano)" in out
    assert "examen final" in out
    summary = (books_dir.parent / "examen" / "resumen.md").read_text(encoding="utf-8")
    assert summary.count("| GPT (paso 7) |") == 2
    saved = json.loads((books_dir.parent / "examen" / "examen.json").read_text("utf-8"))
    assert set(saved) == {"quixote-en", "quijote-es"}
    assert set(saved["quijote-es"]["GPT (paso 7)"]) == {"val", "test"}


def test_a_model_from_another_book_version_is_refused(books_dir, tmp_path):
    save_toy(tmp_path / "otros", books_dir, "quijote-es", fingerprint="otra")
    with pytest.raises(SystemExit, match="huella"):
        run(books_dir, tmp_path / "otros", "--book", "quijote-es")


def test_missing_model_says_how(books_dir, tmp_path):
    with pytest.raises(SystemExit, match="--models-dir"):
        run(books_dir, tmp_path / "vacio")


def test_the_row_says_when_the_model_is_the_last_one(books_dir, tmp_path):
    save_toy(tmp_path / "otros", books_dir, "quijote-es", kept="last")
    result = final_exam.exam_book(
        tmp_path / "otros" / "quijote-es.pt", books_dir, torch.device("cpu")
    )
    assert "GPT (el último, paso 7)" in result.rows
