"""Tests del programa de la atención (con dos libros de mentira y un GPT de juguete, en la CPU)."""

import io
import re
import sys

import pytest
import torch

import attention_demo

TOY = ["n_layer=1", "n_head=2", "n_embd=16", "block_size=32", "dropout=0"]
QUICK = ["--set", "steps=6", "batch_size=4", "eval_every=3", "device=cpu", *TOY]


@pytest.fixture
def books_dir(tmp_path):
    """Dos libros de mentira de unas 220.000 letras, con las letras de las frases de fábrica."""
    folder = tmp_path / "books"
    folder.mkdir()
    en = "Don Quixote rode out, and said Don Quixote to Sancho Panza quietly. " * 3300
    es = "Don Quijote salió, y dijo don Quijote a Sancho Panza callado ж 😀. " * 3400
    (folder / "quixote_en.txt").write_text(en, encoding="utf-8")
    (folder / "quijote_es.txt").write_text(es, encoding="utf-8")
    return folder


def run(books_dir, *extra):
    return attention_demo.main(["--books-dir", str(books_dir), "--out", "salida", *QUICK, *extra])


def test_demo_writes_maps_and_summary(books_dir, tmp_path):
    assert run(books_dir) == 0
    for key in ("quixote-en", "quijote-es"):
        assert (tmp_path / "salida" / f"atencion-{key}.png").stat().st_size > 20_000
    text = (tmp_path / "salida" / "resumen.md").read_text(encoding="utf-8")
    assert "Don Quixote (inglés)" in text and "Don Quijote (castellano)" in text
    assert text.count("| mini-GPT (6 pasos) |") == 2
    assert "atencion-quijote-es.png" in text


def test_demo_prints_the_table(books_dir, capsys):
    run(books_dir, "--book", "quijote-es")
    out = capsys.readouterr().out
    for row in ("al azar", "la letra más común", "bigrama contado", "mini-GPT (6 pasos)"):
        assert row in out
    assert "de cada 100" in out
    assert re.search(r"paso +6 · sorpresa \d,\d\d · bigrama: \d,\d\d · +\d+ s", out)
    assert "Don Quijote" in out  # el texto escrito arranca como sample_start


def test_demo_one_book(books_dir, tmp_path):
    run(books_dir, "--book", "quixote-en")
    assert (tmp_path / "salida" / "atencion-quixote-en.png").exists()
    assert not (tmp_path / "salida" / "atencion-quijote-es.png").exists()


def test_result_has_maps_before_and_after(books_dir):
    from minigpt.books import BOOKS, load_book
    from minigpt.config import GPTConfig, TrainConfig

    gpt_cfg = GPTConfig(n_layer=2, n_head=2, n_embd=16, block_size=32, dropout=0.0)
    train_cfg = TrainConfig(steps=4, batch_size=4, eval_every=2, device="cpu")
    phrase = "dijo don Quijote"
    result = attention_demo.run_book(
        BOOKS["quijote-es"],
        load_book("quijote-es", books_dir),
        train_cfg,
        gpt_cfg,
        phrase=phrase,
        layer=2,
        say=lambda *args: None,
    )
    assert list(result.scores) == [
        "al azar",
        "la letra más común",
        "bigrama contado",
        "mini-GPT (4 pasos)",
    ]
    assert result.before.shape == result.after.shape == (2, len(phrase), len(phrase))
    assert not torch.allclose(result.before, result.after)  # entrenar cambió a dónde mira
    assert [point.step for point in result.history] == [0, 2, 4]
    assert result.sample.startswith("Don Quijote")


@pytest.mark.parametrize("knob", ["n_head=5", "nope=1", "dropout=1"])
def test_bad_knob_exits_cleanly(books_dir, knob):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--set", knob)
    assert isinstance(err.value.code, str)  # un mensaje, no un traceback
    assert knob.split("=")[0] in err.value.code


def test_phrase_with_unknown_letter_exits_cleanly(books_dir):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--book", "quixote-en", "--phrase", "Sancho comió ñoquis")
    assert "ñ" in err.value.code and "Don Quixote" in err.value.code


def test_phrase_longer_than_memory_exits_cleanly(books_dir):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--phrase", "Don Quixote " * 4)  # 48 letras, y la memoria es de 32
    assert "block_size" in err.value.code


@pytest.mark.parametrize("layer", ["0", "2"])
def test_layer_out_of_range_exits_cleanly(books_dir, layer):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--layer", layer)  # el GPT de juguete tiene un solo bloque
    assert "--layer" in err.value.code


def test_missing_book_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit) as err:
        attention_demo.main(["--books-dir", str(tmp_path), *QUICK])
    assert "get_book.py" in err.value.code


def test_demo_survives_cp1252_stdout(books_dir, monkeypatch):
    # La consola de Windows, cuando la salida va a un archivo, escribe en cp1252: sin "ж" ni "😀".
    fake = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", fake)
    assert run(books_dir, "--book", "quijote-es") == 0


def test_empty_phrase_exits_cleanly(books_dir):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--phrase", "")
    assert "vacía" in err.value.code


@pytest.mark.parametrize("training", [True, False])
def test_look_is_repeatable_and_leaves_the_mode(training):
    """El mapa se toma sin dropout (si no, cambia en cada pasada) y el modelo queda como estaba."""
    from minigpt.config import GPTConfig
    from minigpt.model import GPT

    torch.manual_seed(0)
    model = GPT(20, GPTConfig(n_layer=2, n_head=2, n_embd=16, block_size=16, dropout=0.5))
    model.train(training)
    ids = torch.arange(10)
    first = attention_demo.look(model, ids, layer=2)
    assert torch.equal(first, attention_demo.look(model, ids, layer=2))
    assert first.shape == (2, 10, 10)
    assert model.training is training
