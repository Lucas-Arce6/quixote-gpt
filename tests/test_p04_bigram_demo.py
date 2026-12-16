"""Tests del programa del bigrama (con dos libros de mentira y pocas tandas, en la CPU)."""

import io
import re
import sys

import pytest

import bigram_demo

QUICK = ["--set", "steps=10", "batch_size=4", "block_size=16", "eval_every=5", "device=cpu"]


@pytest.fixture
def books_dir(tmp_path):
    """Dos libros de mentira de unas 220.000 letras (alcanza para las tres pilas)."""
    folder = tmp_path / "books"
    folder.mkdir()
    en = "Don Quixote rode out on his horse, and Sancho followed him quietly. " * 3300
    es = "Don Quijote salió en su rocín, y Sancho lo siguió callado ж 😀. " * 3500
    (folder / "quixote_en.txt").write_text(en, encoding="utf-8")
    (folder / "quijote_es.txt").write_text(es, encoding="utf-8")
    return folder


def run(books_dir, *extra):
    return bigram_demo.main(["--books-dir", str(books_dir), "--out", "salida", *QUICK, *extra])


def test_demo_writes_image_and_summary(books_dir, tmp_path):
    assert run(books_dir) == 0
    image = tmp_path / "salida" / "planillas.png"
    summary = tmp_path / "salida" / "resumen.md"
    assert image.stat().st_size > 10_000
    text = summary.read_text(encoding="utf-8")
    assert "Don Quixote (inglés)" in text and "Don Quijote (castellano)" in text
    assert text.count("| bigrama aprendido |") == 2
    assert re.search(r"pasos en \d+,\d s", text)  # los decimales, con coma


def test_demo_prints_the_four_rows(books_dir, capsys):
    run(books_dir, "--book", "quixote-en")
    out = capsys.readouterr().out
    for key in ("al azar", "la letra más común", "bigrama contado", "bigrama aprendido"):
        assert key in out
    assert "de cada 100" in out
    assert "lr 0,1" in out  # los decimales, con coma
    assert re.search(r"paso +10 · sorpresa \d,\d\d · contando: \d,\d\d", out)
    assert "Don Quixote" in out  # el texto escrito arranca como sample_start


def test_demo_one_book(books_dir, tmp_path):
    run(books_dir, "--book", "quijote-es")
    text = (tmp_path / "salida" / "resumen.md").read_text(encoding="utf-8")
    assert "Don Quijote (castellano)" in text and "inglés" not in text


def test_result_scores_in_order(books_dir):
    from minigpt.books import BOOKS, load_book
    from minigpt.config import BigramConfig, TrainConfig

    cfg = TrainConfig(steps=10, batch_size=4, eval_every=5, device="cpu")
    result = bigram_demo.run_book(
        BOOKS["quixote-en"],
        load_book("quixote-en", books_dir),
        cfg,
        BigramConfig(sample_letters=40, block_size=16),
        say=lambda *args: None,
    )
    assert list(result.scores) == [
        "al azar",
        "la letra más común",
        "bigrama contado",
        "bigrama aprendido",
    ]
    assert result.sample.startswith("Don Quixote") and len(result.sample) == len("Don Quixote") + 40
    assert sum(result.sizes.values()) == 3300 * len(
        "Don Quixote rode out on his horse, and Sancho followed him quietly. "
    )
    assert [point.step for point in result.history] == [0, 5, 10]


@pytest.mark.parametrize("knob", ["smoothing=0", "nope=1", "device=gpu"])
def test_bad_knob_exits_cleanly(books_dir, knob):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--set", knob)
    assert isinstance(err.value.code, str)  # un mensaje, no un traceback
    assert knob.split("=")[0] in err.value.code


def test_missing_book_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit) as err:
        bigram_demo.main(["--books-dir", str(tmp_path), *QUICK])
    assert "get_book.py" in err.value.code


def test_demo_survives_cp1252_stdout(books_dir, monkeypatch):
    # La consola de Windows, cuando la salida va a un archivo, escribe en cp1252: sin "ж" ni "😀".
    fake = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", fake)
    assert run(books_dir, "--book", "quijote-es", "--set", "sample_letters=400") == 0


def test_drawn_table_is_what_came_after(books_dir):
    """En el libro de mentira la "q" (de "quietly") siempre va con "u": la planilla dice 100 de 100."""
    from minigpt.books import BOOKS, load_book
    from minigpt.config import BigramConfig, TrainConfig

    cfg = TrainConfig(steps=1, batch_size=4, eval_every=1, device="cpu")
    result = bigram_demo.run_book(
        BOOKS["quixote-en"],
        load_book("quixote-en", books_dir),
        cfg,
        BigramConfig(sample_letters=1, block_size=16),
        say=lambda *args: None,
    )
    q, u = result.vocab.encode("qu").tolist()
    assert result.table[q, u].item() == 1.0
