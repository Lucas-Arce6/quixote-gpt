"""Tests del programa que escribe con el GPT y controla si copia (libros de mentira, GPT de juguete)."""

import pytest
import torch

import write
from minigpt.books import fingerprint, load_book
from minigpt.config import GPTConfig, WriteConfig
from minigpt.copycheck import BookIndex, CopySummary
from minigpt.model import GPT
from minigpt.storage import save_model
from minigpt.text import Vocab, split_three

TOY = GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=32, dropout=0)
KNOBS = ["--set", "letters=80", "samples=2", "control=3", "device=cpu"]
ES = (
    "El caballero se volvió a su escudero y dijo: Señor, en un lugar de la Mancha vivía un "
    "hidalgo de los de lanza en astillero. Respondió Sancho que no quería ir. "
)
EN = (
    "The knight turned to his squire and said: Sir, in a village of La Mancha there lived a "
    "gentleman with a lance in the rack. Sancho answered that he did not want to go. "
)


@pytest.fixture
def books_dir(tmp_path):
    """Tres libros de mentira de unas 40.000 letras."""
    folder = tmp_path / "books"
    folder.mkdir()
    (folder / "quijote_es.txt").write_text(ES * 260, encoding="utf-8")
    (folder / "quixote_en.txt").write_text(EN * 260, encoding="utf-8")
    fierro = "Aquí me pongo a cantar\nal compás de la vigüela,\n\n" * 850
    (folder / "martin_fierro.txt").write_text(fierro, encoding="utf-8")
    return folder


def save_toy(folder, books_dir, key, **card):
    """Un GPT de juguete (sin entrenar) guardado como si fuera el modelo de ese libro."""
    text = load_book(key, books_dir)
    vocab = Vocab.from_text(text)
    torch.manual_seed(0)
    model = GPT(vocab.size, TOY)
    card = {
        "book": key,
        "fingerprint": fingerprint(text),
        "best_step": 7,
        "val": {"loss": 3.0, "per_100": 12},
        **card,
    }
    return save_model(folder / f"{key}.pt", model, vocab, card)


@pytest.fixture
def models_dir(tmp_path, books_dir):
    folder = tmp_path / "models"
    for key in ("quixote-en", "quijote-es"):
        save_toy(folder, books_dir, key)
    return folder


def run(books_dir, models_dir, *extra):
    args = ["--books-dir", str(books_dir), "--models-dir", str(models_dir), "--out", "salida"]
    return write.main([*args, *KNOBS, *extra])


def honest(**changes):
    """La vara de un libro como el Quijote (lo medido en castellano)."""
    values = {"texts": 20, "copied": 0.23, "repeated": 0.0, "invented": 0.05, "longest_mean": 5.5}
    values.update(longest_max=9)
    values.update(changes)
    return CopySummary(**values)


def test_judge_skips_the_start_and_the_cut_words():
    index = BookIndex.from_text("en un lugar de la Mancha de cuyo nombre")
    # "En un lug" + "ar de la Mancha zas": "ar" es el final de "lugar" (no se juzga) y "zas"
    # puede estar cortada (la última letra cae donde cae).
    report = write.judge("En un lug", "ar de la Mancha zas", index, min_words=4)
    assert report.words == 3 and report.longest.text == "de la Mancha"
    report = write.judge("y dijo:", " de la Mancha zas.", index, min_words=4)
    assert report.words == 4  # la frase terminó en un signo y el texto en un punto: todo cuenta


def test_reading_compares_with_the_real_book():
    book = honest()
    like_the_book = honest(copied=0.27, invented=0.02, longest_max=6)
    assert write.reading(like_the_book, book) == "escribe a la manera del libro, sin copiarlo"
    # Recita: su pedazo copiado más largo es más del doble que el del libro (en promedio).
    assert write.reading(honest(longest_mean=30, longest_max=60), book).startswith("recita")
    # Un poco más largo no es recitar: puede ser una frase hecha.
    assert write.reading(honest(longest_mean=10, longest_max=40), book).startswith("escribe")
    assert write.reading(honest(copied=0.6), book).startswith("se pega al libro")
    assert "se repite" in write.reading(honest(repeated=0.4), book)
    assert "inventa" in write.reading(honest(invented=0.19), book)


def test_writes_both_books_and_saves_them(books_dir, models_dir, capsys):
    assert run(books_dir, models_dir) == 0
    out = capsys.readouterr().out
    assert out.count("¿Copia el libro?") == 2 and out.count("Lectura:") == 2
    assert "The knight turned to his squire and said" in out
    assert "paso 7, 12 de cada 100 en el simulacro" in out
    saved = (books_dir.parent / "salida" / "quijote-es-escrito.md").read_text(encoding="utf-8")
    assert "| Se repite |" in saved and "El caballero se volvió" in saved
    assert (books_dir.parent / "salida" / "quixote-en-escrito.md").exists()


def test_same_seed_same_text(books_dir, models_dir):
    writer = write.prepare(models_dir / "quijote-es.pt", books_dir, torch.device("cpu"))
    cfg = WriteConfig(letters=60)
    one, again = (write.write_one(writer, "El ", cfg, seed=3) for _ in range(2))
    other = write.write_one(writer, "El ", cfg, seed=4)
    assert one.text == again.text and one.text != other.text
    assert len(one.text) == 60 and one.start == "El "


def test_top_k_one_does_not_depend_on_the_seed(books_dir, models_dir):
    writer = write.prepare(models_dir / "quijote-es.pt", books_dir, torch.device("cpu"))
    cfg = WriteConfig(letters=40)
    texts = {write.write_one(writer, "El ", cfg, seed, top_k=1).text for seed in range(3)}
    assert len(texts) == 1


def test_the_control_uses_the_exam_pile(books_dir, models_dir):
    writer = write.prepare(models_dir / "quijote-es.pt", books_dir, torch.device("cpu"))
    text = load_book("quijote-es", books_dir)
    vocab = writer.loaded.vocab
    assert "".join(writer.exam) == vocab.decode(split_three(vocab.encode(text)).test)
    assert len(writer.exam) > 1  # tramos sueltos del libro: un pasaje nunca cruza de uno a otro
    assert write.control(writer, WriteConfig(letters=80, control=3)).texts == 3


def test_sweep_writes_the_table_and_the_bars(books_dir, models_dir, capsys):
    assert run(books_dir, models_dir, "--book", "quijote-es", "--sweep") == 0
    out = capsys.readouterr().out
    assert "el libro de verdad (examen)" in out
    folder = books_dir.parent / "salida"
    table = (folder / "quijote-es-temperaturas.md").read_text(encoding="utf-8")
    rows = [line for line in table.splitlines() if line.startswith("| ")]
    assert len(rows) == 1 + len(write.SWEEP) + 1  # el encabezado, las filas y el libro de verdad
    assert "0,2 (muy prudente)" in table and "1,5, top_k 5" in table
    assert (folder / "quijote-es-temperatura.png").stat().st_size > 10_000


def test_model_flag_takes_the_book_from_the_card(books_dir, tmp_path, capsys):
    path = save_toy(tmp_path / "otro", books_dir, "fierro", kept="last")
    assert run(books_dir, tmp_path / "vacio", "--model", str(path)) == 0
    out = capsys.readouterr().out
    assert "Martín Fierro" in out and "el último de su entrenamiento" in out
    assert "Aquí me pongo a cantar" in out


def test_a_model_from_another_book_version_is_refused(books_dir, tmp_path):
    path = save_toy(tmp_path / "otro", books_dir, "quijote-es", fingerprint="otra")
    with pytest.raises(SystemExit, match="huella"):
        run(books_dir, tmp_path, "--model", str(path))


def test_missing_model_says_how(books_dir, tmp_path):
    with pytest.raises(SystemExit, match="--models-dir"):
        run(books_dir, tmp_path / "vacio", "--book", "quijote-es")


@pytest.mark.parametrize(("start", "message"), [("ж", "no usa"), ("", "vacía")])
def test_bad_start(books_dir, models_dir, start, message):
    with pytest.raises(SystemExit, match=message):
        run(books_dir, models_dir, "--book", "quixote-en", "--start", start)


def test_bad_knob(books_dir, models_dir):
    with pytest.raises(SystemExit, match="Perilla mal puesta"):
        run(books_dir, models_dir, "--set", "temperature=0")
