"""Tests de cómo se limpian los libros de Gutenberg (sin internet)."""

from dataclasses import replace

import pytest

from minigpt.books import (
    BOOKS,
    BOOKS_DIR,
    BookFormatError,
    BookSource,
    clean,
    fingerprint,
    load_book,
)

# Un Gutenberg de mentira con todo lo que trae el de verdad: encabezado, marcas de inicio y fin,
# preliminares, renglones cortados, imágenes, cursivas con "_", comillas curvas y la licencia.
FAKE_LINES = [
    "\ufeffThe Project Gutenberg eBook of Don Quixote",
    "",
    "*** START OF THE PROJECT GUTENBERG EBOOK DON QUIXOTE ***",
    "",
    "bookcover.jpg",
    "",
    "TRANSLATOR'S PREFACE",
    "",
    "CHAPTER I.",
    "WHICH TREATS OF THE CHARACTER OF THE FAMOUS GENTLEMAN",
    "",
    "In a village of La Mancha, the name",
    "of which I have no desire to call to mind, there lived",
    "not long since one of those gentlemen.",
    "",
    "p007.jpg (150K)",
    "",
    "Full Size",
    "",
    "He was _very_ fond of “books” and the ‘old’ tales,\u00a0they say.",
    "",
    "",
    "",
    "Farewell.",
    "",
    "*** END OF THE PROJECT GUTENBERG EBOOK DON QUIXOTE ***",
    "",
    "Section 1. General Terms of Use",
]
FAKE_RAW = "\r\n".join(FAKE_LINES)

FAKE = BookSource(
    key="fake",
    title="Libro de mentira",
    language="en",
    url="https://example.invalid/fake.txt",
    filename="fake.txt",
    first_words="In a village of La Mancha",
    sample_start="He",
    min_chars=1,
)


def test_clean_starts_at_first_words():
    text = clean(FAKE_RAW, FAKE)
    assert text.startswith("In a village of La Mancha")
    assert "PREFACE" not in text and "Gutenberg" not in text
    assert "General Terms" not in text  # la licencia del final se va


def test_clean_drops_images_italics_and_curly_quotes():
    text = clean(FAKE_RAW, FAKE)
    assert ".jpg" not in text and "Full Size" not in text
    assert "_" not in text
    assert "He was very fond of \"books\" and the 'old' tales, they say." in text
    assert not set("“”‘’\u00a0\ufeff\r") & set(text)


def test_clean_unwraps_paragraphs():
    text = clean(FAKE_RAW, FAKE)
    first_line = text.split("\n")[0]
    assert first_line == (
        "In a village of La Mancha, the name of which I have no desire to call to mind, "
        "there lived not long since one of those gentlemen."
    )


def test_clean_keeps_paragraph_breaks():
    text = clean(FAKE_RAW, FAKE)
    assert text.split("\n") == [
        (
            "In a village of La Mancha, the name of which I have no desire to call to mind, "
            "there lived not long since one of those gentlemen."
        ),
        "He was very fond of \"books\" and the 'old' tales, they say.",
        "Farewell.",
        "",  # termina en un solo salto de línea
    ]


def test_clean_keeps_lines_when_not_unwrapping():
    text = clean(FAKE_RAW, replace(FAKE, unwrap=False))
    assert text.startswith("In a village of La Mancha, the name\nof which")


def test_clean_refuses_missing_markers():
    raw = FAKE_RAW.replace("*** START OF", "*** BEGINNING")
    with pytest.raises(BookFormatError, match="START OF"):
        clean(raw, FAKE)
    raw = FAKE_RAW.replace("*** END OF", "*** FINISH")
    with pytest.raises(BookFormatError, match="END OF"):
        clean(raw, FAKE)


def test_clean_refuses_missing_first_words():
    with pytest.raises(BookFormatError, match="In a village of La Mancha"):
        clean(FAKE_RAW.replace("In a village", "In a town"), FAKE)


def test_clean_refuses_odd_size():
    with pytest.raises(BookFormatError, match="letras"):
        clean(FAKE_RAW, replace(FAKE, min_chars=10_000))
    with pytest.raises(BookFormatError, match="letras"):
        clean(FAKE_RAW, replace(FAKE, max_chars=50))


def test_fingerprint_is_short_and_stable():
    assert fingerprint("hola") == fingerprint("hola")
    assert fingerprint("hola") != fingerprint("hola.")
    assert len(fingerprint("hola")) == 12
    assert set(fingerprint("hola")) <= set("0123456789abcdef")


def test_load_book_missing_says_how(tmp_path):
    with pytest.raises(FileNotFoundError, match="get_book.py"):
        load_book("quixote-en", books_dir=tmp_path)


def test_load_book_reads_the_file(tmp_path):
    (tmp_path / "quixote_en.txt").write_text("In a village ñ\n", encoding="utf-8")
    assert load_book("quixote-en", books_dir=tmp_path) == "In a village ñ\n"


def test_load_book_unknown_key_lists_books():
    with pytest.raises(KeyError, match="quijote-es"):
        load_book("hamlet")


def test_the_two_quixotes():
    assert set(BOOKS) == {"quixote-en", "quijote-es"}
    assert BOOKS["quixote-en"].url == "https://www.gutenberg.org/ebooks/996.txt.utf-8"
    assert BOOKS["quijote-es"].url == "https://www.gutenberg.org/ebooks/2000.txt.utf-8"
    assert BOOKS["quijote-es"].first_words == "En un lugar de la Mancha"


@pytest.mark.parametrize("key", sorted(BOOKS))
def test_real_books_are_clean(key):
    source = BOOKS[key]
    if not (BOOKS_DIR / source.filename).exists():
        pytest.skip(f"falta {source.filename}: corré get_book.py")
    text = load_book(key)
    assert text.startswith(source.first_words)
    assert source.min_chars <= len(text) <= source.max_chars
    assert "Gutenberg" not in text
    assert ".jpg" not in text
    assert "_" not in text
    assert text.endswith("\n") and not text.endswith("\n\n")
