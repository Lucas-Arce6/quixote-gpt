"""Tests de cómo se limpian los libros de Gutenberg (sin internet)."""

from dataclasses import replace

import pytest

from minigpt.books import (
    BOOKS,
    BOOKS_DIR,
    LENS_STARTS,
    QUIXOTES,
    WRITING_STARTS,
    BookFormatError,
    BookPart,
    BookSource,
    clean,
    clean_parts,
    fingerprint,
    lens_start,
    load_book,
    writing_start,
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
    assert QUIXOTES == ("quixote-en", "quijote-es")
    assert set(BOOKS) == {"quixote-en", "quijote-es", "fierro"}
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


def gutenberg(title: str, body: list[str]) -> str:
    """Un archivo de Gutenberg de mentira con ese cuerpo, entre las marcas de inicio y fin."""
    return "\r\n".join(
        [
            f"The Project Gutenberg eBook of {title}",
            f"*** START OF THE PROJECT GUTENBERG EBOOK {title.upper()} ***",
            *body,
            f"End of Project Gutenberg's {title}",
            f"*** END OF THE PROJECT GUTENBERG EBOOK {title.upper()} ***",
            "Section 1. General Terms of Use",
        ]
    )


IDA = gutenberg(
    "El Gaucho Martín Fierro",
    [
        "Buenos Aires, 1872.",
        "",
        "1",
        "Aquí me pongo a cantar",
        "Al compás de la vigüela,  ",
        "",
        "",
        "",
        "2",
        "Pido a los Santos del Cielo",
        "Que ayuden mi pensamiento;",
        "",
    ],
)
VUELTA = gutenberg(
    "La Vuelta de Martín Fierro",
    [
        "Prólogo del autor.",
        "",
        "I",
        "",
        "MARTÍN FIERRO",
        "",
        "396",
        "Atención pido al silencio",
        "y silencio a la atención,",
        "",
        "XXIII",
        "       *       *       *",
        "",
        "EL MORENO",
        "",
        "1193",
        "sino para bien de todos.",
        "",
        "",
        "FIN",
        "",
    ],
)
FIERRO = BookSource(
    key="fierro-fake",
    title="Martín Fierro de mentira",
    language="es",
    url="https://example.invalid/ida.txt",
    filename="fierro.txt",
    first_words="Aquí me pongo a cantar",
    sample_start="Aquí",
    min_chars=1,
    unwrap=False,
    more=(BookPart("https://example.invalid/vuelta.txt", "Atención pido al silencio"),),
)


def test_verse_keeps_lines_and_drops_the_marks():
    """En verso: los renglones quedan como están, sin números de estrofa, de canto ni el FIN."""
    text = clean_parts([IDA, VUELTA], FIERRO)
    assert text == (
        "Aquí me pongo a cantar\nAl compás de la vigüela,\n\n"
        "Pido a los Santos del Cielo\nQue ayuden mi pensamiento;\n\n"
        "Atención pido al silencio\ny silencio a la atención,\n\n"
        "EL MORENO\n\nsino para bien de todos.\n"
    )


def test_parts_are_cleaned_in_order_and_counted_whole():
    assert FIERRO.parts == (
        BookPart("https://example.invalid/ida.txt", "Aquí me pongo a cantar"),
        BookPart("https://example.invalid/vuelta.txt", "Atención pido al silencio"),
    )
    with pytest.raises(BookFormatError, match="2 archivos"):
        clean_parts([IDA], FIERRO)
    with pytest.raises(BookFormatError, match="Atención pido"):
        clean_parts([IDA, IDA], FIERRO)  # la segunda parte no es La Vuelta
    whole = len(clean_parts([IDA, VUELTA], FIERRO))
    with pytest.raises(BookFormatError, match="letras"):
        clean_parts([IDA, VUELTA], replace(FIERRO, min_chars=whole + 1))


def test_the_fierro():
    fierro = BOOKS["fierro"]
    assert [part.url for part in fierro.parts] == [
        "https://www.gutenberg.org/ebooks/14765.txt.utf-8",
        "https://www.gutenberg.org/ebooks/15066.txt.utf-8",
    ]
    assert not fierro.unwrap and fierro.language == "es"


def test_writing_starts():
    """La frase con la que escriben los modelos: la de "aprendiendo a escribir"."""
    assert set(WRITING_STARTS) == set(BOOKS)
    assert writing_start("quijote-es") == "El caballero se volvió a su escudero y dijo"
    assert writing_start("quixote-en") == "The knight turned to his squire and said"
    with pytest.raises(KeyError, match="no existe"):
        writing_start("odisea")


def test_lens_starts_are_not_in_the_books():
    # Si estuvieran, la primera apuesta que ve quien abre la página podría ser de memoria.
    assert set(LENS_STARTS) == set(QUIXOTES)
    for key in QUIXOTES:
        assert lens_start(key) not in load_book(key)
    assert lens_start("fierro") == writing_start("fierro")
