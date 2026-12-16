"""Los libros: de dónde se bajan y cómo se limpian.

Un libro de Gutenberg trae mucho más que la novela: un encabezado, una licencia larga al final,
prólogos del traductor, nombres de imágenes y los renglones cortados a 70 letras como en papel.
Si el modelo aprende de eso, después lo escribe. Limpiar es como sacarle las etiquetas y el
envoltorio a lo que se va a cocinar: queda solo la novela, un párrafo por renglón.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

BOOKS_DIR = Path(__file__).resolve().parent.parent / "books"

START_MARK = "*** START OF"
END_MARK = "*** END OF"
# Algunos archivos viejos repiten el final antes de la marca: "End of Project Gutenberg's ...".
END_NOTE = re.compile(r"^\s*End of (the )?Project Gutenberg", re.MULTILINE)
# Líneas que en el libro eran una imagen: "bookcover.jpg", "p007.jpg (150K)" y "Full Size".
IMAGE_LINE = re.compile(
    r"^\s*(\S+\.(jpg|jpeg|png|gif)( \(\d+K\))?|Full Size)\s*$", re.IGNORECASE | re.MULTILINE
)
# Cursivas marcadas con "_", comillas curvas y el espacio duro: letras que no suman nada.
SIMPLER_LETTERS = str.maketrans({"_": None, "’": "'", "‘": "'", "“": '"', "”": '"', "\u00a0": " "})


@dataclass(frozen=True)
class BookSource:
    """Un libro: dónde está, cómo se llama el archivo limpio y cómo reconocer dónde empieza."""

    key: str  # el nombre corto que se usa en --book
    title: str
    language: str  # "en" o "es"
    url: str
    filename: str
    first_words: str  # las primeras palabras de la novela (lo de antes se descarta)
    sample_start: str  # cómo arranca el texto que escriben los modelos
    min_chars: int = 1_800_000  # un Quijote limpio tiene unos 2,1 millones de letras
    max_chars: int = 2_500_000
    unwrap: bool = True  # pegar los renglones de cada párrafo (en verso no se pega)


BOOKS = {
    "quixote-en": BookSource(
        key="quixote-en",
        title="Don Quixote (inglés)",
        language="en",
        url="https://www.gutenberg.org/ebooks/996.txt.utf-8",
        filename="quixote_en.txt",
        first_words="In a village of La Mancha",
        sample_start="Don Quixote",
    ),
    "quijote-es": BookSource(
        key="quijote-es",
        title="Don Quijote (castellano)",
        language="es",
        url="https://www.gutenberg.org/ebooks/2000.txt.utf-8",
        filename="quijote_es.txt",
        first_words="En un lugar de la Mancha",
        sample_start="Don Quijote",
    ),
}


class BookFormatError(ValueError):
    """El archivo no tiene la forma de un libro de Gutenberg (o no es el libro esperado)."""


def clean(raw: str, source: BookSource) -> str:
    """Deja solo la novela: desde sus primeras palabras hasta el final, un párrafo por renglón."""
    text = unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.lstrip("\ufeff")

    start = text.find(START_MARK)
    if start < 0:
        raise BookFormatError(
            f'no encontré la marca "{START_MARK}" de Gutenberg: ¿es el archivo de texto del libro?'
        )
    text = text[text.find("\n", start) + 1 :]
    end = text.find(END_MARK)
    if end < 0:
        raise BookFormatError(f'no encontré la marca "{END_MARK}" de Gutenberg: ¿está completo?')
    text = text[:end]
    note = END_NOTE.search(text)
    if note:
        text = text[: note.start()]

    begin = text.find(source.first_words)
    if begin < 0:
        raise BookFormatError(
            f'no encontré "{source.first_words}", el comienzo de la novela: ¿es otro libro?'
        )
    text = text[begin:]

    text = IMAGE_LINE.sub("", text).translate(SIMPLER_LETTERS)
    if source.unwrap:
        paragraphs = re.split(r"\n\s*\n", text)
        lines = (" ".join(part.split()) for part in paragraphs)
        text = "\n".join(line for line in lines if line)
    else:
        text = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", text).strip()
    text = text.strip() + "\n"

    if not source.min_chars <= len(text) <= source.max_chars:
        raise BookFormatError(
            f"el libro limpio tiene {len(text):,} letras y se esperaban entre "
            f"{source.min_chars:,} y {source.max_chars:,}: ¿Gutenberg cambió el archivo?"
        )
    return text


def fingerprint(text: str) -> str:
    """La huella del texto: cambia si cambia una sola letra (sirve para saber con cuál se entrenó)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_book(key: str, books_dir: Path = BOOKS_DIR) -> str:
    """Lee un libro ya limpio de la carpeta `books/`."""
    if key not in BOOKS:
        raise KeyError(f'no conozco el libro "{key}". Los que hay: {", ".join(BOOKS)}')
    path = books_dir / BOOKS[key].filename
    if not path.exists():
        raise FileNotFoundError(
            f"no está {path}: corré python proyectos/p04_minigpt/get_book.py --book {key}"
        )
    return path.read_text(encoding="utf-8")
