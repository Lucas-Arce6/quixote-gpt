"""Los libros: de dónde se bajan y cómo se limpian.

Un libro de Gutenberg trae mucho más que la novela: un encabezado, una licencia larga al final,
prólogos del traductor, nombres de imágenes y los renglones cortados a 70 letras como en papel.
Si el modelo aprende de eso, después lo escribe. Limpiar es como sacarle las etiquetas y el
envoltorio a lo que se va a cocinar: queda solo la novela, un párrafo por renglón.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass, replace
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
# En verso (el Martín Fierro): los renglones que son solo un número de estrofa ("394"), un número
# de canto en romanos ("XXIII"), el "FIN" o una fila de asteriscos (cambio de escena). Son marcas
# de la edición, no parte del poema.
VERSE_MARK = re.compile(r"^[ \t]*(\d+|[IVXLC]+|FIN|\*[ \t*]*)[ \t]*\n", re.MULTILINE)
# Cursivas marcadas con "_", comillas curvas y el espacio duro: letras que no suman nada.
SIMPLER_LETTERS = str.maketrans({"_": None, "’": "'", "‘": "'", "“": '"', "”": '"', "\u00a0": " "})


@dataclass(frozen=True)
class BookPart:
    """Un archivo de Gutenberg que forma parte de un libro."""

    url: str
    first_words: str  # las primeras palabras de esta parte (lo de antes se descarta)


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
    # Otros archivos que siguen al primero, en orden: el Martín Fierro son dos libros de Gutenberg
    # (La Ida y La Vuelta) que van juntos en un solo archivo limpio.
    more: tuple[BookPart, ...] = ()

    @property
    def parts(self) -> tuple[BookPart, ...]:
        """Todos los archivos del libro, en orden (el primero es `url`)."""
        return (BookPart(self.url, self.first_words), *self.more)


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
    # La perilla de la etapa 3: un libro 11 veces más corto, que el GPT se aprende de memoria.
    "fierro": BookSource(
        key="fierro",
        title="Martín Fierro (castellano)",
        language="es",
        url="https://www.gutenberg.org/ebooks/14765.txt.utf-8",
        filename="martin_fierro.txt",
        first_words="Aquí me pongo a cantar",
        sample_start="Aquí me pongo a cantar",
        min_chars=150_000,  # La Ida y La Vuelta limpias tienen unas 188.000 letras
        max_chars=230_000,
        unwrap=False,
        more=(
            BookPart(
                "https://www.gutenberg.org/ebooks/15066.txt.utf-8", "Atención pido al silencio"
            ),
        ),
    ),
}
# Los dos Quijotes: lo que entrenan los programas con --book all. El Martín Fierro se pide aparte.
QUIXOTES = ("quixote-en", "quijote-es")
# La frase que continúan los modelos al escribir ("aprendiendo a escribir" y `write.py`). En los
# Quijotes no está tal cual en el libro (hay un test): si estuviera, el modelo podría recitarla de
# memoria y parecería que escribe mejor de lo que escribe. En el Martín Fierro sí es el primer
# verso: ahí lo que se quiere ver es si lo recita.
WRITING_STARTS = {
    "quixote-en": "The knight turned to his squire and said",
    "quijote-es": "El caballero se volvió a su escudero y dijo",
    "fierro": "Aquí me pongo a cantar",
}

# Lo que trae escrito la lupa al abrir: la misma frase en los dos idiomas, cortada en una letra
# donde el modelo duda de verdad (¿"ground", "gate", "giant"?). Tampoco está en el libro.
LENS_STARTS = {
    "quixote-en": "The knight raised his lance against the g",
    "quijote-es": "El caballero levantó la lanza contra el g",
}


def writing_start(key: str) -> str:
    """La frase con la que empieza a escribir el modelo de un libro."""
    if key not in BOOKS:
        raise KeyError(f'el libro "{key}" no existe. Los que hay: {", ".join(BOOKS)}')
    return WRITING_STARTS.get(key, BOOKS[key].sample_start)


def lens_start(key: str) -> str:
    """Lo que trae escrito la lupa al abrir un libro."""
    return LENS_STARTS.get(key) or writing_start(key)


class BookFormatError(ValueError):
    """El archivo no tiene la forma de un libro de Gutenberg (o no es el libro esperado)."""


def clean(raw: str, source: BookSource) -> str:
    """Deja solo la novela: desde sus primeras palabras hasta el final, un párrafo por renglón."""
    return clean_parts([raw], replace(source, more=()))


def clean_parts(raws: list[str], source: BookSource) -> str:
    """Como `clean`, para un libro de varios archivos: limpia cada uno y los junta en orden."""
    if len(raws) != len(source.parts):
        raise BookFormatError(
            f"{source.title} tiene {len(source.parts)} archivos y llegaron {len(raws)}"
        )
    separator = "\n" if source.unwrap else "\n\n"  # en verso, un renglón en blanco entre partes
    pieces = [
        _clean_one(raw, part.first_words, source.unwrap) for raw, part in zip(raws, source.parts)
    ]
    text = separator.join(pieces) + "\n"
    if not source.min_chars <= len(text) <= source.max_chars:
        raise BookFormatError(
            f"el libro limpio tiene {len(text):,} letras y se esperaban entre "
            f"{source.min_chars:,} y {source.max_chars:,}: ¿Gutenberg cambió el archivo?"
        )
    return text


def _clean_one(raw: str, first_words: str, unwrap: bool) -> str:
    """Limpia un archivo de Gutenberg: de `first_words` hasta el final, sin el final de línea."""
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

    begin = text.find(first_words)
    if begin < 0:
        raise BookFormatError(
            f'no encontré "{first_words}", el comienzo del libro: ¿es otro libro?'
        )
    text = text[begin:]

    text = IMAGE_LINE.sub("", text).translate(SIMPLER_LETTERS)
    if unwrap:
        paragraphs = re.split(r"\n\s*\n", text)
        lines = (" ".join(part.split()) for part in paragraphs)
        text = "\n".join(line for line in lines if line)
    else:
        text = VERSE_MARK.sub("", text + "\n")
        text = re.sub(r"[ \t]+\n", "\n", text)  # espacios sueltos al final de un verso
        text = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", text).strip()
    return text.strip()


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
