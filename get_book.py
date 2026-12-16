"""Baja los Quijotes de Gutenberg, los limpia y los guarda en `books/`.

    python proyectos/p04_minigpt/get_book.py                     # los dos
    python proyectos/p04_minigpt/get_book.py --book quijote-es   # uno solo
    python proyectos/p04_minigpt/get_book.py --book quijote-es --from-file bajado.txt

Si un libro ya está, no lo vuelve a bajar (con --force lo reemplaza). Si no hay internet, se puede
bajar a mano desde el navegador y pasarlo con --from-file.
"""

import argparse
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from minigpt.books import BOOKS, BOOKS_DIR, BookFormatError, BookSource, clean, fingerprint

USER_AGENT = "quixote-gpt (single book download)"


def download(url: str, timeout: float = 60) -> str:
    """Baja un archivo de texto y lo devuelve como texto."""
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8")


def fetch_book(
    source: BookSource, dest_dir: Path, from_file: Path | None = None, force: bool = False
) -> Path:
    """Consigue un libro (de internet o de un archivo), lo limpia y lo guarda. Devuelve la ruta.

    Escribe primero en `<archivo>.part` y recién al final lo renombra: si algo se corta a mitad
    de camino, nunca queda un libro a medio escribir.
    """
    path = dest_dir / source.filename
    if path.exists() and not force:
        print(f"{source.title}: ya está en {path}, no lo bajo de nuevo (--force lo reemplaza).")
        return path

    if from_file is not None:
        try:
            raw = from_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise SystemExit(
                f'{from_file} no está en UTF-8: en Gutenberg elegí "Plain Text UTF-8".'
            ) from None
        except OSError as err:
            raise SystemExit(f"No pude leer {from_file} ({err.strerror or err}).") from None
    else:
        print(f"{source.title}: bajando {source.url} ...")
        try:
            raw = download(source.url)
        # HTTPException: la conexión se cortó a mitad del libro (no es un OSError).
        except (URLError, OSError, HTTPException, UnicodeDecodeError) as err:
            raise SystemExit(
                f"No pude bajar {source.title} de {source.url} ({err}).\n"
                "Si no hay internet o Gutenberg no responde, bajalo a mano desde el navegador "
                f"(Plain Text UTF-8) y pasalo con: --book {source.key} --from-file ARCHIVO"
            ) from None
    try:
        text = clean(raw, source)
    except BookFormatError as err:
        raise SystemExit(f"{source.title}: {err}") from None

    dest_dir.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    part.replace(path)
    letters = f"{len(text):,}".replace(",", ".")
    print(
        f"{source.title}: {letters} letras ({len(set(text))} distintas), huella {fingerprint(text)}"
    )
    print(f'  empieza: "{text[:80]}..."')
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="Baja y limpia los Quijotes de Gutenberg.")
    parser.add_argument("--book", choices=[*BOOKS, "all"], default="all")
    parser.add_argument("--from-file", type=Path, help="usar un archivo ya bajado a mano")
    parser.add_argument("--force", action="store_true", help="reemplazar el libro si ya está")
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    args = parser.parse_args(argv)
    if args.from_file is not None and args.book == "all":
        parser.error("--from-file va con un solo libro: elegí cuál con --book")

    keys = list(BOOKS) if args.book == "all" else [args.book]
    for key in keys:
        fetch_book(BOOKS[key], args.books_dir, from_file=args.from_file, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
