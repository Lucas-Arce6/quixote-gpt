"""Etapa 6: arma la página de la demo online, para GitHub Pages.

La página es la misma de la lupa (`minigpt/app/static/`), copiada a una carpeta aparte con dos
agregados:

- **Dónde está la API.** Con `lens.py`, la página y la API viven juntas y se encuentran solas. En la
  demo online viven separadas: la página en GitHub Pages (gratis, abre al instante) y la API en
  Render (gratis, pero se duerme). Es un local con la cocina en otra cuadra: la vidriera abre
  siempre, y si la cocina estaba cerrada, un cartel avisa que se están prendiendo los hornos.
- **La primera visita, guardada** (`first-visit.json`): los platos de muestra en la vidriera. Lo que
  la API contestaría al abrir (las apuestas de la frase inicial y "cómo aprendió a escribir") se
  calcula acá con los modelos de verdad. Mientras la cocina se prende, ya hay algo para mirar.

    python build_page.py --api https://quixote-gpt.onrender.com   # build/page

Para probar la demo entera en la compu, dos terminales (o el botón "Mini-GPT: la demo online en la
compu" de VS Code, que abre las dos):

    python lens.py --port 8010 --allow-origin http://127.0.0.1:8011 --no-browser
    python build_page.py --api http://127.0.0.1:8010 --serve 8011

La segunda arma la página en una carpeta temporal, la sirve en http://127.0.0.1:8011 y abre el
navegador. Si no prendés la primera (la API), la página muestra el cartel de "despertando".
"""

import argparse
import functools
import html
import json
import shutil
import tempfile
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from lens import MODELS_DIR, factory_models, load_shelves
from minigpt.app.main import STATIC, first_visit
from minigpt.books import BOOKS_DIR
from minigpt.config import LensConfig
from minigpt.origin import check_origin

PREVIEW = Path(__file__).resolve().parent / "docs" / "media" / "preview.png"
EMPTY_API = '<meta name="quixote-gpt-api" content="">'
# La barra de arriba y la pantalla de espera: las publica el portfolio (Lucas-Arce6.github.io) en el
# mismo dominio que esta página. Si el archivo no está, la página anda igual, con su encabezado.
FRAME = '<script src="/frame.js" data-project="quixote-gpt"></script>'
TITLE = "quixote-gpt: which letter comes next?"
SUMMARY = (
    "A small GPT written from scratch that learned to write from Don Quixote. "
    "See its bets for the next letter and where it looked. By Lucas Arce."
)


def saved_visit(models: list[Path], books_dir: Path = BOOKS_DIR) -> dict[str, Any]:
    """La primera visita, calculada en la CPU con los modelos de verdad (perillas de fábrica)."""
    cfg = LensConfig()
    return first_visit(load_shelves(models, books_dir, cfg, torch.device("cpu")), cfg)


def build_page(
    api: str, out: Path, visit: dict[str, Any], site: str | None = None, static: Path = STATIC
) -> Path:
    """Arma la página en `out` y devuelve su index.html.

    `site` es la dirección donde va a quedar publicada: con ella se suman las etiquetas que usan
    LinkedIn y compañía para mostrar la imagen y el título cuando alguien comparte el link, y la
    barra del portfolio. `out` tiene que estar vacía o no existir: así nunca pisa una carpeta con
    otras cosas.
    """
    api = check_origin(api)
    page = (static / "index.html").read_text(encoding="utf-8")
    if page.count(EMPTY_API) != 1:
        raise ValueError(f"no encuentro {EMPTY_API} (una sola vez) en {static / 'index.html'}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out.as_posix()} ya tiene cosas: borrala o elegí otra con --out")
    tags = [f'<meta name="quixote-gpt-api" content="{html.escape(api, quote=True)}">']
    shutil.copytree(static, out, dirs_exist_ok=True)
    if site is not None:
        tags += share_tags(site.rstrip("/"))
        shutil.copyfile(PREVIEW, out / "preview.png")
        page = page.replace("<body>", f"<body>\n  {FRAME}", 1)
    index = out / "index.html"
    index.write_text(page.replace(EMPTY_API, "\n  ".join(tags)), encoding="utf-8")
    (out / "first-visit.json").write_text(json.dumps(visit, ensure_ascii=False), encoding="utf-8")
    return index


def share_tags(site: str) -> list[str]:
    """Las etiquetas Open Graph: lo que se ve al compartir el link."""
    content = {
        "og:type": "website",
        "og:url": f"{site}/",
        "og:title": TITLE,
        "og:description": SUMMARY,
        "og:image": f"{site}/preview.png",
    }
    return [
        f'<meta property="{name}" content="{html.escape(value, quote=True)}">'
        for name, value in content.items()
    ] + ['<meta name="twitter:card" content="summary_large_image">']


def serve_folder(folder: Path, port: int, browser: bool = True) -> None:
    """Sirve `folder` en http://127.0.0.1:<port> (solo esta compu) hasta Ctrl+C."""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(folder))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        url = f"http://127.0.0.1:{port}"
        print(f"\nAbrí {url}. Para cortar: Ctrl+C\n", flush=True)
        if browser:
            threading.Timer(1.0, webbrowser.open, (url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Arma la página de la demo online (etapa 6).")
    parser.add_argument(
        "--api",
        required=True,
        help="dónde está la API, por ejemplo https://quixote-gpt.onrender.com",
    )
    parser.add_argument("--site", help="dónde va a quedar publicada (para compartir el link)")
    parser.add_argument(
        "--out", type=Path, default=Path("build/page"), help="dónde dejarla (build/page)"
    )
    parser.add_argument(
        "--serve",
        type=int,
        metavar="PUERTO",
        help="armarla en una carpeta temporal y servirla en este puerto, para probarla",
    )
    parser.add_argument("--no-browser", action="store_true", help="con --serve, no abrirla")
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args(argv)
    try:
        check_origin(args.api)  # antes de cargar los modelos, que tarda
        visit = saved_visit(factory_models(args.models_dir), args.books_dir)
        if args.serve is None:
            index = build_page(args.api, args.out, visit, args.site)
            print(f"La página quedó en {index.parent.as_posix()}, hablándole a {args.api}")
            return
        with tempfile.TemporaryDirectory(prefix="quixote-gpt-page-") as folder:
            index = build_page(args.api, Path(folder) / "page", visit, args.site)
            print(f"La página le habla a la API de {args.api}")
            serve_folder(index.parent, args.serve, browser=not args.no_browser)
    except FileNotFoundError as error:
        raise SystemExit(f"\nFalta un archivo: {error}") from None
    except (ValueError, OSError) as error:
        raise SystemExit(f"\nNo pude armar o servir la página: {error}") from None


if __name__ == "__main__":
    main()
