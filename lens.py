"""La lupa: levanta la app y abre el navegador para ver qué letra cree el modelo que sigue.

Correr desde la carpeta neural_networks, con el .venv activado (o con el botón "Mini-GPT: la
lupa" de VS Code):

    python proyectos/p04_minigpt/lens.py
    python proyectos/p04_minigpt/lens.py --set temperature=1.5 shown=12    # otras perillas
    python proyectos/p04_minigpt/lens.py --set device=cpu                  # sin la GPU
    python proyectos/p04_minigpt/lens.py --model checkpoints/p04/fierro-ultimo/fierro.pt

La app queda en http://127.0.0.1:8000 (solo en esta compu). Para cortarla: Ctrl+C.

Carga los dos modelos de `models/` (el inglés es el que abre la página). `--model` suma otro: si
es de un libro que ya estaba, lo reemplaza.

Etapa 6, la demo online: la página vive en GitHub Pages y le habla a esta API, que corre en Render
(ver render.yaml). Ahí arranca con `--allow-origin`, la dirección de la página: el navegador solo
deja que una página le hable a una API de otro sitio si la API dice que esa página puede.
"""

import argparse
import json
import socket
import sys
import threading
import webbrowser
from pathlib import Path

import torch
import uvicorn

from minigpt.app.main import Shelf, create_app
from minigpt.books import BOOKS_DIR, QUIXOTES
from minigpt.config import LensConfig, with_overrides
from minigpt.device import pick_device
from minigpt.lens import Lens
from minigpt.origin import check_origin
from minigpt.writer import prepare

MODELS_DIR = Path(__file__).resolve().parent / "models"
HOST = "127.0.0.1"  # solo esta compu: nadie de la red de tu casa la ve
DEFAULT_PORT = 8000


def open_browser_soon(url: str) -> None:
    """Abre el navegador un segundo después, cuando el servidor ya está escuchando."""
    threading.Timer(1.0, webbrowser.open, (url,)).start()


def check_port_is_free(port: int, host: str = HOST) -> None:
    """Frena con un mensaje claro si el puerto ya está tomado (por ejemplo, la app ya abierta)."""
    with socket.socket() as probe:
        try:
            probe.bind((host, port))
        except OSError:
            raise ValueError(
                f"el puerto {port} está ocupado: ¿la app ya está abierta en otra terminal? "
                f"Cerrala (Ctrl+C) o usá otro puerto, por ejemplo --port {port + 1}"
            ) from None


def factory_models(models_dir: Path = MODELS_DIR) -> list[Path]:
    """Los dos modelos que vienen con el proyecto, el inglés primero."""
    return [models_dir / f"{key}.pt" for key in QUIXOTES]


def load_shelves(
    paths: list[Path], books_dir: Path, cfg: LensConfig, device: torch.device
) -> list[Shelf]:
    """Carga cada modelo con su libro y sus muestras. Un libro repetido se queda con el último."""
    shelves: dict[str, Shelf] = {}
    for path in paths:
        writer = prepare(path, books_dir, device)
        saved = path.with_name(f"{path.stem}-muestras.json")  # lo guarda train_gpt.py
        samples = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else None
        shelves[writer.source.key] = Shelf(lens=Lens(writer, cfg), samples=samples)
    return list(shelves.values())


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="La lupa de la próxima letra (etapa 5).")
    parser.add_argument(
        "--model",
        type=Path,
        action="append",
        default=[],
        help="sumar otro modelo, o reemplazar el de su libro (se puede repetir)",
    )
    parser.add_argument(
        "--set",
        action="extend",
        nargs="+",
        default=[],
        metavar="campo=valor",
        help="tocar perillas, por ejemplo --set temperature=1.5 shown=12",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="puerto (8000)")
    parser.add_argument(
        "--host",
        default=HOST,
        help="dónde escuchar: 127.0.0.1 = solo esta compu (adentro de Docker hace falta 0.0.0.0)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="URL",
        help="una página de otro sitio que puede usar la API, por ejemplo https://usuario.github.io",
    )
    parser.add_argument("--no-browser", action="store_true", help="no abrir el navegador")
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args(argv)

    try:
        cfg = with_overrides(LensConfig(), args.set)
        device = pick_device(cfg.device)
        origins = [check_origin(origin) for origin in args.allow_origin]
        check_port_is_free(args.port, args.host)  # antes de cargar los modelos, que tarda
        paths = factory_models(args.models_dir) + args.model
        shelves = load_shelves(paths, args.books_dir, cfg, device)
        app = create_app(shelves, cfg, allow_origins=origins)
    except FileNotFoundError as error:
        raise SystemExit(f"\nFalta un archivo: {error}") from None
    except (ValueError, RuntimeError) as error:  # ModelFileError también es un ValueError
        raise SystemExit(f"\nNo pude arrancar la lupa: {error}") from None

    place = "la GPU" if device.type == "cuda" else "la CPU"
    print(f"\nLa lupa, con las cuentas en {place}:")
    for shelf in shelves:
        card = shelf.lens.writer.loaded.card
        per_100 = (card.get("val") or {}).get("per_100", "?")
        print(f"  {shelf.lens.writer.source.title}: adivina {per_100} de cada 100 letras")
    for origin in origins:
        print(f"La página de {origin} puede usar la API")
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nAbrí {url}. Para cortar: Ctrl+C\n", flush=True)
    if not args.no_browser:
        open_browser_soon(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
