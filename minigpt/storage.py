"""Guardar y cargar un GPT entrenado, con su ficha.

Un modelo guardado es como un frasco de conserva con la etiqueta pegada: adentro van los números
que aprendió y, en la etiqueta, todo lo necesario para volver a usarlo sin adivinar nada: su
vocabulario (qué número es cada letra), su forma (`GPTConfig`) y la ficha (de qué libro aprendió,
la huella del libro, cuántos pasos, cuánto tardó y su nota en el simulacro).

Se guarda solo con tensores, textos y números (nada de objetos de Python): así se carga con
`weights_only=True`, la forma segura de abrir un archivo de PyTorch.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from minigpt.books import BOOKS, BOOKS_DIR, fingerprint, load_book
from minigpt.config import GPTConfig
from minigpt.model import GPT
from minigpt.text import SPLIT_EVERY, Vocab, split_chunk

FORMAT = "quixote-gpt/1"  # cambia si cambia lo que hay adentro del archivo


class ModelFileError(ValueError):
    """El archivo existe pero no es un modelo de este proyecto (o está roto)."""


@dataclass
class Loaded:
    """Un modelo cargado, listo para escribir."""

    model: GPT  # en modo examen y en fp32, en la CPU
    vocab: Vocab
    gpt_cfg: GPTConfig
    card: dict[str, Any]


def save_model(
    path: Path, model: GPT, vocab: Vocab, card: dict[str, Any], *, half: bool = False
) -> Path:
    """Guarda el modelo con su vocabulario, su forma y su ficha. Devuelve la ruta.

    Con `half=True` los números van en fp16: el archivo pesa la mitad (unos 22 MB para el de
    fábrica) y las apuestas cambian en el tercer decimal. Es lo que usa la app. El modelo en uso
    no se toca: se guarda una copia.
    """
    weights = {}
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().to("cpu", copy=True)
        weights[name] = tensor.half() if half and tensor.is_floating_point() else tensor
    payload = {
        "format": FORMAT,
        "vocab": vocab.chars,
        "gpt": asdict(model.cfg),
        "card": card,
        "weights": weights,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    torch.save(payload, part)
    part.replace(path)  # nunca queda un modelo a medio escribir
    return path


def load_model(path: Path) -> Loaded:
    """Carga un modelo guardado con `save_model`, en la CPU, en fp32 y en modo examen."""
    if not path.exists():
        raise FileNotFoundError(
            f"no está {path}: entrenalo con python proyectos/p04_minigpt/train_gpt.py"
        )
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:  # noqa: BLE001 (lo que sea que no se deje abrir no es un modelo)
        raise ModelFileError(f"{path} no es un modelo guardado por train_gpt.py ({err})") from None
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ModelFileError(f"{path} no es un modelo guardado por train_gpt.py")
    vocab = Vocab(payload["vocab"])
    gpt_cfg = GPTConfig(**payload["gpt"])
    model = GPT(vocab.size, gpt_cfg)
    weights = {
        name: tensor.float() if tensor.is_floating_point() else tensor
        for name, tensor in payload["weights"].items()
    }
    model.load_state_dict(weights)
    model.eval()
    return Loaded(model=model, vocab=vocab, gpt_cfg=gpt_cfg, card=payload["card"])


def load_model_and_book(path: Path, books_dir: Path = BOOKS_DIR) -> tuple[Loaded, str]:
    """Carga un modelo y el libro del que aprendió, y comprueba que es el mismo libro.

    El libro sale de la ficha y su huella tiene que coincidir: si el libro cambió desde que se
    entrenó, las tres pilas ya no son las mismas (el examen podría tener texto que estudió).
    """
    loaded = load_model(path)
    key = loaded.card.get("book")
    if key not in BOOKS:
        raise ModelFileError(f"{path}: la ficha no dice de qué libro aprendió")
    text = load_book(key, books_dir)
    if fingerprint(text) != loaded.card.get("fingerprint"):
        raise ModelFileError(
            f"{path} aprendió con otra versión de {BOOKS[key].title} (la huella del libro no "
            "coincide): las pilas de estudio, simulacro y examen no serían las mismas"
        )
    # Las fichas desde la etapa 4 anotan cómo se repartió el libro; las de antes, no (se
    # entrenaron con el mismo reparto que hay hoy).
    if "split" in loaded.card and loaded.card["split"] != book_split(text):
        raise ModelFileError(
            f"{path} se entrenó con otro reparto del libro en tres pilas ({loaded.card['split']}, "
            f"hoy {book_split(text)}): el examen podría tener texto que estudió"
        )
    return loaded, text


def book_split(text: str) -> dict[str, int]:
    """Cómo se reparte un libro en tres pilas: el largo de cada bloque y cada cuántos se toman."""
    return {"chunk": split_chunk(len(text)), "every": SPLIT_EVERY}
