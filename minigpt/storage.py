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

from minigpt.config import GPTConfig
from minigpt.model import GPT
from minigpt.text import Vocab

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
