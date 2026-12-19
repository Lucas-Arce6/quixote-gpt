"""Un modelo listo para escribir, con su libro preparado para el control de "¿copia el libro?".

Lo usan el programa `write.py` (etapa 4) y la lupa (etapa 5). Es la mesa de trabajo del copista:
el modelo, el libro del que aprendió abierto al lado (para buscar lo copiado) y unos pasajes que
nunca leyó (la vara honesta). Acá no hay gráficos: la app no necesita matplotlib.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import torch

from minigpt.books import BOOKS, BookSource
from minigpt.config import WriteConfig
from minigpt.copycheck import BookIndex, CopyReport, CopySummary, check, passages, summarize
from minigpt.storage import Loaded, load_model_and_book
from minigpt.text import split_stretches


@dataclass
class Writer:
    """Un modelo listo para escribir, con su libro preparado para el control."""

    loaded: Loaded
    source: BookSource
    index: BookIndex  # lo que estudió (la pila de estudio): lo único que pudo memorizar
    exam: list[str]  # los tramos del examen: texto de verdad que el modelo nunca vio (la vara)
    device: torch.device

    @property
    def context(self) -> int:
        return self.loaded.model.block_size


def prepare(model_path: Path, books_dir: Path, device: torch.device) -> Writer:
    """Carga el modelo y prepara su libro: el índice de lo que estudió y la pila de examen.

    El libro sale de la ficha del modelo, y su huella tiene que coincidir (si no, el control
    compararía contra otro texto).
    """
    loaded, text = load_model_and_book(model_path, books_dir)
    train, _, test = split_stretches(loaded.vocab.encode(text))
    loaded.model.to(device)
    return Writer(
        loaded=loaded,
        source=BOOKS[loaded.card["book"]],
        index=BookIndex.from_texts(loaded.vocab.decode(stretch) for stretch in train),
        exam=[loaded.vocab.decode(stretch) for stretch in test],
        device=device,
    )


def judge(start: str, text: str, index: BookIndex, min_words: int) -> CopyReport:
    """El control de lo que escribió el modelo: sin la frase de arranque ni la palabra cortada.

    Si la frase termina en la mitad de una palabra ("Sanch") y el modelo la completa ("o dijo"),
    ese pedazo de palabra no se juzga. La última palabra tampoco: la letra 600 cae donde cae.
    """
    glued = bool(start) and bool(re.match(r"\w", start[-1]))
    return check(text, index, min_words=min_words, partial_head=glued, partial_tail=True)


def control(writer: Writer, cfg: WriteConfig) -> CopySummary:
    """La vara honesta: el control en pasajes de verdad del libro, que el modelo nunca vio.

    Del mismo largo que lo que escribe el modelo, comparados con el mismo estudio. Están
    cortados en cualquier letra: las palabras a medias de los bordes no se juzgan.
    """
    reports = [
        check(p, writer.index, min_words=cfg.min_words, partial_head=True, partial_tail=True)
        for p in passages(writer.exam, cfg.control, cfg.letters)
    ]
    return summarize(reports)
