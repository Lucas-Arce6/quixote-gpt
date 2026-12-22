"""La lupa: qué letra cree el modelo que sigue, a dónde miró para decidirlo y cómo salió el sorteo.

Es la ventanita de la cocina de un restaurante: el plato (la letra que se escribe) es el mismo de
la etapa 4, pero acá se ve cómo se prepara. Para un texto, muestra:

- **Las candidatas:** las letras con más chance, ya con la temperatura puesta (las barras).
- **A dónde miró:** cuánta atención le puso a cada letra anterior la última letra del texto, que
  es la que pregunta "¿qué sigue?". Una cabeza sola o el promedio de todas.
- **El sorteo:** al escribir, cada letra nueva viene con lo que se veía antes de tirar el dado.

Ojo: la atención dice a dónde miró cada cabeza, no por qué decidió lo que decidió.

Para contestar rápido no relee lo que ya leyó: toma apuntes (`minigpt/notebooks.py`).

Esta pieza no sabe nada de páginas ni de HTTP (eso es `minigpt/app/main.py`): recibe textos y
devuelve datos.
"""

import math
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch

from minigpt.books import SIMPLER_LETTERS, lens_start
from minigpt.config import LensConfig, WriteConfig
from minigpt.copycheck import CopyReport
from minigpt.notebooks import Notebooks
from minigpt.sampling import chances
from minigpt.writer import Writer, control, judge

# Qué cabeza se mira: (capa, cabeza), contando desde 1. `None`: el promedio de todas.
View = tuple[int, int] | None
REMEMBERED = 64  # cuántos textos recuerda la lupa para no volver a pensarlos


class UnknownLetters(ValueError):
    """El texto tiene letras que el libro no usa nunca: no tienen número, el modelo no las conoce."""

    def __init__(self, letters: tuple[str, ...]) -> None:
        super().__init__(f"the book never uses: {' '.join(letters)}")
        self.letters = letters


@dataclass(frozen=True)
class Candidate:
    """Una letra que puede seguir y la chance de que salga en el sorteo (de 0 a 1)."""

    letter: str
    chance: float


@dataclass(frozen=True)
class Look:
    """Lo que se ve con la lupa antes de tirar el dado."""

    candidates: tuple[Candidate, ...]  # de la más probable a la menos
    others: int  # cuántas letras quedaron afuera de las candidatas
    others_chance: float  # la chance de que salga alguna de esas
    # Cuánto miró a cada letra (suman 1). Es una por cada letra que recuerda: si el texto es más
    # largo que su memoria, son las últimas.
    attention: tuple[float, ...]


@dataclass(frozen=True)
class Step:
    """Una letra escrita por el modelo, con el sorteo del que salió."""

    letter: str
    chance: float  # la chance que tenía
    rank: int  # su puesto entre todas las letras (1 = era la favorita)
    look: Look  # lo que se veía antes de tirar el dado


def tidy(text: str) -> str:
    """Los mismos arreglos que se le hicieron al libro al limpiarlo.

    Comillas curvas y espacios duros (los pone el teclado del teléfono o Word) y tildes en dos
    partes (una "e" y un acento suelto que se dibujan juntos): para el modelo serían letras
    desconocidas.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text).translate(SIMPLER_LETTERS)


class Lens:
    """La lupa sobre un modelo ya entrenado."""

    def __init__(self, writer: Writer, cfg: LensConfig) -> None:
        self.writer = writer
        self.cfg = cfg
        self.model = writer.loaded.model.eval()  # modo examen: sin tapar números al azar
        self.vocab = writer.loaded.vocab
        self.notebooks = Notebooks(self.model, cfg.notebooks)
        # Recuerda los últimos textos que pensó: cambiar la temperatura o la cabeza es volver a
        # leer la misma respuesta, no hace falta preguntarle de nuevo al modelo.
        self._think = lru_cache(maxsize=REMEMBERED)(self.notebooks.read)

    def look(self, text: str, *, temperature: float, view: View = None) -> Look:
        """Las candidatas para la letra que sigue a `text` y a dónde miró el modelo."""
        self._check_view(view)
        thought = self._think(self._remembered(self._encode(text)))
        return self._see(thought, temperature, view)[0]

    def write(
        self, text: str, letters: int, *, temperature: float, seed: int, view: View = None
    ) -> Iterator[Step]:
        """Escribe hasta `letters` letras después de `text`, de a una, cada una con su sorteo.

        Es el lazo de `generate` (etapa 4) contado en cámara lenta: con la misma semilla escribe
        lo mismo, hasta que el texto no entra en su memoria (`generate` olvida de a una letra y la
        lupa de a `forget`, que es mucho más rápido). Las letras se piensan a medida que se piden:
        si quien las pide frena, el modelo también. Los errores del pedido saltan al llamarla,
        antes de la primera letra.
        """
        self._check_view(view)
        ids = self._encode(text)
        chances(torch.zeros(1), temperature)  # una temperatura mal puesta, también
        return self._write(ids, letters, temperature, seed, view)

    def check(self, start: str, text: str) -> CopyReport:
        """ "¿Copia el libro?" para lo que escribió el modelo (`text`) después de `start`."""
        return judge(start, text, self.writer.index, self.cfg.min_words)

    def describe(self) -> dict[str, Any]:
        """La ficha del modelo para la página."""
        card, source = self.writer.loaded.card, self.writer.source
        honest = control(self.writer, WriteConfig(min_words=self.cfg.min_words))
        return {
            "key": source.key,
            "title": source.title,
            "language": source.language,
            "start": lens_start(source.key),
            "parameters": card.get("parameters"),
            "layers": self.model.cfg.n_layer,
            "heads": self.model.cfg.n_head,
            "memory": self.model.block_size,
            "vocabulary": self.vocab.size,
            "per_100": (card.get("val") or {}).get("per_100"),
            "best_step": card.get("best_step"),  # qué momento del entrenamiento se guardó
            "book_copied": honest.copied,  # la vara honesta: cuánto "se copia" el propio libro
        }

    def _write(
        self, ids: tuple[int, ...], letters: int, temperature: float, seed: int, view: View
    ) -> Iterator[Step]:
        generator = torch.Generator().manual_seed(seed)
        for _ in range(letters):
            # Sin pasar por los textos recordados (`_think`): cada letra es un texto nuevo que no se
            # vuelve a pedir, y desalojaría a los que sí.
            thought = self.notebooks.read(self._remembered(ids))
            look, loaded = self._see(thought, temperature, view)
            drawn = int(torch.multinomial(loaded, 1, generator=generator))  # se tira el dado
            chance = loaded[drawn]
            # Con empates, su puesto es el que tiene en la lista de candidatas que se muestra.
            rank = torch.argsort(loaded, descending=True, stable=True).tolist().index(drawn) + 1
            yield Step(self.vocab.chars[drawn], chance.item(), rank, look)
            ids = (*ids, drawn)

    def _see(
        self, thought: tuple[torch.Tensor, torch.Tensor], temperature: float, view: View
    ) -> tuple[Look, torch.Tensor]:
        """Lo que se ve en lo que pensó el modelo, y el dado cargado `(V,)` para tirarlo."""
        logits, maps = thought
        loaded = chances(logits, temperature)
        order = torch.argsort(loaded, descending=True, stable=True)[: self.cfg.shown].tolist()
        shown = loaded[order]
        attention = maps.mean(dim=(0, 1)) if view is None else maps[view[0] - 1, view[1] - 1]
        look = Look(
            candidates=tuple(
                Candidate(self.vocab.chars[i], chance) for i, chance in zip(order, shown.tolist())
            ),
            others=self.vocab.size - len(order),
            others_chance=max(0.0, 1 - shown.sum().item()),
            attention=tuple(attention.tolist()),
        )
        return look, loaded

    def _remembered(self, ids: tuple[int, ...]) -> tuple[int, ...]:
        """La parte del texto que entra en su memoria: todo, o las últimas letras si es largo.

        Cuando no entra, olvida las más viejas de a `forget` (como mucho, media memoria). Depende
        solo del largo del texto: mirar un texto y llegar a él escribiendo dan lo mismo.
        """
        memory = self.model.block_size
        extra = len(ids) - memory
        if extra <= 0:
            return ids
        forget = max(1, min(self.cfg.forget, memory // 2))
        return ids[math.ceil(extra / forget) * forget :]

    def _encode(self, text: str) -> tuple[int, ...]:
        text = tidy(text)
        if not text:
            raise ValueError("empty text: the model needs at least one letter to look at")
        unknown = tuple(sorted(set(text) - set(self.vocab.chars)))
        if unknown:
            raise UnknownLetters(unknown)
        return tuple(self.vocab.encode(text).tolist())

    def _check_view(self, view: View) -> None:
        if view is None:
            return
        layers, heads = self.model.cfg.n_layer, self.model.cfg.n_head
        if not (1 <= view[0] <= layers and 1 <= view[1] <= heads):
            raise ValueError(f"layer goes from 1 to {layers} and head from 1 to {heads}: {view}")
