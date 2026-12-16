"""Los primeros modelos: los que cuentan.

- **La letra más común** (`Unigram`): no mira nada. Siempre apuesta lo mismo: mucho al espacio y
  a la "e", poco a la "z". Es el que contesta "e" sin escuchar la pregunta.
- **El bigrama contado** (`CountedBigram`): mira solo la última letra. Es una planilla de
  "después de esta letra, qué vino cuántas veces": después de "q" casi siempre "u"; después de
  "n" muchas cosas. Se arma contando todo el libro una vez, sin entrenar.

Los dos cumplen el trato de todos los modelos (ver `metrics.py`): reciben `(B, T)` y devuelven
`(B, T, V)`, los logaritmos de cuánto apuestan a cada letra.
"""

import torch
from torch import nn


def count_pairs(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """La planilla de parejas: cuántas veces la letra de la columna vino después de la de la fila."""
    pairs = ids[:-1] * vocab_size + ids[1:]
    counts = torch.bincount(pairs, minlength=vocab_size * vocab_size)
    return counts.reshape(vocab_size, vocab_size)


def pair_shares(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """De lo que vino después de cada letra (fila), qué parte fue cada una (columna). Sin suavizar.

    Es el libro tal cual, para dibujarlo: si después de la "q" siempre vino la "u", da 1. El
    bigrama contado reparte además una ficha de suavizado en cada casilla (para que ninguna pareja
    valga cero en el simulacro), y en una letra poco común eso se nota: no sirve para el dibujo.
    Una letra que nunca tuvo siguiente da una fila de NaN (en el dibujo, en blanco).
    """
    counts = count_pairs(ids, vocab_size).double()
    return (counts / counts.sum(dim=1, keepdim=True)).float()


def _check_smoothing(smoothing: float) -> None:
    if smoothing <= 0:
        raise ValueError(
            f'"smoothing" tiene que ser mayor que 0, y llegó "{smoothing}": con 0, una letra que '
            "nunca tuvo siguiente deja su fila vacía y la cuenta da NaN"
        )


class Unigram(nn.Module):
    """La letra más común: la misma apuesta siempre, mire lo que mire."""

    def __init__(self, log_probs: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("log_probs", log_probs)  # (V,)

    @classmethod
    def from_ids(cls, ids: torch.Tensor, vocab_size: int, smoothing: float) -> "Unigram":
        _check_smoothing(smoothing)
        counts = torch.bincount(ids, minlength=vocab_size).double() + smoothing
        return cls((counts / counts.sum()).log().float())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.log_probs.expand(*idx.shape, -1).contiguous()


class CountedBigram(nn.Module):
    """El bigrama contado: la planilla de qué letra vino después de cuál."""

    def __init__(self, log_probs: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("log_probs", log_probs)  # (V, V): fila = letra de ahora

    @classmethod
    def from_ids(cls, ids: torch.Tensor, vocab_size: int, smoothing: float) -> "CountedBigram":
        _check_smoothing(smoothing)
        # El suavizado suma unas fichas a cada casilla: así ninguna pareja vale cero.
        counts = count_pairs(ids, vocab_size).double() + smoothing
        return cls((counts / counts.sum(dim=1, keepdim=True)).log().float())

    @property
    def probs(self) -> torch.Tensor:
        """La planilla en probabilidades: cada fila suma 1."""
        return self.log_probs.exp()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # Para cada letra, su fila de la planilla: la apuesta de qué viene después.
        return self.log_probs[idx]


class LearnedBigram(nn.Module):
    """El bigrama que aprende: la misma planilla, pero no se cuenta, se aprende corrigiendo.

    Arranca con la planilla en cero (apuesta parejo a todas las letras, como el azar). En cada
    tanda ve qué letra vino de verdad después de cada una y corre un poquito sus números hacia
    ahí. Después de unos cientos de tandas llega a la misma planilla que contando: es el primer
    modelo que aprende, y lo hace con el mismo lazo que va a usar el GPT.
    """

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)  # fila = letra de ahora
        nn.init.zeros_(self.table.weight)  # todo en cero: adivina al azar en el paso 0

    @property
    def probs(self) -> torch.Tensor:
        """La planilla aprendida en probabilidades: cada fila suma 1."""
        return torch.softmax(self.table.weight.detach(), dim=1)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # Para cada letra, su fila: cuánto apuesta a cada siguiente (antes de pasar a chances).
        return self.table(idx)
