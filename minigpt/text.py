"""Del texto a números, las tres pilas y las tandas.

Una red no lee letras: lee números. El vocabulario es el diccionario de bolsillo que le da un
número a cada letra distinta del libro (el espacio es el 0, la "a" algún otro, la "ñ" otro).

Después el libro se reparte en tres pilas, como en el Proyecto 2: el estudio (con lo que aprende),
el simulacro (para ver si va bien mientras aprende) y el examen (una sola vez, al final). Y para
aprender se le dan tandas: pedazos del libro tomados al azar, cada uno con su "respuesta" al lado,
que es el mismo pedazo corrido una letra (la letra que vino después de cada una).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import torch

# El libro se corta en bloques de 10.000 letras (unas 4 páginas) y se reparten de a 20: los
# primeros 18 al estudio, el 19.º al simulacro y el 20.º al examen. Así las tres pilas tienen
# texto de todo el libro (el principio, el medio y el final), no solo de los últimos capítulos.
SPLIT_CHUNK = 10_000
SPLIT_EVERY = 20
# Un libro corto (el Martín Fierro, 188.000 letras) no llega a 20 bloques de 10.000: el bloque se
# achica hasta que el libro dé al menos estas vueltas de 20 bloques.
SPLIT_MIN_ROUNDS = 5


@dataclass(frozen=True)
class Vocab:
    """El diccionario de bolsillo: cada letra distinta del libro tiene su número."""

    chars: str  # las letras distintas, ordenadas: su posición es su número

    @classmethod
    def from_text(cls, text: str) -> "Vocab":
        return cls("".join(sorted(set(text))))

    @property
    def size(self) -> int:
        return len(self.chars)

    @cached_property
    def _index(self) -> dict[str, int]:
        return {char: i for i, char in enumerate(self.chars)}

    def encode(self, text: str) -> torch.Tensor:
        """Convierte texto en números (un tensor de enteros, uno por letra)."""
        unknown = sorted(set(text) - set(self.chars))
        if unknown:
            names = ", ".join(f'"{char}"' for char in unknown)
            raise ValueError(
                f"estas letras no están en el libro, así que no tienen número: {names}"
            )
        index = self._index
        return torch.tensor([index[char] for char in text], dtype=torch.long)

    def decode(self, ids: Iterable[int] | torch.Tensor) -> str:
        """Convierte números en texto."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.chars[i] for i in ids)


@dataclass(frozen=True)
class Splits:
    """Las tres pilas del libro, ya en números."""

    train: torch.Tensor  # el estudio
    val: torch.Tensor  # el simulacro
    test: torch.Tensor  # el examen (no se mira hasta la etapa 4)


def split_chunk(letters: int, every: int = SPLIT_EVERY) -> int:
    """El largo de cada bloque del reparto: 10.000 letras, o menos si el libro es corto.

    Un Quijote (2 millones de letras) da diez vueltas de 20 bloques de 10.000. El Martín Fierro no
    llega ni a una: el bloque se achica para que dé SPLIT_MIN_ROUNDS vueltas (unas 1.900 letras).
    """
    return max(1, min(SPLIT_CHUNK, letters // (every * SPLIT_MIN_ROUNDS)))


def split_stretches(
    ids: torch.Tensor, chunk: int | None = None, every: int = SPLIT_EVERY
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Las tres pilas (estudio, simulacro, examen) como tramos de texto seguido del libro.

    Cada pila es una lista de tramos: 18 bloques seguidos de estudio, después uno de simulacro,
    uno de examen y vuelta a empezar. Dentro de un tramo el texto es el del libro tal cual; entre
    dos tramos de la misma pila hay texto de las otras pilas en el medio. Lo que busca frases
    (el control de "¿copia el libro?") tiene que mirar tramo por tramo: pegados, la última
    palabra de un tramo y la primera del siguiente formarían una frase que el libro no tiene.
    """
    if chunk is None:
        chunk = split_chunk(len(ids), every)
    piles: tuple[list[list[torch.Tensor]], ...] = ([], [], [])
    previous = None
    for i, block in enumerate(torch.split(ids, chunk)):
        place = i % every
        pile = 0 if place < every - 2 else (1 if place == every - 2 else 2)
        if pile != previous:
            piles[pile].append([])  # un tramo nuevo
        piles[pile][-1].append(block)
        previous = pile
    if not piles[1] or not piles[2]:
        raise ValueError(
            f"el texto es muy corto para tres pilas: con {len(ids)} letras no llega a "
            f"{every} bloques de {chunk} (hacen falta al menos {every * chunk - chunk + 1})"
        )
    train, val, test = ([torch.cat(stretch) for stretch in pile] for pile in piles)
    return train, val, test


def split_three(ids: torch.Tensor, chunk: int | None = None, every: int = SPLIT_EVERY) -> Splits:
    """Reparte el libro en estudio, simulacro y examen, por bloques (ver SPLIT_CHUNK).

    Sin `chunk`, el largo del bloque sale del largo del libro (`split_chunk`). Cada pila son sus
    tramos pegados (`split_stretches`).
    """
    train, val, test = split_stretches(ids, chunk, every)
    return Splits(train=torch.cat(train), val=torch.cat(val), test=torch.cat(test))


def study_sample(data: torch.Tensor, letters: int, pieces: int = 20) -> torch.Tensor:
    """Un pedazo fijo del estudio: `pieces` tramos seguidos, repartidos parejo por todo el libro.

    Sirve para tomarle al modelo la nota del estudio igual que la del simulacro (en modo examen y
    con el mismo largo), así las dos curvas se pueden comparar. Siempre devuelve el mismo pedazo.
    """
    if letters >= len(data):
        return data
    # Tramos casi iguales (los primeros, una letra más si no se reparte justo) y sus comienzos
    # repartidos parejo, del principio del libro hasta que el último termina en el final.
    sizes = [letters // pieces + (i < letters % pieces) for i in range(pieces)]
    starts = torch.linspace(0, len(data) - max(sizes), pieces).long().tolist()
    return torch.cat([data[start : start + size] for start, size in zip(starts, sizes)])


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Una tanda: `batch_size` pedazos al azar de `block_size` letras, y sus respuestas.

    `x` son los pedazos y `y` los mismos corridos una letra: en cada posición, `y` dice qué letra
    vino después. Así cada pedazo de 256 letras son 256 preguntas de "¿qué letra sigue?" a la vez.
    """
    if len(data) <= block_size:
        raise ValueError(
            f"el texto tiene {len(data)} letras y block_size pide pedazos de {block_size}: "
            "hace falta al menos una letra más que el pedazo (la respuesta de la última)"
        )
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    positions = starts[:, None] + torch.arange(block_size)
    x, y = data[positions], data[positions + 1]
    return x.to(device), y.to(device)
