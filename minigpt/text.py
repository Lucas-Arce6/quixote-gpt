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


def split_three(ids: torch.Tensor, chunk: int = SPLIT_CHUNK, every: int = SPLIT_EVERY) -> Splits:
    """Reparte el libro en estudio, simulacro y examen, por bloques (ver SPLIT_CHUNK)."""
    blocks = torch.split(ids, chunk)
    train = [b for i, b in enumerate(blocks) if i % every < every - 2]
    val = [b for i, b in enumerate(blocks) if i % every == every - 2]
    test = [b for i, b in enumerate(blocks) if i % every == every - 1]
    if not val or not test:
        raise ValueError(
            f"el texto es muy corto para tres pilas: con {len(ids)} letras no llega a "
            f"{every} bloques de {chunk} (hacen falta al menos {every * chunk - chunk + 1})"
        )
    return Splits(train=torch.cat(train), val=torch.cat(val), test=torch.cat(test))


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
