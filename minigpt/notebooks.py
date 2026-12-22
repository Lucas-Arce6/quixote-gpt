"""Los cuadernos de apuntes: lo que el modelo leyó hace poco, para no releer lo que no cambió.

Sin apuntes, escribir una letra es releer toda la hoja: con 256 letras, 70 milésimas de segundo de
un procesador entero, y más de un segundo en el servidor gratis de la demo. Con apuntes (`Memory`,
en `model.py`) se piensa solo la letra nueva: 15 veces menos trabajo.

El que escribe en la página casi siempre agrega algo al final de lo que ya había. Por eso, antes de
leer un texto, se busca el cuaderno que empieza igual:

- si el texto nuevo es ese cuaderno **más algo**, se sigue escribiendo en el mismo cuaderno;
- si empieza igual y después **se separa** (borraron unas letras, o es otra persona que arrancó con
  la misma frase), se copia la parte que sirve a otro cuaderno y el primero queda como estaba;
- si ninguno se parece, se empieza uno en blanco.

Se guardan pocos (cada uno ocupa unos 5 MB): cuando sobran, se tira el que hace más que no se usa.
Nunca cambia el resultado, solo cuánto se tarda.
"""

from dataclasses import dataclass
from threading import Lock

import torch

from minigpt.model import GPT, Memory

# Un solo modelo piensa a la vez, aunque haya varios libros y varias visitas. Con la décima de
# procesador del servidor gratis, cuatro visitas pensando juntas se estorban: escribían 1,8 letras
# por segundo cada una (7 entre todas), contra 17 de una sola. En fila escriben 4 cada una (16
# entre todas): cada visita espera a lo sumo una letra de cada otra.
THINKING = Lock()


@dataclass
class Notebook:
    """Un cuaderno: qué letras tiene leídas y los apuntes de esas letras."""

    ids: tuple[int, ...]
    memory: Memory


class Notebooks:
    """Los cuadernos de un modelo. Los pueden usar varios pedidos a la vez."""

    def __init__(self, model: GPT, keep: int) -> None:
        self._model = model
        self._keep = keep  # cuántos se guardan
        # Del que hace más que no se usa al más reciente. Mientras alguien escribe en un cuaderno,
        # no está en la lista: dos pedidos nunca comparten uno.
        self._shelf: list[Notebook] = []
        self._lock = Lock()

    @torch.no_grad()
    def read(self, ids: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """Lee un texto que entra en la memoria y contesta por su última letra.

        Devuelve las apuestas crudas `(V,)` y a quién miró `(capas, cabezas, T)`.
        """
        notebook = self._take(ids)
        fresh = ids[len(notebook.ids) :]  # lo único que hay que leer
        device = next(self._model.parameters()).device
        with THINKING:
            logits, maps = self._model(
                torch.tensor([fresh], device=device), return_attention=True, memory=notebook.memory
            )
        # Si la lectura falla, no llega hasta acá: un cuaderno a medio anotar no vuelve al estante.
        notebook.ids = ids
        self._put_back(notebook)
        # `.clone()`: en la CPU, `.cpu()` no copia, y quien guarde la última fila se quedaría con
        # los mapas enteros (unos 9 MB por texto).
        return logits[0, -1].cpu().clone(), maps[0, :, :, -1].cpu().clone()

    def _take(self, ids: tuple[int, ...]) -> Notebook:
        """Un cuaderno que ya tiene leído todo lo que se pueda del comienzo de `ids`."""
        # La última letra se lee siempre: en los apuntes no quedan sus apuestas.
        start = ids[:-1]
        with self._lock:
            same = [_same_start(book.ids, start) for book in self._shelf]
            most = max(same, default=0)
            if most == 0:
                return Notebook((), Memory(self._model.cfg))
            best = same.index(most)
            if most == len(self._shelf[best].ids):
                return self._shelf.pop(best)  # el texto nuevo es este cuaderno más algo
            memory = Memory(self._model.cfg)
            memory.copy_start(self._shelf[best].memory, most)
            return Notebook(ids[:most], memory)

    def _put_back(self, notebook: Notebook) -> None:
        with self._lock:
            self._shelf.append(notebook)
            del self._shelf[: -self._keep]


def _same_start(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Cuántas letras tienen iguales desde el principio."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))
