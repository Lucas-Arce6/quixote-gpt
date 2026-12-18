"""Escribir: el modelo agrega una letra por vez, sorteándola según cuánto apuesta a cada una.

No elige siempre su favorita: tira un dado cargado con sus apuestas. Si después de "Sanch" le da
95 % a la "o", casi siempre sale "o"; pero a veces sale otra cosa, y eso le da variedad.

Dos perillas cargan el dado antes de tirarlo (`chances`):

- **La temperatura** carga más o menos el dado: menos de 1 lo vuelve prudente (casi siempre la
  favorita, y termina repitiéndose); más de 1 lo vuelve alocado (salen letras que no van).
- **`top_k`** saca del dado todas las caras menos las k mejores: con `top_k=5` solo pueden salir
  las 5 letras que más apuesta, y las locas (las que apuesta casi nada) no salen nunca. Con
  `top_k=1` sale siempre la favorita. Con 0, todas.
"""

import itertools

import torch
from torch import nn


def chances(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0) -> torch.Tensor:
    """Las chances de cada letra después de cargar el dado: cada fila suma 1.

    Recibe las apuestas crudas del modelo para la próxima letra `(..., V)` y devuelve, para cada
    letra, la chance de que salga en el sorteo `(..., V)`. Las letras que `top_k` deja afuera
    quedan con chance 0.
    """
    if temperature <= 0:
        raise ValueError(f'"temperature" tiene que ser mayor que 0, y llegó "{temperature}"')
    if not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f'"top_k" tiene que ser un entero de 0 (todas) para arriba: "{top_k}"')
    # Dividir por la temperatura estira o aplasta las diferencias entre las apuestas: con 0,5 las
    # diferencias se duplican (la favorita se lleva casi todo); con 2 se achican a la mitad (las
    # chances quedan más parejas).
    logits = logits.float() / temperature
    if 0 < top_k < logits.size(-1):
        # Las k mejores se quedan con su apuesta; el resto pasa a "menos infinito" (chance 0).
        best = torch.topk(logits, top_k, dim=-1)
        kept = torch.full_like(logits, float("-inf"))
        logits = kept.scatter(-1, best.indices, best.values)
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def letter_chances(
    model: nn.Module,
    ids: torch.Tensor,
    *,
    context: int,
    temperature: float = 1.0,
    top_k: int = 0,
) -> torch.Tensor:
    """Las chances de la próxima letra después de `ids`, con el dado ya cargado `(V,)`.

    El modelo mira solo las últimas `context` letras. Es lo que dibuja la lupa: las barras de
    las candidatas, antes del sorteo.
    """
    device = _device_of(model)
    was_training = model.training
    model.eval()
    try:
        logits = model(ids[-context:].to(device)[None])[0, -1]
    finally:
        model.train(was_training)
    return chances(logits, temperature, top_k).cpu()


@torch.no_grad()
def generate(
    model: nn.Module,
    start: torch.Tensor,
    letters: int,
    *,
    context: int,
    temperature: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator,
) -> torch.Tensor:
    """Escribe `letters` letras después de `start` y devuelve solo las nuevas.

    En cada paso el modelo mira las últimas `context` letras (el bigrama, 1; el GPT, su
    `block_size`), se cargan las chances con la temperatura y `top_k`, y se tira el dado.
    """
    chances(torch.zeros(1), temperature, top_k)  # perillas mal puestas: el error antes de empezar
    if len(start) == 0:
        raise ValueError("hace falta al menos una letra para empezar a escribir")
    device = _device_of(model)
    was_training = model.training
    model.eval()
    ids = start.to(device)
    try:
        for _ in range(letters):
            logits = model(ids[-context:][None])[0, -1]  # la apuesta para la letra que sigue
            loaded = chances(logits, temperature, top_k).cpu()  # el dado cargado
            following = torch.multinomial(loaded, 1, generator=generator)  # y se tira
            ids = torch.cat([ids, following.to(device)])
    finally:
        model.train(was_training)  # como estaba, aunque algo falle en el medio
    return ids[len(start) :].cpu()


def _device_of(model: nn.Module) -> torch.device:
    """Dónde están los números del modelo (la CPU si no tiene ninguno)."""
    first = next(itertools.chain(model.parameters(), model.buffers()), None)
    return first.device if first is not None else torch.device("cpu")
