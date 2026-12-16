"""Escribir: el modelo agrega una letra por vez, sorteándola según cuánto apuesta a cada una.

No elige siempre su favorita: tira un dado cargado con sus apuestas. Si después de "Sanch" le da
95 % a la "o", casi siempre sale "o"; pero a veces sale otra cosa, y eso le da variedad.

La temperatura carga más o menos el dado: menos de 1 lo vuelve prudente (casi siempre la
favorita, y termina repitiéndose); más de 1 lo vuelve alocado (salen letras que no van).
"""

import itertools

import torch
from torch import nn


@torch.no_grad()
def generate(
    model: nn.Module,
    start: torch.Tensor,
    letters: int,
    *,
    context: int,
    temperature: float = 1.0,
    generator: torch.Generator,
) -> torch.Tensor:
    """Escribe `letters` letras después de `start` y devuelve solo las nuevas.

    En cada paso el modelo mira las últimas `context` letras (el bigrama, 1; el GPT, su
    `block_size`).
    """
    if temperature <= 0:
        raise ValueError(f'"temperature" tiene que ser mayor que 0, y llegó "{temperature}"')
    if len(start) == 0:
        raise ValueError("hace falta al menos una letra para empezar a escribir")
    first = next(itertools.chain(model.parameters(), model.buffers()), None)
    device = first.device if first is not None else torch.device("cpu")
    was_training = model.training
    model.eval()
    ids = start.to(device)
    try:
        for _ in range(letters):
            logits = model(ids[-context:][None])[0, -1]  # la apuesta para la letra que sigue
            chances = torch.softmax(logits.float() / temperature, dim=-1).cpu()
            following = torch.multinomial(chances, 1, generator=generator)  # el dado cargado
            ids = torch.cat([ids, following.to(device)])
    finally:
        model.train(was_training)  # como estaba, aunque algo falle en el medio
    return ids[len(start) :].cpu()
