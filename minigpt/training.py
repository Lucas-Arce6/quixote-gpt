"""El lazo de entrenamiento: tanda, apuesta, sorpresa, corrección. Y otra vez.

Es el mismo para el bigrama y para el GPT:

1. Se saca una tanda de pedazos del libro al azar (con su letra siguiente en cada posición).
2. El modelo apuesta en cada posición qué letra viene.
3. Se mide la sorpresa promedio con la letra que vino de verdad.
4. La sorpresa se reparte hacia atrás (como en el Proyecto 2) y cada número del modelo se corre
   un poquito para sorprenderse menos la próxima vez. `lr` es el tamaño de ese poquito.

Cada `eval_every` pasos se toma el simulacro (texto que nunca usa para corregirse): si el estudio
baja y el simulacro no, está memorizando en vez de aprender.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from minigpt.config import TrainConfig
from minigpt.device import pick_device
from minigpt.metrics import Score, evaluate
from minigpt.text import Splits, get_batch


@dataclass(frozen=True)
class EvalPoint:
    """Una medición durante el entrenamiento."""

    step: int
    train_loss: float | None  # la sorpresa promedio en las tandas desde la medición anterior
    val: Score  # la nota en el simulacro
    seconds: float  # desde que arrancó el entrenamiento


def train(
    model: nn.Module,
    splits: Splits,
    cfg: TrainConfig,
    *,
    block_size: int,
    on_eval: Callable[[EvalPoint], None] | None = None,
) -> list[EvalPoint]:
    """Entrena `model` con el estudio y devuelve las mediciones del simulacro.

    `block_size` es el largo de los pedazos (la memoria del modelo): viene de la caja del modelo
    (`GPTConfig` o `BigramConfig`), así el modelo y sus tandas nunca quedan de largos distintos.

    La semilla fija las tandas (con su propio generador) y todo lo que el modelo sortee mientras
    entrena, como el dropout (con la semilla general de torch). Los pesos iniciales se sortean al
    construir el modelo, antes de llegar acá: el programa fija la semilla antes de construirlo.
    """
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    generator = torch.Generator().manual_seed(cfg.seed)
    history: list[EvalPoint] = []
    started = time.perf_counter()
    running, batches = torch.zeros((), device=device), 0

    def measure(step: int) -> None:
        nonlocal running, batches
        val = evaluate(model, splits.val, cfg.batch_size, block_size, device)
        train_loss = (running / batches).item() if batches else None
        point = EvalPoint(step, train_loss, val, time.perf_counter() - started)
        history.append(point)
        if on_eval is not None:
            on_eval(point)
        running, batches = torch.zeros((), device=device), 0

    measure(0)
    for step in range(1, cfg.steps + 1):
        x, y = get_batch(splits.train, cfg.batch_size, block_size, generator, device)
        logits = model(x)  # (B, T, V): la apuesta en cada posición
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # la sorpresa
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # repartir la culpa hacia atrás
        optimizer.step()  # correr cada número un poquito
        running, batches = running + loss.detach(), batches + 1
        if step % cfg.eval_every == 0 or step == cfg.steps:
            measure(step)
    return history
