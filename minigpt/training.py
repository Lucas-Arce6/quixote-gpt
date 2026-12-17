"""El lazo de entrenamiento: tanda, apuesta, sorpresa, corrección. Y otra vez.

Es el mismo para el bigrama y para el GPT:

1. Se saca una tanda de pedazos del libro al azar (con su letra siguiente en cada posición).
2. El modelo apuesta en cada posición qué letra viene.
3. Se mide la sorpresa promedio con la letra que vino de verdad.
4. La sorpresa se reparte hacia atrás (como en el Proyecto 2) y cada número del modelo se corre
   un poquito para sorprenderse menos la próxima vez. `lr` es el tamaño de ese poquito.

Cada `eval_every` pasos se toma el simulacro (texto que nunca usa para corregirse) y la nota de un
pedazo fijo del estudio, las dos en modo examen: si el estudio baja y el simulacro no, está
memorizando en vez de aprender.

Para el GPT de fábrica (etapa 3) el lazo suma cuatro cosas, todas perillas de `TrainConfig`:
- **Calentamiento y bajada del `lr`** (`learning_rate`): arranca despacio, acelera y termina con
  pasos finos.
- **fp16** (`precision`): las cuentas de cada paso con números de 16 bits, el doble de rápido en
  la GPU. Los pesos se guardan en 32 bits; solo las cuentas van en 16.
- **El recorte** (`grad_clip`): una corrección enorme se achica antes de aplicarla.
- **El freno a los pesos grandes** (`weight_decay`), solo en las planillas de números.
"""

import math
import time
from collections.abc import Callable, Collection
from contextlib import AbstractContextManager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from minigpt.config import TrainConfig
from minigpt.device import pick_device
from minigpt.metrics import Score, evaluate
from minigpt.text import Splits, get_batch, study_sample


@dataclass(frozen=True)
class EvalPoint:
    """Una medición durante el entrenamiento."""

    step: int
    train_loss: float | None  # la sorpresa promedio en las tandas desde la medición anterior
    val: Score  # la nota en el simulacro
    seconds: float  # desde que arrancó el entrenamiento
    # La nota de un pedazo fijo del estudio, en modo examen como el simulacro. `train_loss` tiene
    # el dropout prendido y sale más alta: para comparar con el simulacro, esta.
    study: Score | None = None
    lr: float = 0.0  # el tamaño del paso en ese momento


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """El `lr` del paso `step` (desde 1; el 0 es antes de corregir nada).

    Calentamiento: en los primeros `warmup_steps` sube parejo desde 0 hasta `lr`. Después, con
    `schedule="cosine"`, baja como una loma suave hasta `min_lr` en el último paso; con
    `"constant"` queda en `lr`.
    """
    if cfg.warmup_steps and step <= cfg.warmup_steps:
        return cfg.lr * step / cfg.warmup_steps
    if cfg.schedule == "constant":
        return cfg.lr
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def optimizer_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Reparte los números del modelo en dos grupos para el optimizador.

    El freno a los pesos grandes va solo en las planillas (las que tienen filas y columnas: las de
    cada capa y las fichas de letras y lugares). Los sesgos y las normalizaciones son una lista
    de números sueltos que ajustan escalas: frenarlos no ayuda a no memorizar, solo estorba.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    return [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]


def uses_fp16(cfg: TrainConfig, device: torch.device) -> bool:
    """fp16 solo en la GPU: en la CPU no acelera y algunas cuentas no están, así que va en fp32."""
    return cfg.precision == "fp16" and device.type == "cuda"


def train(
    model: nn.Module,
    splits: Splits,
    cfg: TrainConfig,
    *,
    block_size: int,
    on_eval: Callable[[EvalPoint], None] | None = None,
    extra_steps: Collection[int] = (),
) -> list[EvalPoint]:
    """Entrena `model` con el estudio y devuelve las mediciones.

    `block_size` es el largo de los pedazos (la memoria del modelo): viene de la caja del modelo
    (`GPTConfig` o `BigramConfig`), así el modelo y sus tandas nunca quedan de largos distintos.
    Mide en el paso 0, cada `eval_every` pasos, en el último y en los `extra_steps` (por ejemplo,
    los pasos de "aprendiendo a escribir", más seguidos al principio).

    La semilla fija las tandas (con su propio generador) y todo lo que el modelo sortee mientras
    entrena, como el dropout (con la semilla general de torch). Los pesos iniciales se sortean al
    construir el modelo, antes de llegar acá: el programa fija la semilla antes de construirlo.
    """
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, cfg.weight_decay), lr=learning_rate(1, cfg)
    )
    fp16 = uses_fp16(cfg, device)
    # El GradScaler agranda la sorpresa antes de repartir la culpa hacia atrás: en fp16 las
    # correcciones chiquitas se redondearían a cero ("se pierden por debajo de la regla"). Antes
    # de aplicarlas las vuelve a achicar, y si alguna se pasó de rango saltea ese paso.
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)
    generator = torch.Generator().manual_seed(cfg.seed)
    study = study_sample(splits.train, len(splits.val))
    extra = set(extra_steps)
    history: list[EvalPoint] = []
    started = time.perf_counter()
    running, batches = torch.zeros((), device=device), 0

    def fp16_math() -> AbstractContextManager:
        # Adentro de este bloque, PyTorch hace en fp16 las cuentas que lo aguantan (multiplicar
        # planillas) y deja en fp32 las delicadas (sumas largas, proporciones).
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16)

    def measure(step: int) -> None:
        nonlocal running, batches
        with fp16_math():
            val = evaluate(model, splits.val, cfg.batch_size, block_size, device)
            study_score = evaluate(model, study, cfg.batch_size, block_size, device)
        train_loss = (running / batches).item() if batches else None
        elapsed = time.perf_counter() - started
        point = EvalPoint(
            step, train_loss, val, elapsed, study=study_score, lr=learning_rate(step, cfg)
        )
        history.append(point)
        if on_eval is not None:
            on_eval(point)
        running, batches = torch.zeros((), device=device), 0

    measure(0)
    for step in range(1, cfg.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)  # el calendario: calentamiento y bajada
        x, y = get_batch(splits.train, cfg.batch_size, block_size, generator, device)
        with fp16_math():
            logits = model(x)  # (B, T, V): la apuesta en cada posición
            loss = F.cross_entropy(  # la sorpresa
                logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1)
            )
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()  # repartir la culpa hacia atrás (agrandada, si es fp16)
        if cfg.grad_clip:
            # Primero se vuelve al tamaño real: recortar la corrección agrandada la dejaría casi
            # en cero. Después, si es más grande que grad_clip, se achica entera (sin torcerla).
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)  # correr cada número un poquito
        scaler.update()
        running, batches = running + loss.detach(), batches + 1
        if step % cfg.eval_every == 0 or step == cfg.steps or step in extra:
            measure(step)
    return history
