"""Tests del bigrama que aprende corrigiendo y del lazo de entrenamiento.

Todos en la CPU, salvo el de fp16, que necesita la GPU (se saltea si no hay).
"""

import math
from dataclasses import replace
from itertools import pairwise

import pytest
import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook

from minigpt.bigram import CountedBigram, LearnedBigram
from minigpt.config import GPTConfig, TrainConfig
from minigpt.metrics import evaluate
from minigpt.model import GPT
from minigpt.text import Vocab, split_three
from minigpt.training import EvalPoint, learning_rate, optimizer_groups, train, uses_fp16

# Unas 3.000 letras de Quijote: alcanza para aprender las parejas sin tardar.
SMALL_TEXT = (
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que "
    "vivía un hidalgo de los de lanza en astillero, adarga antigua, rocín flaco y galgo "
    "corredor. "
) * 18
FAST = TrainConfig(steps=300, batch_size=16, lr=0.1, eval_every=50, device="cpu")
BLOCK = 32  # el largo de los pedazos


@pytest.fixture
def small():
    vocab = Vocab.from_text(SMALL_TEXT)
    return vocab, split_three(vocab.encode(SMALL_TEXT), chunk=50)


def test_learned_starts_at_random_guess(small):
    vocab, splits = small
    model = LearnedBigram(vocab.size)
    score = evaluate(model, splits.val, batch_size=8, block_size=32, device="cpu")
    assert score.loss == pytest.approx(math.log(vocab.size), rel=1e-6)
    assert model.probs.shape == (vocab.size, vocab.size)


def test_learned_reaches_counted(small):
    vocab, splits = small
    model = LearnedBigram(vocab.size)
    train(model, splits, FAST, block_size=BLOCK)
    learned = evaluate(model, splits.train, batch_size=64, block_size=32, device="cpu")
    counted_model = CountedBigram.from_ids(splits.train, vocab.size, smoothing=1e-3)
    counted = evaluate(counted_model, splits.train, batch_size=64, block_size=32, device="cpu")
    # Contar es lo mejor que puede hacer un bigrama con el estudio: aprender llega casi ahí.
    assert learned.loss < counted.loss + 0.02
    assert learned.loss > counted.loss - 0.001


def test_train_history_steps(small):
    vocab, splits = small
    seen = []
    history = train(
        LearnedBigram(vocab.size),
        splits,
        replace(FAST, steps=120),
        block_size=BLOCK,
        on_eval=seen.append,
    )
    assert [point.step for point in history] == [0, 50, 100, 120]
    assert seen == history
    assert history[0].train_loss is None
    assert all(point.train_loss is not None for point in history[1:])
    assert all(isinstance(point, EvalPoint) for point in history)
    assert history[-1].val.loss < history[0].val.loss  # aprendió algo
    assert history[-1].seconds >= history[0].seconds >= 0


def test_same_seed_same_history(small):
    vocab, splits = small
    cfg = replace(FAST, steps=60)
    first = train(LearnedBigram(vocab.size), splits, cfg, block_size=BLOCK)
    again = train(LearnedBigram(vocab.size), splits, cfg, block_size=BLOCK)
    other = train(LearnedBigram(vocab.size), splits, replace(cfg, seed=1), block_size=BLOCK)
    assert [p.val.loss for p in first] == [p.val.loss for p in again]
    assert [p.train_loss for p in first] == [p.train_loss for p in again]
    assert [p.train_loss for p in first] != [p.train_loss for p in other]


class DroppyBigram(LearnedBigram):
    """El bigrama que aprende, con dropout: en cada tanda tapa al azar la mitad de sus apuestas."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__(vocab_size)
        self.drop = nn.Dropout(0.5)

    def forward(self, idx):
        return self.drop(super().forward(idx))


def test_same_seed_same_history_with_dropout(small):
    """La semilla fija también lo que se sortea adentro del modelo (el GPT de la etapa 2 lo usa)."""
    vocab, splits = small
    cfg = replace(FAST, steps=30, eval_every=10)
    first = train(DroppyBigram(vocab.size), splits, cfg, block_size=BLOCK)
    again = train(DroppyBigram(vocab.size), splits, cfg, block_size=BLOCK)
    assert [p.train_loss for p in first] == [p.train_loss for p in again]


# --- Etapa 3: el calendario del lr, el freno a los pesos, el recorte y fp16 -------------------


def test_constant_lr_stays():
    cfg = TrainConfig(lr=0.01)
    assert [learning_rate(step, cfg) for step in (1, 100, 5000)] == [0.01] * 3


def test_constant_lr_with_warmup():
    cfg = TrainConfig(steps=100, lr=0.01, warmup_steps=10)
    assert learning_rate(5, cfg) == pytest.approx(0.005)
    assert learning_rate(10, cfg) == pytest.approx(0.01)
    assert learning_rate(100, cfg) == pytest.approx(0.01)


def test_warmup_then_cosine():
    """Sube parejo en el calentamiento, toca el `lr` y baja suave hasta `min_lr` en el último paso."""
    cfg = TrainConfig(steps=1000, lr=1e-3, min_lr=1e-4, warmup_steps=100, schedule="cosine")
    assert learning_rate(0, cfg) == 0  # antes de corregir nada
    assert learning_rate(1, cfg) == pytest.approx(1e-5)  # el primer paso: 1 de 100
    assert learning_rate(50, cfg) == pytest.approx(5e-4)
    assert learning_rate(100, cfg) == pytest.approx(1e-3)  # la cima, al terminar de calentar
    assert learning_rate(550, cfg) == pytest.approx(5.5e-4)  # a mitad de la bajada, a mitad
    assert learning_rate(1000, cfg) == pytest.approx(1e-4)  # el último paso: el mínimo
    after_peak = [learning_rate(step, cfg) for step in range(100, 1001)]
    assert all(a >= b for a, b in pairwise(after_peak))  # nunca vuelve a subir
    assert min(after_peak) == pytest.approx(1e-4)


def test_the_optimizer_uses_the_schedule_every_step(small):
    """No alcanza con que la consola diga el lr: se espía el que usa el optimizador al corregir."""
    vocab, splits = small
    cfg = replace(FAST, steps=100, warmup_steps=20, schedule="cosine", min_lr=0.01)
    used = []
    spy = register_optimizer_step_pre_hook(
        lambda optimizer, args, kwargs: used.append({g["lr"] for g in optimizer.param_groups})
    )
    try:
        history = train(LearnedBigram(vocab.size), splits, cfg, block_size=BLOCK)
    finally:
        spy.remove()
    assert len(used) == cfg.steps  # una corrección por paso, todas con el lr del calendario
    assert all(len(lrs) == 1 for lrs in used)  # el mismo lr en los dos grupos
    assert [lrs.pop() for lrs in used] == pytest.approx(
        [learning_rate(step, cfg) for step in range(1, cfg.steps + 1)]
    )
    assert learning_rate(1, cfg) == pytest.approx(cfg.lr / 20)  # el primero: calentando
    assert history[-1].lr == pytest.approx(0.01)  # el último: el mínimo, y lo informa


def test_warmup_really_slows_the_first_steps(small):
    """El calentamiento no es solo un número en la consola: los primeros pasos corrigen poquito."""
    vocab, splits = small
    quick = replace(FAST, steps=5, eval_every=5)
    cold = train(LearnedBigram(vocab.size), splits, quick, block_size=BLOCK)
    warm = train(
        LearnedBigram(vocab.size), splits, replace(quick, warmup_steps=1000), block_size=BLOCK
    )
    start = cold[0].val.loss
    assert start - warm[-1].val.loss < (start - cold[-1].val.loss) / 20


def test_weight_decay_skips_biases_and_norms():
    """El freno a los pesos va en las planillas, no en los sesgos ni en las normalizaciones."""
    model = GPT(20, GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=8))
    decay, no_decay = optimizer_groups(model, weight_decay=0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert decay["params"] and all(p.dim() >= 2 for p in decay["params"])
    assert no_decay["params"] and all(p.dim() < 2 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_grad_clip_is_used_only_when_asked(small, monkeypatch):
    vocab, splits = small
    calls = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *args, **kwargs):
        calls.append(max_norm)
        return real(params, max_norm, *args, **kwargs)

    def unscale_spy(self, optimizer):
        calls.append("lupa")
        return real_unscale(self, optimizer)

    real_unscale = torch.amp.GradScaler.unscale_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    monkeypatch.setattr(torch.amp.GradScaler, "unscale_", unscale_spy)
    train(LearnedBigram(vocab.size), splits, replace(FAST, steps=4), block_size=BLOCK)
    assert calls == []
    train(
        LearnedBigram(vocab.size), splits, replace(FAST, steps=4, grad_clip=1.0), block_size=BLOCK
    )
    # En cada paso, primero se saca la lupa del fp16 y recién después se recorta.
    assert calls == ["lupa", 1.0] * 4


def test_extra_steps_and_study_score(small):
    """Mide también en los pasos pedidos aparte, y toma la nota del estudio en modo examen."""
    vocab, splits = small
    history = train(
        LearnedBigram(vocab.size),
        splits,
        replace(FAST, steps=60),
        block_size=BLOCK,
        extra_steps=[5, 25, 50, 999],
    )
    assert [p.step for p in history] == [0, 5, 25, 50, 60]
    assert all(p.study.letters == p.val.letters for p in history)  # el mismo largo
    assert history[-1].study.loss < history[0].study.loss


def test_fp16_only_on_the_gpu():
    fp16 = TrainConfig(precision="fp16")
    assert uses_fp16(fp16, torch.device("cuda"))
    assert not uses_fp16(fp16, torch.device("cpu"))
    assert not uses_fp16(TrainConfig(), torch.device("cuda"))


def test_fp16_on_the_cpu_trains_in_fp32(small):
    vocab, splits = small
    history = train(
        LearnedBigram(vocab.size), splits, replace(FAST, precision="fp16"), block_size=BLOCK
    )
    assert history[-1].val.loss < history[0].val.loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="hace falta la GPU")
def test_fp16_on_the_gpu_learns(small):
    """En la GPU, las cuentas van en fp16 (la salida sale en fp16) y el error igual baja."""
    vocab, splits = small
    torch.manual_seed(0)
    model = GPT(vocab.size, GPTConfig(n_layer=1, n_head=2, n_embd=32, block_size=BLOCK, dropout=0))
    seen = []
    model.out.register_forward_hook(lambda module, args, out: seen.append(out.dtype))
    cfg = replace(
        FAST, steps=150, lr=3e-3, precision="fp16", grad_clip=1.0, device="cuda", eval_every=150
    )
    history = train(model, splits, cfg, block_size=BLOCK)
    assert torch.float16 in seen
    assert history[-1].val.loss < history[0].val.loss - 0.5
    # Los pesos guardados siguen en fp32: fp16 es solo para las cuentas de cada paso.
    assert next(model.parameters()).dtype == torch.float32
