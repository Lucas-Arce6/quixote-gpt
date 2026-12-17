"""Tests de las perillas del Proyecto 4 y de dónde se hacen las cuentas."""

from dataclasses import dataclass

import pytest
import torch

from minigpt.config import (
    BigramConfig,
    GPTConfig,
    TrainConfig,
    WriteConfig,
    split_overrides,
    with_overrides,
)
from minigpt.device import pick_device


def test_defaults():
    train = TrainConfig()
    assert (train.steps, train.batch_size) == (5000, 64)
    assert (train.lr, train.weight_decay, train.eval_every) == (1e-3, 0.0, 250)
    assert (train.seed, train.device) == (0, "auto")
    # Las perillas de la etapa 3, de fábrica, dejan el lazo como en las etapas 1 y 2.
    assert (train.warmup_steps, train.schedule, train.min_lr) == (0, "constant", 1e-4)
    assert (train.grad_clip, train.precision) == (0.0, "fp32")
    bigram = BigramConfig()
    assert (bigram.smoothing, bigram.sample_letters, bigram.temperature) == (1.0, 300, 1.0)
    assert bigram.block_size == 256


def test_gpt_defaults():
    """El "baby GPT" de nanoGPT: 6 bloques, 6 cabezas, 384 de ancho, 256 letras de memoria."""
    gpt = GPTConfig()
    assert (gpt.block_size, gpt.n_layer, gpt.n_head, gpt.n_embd) == (256, 6, 6, 384)
    assert gpt.dropout == 0.2
    assert gpt.head_size == 64  # cada cabeza se queda con 384 / 6 del ancho


def test_overrides_parse_types():
    cfg = with_overrides(TrainConfig(), ["lr=0.1", "steps=20", "device=cpu"])
    assert cfg.lr == 0.1 and isinstance(cfg.lr, float)
    assert cfg.steps == 20 and isinstance(cfg.steps, int)
    assert cfg.device == "cpu"
    assert cfg.batch_size == 64  # lo que no se nombra queda como estaba


@pytest.mark.parametrize(
    ("kind", "pair", "knob"),
    [
        (TrainConfig, "steps=0", "steps"),
        (TrainConfig, "lr=-1", "lr"),
        (TrainConfig, "device=gpu", "device"),
        (TrainConfig, "weight_decay=-0.1", "weight_decay"),
        (TrainConfig, "steps=muchos", "steps"),
        (TrainConfig, "warmup_steps=-1", "warmup_steps"),
        (TrainConfig, "schedule=linear", "schedule"),
        (TrainConfig, "min_lr=-0.1", "min_lr"),
        (TrainConfig, "grad_clip=-1", "grad_clip"),
        (TrainConfig, "precision=bf16", "precision"),
        (BigramConfig, "smoothing=0", "smoothing"),
        (BigramConfig, "temperature=0", "temperature"),
        (BigramConfig, "sample_letters=0", "sample_letters"),
        (BigramConfig, "block_size=0", "block_size"),
        (GPTConfig, "n_layer=0", "n_layer"),
        (GPTConfig, "block_size=0", "block_size"),
        (GPTConfig, "dropout=1", "dropout"),
        (GPTConfig, "dropout=-0.1", "dropout"),
    ],
)
def test_invalid_values_explain(kind, pair, knob):
    with pytest.raises(ValueError, match=knob):
        with_overrides(kind(), [pair])


def test_min_lr_above_lr_only_matters_with_the_cosine():
    with pytest.raises(ValueError, match="min_lr"):
        with_overrides(TrainConfig(), ["schedule=cosine", "min_lr=0.01"])  # lr es 0,001
    # Con el lr fijo min_lr no se usa: un lr chico no choca con el min_lr de fábrica.
    assert with_overrides(TrainConfig(), ["lr=0.00001"]).lr == 1e-5


def test_bf16_explains_why_not():
    """La 2060 no tiene bf16: el mensaje lo dice, para que nadie lo pruebe a ciegas."""
    with pytest.raises(ValueError, match="2060"):
        with_overrides(TrainConfig(), ["precision=bf16"])


def test_heads_must_split_the_width_evenly():
    with pytest.raises(ValueError, match=r"n_head.*384.*5"):
        with_overrides(GPTConfig(), ["n_head=5"])


def test_pair_without_equals_explains():
    with pytest.raises(ValueError, match="campo=valor"):
        with_overrides(TrainConfig(), ["lr"])


def test_split_sends_each_knob_home():
    pairs = ["lr=0.1", "smoothing=0.5", "steps=10"]
    assert split_overrides(pairs, TrainConfig, BigramConfig) == [
        ["lr=0.1", "steps=10"],
        ["smoothing=0.5"],
    ]


@pytest.mark.parametrize("model_box", [GPTConfig, BigramConfig])
def test_block_size_lives_in_one_box(model_box):
    """`block_size` es la memoria del modelo: está en su caja y no en la del entrenamiento."""
    assert split_overrides(["block_size=128", "lr=0.1"], TrainConfig, model_box) == [
        ["lr=0.1"],
        ["block_size=128"],
    ]


def test_unknown_knob_lists_all():
    with pytest.raises(ValueError) as err:
        split_overrides(["nope=1"], TrainConfig, BigramConfig)
    message = str(err.value)
    assert "nope" in message
    assert "lr" in message and "smoothing" in message


def test_auto_device_without_gpu_is_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pick_device("auto") == torch.device("cpu")
    assert pick_device("cpu") == torch.device("cpu")


def test_cuda_without_gpu_explains(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="device=cpu"):
        pick_device("cuda")


def test_knob_in_two_boxes_is_refused():
    """Si dos cajas tienen la misma perilla, `--set` cambiaría solo una y la otra quedaría vieja."""

    @dataclass(frozen=True)
    class ModelConfig:
        lr: float = 0.1

    with pytest.raises(TypeError, match=r'"lr".*TrainConfig.*ModelConfig'):
        split_overrides([], TrainConfig, ModelConfig)


def test_write_defaults():
    cfg = WriteConfig()
    assert (cfg.letters, cfg.temperature, cfg.top_k, cfg.seed) == (600, 0.8, 0, 0)
    assert (cfg.min_words, cfg.samples, cfg.control, cfg.device) == (4, 5, 20, "auto")


@pytest.mark.parametrize(
    "pair",
    ["letters=0", "temperature=0", "temperature=-1", "top_k=-1", "seed=-1", "min_words=0",
     "samples=0", "control=0", "device=tpu"],
)  # fmt: skip
def test_write_rejects_bad_values(pair):
    name = pair.split("=")[0]
    with pytest.raises(ValueError, match=name):
        with_overrides(WriteConfig(), [pair])


def test_write_overrides():
    cfg = with_overrides(WriteConfig(), ["temperature=1.5", "top_k=5"])
    assert (cfg.temperature, cfg.top_k) == (1.5, 5)
