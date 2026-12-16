"""Tests de las perillas del Proyecto 4 y de dónde se hacen las cuentas."""

from dataclasses import dataclass

import pytest
import torch

from minigpt.config import BigramConfig, TrainConfig, split_overrides, with_overrides
from minigpt.device import pick_device


def test_defaults():
    train = TrainConfig()
    assert (train.steps, train.batch_size, train.block_size) == (5000, 64, 256)
    assert (train.lr, train.weight_decay, train.eval_every) == (1e-3, 0.0, 250)
    assert (train.seed, train.device) == (0, "auto")
    bigram = BigramConfig()
    assert (bigram.smoothing, bigram.sample_letters, bigram.temperature) == (1.0, 300, 1.0)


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
        (BigramConfig, "smoothing=0", "smoothing"),
        (BigramConfig, "temperature=0", "temperature"),
        (BigramConfig, "sample_letters=0", "sample_letters"),
    ],
)
def test_invalid_values_explain(kind, pair, knob):
    with pytest.raises(ValueError, match=knob):
        with_overrides(kind(), [pair])


def test_pair_without_equals_explains():
    with pytest.raises(ValueError, match="campo=valor"):
        with_overrides(TrainConfig(), ["lr"])


def test_split_sends_each_knob_home():
    pairs = ["lr=0.1", "smoothing=0.5", "steps=10"]
    assert split_overrides(pairs, TrainConfig, BigramConfig) == [
        ["lr=0.1", "steps=10"],
        ["smoothing=0.5"],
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
        block_size: int = 256

    with pytest.raises(TypeError, match=r'"block_size".*TrainConfig.*ModelConfig'):
        split_overrides([], TrainConfig, ModelConfig)
