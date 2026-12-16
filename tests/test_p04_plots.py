"""Tests de los gráficos: la planilla del bigrama y el mapa de atención."""

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda la imagen

import pytest
import torch

from minigpt.bigram import CountedBigram
from minigpt.plots import (
    PLOT_LETTERS,
    bigram_axis_letters,
    plot_attention_maps,
    plot_bigram_tables,
)
from minigpt.text import Vocab

EN = "Don Quixote quoth the squire, and the queen was quite quiet. " * 20
ES = "En un lugar de la Mancha, el señor quiso que su escudero comiera queso. " * 20


def counted(text: str) -> tuple[CountedBigram, Vocab]:
    vocab = Vocab.from_text(text)
    return CountedBigram.from_ids(vocab.encode(text), vocab.size, smoothing=1.0), vocab


def test_plot_writes_png(tmp_path):
    en_model, en_vocab = counted(EN)
    es_model, es_vocab = counted(ES)
    path = plot_bigram_tables(
        [("Inglés", en_model.probs, en_vocab), ("Castellano", es_model.probs, es_vocab)],
        tmp_path / "planillas.png",
    )
    assert path == tmp_path / "planillas.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert path.stat().st_size > 10_000


def test_plot_skips_missing_letters(tmp_path):
    without = bigram_axis_letters(Vocab.from_text(EN))
    with_enie = bigram_axis_letters(Vocab.from_text(EN + "ñ"))
    assert "ñ" not in without and "ñ" in with_enie
    assert len(with_enie) == len(without) + 1  # una fila (y una columna) más
    model, vocab = counted(EN)
    plot_bigram_tables([("Inglés", model.probs, vocab)], tmp_path / "una.png")
    assert (tmp_path / "una.png").stat().st_size > 10_000


def test_axis_letters_keep_alphabet_order():
    # Solo minúsculas y el espacio, en el orden del abecedario (la ñ después de la n).
    assert bigram_axis_letters(Vocab.from_text("Zapato, ñandú.")) == " adnñopt"
    assert PLOT_LETTERS == " abcdefghijklmnñopqrstuvwxyz"


def fake_maps(heads: int, length: int, seed: int) -> torch.Tensor:
    """Mapas de atención de mentira: cada fila reparte 1 entre la letra y las anteriores."""
    scores = torch.randn(heads, length, length, generator=torch.Generator().manual_seed(seed))
    future = torch.ones(length, length, dtype=torch.bool).triu(diagonal=1)
    return torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)


def test_attention_plot_writes_png(tmp_path):
    phrase = "dijo don Quijote a Sancho"
    moments = [
        ("Antes de entrenar", fake_maps(6, len(phrase), seed=0)),
        ("Después de 500 pasos", fake_maps(6, len(phrase), seed=1)),
    ]
    path = plot_attention_maps(
        phrase, moments, tmp_path / "atencion.png", title="Don Quijote (castellano)", layer=1
    )
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert path.stat().st_size > 20_000


def test_attention_plot_rejects_wrong_size(tmp_path):
    with pytest.raises(ValueError, match="letras"):
        plot_attention_maps(
            "corta", [("Antes", fake_maps(2, 9, seed=0))], tmp_path / "x.png", title="", layer=1
        )
