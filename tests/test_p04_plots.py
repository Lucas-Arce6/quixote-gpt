"""Tests de los gráficos: la planilla del bigrama, el mapa de atención y la curva."""

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda la imagen

import pytest
import torch

from minigpt.bigram import CountedBigram
from minigpt.metrics import Score
from minigpt.plots import (
    PLOT_LETTERS,
    CurvePanel,
    bigram_axis_letters,
    plot_attention_maps,
    plot_bigram_tables,
    plot_temperature_bars,
    plot_training_curves,
    temperature_rows,
)
from minigpt.text import Vocab
from minigpt.training import EvalPoint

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


def fake_history(steps: int, memorizes: bool = False) -> list[EvalPoint]:
    """Una curva de mentira: baja rápido y se aplana; si memoriza, el simulacro vuelve a subir."""
    points = []
    for step in range(0, steps + 1, 250):
        study = 1.0 + 3.5 / (1 + step / 100)
        val = study + 0.05 + (0.3 * step / steps if memorizes else 0)
        points.append(
            EvalPoint(
                step,
                None if step == 0 else study + 0.1,
                Score(0.5, val, 1000),
                step / 10,
                study=Score(0.5, study, 1000),
                lr=1e-3,
            )
        )
    return points


def test_curves_plot_writes_png(tmp_path):
    panels = [
        CurvePanel("Don Quixote (inglés)", fake_history(5000), bigram_loss=2.35, best_step=5000),
        CurvePanel("Martín Fierro", fake_history(5000, memorizes=True), 2.27, best_step=750),
    ]
    path = plot_training_curves(panels, tmp_path / "curvas.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert path.stat().st_size > 20_000


def test_the_step_axis_says_the_real_batch_size():
    import matplotlib.pyplot as plt

    from minigpt.plots import _draw_curve

    fig, ax = plt.subplots()
    _draw_curve(ax, CurvePanel("x", fake_history(1000), 2.3, best_step=500, batch_size=32))
    assert "tanda de 32 pedazos" in ax.get_xlabel()
    plt.close(fig)


def test_curves_plot_needs_measurements(tmp_path):
    with pytest.raises(ValueError, match="mediciones"):
        plot_training_curves([CurvePanel("x", [], 2.0, 0)], tmp_path / "x.png")


def test_temperature_rows_keep_the_same_letters_in_every_panel():
    vocab = Vocab(" abc")
    cold = torch.tensor([0.0, 0.9, 0.1, 0.0])
    warm = torch.tensor([0.1, 0.5, 0.3, 0.1])
    rows = temperature_rows([cold, warm], vocab, letters=2)
    # Las 2 letras con más chance en promedio, y una fila con todas las demás juntas.
    assert [label for label, _ in rows] == ["a", "b", "otras 2"]
    assert rows[0][1] == pytest.approx([0.9, 0.5])
    assert rows[1][1] == pytest.approx([0.1, 0.3])
    assert rows[2][1] == pytest.approx([0.0, 0.2])
    assert temperature_rows([cold], vocab, letters=10)[-1][0] == "c"  # sin fila de "otras"


def test_temperature_rows_name_the_invisible_letters():
    vocab = Vocab("\n a")
    rows = temperature_rows([torch.tensor([0.5, 0.3, 0.2])], vocab, letters=3)
    assert [label for label, _ in rows] == ["⏎", "␣", "a"]


def test_temperature_bars_plot_writes_png(tmp_path):
    vocab = Vocab(" abc")
    panels = [("0,5: prudente", torch.tensor([0.0, 0.9, 0.1, 0.0]))]
    panels.append(("1,5: alocado", torch.tensor([0.1, 0.5, 0.3, 0.1])))
    path = plot_temperature_bars("y dijo: —Señor, ", panels, vocab, tmp_path / "t.png")
    assert path.exists() and path.stat().st_size > 10_000
    with pytest.raises(ValueError, match="letras"):
        plot_temperature_bars("x", [("1", torch.ones(3) / 3)], vocab, tmp_path / "u.png")
    with pytest.raises(ValueError, match="al menos"):
        plot_temperature_bars("x", [], vocab, tmp_path / "v.png")
