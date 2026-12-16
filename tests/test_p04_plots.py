"""Tests de la planilla del bigrama en imagen."""

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda la imagen

from minigpt.bigram import CountedBigram
from minigpt.plots import PLOT_LETTERS, bigram_axis_letters, plot_bigram_tables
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
