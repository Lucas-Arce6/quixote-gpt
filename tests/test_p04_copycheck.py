"""Tests del control de "¿copia el libro?": pedazos copiados, lo que se repite y lo inventado."""

import numpy as np
import pytest

from minigpt.copycheck import BookIndex, CopyReport, check, mark, passages, summarize

BOOK = "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo."


@pytest.fixture
def index():
    return BookIndex.from_text(BOOK)


def test_index_knows_the_words_of_the_book(index):
    assert "mancha" in index.vocabulary and "quiero" in index.vocabulary
    assert index.has(["de", "la", "mancha"])
    assert not index.has(["la", "de", "mancha"])  # las palabras están, pero no en ese orden


def test_longest_piece_ignores_case_and_punctuation(index):
    report = check("¡En un LUGAR de... la mancha!", index)
    assert report.longest.words == 6
    assert report.longest.text == "En un LUGAR de... la mancha"
    assert report.copied == 1.0


def test_whole_words_only(index):
    # "la manchada" no es una copia de "la Mancha": la búsqueda es por palabras enteras.
    report = check("de la manchada", index)
    assert report.longest.words == 2 and report.longest.text == "de la"
    assert report.invented_words == ("manchada",)


def test_pieces_have_their_place_in_the_text(index):
    text = "Zas, en un lugar de la Mancha zas zas. De cuyo nombre zas"
    report = check(text, index, min_words=4)
    assert [(p.words, p.text) for p in report.pieces] == [(6, "en un lugar de la Mancha")]
    piece = report.pieces[0]
    assert text[piece.start : piece.end] == piece.text
    # "De cuyo nombre" son 3 palabras: está en el libro, pero no llega a pedazo copiado.
    assert report.words == 13
    assert report.copied == pytest.approx(6 / 13)


def test_min_words_is_the_knob(index):
    text = "zas de cuyo nombre zas"
    assert check(text, index, min_words=4).pieces == ()
    assert [p.text for p in check(text, index, min_words=3).pieces] == ["de cuyo nombre"]


def test_overlapping_pieces_count_each_word_once():
    index = BookIndex.from_text("p a b c d q r b c d e s")
    report = check("a b c d e", index, min_words=4)
    # "a b c d" está en un lugar del libro y "b c d e" en otro: dos pedazos que se pisan.
    assert [p.text for p in report.pieces] == ["a b c d", "b c d e"]
    assert report.copied == 1.0
    assert report.longest.words == 4
    assert mark("a b c d e", report) == "[a b c d e]"


def test_mark_wraps_the_copied_pieces(index):
    text = "Zas, en un lugar de la Mancha zas."
    assert mark(text, check(text, index)) == "Zas, [en un lugar de la Mancha] zas."


def test_repeated_counts_what_it_already_wrote(index):
    report = check("de la de la de la", index, min_words=4)
    assert report.repeated == pytest.approx(4 / 6)
    assert check("en un lugar de la Mancha", index).repeated == 0.0


def test_invented_words_are_listed_once_in_order(index):
    report = check("lugar zorp de la Mancha zorp hóec", index)
    assert report.invented_words == ("zorp", "hóec")
    assert report.invented == pytest.approx(3 / 7)


def test_partial_words_at_the_edges_are_dropped(index):
    # El texto empieza en la mitad de una palabra ("ncha") y termina en otra ("acord"): no se
    # juzgan, ni como inventadas ni como copiadas.
    report = check(
        "ncha de cuyo nombre no quiero acord", index, partial_head=True, partial_tail=True
    )
    assert report.words == 5
    assert report.invented == 0.0
    # Si el texto termina en un signo, la última palabra está completa y se juzga.
    report = check("ncha de cuyo nombre.", index, partial_head=True, partial_tail=True)
    assert report.words == 3
    # Si empieza con un espacio, la primera también.
    report = check(" de cuyo nombre", index, partial_head=True)
    assert report.words == 3


def test_empty_text(index):
    report = check("¡...!", index)
    assert report == CopyReport(
        words=0,
        pieces=(),
        longest=None,
        copied=0.0,
        repeated=0.0,
        invented=0.0,
        invented_words=(),
        min_words=4,
    )
    assert report.longest_words == 0
    assert mark("¡...!", report) == "¡...!"


def test_bad_min_words(index):
    with pytest.raises(ValueError, match="min_words"):
        check("de la Mancha", index, min_words=0)


def test_passages_are_spread_over_the_text():
    text = "".join(str(i % 10) for i in range(1000))
    out = passages(text, count=5, letters=100)
    assert len(out) == 5 and all(len(p) == 100 for p in out)
    assert out[0] == text[:100] and out[-1] == text[-100:]
    assert passages("corto", count=3, letters=100) == ["corto"]
    with pytest.raises(ValueError, match="count"):
        passages(text, count=0, letters=10)


def test_summarize_averages_the_reports(index):
    reports = [
        check("en un lugar de la Mancha zas", index),  # 6 de 7 copiadas, el más largo 6
        check("zas zas de cuyo nombre", index),  # nada copiado, el más largo 3
    ]
    summary = summarize(reports)
    assert summary.texts == 2
    assert summary.copied == pytest.approx((6 / 7 + 0) / 2)
    assert summary.longest_mean == pytest.approx(4.5)
    assert summary.longest_max == 6
    assert summary.invented == pytest.approx((1 / 7 + 2 / 5) / 2)
    with pytest.raises(ValueError, match="al menos un texto"):
        summarize([])


def test_index_of_several_stretches_does_not_glue_them():
    index = BookIndex.from_texts(["en un lugar", "de la Mancha"])
    assert index.has(["un", "lugar"]) and index.has(["de", "la"])
    assert not index.has(["lugar", "de"])  # en el libro no están seguidas: hay texto en el medio
    assert index.vocabulary == BookIndex.from_text("en un lugar de la Mancha").vocabulary


def test_passages_never_cross_from_one_stretch_to_another():
    stretches = ["a" * 300, "b" * 300]
    out = passages(stretches, count=4, letters=100)
    assert len(out) == 4 and all(len(p) == 100 for p in out)
    assert out[0] == out[1] == "a" * 100 and out[2] == out[3] == "b" * 100
    assert passages(["a" * 300, "corto"], count=2, letters=100) == ["a" * 100, "corto"]


def test_a_long_copy_does_not_reread_it_all_for_every_word(monkeypatch):
    # Alguien puede pegar una página entera del libro. Si cada palabra nueva obliga a comparar otra
    # vez todas las anteriores, 4.000 letras tardan 9 segundos en el servidor gratis.
    words = [f"palabra{i}" for i in range(600)]
    index = BookIndex.from_text(" ".join(words))
    asked = []
    places = BookIndex.places_of
    monkeypatch.setattr(
        BookIndex, "places_of", lambda self, run: asked.append(len(run)) or places(self, run)
    )
    report = check(" ".join(words), index)
    assert report.longest.words == 600 and report.copied == 1.0
    assert sum(asked) <= 600  # y no 600 + 599 + 598...


def test_the_fast_search_agrees_with_reading_the_whole_book():
    # Un libro de pocas palabras (se repite mucho) y textos al azar: los pedazos tienen que ser los
    # mismos que se encuentran buscando a mano, tira por tira.
    rng = np.random.default_rng(0)
    letters = list("abcd")
    book = " ".join(rng.choice(letters, 300))
    index = BookIndex.from_text(book)
    for _ in range(30):
        words = list(rng.choice([*letters, "z"], 40, p=[0.24] * 4 + [0.04]))
        report = check(" ".join(words), index, min_words=3)
        found = set()
        for piece in report.pieces:
            assert f" {piece.text} " in f" {book} "
            found |= set(range(piece.start // 2, piece.end // 2 + 1))
        by_hand = {
            k
            for i in range(len(words) - 2)
            if f" {' '.join(words[i : i + 3])} " in f" {book} "
            for k in range(i, i + 3)
        }
        assert found == by_hand
