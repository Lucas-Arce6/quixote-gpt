"""Tests de la lupa: las candidatas, a dónde miró, "que siga" y la copia (GPT de juguete, en CPU)."""

import pytest
import torch

from minigpt.books import BOOKS
from minigpt.config import GPTConfig, LensConfig
from minigpt.copycheck import BookIndex
from minigpt.lens import Lens, UnknownLetters, tidy
from minigpt.model import GPT
from minigpt.sampling import generate, letter_chances
from minigpt.storage import Loaded
from minigpt.text import Vocab
from minigpt.writer import Writer

BOOK = "en un lugar de la Mancha, de cuyo nombre no quiero acordarme.\n—Señor, ¿qué dice?" * 4
TOY = GPTConfig(n_layer=2, n_head=2, n_embd=16, block_size=16, dropout=0.1)


def toy_writer() -> Writer:
    vocab = Vocab.from_text(BOOK)
    torch.manual_seed(0)
    model = GPT(vocab.size, TOY).eval()
    with torch.no_grad():  # recién nacido apuesta casi parejo: se le exagera el gusto
        model.out.weight *= 40
    card = {"book": "quijote-es", "val": {"per_100": 64}, "best_step": 3000, "parameters": 1234}
    return Writer(
        loaded=Loaded(model=model, vocab=vocab, gpt_cfg=TOY, card=card),
        source=BOOKS["quijote-es"],
        index=BookIndex.from_text(BOOK),
        exam=[BOOK],
        device=torch.device("cpu"),
    )


@pytest.fixture
def lens():
    return Lens(toy_writer(), LensConfig(shown=5))


def test_the_candidates_are_the_most_likely_letters_in_order(lens):
    look = lens.look("de la Manch", temperature=0.8)
    writer = lens.writer
    real = letter_chances(
        writer.loaded.model, writer.loaded.vocab.encode("de la Manch"), context=16, temperature=0.8
    )
    best = torch.topk(real, 5)
    assert [c.letter for c in look.candidates] == [
        writer.loaded.vocab.chars[i] for i in best.indices
    ]
    assert [c.chance for c in look.candidates] == pytest.approx(best.values.tolist(), abs=1e-6)


def test_the_candidates_and_the_rest_add_up_to_one(lens):
    look = lens.look("de la Manch", temperature=0.8)
    assert look.others == lens.writer.loaded.vocab.size - 5
    assert sum(c.chance for c in look.candidates) + look.others_chance == pytest.approx(1)


def test_showing_more_than_the_vocabulary_shows_every_letter():
    lens = Lens(toy_writer(), LensConfig(shown=500))
    look = lens.look("de", temperature=1)
    assert len(look.candidates) == lens.writer.loaded.vocab.size
    assert look.others == 0 and look.others_chance == pytest.approx(0, abs=1e-6)


def test_attention_has_one_number_per_letter_and_adds_up_to_one(lens):
    look = lens.look("de la Manch", temperature=0.8, view=(2, 1))
    assert len(look.attention) == len("de la Manch")
    assert sum(look.attention) == pytest.approx(1, abs=1e-3)


def test_attention_is_the_last_row_of_the_chosen_head(lens):
    model, vocab = lens.writer.loaded.model, lens.writer.loaded.vocab
    with torch.no_grad():
        _, maps = model(vocab.encode("de la Manch")[None], return_attention=True)
    # (tanda, capa, cabeza, quién mira, a quién): la capa y la cabeza se cuentan desde 1.
    look = lens.look("de la Manch", temperature=0.8, view=(2, 1))
    assert look.attention == pytest.approx(maps[0, 1, 0, -1].tolist(), abs=1e-6)


def test_without_a_view_the_attention_is_the_average_of_every_head(lens):
    model, vocab = lens.writer.loaded.model, lens.writer.loaded.vocab
    with torch.no_grad():
        _, maps = model(vocab.encode("de la Manch")[None], return_attention=True)
    look = lens.look("de la Manch", temperature=0.8)
    assert look.attention == pytest.approx(maps[0, :, :, -1].mean(dim=(0, 1)).tolist(), abs=1e-6)


def test_a_head_that_does_not_exist_is_refused(lens):
    for view in ((0, 1), (3, 1), (1, 3)):
        with pytest.raises(ValueError, match="layer"):
            lens.look("de la", temperature=1, view=view)


def test_a_long_text_only_gets_attention_on_the_letters_it_remembers(lens):
    text = "de cuyo nombre no quiero acordarme"
    look = lens.look(text, temperature=0.8)
    assert len(look.attention) == 16  # la memoria del de juguete
    assert look == lens.look(text[-16:], temperature=0.8)


def test_changing_the_temperature_or_the_head_does_not_think_again(lens):
    model = lens.writer.loaded.model
    calls = []
    model.register_forward_hook(lambda *_: calls.append(1))
    cold = lens.look("de la Manch", temperature=0.2)
    hot = lens.look("de la Manch", temperature=1.8, view=(1, 2))
    assert len(calls) == 1
    assert cold.candidates[0].chance > hot.candidates[0].chance


def test_letters_the_book_never_uses_are_named(lens):
    with pytest.raises(UnknownLetters) as error:
        lens.look("un kilo 😀 de kk", temperature=1)
    assert error.value.letters == ("k", "😀")


def test_empty_text_is_refused(lens):
    with pytest.raises(ValueError, match="empty"):
        lens.look("", temperature=1)


def test_tidy_fixes_what_the_book_cleaning_fixed():
    # Tildes en dos partes (la letra y el acento sueltos), comillas curvas y el espacio duro.
    assert tidy("Sen\u0303or\u00a0“que\u0301”") == 'Señor "qué"'
    assert tidy("uno\r\ndos") == "uno\ndos"


def test_look_tidies_the_text(lens):
    assert lens.look("Sen\u0303or", temperature=1) == lens.look("Señor", temperature=1)


def test_write_is_the_same_as_the_write_program(lens):
    vocab = lens.writer.loaded.vocab
    expected = generate(
        lens.writer.loaded.model,
        vocab.encode("de la Manch"),
        40,
        context=16,
        temperature=0.9,
        generator=torch.Generator().manual_seed(7),
    )
    steps = list(lens.write("de la Manch", 40, temperature=0.9, seed=7))
    assert "".join(step.letter for step in steps) == vocab.decode(expected)


def test_each_step_shows_the_draw_it_came_from(lens):
    text = "de la Manch"
    for step in lens.write(text, 12, temperature=0.9, seed=3):
        assert step.look == lens.look(text, temperature=0.9)  # lo que veía antes de tirar el dado
        if step.rank <= len(step.look.candidates):
            drawn = step.look.candidates[step.rank - 1]
            assert (drawn.letter, drawn.chance) == (step.letter, step.chance)
        else:
            assert step.letter not in [c.letter for c in step.look.candidates]
            assert 0 < step.chance <= step.look.candidates[-1].chance
        text += step.letter


def test_write_checks_the_request_before_the_first_letter(lens):
    # Sin pedir ninguna letra todavía: si no, la API contestaría "todo bien" y fallaría después.
    with pytest.raises(UnknownLetters):
        lens.write("un kilo", 5, temperature=1, seed=0)
    with pytest.raises(ValueError, match="layer"):
        lens.write("un", 5, temperature=1, seed=0, view=(9, 9))


def test_write_thinks_only_when_asked_for_the_next_letter(lens):
    calls = []
    lens.writer.loaded.model.register_forward_hook(lambda *_: calls.append(1))
    steps = lens.write("de la", 100, temperature=1, seed=0)
    next(steps)
    next(steps)
    assert len(calls) == 2  # si la página frena, el resto no se escribe


def test_copy_check_marks_the_pieces_inside_what_it_wrote(lens):
    start, text = "dijo que en un lug", "ar de la Mancha, de cuyo zapato"
    report = lens.check(start, text)
    assert [piece.text for piece in report.pieces] == ["de la Mancha, de cuyo"]
    piece = report.pieces[0]
    assert text[piece.start : piece.end] == "de la Mancha, de cuyo"


def test_describe_has_what_the_page_needs(lens):
    info = lens.describe()
    assert info["key"] == "quijote-es" and info["language"] == "es"
    assert (info["layers"], info["heads"], info["memory"]) == (2, 2, 16)
    assert info["vocabulary"] == lens.writer.loaded.vocab.size
    assert info["per_100"] == 64 and info["parameters"] == 1234
    assert 0 <= info["book_copied"] <= 1  # la vara honesta: el libro contra sí mismo
    assert info["best_step"] == 3000
    assert info["start"] == "El caballero levantó la lanza contra el g"


def test_the_toy_is_in_exam_mode(lens):
    # Con el dropout prendido, dos miradas iguales darían barras distintas.
    lens.writer.loaded.model.train()
    again = Lens(lens.writer, LensConfig())
    assert not again.writer.loaded.model.training


def test_lens_config_checks_its_knobs():
    for bad in (
        {"shown": 0},
        {"temperature": 0},
        {"temperature": 9},
        {"letters": 0},
        {"device": "tpu"},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            LensConfig(**bad)


def test_remembering_a_text_does_not_hold_the_whole_maps():
    # En la CPU, `.cpu()` no copia: guardar la última fila de los mapas guardaría también los
    # mapas enteros (unos 9 MB por texto con el modelo de verdad).
    lens = Lens(toy_writer(), LensConfig())
    for kept in lens._think(lens._encode("de la mancha")):
        assert kept.untyped_storage().nbytes() == kept.numel() * kept.element_size()


def test_writing_does_not_push_out_the_remembered_texts(lens):
    lens.look("de la", temperature=1.0)
    remembered = lens._think.cache_info().currsize
    list(lens.write("que", 70, temperature=1.0, seed=0))  # más letras que textos recuerda
    assert lens._think.cache_info().currsize == remembered
