"""Tests del programa que entrena el GPT de fábrica (libros de mentira y un GPT de juguete, en CPU)."""

import io
import json
import re
import sys

import pytest

import train_gpt
from minigpt.books import BOOKS, load_book
from minigpt.config import GPTConfig, TrainConfig
from minigpt.metrics import Score, evaluate
from minigpt.storage import load_model
from minigpt.text import SPLIT_EVERY, Vocab, split_chunk, split_three
from minigpt.training import EvalPoint

TOY = ["n_layer=1", "n_head=2", "n_embd=16", "block_size=32", "dropout=0"]
QUICK = ["--set", "steps=8", "batch_size=4", "eval_every=4", "device=cpu", *TOY]
STEPS = [0, 1, 2, 3, 5, 6, 8]  # learning_steps(8): más seguidos al principio


@pytest.fixture
def books_dir(tmp_path):
    """Tres libros de mentira de unas 40.000 letras, con las letras de las frases de arranque."""
    folder = tmp_path / "books"
    folder.mkdir()
    en = "The knight turned to his squire and said: Don Quixote rode out quietly. " * 560
    es = "El caballero se volvió a su escudero y dijo: don Quijote salió ж 😀. " * 600
    fierro = "Aquí me pongo a cantar\nal compás de la vigüela,\n\n" * 850
    (folder / "quixote_en.txt").write_text(en, encoding="utf-8")
    (folder / "quijote_es.txt").write_text(es, encoding="utf-8")
    (folder / "martin_fierro.txt").write_text(fierro, encoding="utf-8")
    return folder


def run(books_dir, *extra):
    return train_gpt.main(
        [
            "--books-dir",
            str(books_dir),
            "--out",
            "salida",
            "--checkpoints",
            "guardados",
            *QUICK,
            *extra,
        ]
    )


def test_learning_steps_are_denser_at_the_start():
    assert train_gpt.learning_steps(5000) == [
        0, 25, 50, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 4000, 5000,
    ]  # fmt: skip
    assert train_gpt.learning_steps(8) == STEPS


def test_factory_recipe():
    """La receta del "baby GPT" de nanoGPT, con fp16 para la 2060."""
    cfg = train_gpt.FACTORY_TRAINING
    assert (cfg.steps, cfg.batch_size, cfg.lr, cfg.min_lr) == (5000, 64, 1e-3, 1e-4)
    assert (cfg.warmup_steps, cfg.schedule, cfg.grad_clip) == (100, "cosine", 1.0)
    assert (cfg.weight_decay, cfg.precision) == (0.1, "fp16")


def test_starts_are_not_in_the_real_books():
    """La frase de "aprendiendo a escribir" no está tal cual en el libro: así no la recita."""
    for key in ("quixote-en", "quijote-es"):
        try:
            text = load_book(key)
        except FileNotFoundError:
            pytest.skip(f"falta el libro {key}")
        assert train_gpt.LEARNING_STARTS[key] not in text


def test_writes_everything(books_dir, tmp_path):
    assert run(books_dir) == 0
    out = tmp_path / "salida"
    assert (out / "curvas.png").stat().st_size > 20_000
    summary = (out / "resumen.md").read_text(encoding="utf-8")
    assert "Don Quixote (inglés)" in summary and "Don Quijote (castellano)" in summary
    assert "Aprendiendo a escribir" in summary and "curvas.png" in summary
    for key in ("quixote-en", "quijote-es"):
        card = json.loads((out / f"{key}-ficha.json").read_text(encoding="utf-8"))
        assert card["book"] == key and card["steps"] == 8
        assert card["gpt"]["n_embd"] == 16 and card["train"]["steps"] == 8
        assert len(card["fingerprint"]) == 12
        loaded = load_model(tmp_path / "guardados" / f"{key}.pt")
        assert loaded.card == card
    assert not (out / "fierro-ficha.json").exists()  # --book all: los dos Quijotes


def test_samples_follow_the_schedule(books_dir, tmp_path):
    run(books_dir, "--book", "quijote-es")
    saved = json.loads((tmp_path / "salida" / "quijote-es-muestras.json").read_text("utf-8"))
    start = train_gpt.LEARNING_STARTS["quijote-es"]
    assert saved["start"] == start
    assert saved["temperature"] == train_gpt.LEARNING_TEMPERATURE
    assert [sample["step"] for sample in saved["samples"]] == STEPS
    for sample in saved["samples"]:
        assert sample["text"].startswith(start)
        assert len(sample["text"]) == len(start) + train_gpt.LEARNING_LETTERS
        assert sample["val_loss"] > 0 and 0 <= sample["per_100"] <= 100


def test_the_saved_model_is_the_best_not_the_last(books_dir, tmp_path):
    """Lo guardado es el mejor en el simulacro, aunque después haya empeorado."""
    source = BOOKS["quijote-es"]
    text = load_book("quijote-es", books_dir)
    gpt_cfg = GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=32, dropout=0.0)
    # Un lr que sube hasta 0,8 (calentamiento hacia 1): aprende un poco y después se pasa de largo
    # (medido: mejora hasta el paso 8 y empeora después).
    train_cfg = TrainConfig(
        steps=16, batch_size=4, eval_every=2, lr=1.0, warmup_steps=20, device="cpu"
    )
    result = train_gpt.run_book(
        source, text, train_cfg, gpt_cfg, checkpoints=tmp_path / "g", say=lambda *a: None
    )
    best = min(result.history, key=lambda point: point.val.loss)
    assert result.card["best_step"] == best.step and result.card["kept"] == "best"
    assert 0 < best.step < 16  # ni el recién nacido ni el último
    assert result.history[-1].val.loss > best.val.loss  # el último fue peor: sirve la prueba
    loaded = load_model(result.checkpoint)
    vocab = Vocab.from_text(text)
    again = evaluate(loaded.model, split_three(vocab.encode(text)).val, 4, 32, "cpu")
    assert again.loss == pytest.approx(best.val.loss, abs=1e-4)


def test_keep_last_saves_the_last_one(books_dir, tmp_path):
    """Con keep="last" se guarda el último aunque el mejor haya sido otro (el que recita)."""
    source = BOOKS["quijote-es"]
    text = load_book("quijote-es", books_dir)
    gpt_cfg = GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=32, dropout=0.0)
    train_cfg = TrainConfig(
        steps=16, batch_size=4, eval_every=2, lr=1.0, warmup_steps=20, device="cpu"
    )  # el mismo de arriba: el mejor es un paso del medio
    result = train_gpt.run_book(
        source,
        text,
        train_cfg,
        gpt_cfg,
        checkpoints=tmp_path / "g",
        say=lambda *a: None,
        keep="last",
    )
    last = result.history[-1]
    assert result.best.step == last.step == 16
    assert result.card["best_step"] == 16 and result.card["kept"] == "last"
    loaded = load_model(result.checkpoint)
    vocab = Vocab.from_text(text)
    again = evaluate(loaded.model, split_three(vocab.encode(text)).val, 4, 32, "cpu")
    assert again.loss == pytest.approx(last.val.loss, abs=1e-4)


def test_keep_last_from_the_command_line(books_dir, tmp_path, capsys):
    run(books_dir, "--book", "quixote-en", "--keep", "last")
    assert "(el último de cada libro)" in capsys.readouterr().out
    card = json.loads((tmp_path / "salida" / "quixote-en-ficha.json").read_text("utf-8"))
    assert card["kept"] == "last" and card["best_step"] == 8


def test_prints_progress_and_the_table(books_dir, capsys):
    run(books_dir, "--book", "quixote-en")
    out = capsys.readouterr().out
    assert re.search(r"paso +4 · simulacro \d,\d\d \(\d+ de cada 100\) · estudio \d,\d\d", out)
    assert "guardado" in out and "escribe:" in out
    for row in ("al azar", "la letra más común", "bigrama contado", "GPT con perillas"):
        assert row in out
    assert "fp32" in out  # en la CPU no hay fp16, y lo dice


def point(step, seconds):
    score = Score(accuracy=0.5, loss=1.0, letters=100)
    return EvalPoint(step=step, train_loss=1.0, val=score, seconds=seconds, study=score)


def test_how_long_uses_the_pace_between_routine_measurements():
    """Medido en la 2060: 48 s en el paso 250, 88 s en el 500 y 13,1 min en total. El promedio
    desde el arranque (6 s en el paso 25) decía 21 min: el álbum es más seguido al principio."""
    total = train_gpt.total_seconds(point(250, 48.0), point(500, 88.0), steps=5000)
    assert total == pytest.approx(88 + 40 / 250 * 4500)  # 808 s: 13,5 min


def test_tells_how_long_once_after_two_routine_measurements(books_dir, capsys):
    run(books_dir, "--book", "quixote-en", "--set", "steps=12")
    out = capsys.readouterr().out
    assert out.count("a este ritmo") == 1
    assert out.index("paso    8") < out.index("a este ritmo") < out.index("paso   12")


def test_short_runs_do_not_guess(books_dir, capsys):
    run(books_dir, "--book", "quixote-en")  # 8 pasos: la segunda medición de rutina es la última
    assert "a este ritmo" not in capsys.readouterr().out


def test_models_dir_gets_half_models(books_dir, tmp_path):
    run(books_dir, "--book", "quixote-en", "--models-dir", "modelos")
    model = tmp_path / "modelos" / "quixote-en.pt"
    assert model.stat().st_size < (tmp_path / "guardados" / "quixote-en.pt").stat().st_size
    assert load_model(model).card["book"] == "quixote-en"
    assert (tmp_path / "modelos" / "quixote-en-muestras.json").exists()


def test_fierro_is_asked_by_name(books_dir, tmp_path):
    run(books_dir, "--book", "fierro")
    saved = json.loads((tmp_path / "salida" / "fierro-muestras.json").read_text("utf-8"))
    assert saved["start"] == "Aquí me pongo a cantar"


@pytest.mark.parametrize("knob", ["n_head=5", "nope=1", "precision=bf16"])
def test_bad_knob_exits_cleanly(books_dir, knob):
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--set", knob)
    assert isinstance(err.value.code, str)  # un mensaje, no un traceback
    assert knob.split("=")[0] in err.value.code


def test_start_with_unknown_letters_exits_cleanly(books_dir, monkeypatch):
    monkeypatch.setitem(train_gpt.LEARNING_STARTS, "quixote-en", "Sancho comió ñoquis")
    with pytest.raises(SystemExit) as err:
        run(books_dir, "--book", "quixote-en")
    assert "ñ" in err.value.code and "Don Quixote" in err.value.code


def test_missing_book_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit) as err:
        train_gpt.main(["--books-dir", str(tmp_path), *QUICK])
    assert "get_book.py" in err.value.code


def test_survives_cp1252_stdout(books_dir, monkeypatch):
    # La consola de Windows, cuando la salida va a un archivo, escribe en cp1252: sin "ж" ni "😀".
    fake = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", fake)
    assert run(books_dir, "--book", "quijote-es") == 0


def test_seed_makes_it_repeatable(books_dir, tmp_path):
    """En la CPU, la misma semilla da exactamente las mismas muestras."""
    run(books_dir, "--book", "quijote-es", "--out", "a")
    run(books_dir, "--book", "quijote-es", "--out", "b")
    first = json.loads((tmp_path / "a" / "quijote-es-muestras.json").read_text("utf-8"))
    again = json.loads((tmp_path / "b" / "quijote-es-muestras.json").read_text("utf-8"))
    assert [s["text"] for s in first["samples"]] == [s["text"] for s in again["samples"]]


def test_keep_last_marks_the_in_between_saves_as_best(books_dir, tmp_path):
    """Mientras entrena se guarda el mejor (por si se corta): su ficha dice "best", no "last"."""
    source = BOOKS["quijote-es"]
    text = load_book("quijote-es", books_dir)
    gpt_cfg = GPTConfig(n_layer=1, n_head=2, n_embd=16, block_size=32, dropout=0.0)
    train_cfg = TrainConfig(steps=4, batch_size=4, eval_every=2, device="cpu")
    checkpoint = tmp_path / "g" / "quijote-es.pt"
    kept_while_training = []

    def say(*args):
        if "guardado" in " ".join(map(str, args)):
            kept_while_training.append(load_model(checkpoint).card["kept"])

    result = train_gpt.run_book(
        source, text, train_cfg, gpt_cfg, checkpoints=tmp_path / "g", say=say, keep="last"
    )
    assert kept_while_training and set(kept_while_training) == {"best"}
    assert load_model(checkpoint).card["kept"] == "last"
    # El reparto en tres pilas va en la ficha, para comprobarlo al cargar.
    assert result.card["split"] == {"chunk": split_chunk(len(text)), "every": SPLIT_EVERY}
