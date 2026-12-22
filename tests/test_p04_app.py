"""Tests de la API de la lupa (GPT de juguete, sin levantar un servidor)."""

import json
import threading
import time
from dataclasses import replace

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from test_p04_lens import BOOK, toy_writer

from minigpt.app.main import MAX_SEED, Shelf, create_app
from minigpt.config import LensConfig
from minigpt.lens import Lens

SAMPLES = {
    "start": "de la",
    "temperature": 0.8,
    "samples": [
        {"step": 0, "seconds": 0.5, "val_loss": 4.6, "per_100": 1, "text": "de laxq?"},
        {"step": 3000, "seconds": 400, "val_loss": 1.1, "per_100": 64, "text": "de la Mancha"},
    ],
}


@pytest.fixture(scope="module")
def lens():
    return Lens(toy_writer(), LensConfig(shown=5, max_text=200, letters=30))


@pytest.fixture
def client(lens):
    return TestClient(create_app([Shelf(lens=lens, samples=SAMPLES)], lens.cfg))


def ask(client, path="/api/look", **changes):
    body = {"book": "quijote-es", "text": "de la Manch", "temperature": 0.8, **changes}
    return client.post(path, json=body)


def test_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_books_lists_the_models_and_the_knobs(client, lens):
    body = client.get("/api/books").json()
    assert body["books"] == [lens.describe()]
    assert body["temperature"] == {"min": 0.1, "max": 2.0, "start": 0.8}
    assert (body["letters"], body["max_text"], body["min_words"]) == (30, 200, 4)


def test_look_returns_the_candidates_and_the_attention(client, lens):
    body = ask(client).json()
    look = lens.look("de la Manch", temperature=0.8)
    assert [c["letter"] for c in body["candidates"]] == [c.letter for c in look.candidates]
    assert body["candidates"][0]["chance"] == pytest.approx(look.candidates[0].chance, abs=1e-4)
    assert body["others"] == look.others
    assert body["attention"] == pytest.approx(look.attention, abs=1e-4)


def test_look_at_one_head(client, lens):
    body = ask(client, view={"layer": 2, "head": 1}).json()
    look = lens.look("de la Manch", temperature=0.8, view=(2, 1))
    assert body["attention"] == pytest.approx(look.attention, abs=1e-4)


def test_unknown_letters_say_which(client):
    for path in ("/api/look", "/api/write"):
        response = ask(client, path, text="un kilo 😀")
        assert response.status_code == 422
        assert response.json()["detail"] == {"code": "unknown_letters", "letters": ["k", "😀"]}


def test_bad_requests_are_422(client):
    for changes in (
        {"text": ""},
        {"text": "a" * 201},
        {"temperature": 0},
        {"temperature": 2.5},
        {"view": {"layer": 3, "head": 1}},
        {"view": {"layer": 0, "head": 1}},
    ):
        for path in ("/api/look", "/api/write"):
            assert ask(client, path, **changes).status_code == 422, (path, changes)
    assert ask(client, "/api/write", letters=31).status_code == 422
    assert ask(client, "/api/write", seed=-1).status_code == 422
    assert ask(client, "/api/write", seed=MAX_SEED + 1).status_code == 422


def test_a_book_that_is_not_there_is_404(client):
    for path in ("/api/look", "/api/write"):
        assert ask(client, path, book="hamlet").status_code == 404
    assert client.get("/api/samples/hamlet").status_code == 404


def test_write_sends_one_line_per_letter(client, lens):
    response = ask(client, "/api/write", letters=12, seed=5)
    assert response.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(line) for line in response.text.splitlines()]
    steps = list(lens.write("de la Manch", 12, temperature=0.8, seed=5))
    assert [line["letter"] for line in lines] == [step.letter for step in steps]
    assert [line["rank"] for line in lines] == [step.rank for step in steps]
    assert lines[3]["look"]["candidates"][0]["letter"] == steps[3].look.candidates[0].letter
    assert len(lines[3]["look"]["attention"]) == len("de la Manch") + 3


def test_write_stops_when_the_sheet_is_full(client):
    # La hoja tiene 200 letras como mucho: con 190 escritas entran 10 más, aunque pida 30.
    response = ask(client, "/api/write", text=BOOK[:190], letters=30, seed=5)
    assert len(response.text.splitlines()) == 10
    assert ask(client, "/api/write", text=BOOK[:200], letters=30).text == ""


def test_copy_check_marks_the_copied_pieces(client):
    text = "ar de la Mancha, de cuyo zapato"
    body = client.post(
        "/api/copycheck", json={"book": "quijote-es", "start": "en un lug", "text": text}
    ).json()
    assert [text[p["start"] : p["end"]] for p in body["pieces"]] == ["de la Mancha, de cuyo"]
    assert body["words"] == 5 and body["longest"] == 5
    assert body["copied"] == pytest.approx(1)


def test_a_huge_request_is_refused_without_reading_it(client):
    # Sin tope, un solo pedido de 400 MB le llena la memoria al servidor gratis (512) y lo tira.
    huge = b'{"book": "quijote-es", "text": "' + b"a" * 200_000 + b'"}'
    assert client.post("/api/look", content=huge).status_code == 413
    # Aunque no avise cuánto pesa (lo manda de a pedazos).
    pieces = (huge[i : i + 10_000] for i in range(0, len(huge), 10_000))
    assert client.post("/api/look", content=pieces).status_code == 413


def test_the_longest_sheet_always_fits(client):
    # 200 emojis como los escribe `json.dumps`: 12 bytes cada uno. Lo rechaza el libro, no el tope.
    text = "\U0001f600" * 200
    assert ask(client, text=text).json()["detail"]["code"] == "unknown_letters"
    body = {"book": "quijote-es", "start": text, "text": text}
    assert client.post("/api/copycheck", json=body).status_code == 200


def test_only_a_few_write_at_once(lens):
    app = create_app([Shelf(lens=lens, samples=None)], replace(lens.cfg, writers=2))
    client = TestClient(app)
    waiting = threading.Barrier(3)
    go = threading.Event()

    def slow_write(*args, **kwargs):
        def steps():
            waiting.wait(timeout=10)  # ya está escribiendo
            go.wait(timeout=10)
            yield from ()

        return steps()

    answers = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lens, "write", slow_write)
        busy = [
            threading.Thread(target=lambda: answers.append(ask(client, "/api/write").status_code))
            for _ in range(2)
        ]
        for thread in busy:
            thread.start()
        waiting.wait(timeout=10)
        refused = ask(client, "/api/write")
        assert refused.status_code == 429 and refused.json()["detail"] == "busy"
        assert ask(client).status_code == 200  # mirar se puede siempre
        go.set()
        for thread in busy:
            thread.join(timeout=10)
    assert answers == [200, 200]
    # Cuando terminan, hay lugar de nuevo, también después de un pedido mal hecho.
    for _ in range(3):
        assert ask(client, "/api/write", text="un kilo").status_code == 422
    for _ in range(3):
        assert ask(client, "/api/write", letters=2, seed=1).status_code == 200


def test_samples_tell_how_it_learned(client):
    body = client.get("/api/samples/quijote-es").json()
    assert body["start"] == "de la"
    assert [s["step"] for s in body["samples"]] == [0, 3000]
    assert body["samples"][1] == {"step": 3000, "per_100": 64, "text": " Mancha"}


def test_a_model_without_samples_has_none(lens):
    client = TestClient(create_app([Shelf(lens=lens, samples=None)], lens.cfg))
    assert client.get("/api/samples/quijote-es").json()["samples"] == []


def test_the_model_stops_when_the_page_hangs_up():
    # Un servidor de verdad: el cliente de los tests espera siempre al final de la respuesta.
    writer = toy_writer()
    thoughts = []

    def slow(*_):
        thoughts.append(1)
        time.sleep(0.01)

    writer.loaded.model.register_forward_hook(slow)
    cfg = LensConfig(letters=2000, max_text=4000, writers=1)
    app = create_app([Shelf(lens=Lens(writer, cfg), samples=None)], cfg)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    body = {"book": "quijote-es", "text": "de la", "letters": 2000}
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/api/write", json=body) as response:
            lines = response.iter_lines()
            next(lines), next(lines)
        time.sleep(0.3)  # lo que tarda en enterarse
        seen = len(thoughts)
        time.sleep(0.3)
        assert len(thoughts) == seen < 200
        # Y deja su lugar a otro (en una compu lenta, un poco después).
        limit = time.monotonic() + 5
        while True:
            again = httpx.post(f"http://127.0.0.1:{port}/api/write", json={**body, "letters": 1})
            if again.status_code == 200 or time.monotonic() > limit:
                break
            time.sleep(0.05)
        assert again.status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_what_is_hidden_stays_hidden(client):
    # Un `display: grid` en una clase le gana al atributo `hidden` si nadie lo aclara: la sección
    # "cómo aprendió a escribir" aparecería vacía en un modelo sin muestras.
    assert "[hidden] { display: none !important; }" in client.get("/styles.css").text
