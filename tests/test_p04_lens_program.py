"""Tests de lens.py, el programa que levanta la app (modelos y libros de mentira)."""

import json
import socket

import pytest
from fastapi.testclient import TestClient
from test_p04_write import books_dir, models_dir, save_toy  # noqa: F401 (fixtures)

import lens as program

REAL_PORT_CHECK = program.check_port_is_free


@pytest.fixture
def started(monkeypatch):
    """Reemplaza uvicorn.run: guarda la app y la dirección en vez de levantar el servidor.

    También saltea el chequeo del puerto: si Lucas tiene una app abierta en el 8000, los tests
    tienen que andar igual.
    """
    calls = {}

    def fake_run(app, host, port, **kwargs):
        calls.update(app=app, host=host, port=port)

    monkeypatch.setattr(program.uvicorn, "run", fake_run)
    monkeypatch.setattr(program, "check_port_is_free", lambda port, host="": None)
    return calls


@pytest.fixture
def run(books_dir, models_dir, started):  # noqa: F811
    def start(*extra):
        folders = ["--books-dir", str(books_dir), "--models-dir", str(models_dir)]
        program.main([*folders, "--no-browser", "--set", "device=cpu", *extra])
        return TestClient(started["app"])

    return start


def test_starts_with_both_books_english_first(run, started, capsys):
    books = run().get("/api/books").json()["books"]
    assert [book["key"] for book in books] == ["quixote-en", "quijote-es"]
    assert (started["host"], started["port"]) == ("127.0.0.1", 8000)  # solo esta compu
    assert "http://127.0.0.1:8000" in capsys.readouterr().out


def test_knobs_reach_the_app(run):
    body = run("--set", "temperature=1.2", "letters=50").get("/api/books").json()
    assert body["temperature"]["start"] == 1.2 and body["letters"] == 50


def test_the_samples_next_to_the_model_reach_the_app(run, models_dir):  # noqa: F811
    saved = {"start": "Hola", "samples": [{"step": 5, "per_100": 30, "text": "Hola mundo"}]}
    path = models_dir / "quijote-es-muestras.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    client = run()
    assert client.get("/api/samples/quijote-es").json()["samples"][0]["text"] == " mundo"
    assert client.get("/api/samples/quixote-en").json()["samples"] == []


def test_another_model_joins_or_replaces(run, books_dir, tmp_path):  # noqa: F811
    fierro = save_toy(tmp_path, books_dir, "fierro")
    other = save_toy(tmp_path, books_dir, "quijote-es", val={"loss": 1, "per_100": 99})
    books = run("--model", str(fierro), "--model", str(other)).get("/api/books").json()["books"]
    assert [b["key"] for b in books] == ["quixote-en", "quijote-es", "fierro"]
    assert books[1]["per_100"] == 99  # el de su libro, reemplazado


def test_missing_model_exits_cleanly(run, started, tmp_path):
    with pytest.raises(SystemExit, match="Falta un archivo"):
        run("--models-dir", str(tmp_path / "nada"))
    assert not started


def test_bad_knob_exits_cleanly(run):
    with pytest.raises(SystemExit, match="temperature"):
        run("--set", "temperature=9")


def test_busy_port_exits_cleanly(run, started, monkeypatch):
    monkeypatch.setattr(program, "check_port_is_free", REAL_PORT_CHECK)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(SystemExit, match="ocupado"):
            run("--port", str(busy.getsockname()[1]))
    assert not started


def test_host_reaches_uvicorn(run, started):
    run("--host", "0.0.0.0")  # adentro de Docker hace falta
    assert started["host"] == "0.0.0.0"
