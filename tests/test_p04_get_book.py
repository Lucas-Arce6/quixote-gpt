"""Tests del programa que baja los libros (sin internet: la descarga se reemplaza)."""

from dataclasses import replace
from http.client import IncompleteRead
from urllib.error import URLError

import pytest
from test_p04_books import FAKE, FAKE_RAW, FIERRO, IDA, VUELTA

import get_book
from minigpt.books import BOOKS, QUIXOTES


@pytest.fixture
def fake_download(monkeypatch):
    """Cambia la descarga por una que devuelve el Gutenberg de mentira y anota las direcciones."""
    urls = []

    def download(url, timeout=60):
        urls.append(url)
        return FAKE_RAW

    monkeypatch.setattr(get_book, "download", download)
    return urls


def test_fetch_writes_clean_book(tmp_path, fake_download, capsys):
    path = get_book.fetch_book(FAKE, tmp_path)
    assert path == tmp_path / "fake.txt"
    assert path.read_text(encoding="utf-8").startswith("In a village of La Mancha")
    assert fake_download == [FAKE.url]
    out = capsys.readouterr().out
    assert "letras" in out and "huella" in out
    assert not list(tmp_path.glob("*.part"))


def test_from_file_skips_download(tmp_path, fake_download):
    raw = tmp_path / "bajado.txt"
    raw.write_text(FAKE_RAW, encoding="utf-8")
    path = get_book.fetch_book(FAKE, tmp_path / "books", from_file=raw)
    assert path.read_text(encoding="utf-8").startswith("In a village")
    assert fake_download == []


def test_existing_book_is_kept_without_force(tmp_path, fake_download, capsys):
    (tmp_path / "fake.txt").write_text("el de antes\n", encoding="utf-8")
    get_book.fetch_book(FAKE, tmp_path)
    assert (tmp_path / "fake.txt").read_text(encoding="utf-8") == "el de antes\n"
    assert fake_download == []
    assert "--force" in capsys.readouterr().out

    get_book.fetch_book(FAKE, tmp_path, force=True)
    assert (tmp_path / "fake.txt").read_text(encoding="utf-8").startswith("In a village")


def test_download_failure_explains_and_leaves_no_file(tmp_path, monkeypatch):
    def broken(url, timeout=60):
        raise URLError("sin internet")

    monkeypatch.setattr(get_book, "download", broken)
    with pytest.raises(SystemExit) as err:
        get_book.fetch_book(FAKE, tmp_path)
    message = str(err.value)
    assert FAKE.url in message and "--from-file" in message
    assert list(tmp_path.iterdir()) == []


def test_bad_book_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(get_book, "download", lambda url, timeout=60: "no es un libro")
    with pytest.raises(SystemExit, match="START OF"):
        get_book.fetch_book(FAKE, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_main_fetches_every_book(tmp_path, monkeypatch, fake_download):
    small = {key: replace(source, min_chars=1) for key, source in BOOKS.items()}
    small = {
        key: replace(source, first_words="In a village of La Mancha")
        for key, source in small.items()
    }
    monkeypatch.setattr(get_book, "BOOKS", small)
    assert get_book.main(["--books-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["quijote_es.txt", "quixote_en.txt"]
    # --book all son los dos Quijotes: el Martín Fierro se pide por nombre.
    assert sorted(fake_download) == sorted(BOOKS[key].url for key in QUIXOTES)


def test_download_cut_halfway_explains(tmp_path, monkeypatch):
    """Si el WiFi se corta a mitad del libro, el mismo mensaje que sin internet (no un traceback)."""

    def cut(url, timeout=60):
        raise IncompleteRead(b"En un lugar de la")

    monkeypatch.setattr(get_book, "download", cut)
    with pytest.raises(SystemExit) as err:
        get_book.fetch_book(FAKE, tmp_path)
    assert FAKE.url in str(err.value) and "--from-file" in str(err.value)
    assert list(tmp_path.iterdir()) == []


def test_from_file_missing_explains(tmp_path):
    with pytest.raises(SystemExit) as err:
        get_book.fetch_book(FAKE, tmp_path / "books", from_file=tmp_path / "bajado.txt")
    assert "bajado.txt" in str(err.value)


def test_from_file_not_utf8_explains(tmp_path):
    saved = tmp_path / "bajado.txt"
    saved.write_bytes("En un lugar de la Mancha, señor".encode("cp1252"))
    with pytest.raises(SystemExit) as err:
        get_book.fetch_book(FAKE, tmp_path / "books", from_file=saved)
    assert "UTF-8" in str(err.value)


def test_fetch_a_book_of_two_files(tmp_path, monkeypatch, capsys):
    urls = []

    def download(url, timeout=60):
        urls.append(url)
        return IDA if url.endswith("ida.txt") else VUELTA

    monkeypatch.setattr(get_book, "download", download)
    path = get_book.fetch_book(FIERRO, tmp_path)
    assert urls == [part.url for part in FIERRO.parts]
    text = path.read_text(encoding="utf-8")
    assert text.startswith("Aquí me pongo a cantar\n")
    assert "Atención pido al silencio" in text
    assert "1193" not in text


def test_from_file_needs_one_file_per_part(tmp_path, fake_download):
    ida = tmp_path / "ida.txt"
    ida.write_text(IDA, encoding="utf-8")
    with pytest.raises(SystemExit, match="2 archivos"):
        get_book.fetch_book(FIERRO, tmp_path / "books", from_file=[ida])
    vuelta = tmp_path / "vuelta.txt"
    vuelta.write_text(VUELTA, encoding="utf-8")
    path = get_book.fetch_book(FIERRO, tmp_path / "books", from_file=[ida, vuelta])
    assert "Atención pido" in path.read_text(encoding="utf-8")
    assert fake_download == []
