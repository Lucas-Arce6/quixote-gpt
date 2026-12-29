"""Tests de la demo online (etapa 6): el permiso para la página de GitHub Pages (CORS), lens.py
como lo arranca Render, la primera visita guardada y la página armada con build_page.py.

Con modelos y libros de mentira (los de test_p04_write.py): no cargan los modelos de verdad.
"""

import importlib.util
import json
import re
import shlex
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_p04_write import books_dir, models_dir, save_toy  # noqa: F401 (fixtures)

import lens as program
from minigpt.app.main import STATIC
from minigpt.config import LensConfig
from minigpt.origin import check_origin

ROOT = Path(__file__).resolve().parents[1]
PAGES = "https://lucas-arce6.github.io"
RENDER = "https://quixote-gpt.onrender.com"


def _load_build_page():
    """build_page.py de este proyecto, cargado por su ruta y con un nombre propio.

    En el taller hay otro proyecto con un build_page.py: corriendo todos los tests juntos,
    `import build_page` agarraría el que pytest haya cargado primero.
    """
    spec = importlib.util.spec_from_file_location("p04_build_page", ROOT / "build_page.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_page = _load_build_page()


@pytest.fixture
def started(monkeypatch):
    """lens.main sin levantar el servidor (como en test_p04_lens_program.py)."""
    calls = {}
    monkeypatch.setattr(program.uvicorn, "run", lambda app, host, port, **kw: calls.update(app=app))
    monkeypatch.setattr(program, "check_port_is_free", lambda port, host="": None)
    return calls


@pytest.fixture
def folders(books_dir, models_dir):  # noqa: F811
    return ["--books-dir", str(books_dir), "--models-dir", str(models_dir)]


@pytest.fixture
def run(folders, started):
    """Arranca lens.py con los modelos de juguete y devuelve un cliente de su API."""

    def start(*extra):
        program.main([*folders, "--no-browser", "--set", "device=cpu", *extra])
        return TestClient(started["app"])

    return start


def preflight(client, origin, path="/api/look"):
    """La pregunta que hace el navegador antes de mandar un texto desde otro sitio."""
    return client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


def look(client, origin, path="/api/look"):
    body = {"book": "quixote-en", "text": "The knight said", "letters": 3, "seed": 1}
    return client.post(path, json=body, headers={"Origin": origin})


# --- El portero (CORS) --------------------------------------------------------------------------
def test_the_page_on_github_pages_can_use_the_api(run):
    client = run("--allow-origin", PAGES)
    for path in ("/api/look", "/api/write"):
        assert preflight(client, PAGES, path).headers["access-control-allow-origin"] == PAGES
        answer = look(client, PAGES, path)
        assert answer.status_code == 200
        assert answer.headers["access-control-allow-origin"] == PAGES
    books = client.get("/api/books", headers={"Origin": PAGES})
    assert books.headers["access-control-allow-origin"] == PAGES


def test_other_sites_cannot(run):
    client = run("--allow-origin", PAGES)
    assert "access-control-allow-origin" not in preflight(client, "https://otro.sitio").headers
    assert "access-control-allow-origin" not in look(client, "https://otro.sitio").headers


def test_without_a_list_nobody_else_can(run):
    # La lupa de la compu (lens.py sin --allow-origin) solo la usa su propia página.
    client = run()
    assert "access-control-allow-origin" not in preflight(client, PAGES).headers


def test_the_door_lets_in_only_what_the_page_uses(run):
    client = run("--allow-origin", PAGES)
    asked = client.options(
        "/api/look",
        headers={"Origin": PAGES, "Access-Control-Request-Method": "DELETE"},
    )
    assert asked.status_code == 400  # borrar no es algo que haga la página
    assert "access-control-allow-credentials" not in preflight(client, PAGES).headers


@pytest.mark.parametrize("origin", [PAGES, "http://127.0.0.1:8011"])
def test_good_origins(origin):
    assert check_origin(origin) == origin


def test_origins_go_lowercase_like_the_browser_sends_them():
    assert check_origin("https://Lucas-Arce6.github.io") == PAGES
    assert check_origin(" HTTP://127.0.0.1:8011 ") == "http://127.0.0.1:8011"


@pytest.mark.parametrize(
    "origin",
    [
        f"{PAGES}/",  # con barra final: el navegador nunca manda así su dirección
        f"{PAGES}/quixote-gpt",  # con ruta
        "lucas-arce6.github.io",  # sin esquema
        "ftp://lucas-arce6.github.io",
        f"{PAGES}:443",  # el puerto de siempre: el navegador no lo manda
        "https://lucas@lucas-arce6.github.io",  # con usuario
    ],
)
def test_bad_origins(origin):
    with pytest.raises(ValueError, match="no es la dirección de un sitio"):
        check_origin(origin)


# --- lens.py como en Render ---------------------------------------------------------------------
def test_allow_origin_is_announced(run, capsys):
    run("--allow-origin", PAGES)
    assert f"La página de {PAGES} puede usar la API" in capsys.readouterr().out


def test_bad_allow_origin_exits_before_loading_anything(folders, started):
    with pytest.raises(SystemExit) as error:
        program.main([*folders, "--no-browser", "--allow-origin", f"{PAGES}/"])
    assert "no es la dirección de un sitio" in str(error.value)
    assert not started


def render_command() -> list[str]:
    """El comando con que Render arranca la imagen (`dockerCommand` de render.yaml)."""
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    match = re.search(r"^\s*dockerCommand:\s*(.+)$", text, re.MULTILINE)
    assert match, "render.yaml no tiene dockerCommand"
    return shlex.split(match.group(1))


def test_render_starts_the_demo_as_planned(folders, started):
    command = render_command()
    assert command[:2] == ["python", "lens.py"]
    program.main([*command[2:], *folders, "--set", "device=cpu"])  # con uvicorn de mentira
    client = TestClient(started["app"])
    assert [book["key"] for book in client.get("/api/books").json()["books"]] == [
        "quixote-en",
        "quijote-es",
    ]
    assert preflight(client, PAGES).headers["access-control-allow-origin"] == PAGES


def test_render_listens_where_render_looks():
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    command = render_command()
    # Render manda los pedidos al puerto 10000 y, adentro de la caja, hay que escuchar en 0.0.0.0.
    assert command[command.index("--port") + 1] == "10000"
    assert command[command.index("--host") + 1] == "0.0.0.0"
    assert "--no-browser" in command
    assert re.search(r"^\s*plan:\s*free\s*$", text, re.MULTILINE)
    assert re.search(r"^\s*healthCheckPath:\s*/api/books\s*$", text, re.MULTILINE)


def test_render_uses_one_thread():
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert re.search(r"key:\s*OMP_NUM_THREADS\s*\n\s*value:\s*\"1\"", text)


def test_the_letters_are_not_held_on_the_way(run):
    # Si un proxy juntara las letras de "que siga", la página las recibiría todas al final.
    answer = look(run(), PAGES, "/api/write")
    assert answer.headers["x-accel-buffering"] == "no"
    assert "no-store" in answer.headers["cache-control"]


# --- La primera visita guardada -----------------------------------------------------------------
@pytest.fixture
def visit(books_dir, models_dir):  # noqa: F811
    return build_page.saved_visit(program.factory_models(models_dir), books_dir)


def test_the_saved_visit_is_what_the_api_answers(visit, run):
    client = run()
    books = client.get("/api/books").json()
    assert visit["books"] == books
    start = books["temperature"]["start"]
    for book in books["books"]:
        asked = {"book": book["key"], "text": book["start"], "temperature": start}
        answer = client.post("/api/look", json=asked).json()
        saved = visit["looks"][book["key"]]
        assert [c["letter"] for c in saved["candidates"]] == [
            c["letter"] for c in answer["candidates"]
        ]
        assert saved["attention"] == pytest.approx(answer["attention"], abs=1e-4)
        assert visit["samples"][book["key"]] == client.get(f"/api/samples/{book['key']}").json()


def test_the_saved_visit_uses_the_factory_knobs(visit):
    assert visit["books"]["temperature"]["start"] == LensConfig().temperature
    json.dumps(visit)  # viaja como JSON


# --- La página para GitHub Pages ----------------------------------------------------------------
def test_page_knows_where_the_api_is(tmp_path, visit):
    index = build_page.build_page(RENDER, tmp_path / "page", visit)
    html = index.read_text(encoding="utf-8")
    assert f'<meta name="quixote-gpt-api" content="{RENDER}">' in html
    assert build_page.EMPTY_API not in html
    assert "og:image" not in html  # sin --site, sin etiquetas para compartir
    # Todo lo demás viaja tal cual: el código y los estilos.
    for name in ("app.js", "styles.css"):
        assert (tmp_path / "page" / name).read_bytes() == (STATIC / name).read_bytes()
    saved = json.loads((tmp_path / "page" / "first-visit.json").read_text(encoding="utf-8"))
    assert saved == visit


def test_the_app_page_talks_to_its_own_server():
    # La página de lens.py no cambia: dirección vacía = la API está donde está la página.
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert html.count(build_page.EMPTY_API) == 1


def test_sharing_the_link_shows_a_picture(tmp_path, visit, monkeypatch):
    picture = tmp_path / "preview.png"
    picture.write_bytes(b"png")
    monkeypatch.setattr(build_page, "PREVIEW", picture)
    site = "https://lucas-arce6.github.io/quixote-gpt/"
    index = build_page.build_page(RENDER, tmp_path / "page", visit, site=site)
    html = index.read_text(encoding="utf-8")
    assert (
        '<meta property="og:image" content="https://lucas-arce6.github.io/quixote-gpt/preview.png">'
        in html
    )
    assert '<meta property="og:url" content="https://lucas-arce6.github.io/quixote-gpt/">' in html
    assert (tmp_path / "page" / "preview.png").read_bytes() == b"png"


def test_the_published_page_wears_the_frame_of_the_portfolio(tmp_path, visit):
    # /frame.js lo publica el portfolio, en el mismo dominio: la barra de arriba y la espera. Va
    # primero, para que la barra aparezca con la página. En la compu no está, y no hace falta.
    site = "https://lucas-arce6.github.io/quixote-gpt"
    index = build_page.build_page(RENDER, tmp_path / "page", visit, site=site)
    html = index.read_text(encoding="utf-8")
    frame = '<script src="/frame.js" data-project="quixote-gpt"></script>'
    assert html[html.index("<body>") :].splitlines()[1].strip() == frame
    plain = build_page.build_page(RENDER, tmp_path / "sola", visit).read_text(encoding="utf-8")
    assert "/frame.js" not in plain and "/frame.js" not in INDEX


def test_page_never_overwrites_a_folder_with_things(tmp_path, visit):
    (tmp_path / "page").mkdir()
    (tmp_path / "page" / "importante.txt").write_text("no me borres")
    with pytest.raises(ValueError, match="ya tiene cosas"):
        build_page.build_page(RENDER, tmp_path / "page", visit)
    assert (tmp_path / "page" / "importante.txt").read_text() == "no me borres"


def test_page_rejects_a_bad_api(tmp_path, visit):
    with pytest.raises(ValueError, match="no es la dirección de un sitio"):
        build_page.build_page("quixote-gpt.onrender.com", tmp_path / "page", visit)
    assert not (tmp_path / "page").exists()


def test_build_page_program(folders, capsys):
    build_page.main(["--api", RENDER, *folders])
    assert Path("build/page/index.html").is_file()  # en la carpeta del test (conftest)
    saved = json.loads(Path("build/page/first-visit.json").read_text(encoding="utf-8"))
    assert list(saved["looks"]) == ["quixote-en", "quijote-es"]
    assert RENDER in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:  # la segunda vez, la carpeta ya tiene cosas
        build_page.main(["--api", RENDER, *folders])
    assert "No pude armar" in str(error.value)


def test_build_page_checks_the_api_before_loading_the_models(tmp_path):
    with pytest.raises(SystemExit) as error:
        build_page.main(["--api", "quixote-gpt.onrender.com", "--models-dir", str(tmp_path)])
    assert "no es la dirección de un sitio" in str(error.value)


def test_serve_builds_in_a_temporary_folder(folders, monkeypatch):
    served = {}

    def fake_serve(folder, port, browser=True):
        served.update(port=port, browser=browser, html=(folder / "index.html").read_text("utf-8"))

    monkeypatch.setattr(build_page, "serve_folder", fake_serve)
    build_page.main(["--api", "http://127.0.0.1:8010", "--serve", "8011", "--no-browser", *folders])
    assert (served["port"], served["browser"]) == (8011, False)
    assert 'content="http://127.0.0.1:8010"' in served["html"]
    assert not Path("build").exists()  # nada queda en la carpeta del proyecto


def test_the_workflow_builds_the_page_for_the_render_api():
    workflow = (ROOT / ".github" / "workflows" / "page.yml").read_text(encoding="utf-8")
    api = re.search(r"API_URL:\s*(\S+)", workflow).group(1)
    assert check_origin(api) == RENDER
    assert "build_page.py --api" in workflow
    # Y la API deja pasar a la página que arma ese workflow (la de GitHub Pages).
    assert PAGES in render_command()


# --- La página: lo que no se puede olvidar (app.js no tiene tests propios) ----------------------
APP_JS = (STATIC / "app.js").read_text(encoding="utf-8")
INDEX = (STATIC / "index.html").read_text(encoding="utf-8")


def test_every_request_goes_to_the_api_address():
    # Un fetch sin la dirección de la API, en la demo online, le pediría a GitHub Pages.
    calls = re.findall(r"fetch\(([^,)]*)", APP_JS)
    assert len(calls) >= 3, "no encontré los fetch en app.js"
    for argument in calls:
        assert argument.strip().startswith("`${API}") or argument == '"first-visit.json"', argument


def test_the_page_talks_to_the_frame():
    # La barra cambia el idioma, y un link del portfolio puede pedirlo (?lang=es).
    assert 'addEventListener("demo:lang", (event) => chooseLanguage(event.detail));' in APP_JS
    asked = APP_JS[APP_JS.index("function pickLanguage") :].split("\n}\n")[0]
    assert asked.index('get("lang")') < asked.index("LANG_KEY")
    # La página ya abre con la primera visita guardada: para la espera alcanza con un renglón.
    assert 'demoFrame?.wait($("waiting"), "server", { film: false })' in APP_JS
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    assert "[data-framed] :is(.wordmark, .lang, .byline)" in css


def test_the_page_opens_the_novel_of_its_language():
    # Quien llega en castellano ve el Quijote en castellano; el otro queda a un click.
    opened = APP_JS[APP_JS.index("function open(info)") :].split("\n}\n")[0]
    assert "info.books.find((book) => book.language === lang) ?? info.books[0]" in opened


def test_every_element_app_js_uses_is_on_the_page():
    # Si falta uno, la página se cae al arrancar (el elemento es null).
    ids = set(re.findall(r'\$\("([\w-]+)"\)', APP_JS))
    assert "wake-note" in ids
    for element_id in ids:
        assert f'id="{element_id}"' in INDEX, element_id


def text_keys(language: str) -> set[str]:
    """Las claves de los textos de un idioma en app.js (las de primer nivel de TEXTS.en o .es)."""
    block = re.search(rf"^  {language}: \{{\n(.*?)^  \}},", APP_JS, re.MULTILINE | re.DOTALL)
    assert block, language
    return set(re.findall(r"^    (\w+):", block.group(1), re.MULTILINE))


def test_both_languages_say_everything():
    english, spanish = text_keys("en"), text_keys("es")
    assert {"waking", "asleep", "gone", "brokenDemo", "aboutCode"} <= english
    assert english == spanish
    for key in re.findall(r'data-i18n(?:-aria)?="(\w+)"', INDEX):
        assert key in english, key


# --- Los tests en GitHub ------------------------------------------------------------------------
def test_ci_uses_the_same_versions():
    from test_p04_docker import base, pins

    ci, local = pins(ROOT / "requirements-ci.txt"), pins(ROOT / "requirements.txt")
    assert ci.keys() == local.keys()  # todo lo de la compu, nada más
    for name, version in ci.items():
        assert base(version) == base(local[name]), f"{name}: {version} contra {local[name]}"
    assert ci["torch"].endswith("+cpu")


def test_the_page_workflow_installs_what_build_page_needs():
    workflow = (ROOT / ".github" / "workflows" / "page.yml").read_text(encoding="utf-8")
    assert "pip install -r requirements-docker.txt" in workflow
    assert "if: ${{ !github.event.repository.private }}" in workflow  # privado: no publica nada
    site = re.search(r"SITE_URL:\s*(\S+)", workflow).group(1)
    assert site.startswith(PAGES + "/")
    assert build_page.PREVIEW.is_file()  # --site copia la imagen para compartir el link
