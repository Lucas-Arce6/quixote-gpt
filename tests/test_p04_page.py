"""La página en un navegador de verdad: lo que solo se sabe midiéndola.

Un Chrome (o Edge) sin ventana abre una página en blanco, la sala de pruebas, que le va pidiendo
trabajos a este archivo: abrir la lupa en un marco del tamaño de un celular o de una compu, tocarla y
contestar con lo que midió. Es un control remoto con un solo botón: "hacé esto y contame". Sin
librerías nuevas: el navegador ya está en la compu y en las máquinas de GitHub. Donde no hay, estos
tests se saltean.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
import torch
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from test_p04_lens import TOY

from minigpt.app.main import STATIC, Shelf, create_app
from minigpt.books import BOOKS
from minigpt.config import LensConfig
from minigpt.copycheck import BookIndex
from minigpt.lens import Lens
from minigpt.model import GPT
from minigpt.storage import Loaded
from minigpt.text import Vocab
from minigpt.writer import Writer

PROGRAMS = ["google-chrome", "google-chrome-stable", "chromium", "chrome", "msedge"]
FOLDERS = [
    os.environ.get(name, "") for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
]
WINDOWS = ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Todas las letras que usan los comienzos y los textos de los tests.
ABC = (
    "El caballero levantó la lanza contra el gigante.\n"
    "The knight raised his lance against the giant; fifty fine figs, office waffles.\n"
    "«¿Quién sois?» —dijo Sancho: ¡Válgame Dios, señor! "
)

# Lo que corre en la sala de pruebas. `open` abre la lupa en un marco y espera a que conteste.
ROOM = r"""<!doctype html><meta charset="utf-8"><title>sala de pruebas</title><script>
const until = async (ask, what, ms = 15000) => {
  for (const end = performance.now() + ms; performance.now() < end; ) {
    const answer = ask();
    if (answer) return answer;
    await new Promise((done) => setTimeout(done, 15));
  }
  throw new Error(`esperaba ${what}`);
};
// Contesta en lugar del servidor. `change` recibe la respuesta de verdad: sirve para armar los casos
// que el azar trae cada tanto.
const rig = (page, path, change) => {
  const real = page.fetch;
  page.fetch = async (where, options) => {
    const response = await real(where, options);
    return where.endsWith(path) ? change(await response.text()) : response;
  };
};
const open = async ({ width = 1440, height = 900, lang = "es", framed = false } = {}) => {
  document.querySelector("iframe")?.remove();
  const box = Object.assign(document.createElement("iframe"), { width, height, src: `/?lang=${lang}` });
  box.style.border = 0;
  document.body.append(box);
  await new Promise((done) => (box.onload = done));
  const page = box.contentWindow;
  const $ = (one) => page.document.querySelector(one);
  const $$ = (many) => [...page.document.querySelectorAll(many)];
  if (framed) page.document.documentElement.dataset.framed = "";
  // La hoja contestada: las candidatas cuelgan de lo que está escrito ahora.
  // Lo que entra con movimiento, al final de una vez: se mide dónde queda, no por dónde pasa.
  const still = () => page.document.getAnimations().forEach((one) => one.finish());
  const answered = async () => {
    await until(() => $(".tip .hanging"), "las candidatas para lo que está escrito");
    still();
  };
  const type = async (text) => {
    const field = $("#text");
    field.value = text;
    field.dispatchEvent(new page.Event("input", { bubbles: true }));
    if (text) await answered();
  };
  await answered();
  await page.document.fonts.ready;
  return { page, $, $$, type, still, until, rig: (path, change) => rig(page, path, change) };
};
(async () => {
  for (;;) {
    const { code } = await (await fetch("/room/next")).json();
    let answer;
    try {
      answer = { value: await new (async () => {}).constructor("open", code)(open) };
    } catch (error) {
      answer = { error: String(error?.stack ?? error) };
    }
    await fetch("/room/answer", { method: "POST", body: JSON.stringify(answer) });
  }
})();
</script>"""


def find_browser() -> str | None:
    paths = [Path(folder) / one for folder in FOLDERS if folder for one in WINDOWS] + [Path(MAC)]
    found = [shutil.which(name) for name in PROGRAMS] + [str(p) for p in paths if p.is_file()]
    return next(filter(None, found), None)


def toy_lens(key: str) -> Lens:
    """Un GPT recién nacido que conoce todas las letras de estos tests."""
    vocab = Vocab.from_text(ABC)
    torch.manual_seed(0)
    model = GPT(vocab.size, TOY).eval()
    with torch.no_grad():
        model.out.weight *= 12  # duda entre varias letras: hay de dónde colgar
    card = {"book": key, "val": {"per_100": 64}, "best_step": 3000, "parameters": 10_800_000}
    writer = Writer(
        loaded=Loaded(model=model, vocab=vocab, gpt_cfg=TOY, card=card),
        source=BOOKS[key],
        index=BookIndex.from_text(ABC),
        exam=[ABC],
        device=torch.device("cpu"),
    )
    return Lens(writer, LensConfig(shown=8, letters=60))


def samples(start: str) -> dict:
    drafts = [(0, 1, "xq¡zz"), (3000, 64, " el gigante"), (5000, 63, " Sancho")]
    return {
        "start": start,
        "samples": [{"step": s, "per_100": n, "text": start + text} for s, n, text in drafts],
    }


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    """`ask(código)`: lo corre en la sala de pruebas y devuelve lo que contestó."""
    program = find_browser()
    if program is None:
        pytest.skip("no hay Chrome ni Edge para mirar la página")
    jobs: queue.Queue[str] = queue.Queue()
    answers: queue.Queue[dict] = queue.Queue()
    app = FastAPI(max_body_size=1_000_000)

    @app.get("/room")
    def room() -> HTMLResponse:
        return HTMLResponse(ROOM)

    @app.get("/room/next")
    def next_job() -> dict[str, str]:
        return {"code": jobs.get()}

    @app.post("/room/answer")
    async def answer(request: Request) -> Response:
        answers.put(json.loads(await request.body()))
        return Response()

    shelves = [
        Shelf(lens=toy_lens("quixote-en"), samples=samples("The knight said")),
        Shelf(lens=toy_lens("quijote-es"), samples=samples("El caballero dijo")),
    ]
    app.mount("/", create_app(shelves, shelves[0].lens.cfg))
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "no arrancó el servidor de prueba"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    chrome = subprocess.Popen(
        [
            program,
            "--headless=new",
            "--hide-scrollbars",  # como en un celular: no ocupan ancho
            "--window-size=1960,1100",
            "--no-first-run",
            "--disable-gpu",
            f"--user-data-dir={tmp_path_factory.mktemp('chrome')}",
            *(["--no-sandbox"] if os.name == "posix" else []),
            f"http://127.0.0.1:{port}/room",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def run(code: str):
        jobs.put(code)
        try:
            answer = answers.get(timeout=60)
        except queue.Empty:
            pytest.fail("el navegador no contestó en un minuto")
        assert "error" not in answer, answer["error"]
        return answer.get("value")

    yield run
    chrome.terminate()
    try:
        chrome.wait(timeout=10)
    except subprocess.TimeoutExpired:
        chrome.kill()
    jobs.put("")  # el pedido que quedó esperando
    server.should_exit = True
    thread.join(timeout=5)


# --- La hoja ------------------------------------------------------------------------------------
LONG = (
    "The knight raised his lance; fifty fine figs, office waffles.\nEl caballero levantó la lanza. "
)


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (390, 844)])
def test_the_two_layers_of_the_sheet_match(ask, width, height):
    # El campo de texto es transparente y las letras se ven en el espejo de abajo: si no cortan los
    # renglones en el mismo lugar, el cursor aparece lejos de donde se escribe. Se compara con una
    # copia del campo en un div: el navegador no dice dónde está cada letra de un textarea.
    rows = ask(
        f"""
        const {{ page, $, type }} = await open({{ width: {width}, height: {height} }});
        await type({json.dumps(LONG * 6)});
        const lines = (node) => {{
          const walker = page.document.createTreeWalker(node, 4);
          const seen = [];
          for (let text; (text = walker.nextNode()); ) {{
            if (text.parentElement.closest(".hanging")) continue;
            for (let i = 0; i < text.length; i++) {{
              if (/[\\s\\u200b]/.test(text.data[i])) continue;
              const range = page.document.createRange();
              range.setStart(text, i);
              range.setEnd(text, i + 1);
              const place = range.getBoundingClientRect();
              seen.push([text.data[i], place.left, place.top]);
            }}
          }}
          return seen;
        }};
        const field = $("#text");
        const copy = page.document.createElement("div");
        const look = page.getComputedStyle(field);
        for (const name of look) copy.style.setProperty(name, look.getPropertyValue(name));
        copy.textContent = field.value;
        copy.style.height = "auto";
        field.parentElement.append(copy);
        const layers = [lines($("#mirror")), lines(copy)];
        return {{ layers, scrolls: field.scrollHeight > field.clientHeight, font: look.fontFamily,
          ready: page.document.fonts.check('30px "IM Fell Double Pica"') }};
        """
    )
    mirror, field = rows["layers"]
    assert len({top for _, _, top in mirror}) > 5  # hay varios renglones para comparar
    assert [letter for letter, *_ in mirror] == [letter for letter, *_ in field]
    for (letter, *seen), (_, *real) in zip(mirror, field, strict=True):
        assert seen == pytest.approx(real, abs=1), letter
    assert not rows["scrolls"]  # el campo entero a la vista: si no, se correría al llegar al final
    assert rows["ready"] and rows["font"].startswith('"IM Fell Double Pica"')


HANGING = """
    const hanging = () => $$(".hanging > span").map((one) => ({
      letter: one.querySelector(".blank") ? " " : one.textContent,
      ink: Number(one.style.opacity), left: one.getBoundingClientRect().left,
      top: one.getBoundingClientRect().top, height: one.getBoundingClientRect().height,
    }));
    const bets = () => $$("#bets button").map((one) => one.dataset.letter);
"""


def test_the_candidates_hang_from_where_the_text_ends(ask):
    # La respuesta a "¿qué letra sigue?", en su lugar: la primera, donde iría la próxima letra; las
    # demás, una por renglón, en el orden de las apuestas y con menos tinta.
    seen = ask(
        """
        const { page, $, $$, type } = await open({});
        await type("El caballero lev");"""
        + HANGING
        + """
        const end = page.document.createRange();
        end.selectNodeContents($(".tip"));
        return { hanging: hanging(), bets: bets(), line: $("#bets li").offsetHeight,
          end: end.getClientRects()[0].left, sheet: $("#text").getBoundingClientRect().top };
        """
    )
    letters = [one["letter"].replace("¶", "\n") for one in seen["hanging"]]
    assert 2 <= len(letters) <= 5
    assert letters == seen["bets"][: len(letters)]
    inks = [one["ink"] for one in seen["hanging"]]
    assert inks == sorted(inks, reverse=True) and inks[-1] > 0.2
    for row, one in enumerate(seen["hanging"]):
        assert one["height"] == seen["line"]
        assert one["top"] == pytest.approx(seen["sheet"] + row * seen["line"], abs=1)
        assert one["left"] == pytest.approx(seen["end"], abs=1)


# Un sorteo arreglado: sale esa letra, y siete quedan parejas.
RIGGED = """
    const draws = (letter) => (body) => {
      const step = JSON.parse(body);
      const candidates = [..."aeiosn" + letter].map((one) => ({ letter: one, chance: 0.14 }));
      Object.assign(step.look, { candidates });
      return new Response(JSON.stringify({ ...step, letter, chance: 0.14, rank: 7 }) + "\\n");
    };
"""


@pytest.mark.parametrize("text", ["El caballero lev", LONG * 6], ids=["corto", "largo"])
@pytest.mark.parametrize("letter", ["r", " ", "\n"], ids=["letra", "espacio", "renglon"])
@pytest.mark.parametrize("width", [1440, 390])
def test_the_letters_that_lost_hang_from_the_one_that_was_drawn(ask, width, letter, text):
    # Una por renglón, desde el de abajo de la que salió, y todas adentro de la hoja. Si salió un
    # renglón nuevo, ese ya es "el de abajo": cuelgan de donde sigue el texto.
    seen = ask(
        RIGGED
        + f"""
        const {{ page, $, $$, type, still, until, rig }} = await open({{ width: {width} }});
        await type({json.dumps(text)});
        rig("/api/write", draws({json.dumps(letter)}));
        """
        + HANGING
        + """
        $("#one-more").click();
        await until(() => $(".drawn"), "el sorteo");
        still();
        const range = page.document.createRange();
        range.selectNodeContents($(".drawn").firstChild);
        const [place] = range.getClientRects();
        return { hanging: hanging(), drawn: $(".drawn").firstChild.data, copies: $$(".hanging").length,
          left: place.left, middle: (place.top + place.bottom) / 2, line: $("#bets li").offsetHeight,
          margin: $("#text").getBoundingClientRect().left, bottom: $("#mirror").getBoundingClientRect().bottom };
        """
    )
    assert seen["drawn"] == letter and seen["copies"] == 1
    assert [one["letter"] for one in seen["hanging"]] == list("aeio")
    left = seen["margin"] if letter == "\n" else seen["left"]
    for row, one in enumerate(seen["hanging"], start=1):
        middle = one["top"] + one["height"] / 2
        assert middle == pytest.approx(seen["middle"] + row * seen["line"], abs=1)
        assert one["left"] == pytest.approx(left, abs=1)
        assert one["top"] + one["height"] <= seen["bottom"] + 1


def test_the_hanging_letters_never_move_the_sheet(ask):
    # Flotan sobre el papel vacío: con o sin ellas, la hoja mide lo mismo y nada se corre.
    seen = ask(
        """
        const { $, $$, type } = await open({ width: 390, height: 844 });
        const sizes = [];
        for (const text of ["El caballero levantó la lanza contra el gigante", "The knight\\n", "g"]) {
          await type(text);
          const measure = () => ["#mirror", "#actions", "#leaf"].map((one) => $(one).getBoundingClientRect().bottom);
          const hung = measure();
          const box = $(".hanging").getBoundingClientRect();
          const inside = box.bottom <= $("#mirror").getBoundingClientRect().bottom + 1;
          $$(".hanging").forEach((one) => one.remove());
          sizes.push({ hung, alone: measure(), inside });
        }
        return sizes;
        """
    )
    for one in seen:
        assert one["hung"] == one["alone"]
        assert one["inside"]  # hay papel de sobra para la más larga


def test_nothing_hangs_without_an_answer(ask):
    seen = ask(
        """
        const { $, $$, type, until, rig } = await open({});
        await type("");
        await until(() => $("#bets-message").textContent, "el cartel de la hoja vacía");
        const empty = $$(".hanging").length;
        const field = $("#text");
        field.value = "El ☂";
        field.dispatchEvent(new Event("input", { bubbles: true }));
        await until(() => $(".unknown"), "la letra que el libro no usa");
        const unknown = $$(".hanging").length;
        await type("El caballero");
        rig("/api/write", () => new Response("", { status: 500 }));
        $("#one-more").click();
        await until(() => $("#bets-message").textContent, "el cartel de que algo falló");
        return { empty, unknown, broken: $$(".hanging").length, hidden: $("#mirror").getAttribute("aria-hidden") };
        """
    )
    # Y nunca se leen dos veces: para un lector de pantalla están las apuestas, no el espejo.
    assert seen == {"empty": 0, "unknown": 0, "broken": 0, "hidden": "true"}


def test_the_page_follows_what_is_written_until_the_reader_leaves(ask):
    # Mientras el texto crece, la página lo acompaña. Si alguien sube a releer, lo deja leer.
    seen = ask(
        """
        const { page, $, type, until, rig } = await open({ width: 390, height: 664 });
        await type("El caballero");
        rig("/api/write", (body) => {
          const step = JSON.parse(body.split("\\n")[0]);
          return new Response((JSON.stringify({ ...step, letter: "\\n", rank: 9 }) + "\\n").repeat(24));
        });
        const lines = () => $("#text").value.split("\\n").length;
        const hidden = () => Math.round($("#mirror").getBoundingClientRect().bottom + $("#actions").offsetHeight - 664);
        $("#keep-going").click();
        await until(() => lines() > 10, "que escriba");
        const followed = { scroll: page.scrollY, hidden: hidden() };
        page.scrollTo(0, 0);
        const from = lines();
        await until(() => lines() > from + 4, "que siga escribiendo");
        const left = page.scrollY;
        $("#keep-going").click();
        return { followed, left };
        """
    )
    assert seen["followed"]["scroll"] > 0 and seen["followed"]["hidden"] <= 1
    assert seen["left"] == 0


# --- La sala y la hoja, en cada pantalla ---------------------------------------------------------
SIZES = [(320, 640), (390, 664), (390, 844), (768, 1024), (1024, 700), (1366, 650), (1920, 1000)]


@pytest.mark.parametrize("lang", ["en", "es"])
def test_every_screen_fits(ask, lang):
    seen = ask(
        f"""
        const seen = [];
        for (const [width, height] of {json.dumps(SIZES)}) for (const framed of [true, false]) {{
          const {{ page, $, $$ }} = await open({{ width, height, lang: "{lang}", framed }});
          const root = page.document.documentElement;
          const wide = $$("body *").filter((one) => !one.closest(".hidden, .sheet, [hidden]"))
            .filter((one) => {{ const box = one.getBoundingClientRect(); return box.width && box.right > width + 0.5; }})
            .map((one) => one.className || one.id || one.tagName);
          const cut = $$("button, label, h1, h2, p").filter((one) => one.scrollWidth > one.clientWidth + 1 && !one.closest(".hidden, .heads label"))
            .map((one) => one.textContent);
          const go = $("#keep-going").getBoundingClientRect();
          const small = $$("button, .books label, .head-grid label, a.button").filter((one) => one.offsetHeight && one.offsetHeight < 32)
            .map((one) => one.textContent);
          seen.push({{ at: [width, height, framed], extra: root.scrollWidth - width, wide, cut, small, button: go.bottom <= height && go.top > 0,
            kept: parseFloat(page.getComputedStyle(root).scrollPaddingBottom) - $("#actions").offsetHeight }});
        }}
        return seen;
        """
    )
    for one in seen:
        assert one["extra"] <= 0 and not one["wide"], one
        assert not one["cut"] and not one["small"], one
        # Con la barra puesta (60 más de alto) o sin ella, "Que siga" se ve sin bajar.
        assert one["button"], one
        # Los botones van pegados al pie: el navegador tiene que saber cuánto tapan, o al escribir
        # deja el renglón del cursor justo atrás.
        assert -4 <= one["kept"] <= 24, one


def test_every_text_can_be_read(ask):
    # Contraste de cada texto con el fondo que tiene atrás: 4,5 como mínimo (nivel AA). Primero se
    # llena la página: letras de la persona y del modelo, olvidadas, copiadas, y todas las notas.
    seen = ask(
        """
        const { page, $, $$, type, until, rig } = await open({});
        rig("/api/copycheck", () => new Response(JSON.stringify({ words: 40, copied: 0.5, pieces: [{ start: 0, end: 1 }] })));
        let asked = 0; // veinte letras de una vez, y ninguna más
        rig("/api/write", (body) => new Response(asked++ ? "" : (body.split("\\n")[0] + "\\n").repeat(20)));
        await type("El caballero");
        $("#keep-going").click();
        await until(() => $("#copy-note").textContent && $(".by-model.forgotten"), "las notas");
        await until(() => !$("#learning").hidden && $("#sheet-note").textContent, "los borradores");
        const paint = Object.assign(page.document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
        // El color que llega a la pantalla: `color` pintado arriba de `back`.
        const over = (color, back, opacity = 1) => {
          paint.globalAlpha = 1;
          paint.fillStyle = back;
          paint.fillRect(0, 0, 1, 1);
          paint.globalAlpha = opacity;
          paint.fillStyle = color;
          paint.fillRect(0, 0, 1, 1);
          const [r, g, b] = paint.getImageData(0, 0, 1, 1).data;
          return `rgb(${r} ${g} ${b})`;
        };
        const light = (color) => color.match(/[\\d.]+/g).map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
          .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
        const behind = (node) => node ? over(page.getComputedStyle(node).backgroundColor, behind(node.parentElement)) : "rgb(255 255 255)";
        const seen = [];
        const walker = page.document.createTreeWalker(page.document.body, 4);
        for (let text; (text = walker.nextNode()); ) {
          const node = text.parentElement;
          // Las que cuelgan se aclaran a propósito: cuánta tinta tienen es el dato, y las apuestas lo escriben.
          if (!text.data.trim() || !node.checkVisibility() || node.closest("script, .hidden, .hanging, textarea, :disabled")) continue;
          const look = page.getComputedStyle(node);
          const back = behind(node);
          const [a, b] = [light(over(look.color, back, Number(look.opacity))), light(back)];
          seen.push([(Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05), text.data.trim().slice(0, 40), node.className]);
        }
        return seen;
        """
    )
    assert len(seen) > 60
    classes = {name for *_, kind in seen for name in kind.split()}
    assert {"by-model", "forgotten", "copied", "note", "draw-note"} <= classes
    assert [one for one in seen if one[0] < 4.5] == []


def test_the_notices_are_announced(ask):
    # Un lector de pantalla solo avisa de lo que cambia en un lugar que ya estaba: aunque estén
    # vacíos, los carteles no pueden desaparecer de la página.
    seen = ask(
        """
        const { page, $$ } = await open({});
        return $$("[role=status]").map((one) => [one.id, one.offsetHeight, page.getComputedStyle(one).display]);
        """
    )
    assert {one for one, *_ in seen} >= {"wake-note", "copy-note", "bets-message"}
    for name, height, display in seen:
        assert display != "none" and height == 0, name  # y vacíos no ocupan lugar


def test_with_the_frame_nothing_is_said_twice(ask):
    seen = ask(
        """
        const looks = {};
        for (const framed of [true, false]) {
          const { page, $, $$ } = await open({ framed });
          looks[framed] = { bar: $(".masthead").checkVisibility(), letter: page.getComputedStyle(page.document.body).fontFamily.split(",")[0] };
        }
        return looks;
        """
    )
    # Sola, la página dice de quién es, cambia el idioma y trae su letra. Con la barra, usa la de ella.
    assert seen["false"] == {"bar": True, "letter": "Archivo"}
    assert seen["true"] == {"bar": False, "letter": '"Archivo Frame"'}


def test_the_page_changes_language_whole(ask):
    seen = ask(
        """
        const { page, $ } = await open({ lang: "en" });
        const say = () => [$("h1").textContent, $("#keep-going").textContent, $(".books label").textContent, $("#more").href];
        const english = say();
        page.dispatchEvent(new page.CustomEvent("demo:lang", { detail: "es" }));
        return { english, spanish: say() };
        """
    )
    home = "https://lucas-arce6.github.io/"
    assert seen["english"] == [
        "Which letter comes next?",
        "Keep writing",
        "Don Quixote in English",
        home,
    ]
    assert seen["spanish"] == [
        "¿Qué letra sigue?",
        "Que siga",
        "Don Quixote en inglés",
        f"{home}es/",
    ]


# --- Lo que se ve leyendo los estilos --------------------------------------------------------------
CSS = (STATIC / "styles.css").read_text(encoding="utf-8")


def test_nothing_moves_alone_for_who_asked_for_less_motion():
    calm, moving = CSS.split("@media (prefers-reduced-motion: no-preference)")
    assert "animation" not in calm
    assert "animation" in moving


def test_the_browser_paints_its_edges_like_the_room():
    room = re.search(r"--room: (#\w{6});", CSS).group(1)
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert f'<meta name="theme-color" content="{room}">' in page


def test_the_letters_travel_with_the_page():
    # Nada se le pide a otro sitio, y cada letra va con su licencia al lado.
    fonts = re.findall(r'url\("([^"]+)"\)', CSS)
    assert len(fonts) == 2
    for font in fonts:
        path = STATIC / font
        assert path.is_file() and path.stat().st_size < 100_000
        assert path.with_name(f"{path.stem}-OFL.txt").is_file()
