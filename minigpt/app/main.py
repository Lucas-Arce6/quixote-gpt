"""La app con FastAPI: la página de la lupa y la API que el modelo contesta.

FastAPI es el mostrador: recibe los pedidos, revisa que vengan bien escritos (si no, contesta 422
antes de molestar al modelo) y se los pasa a la lupa (`minigpt/lens.py`), que no sabe nada de HTTP.

- `GET /`: la página (`static/`).
- `GET /api/books`: los modelos que hay (uno por libro) y los topes de las perillas.
- `POST /api/look`: para un texto, las letras candidatas y a dónde miró el modelo.
- `POST /api/write`: "que siga". Contesta de a una línea por letra, apenas la escribe: la página
  la muestra sin esperar al final y, si cierra la conexión, el modelo deja de escribir.
- `POST /api/copycheck`: qué pedazos de lo que escribió están tal cual en el libro.
- `GET /api/samples/{book}`: "aprendiendo a escribir", las muestras del entrenamiento.
- `GET /docs`: la documentación que arma FastAPI sola (se puede probar la API desde ahí).

En la demo online (etapa 6) la página vive en otro sitio, GitHub Pages, y le habla a esta API desde
allá. El navegador solo lo permite si la API lo dice (CORS): `allow_origins` es la lista de páginas
que pueden, como la lista de invitados en la puerta. Y como ahí la puede usar cualquiera, hay dos
topes: lo que pesa un pedido (413 si se pasa) y cuántos escriben a la vez (429, "ocupado").
"""

import json
import secrets
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.types import Receive, Scope, Send

from minigpt.config import LENS_TEMPERATURES, LensConfig
from minigpt.lens import Lens, Look, UnknownLetters, View

STATIC = Path(__file__).resolve().parent / "static"
MAX_SEED = 2**32 - 1
DECIMALS = 5  # con cuántos decimales viajan las chances (0,00001 = una en cien mil)
LETTER_BYTES = 12  # lo que más puede ocupar una letra en JSON (un emoji escrito "\\ud83d\\ude00")


@dataclass(frozen=True)
class Shelf:
    """Un libro del estante: la lupa sobre su modelo y sus muestras de "aprendiendo a escribir"."""

    lens: Lens
    samples: dict[str, Any] | None  # lo que guardó train_gpt.py, o nada


class Turn(StreamingResponse):
    """Una respuesta que ocupa un lugar de los que escriben y lo deja libre al terminar.

    También si la persona cierra la página en el medio, o antes de la primera letra.
    """

    seats: BoundedSemaphore

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.seats.release()


# --- Lo que contesta la API ---------------------------------------------------------------------
class BookInfo(BaseModel):
    key: str
    title: str
    language: str
    start: str  # la frase con la que arranca la página
    parameters: int | None
    layers: int
    heads: int
    memory: int  # cuántas letras para atrás puede mirar
    vocabulary: int  # cuántas letras distintas conoce
    per_100: int | None  # de cada 100 letras que no estudió, cuántas adivina (simulacro)
    best_step: int | None  # el momento del entrenamiento que usa la lupa
    book_copied: float  # el libro contra sí mismo: la vara de "¿copia el libro?"


class TemperatureKnob(BaseModel):
    min: float
    max: float
    start: float


class Books(BaseModel):
    books: list[BookInfo]  # el primero es el que abre la página
    temperature: TemperatureKnob
    letters: int  # cuántas escribe cada "que siga"
    max_text: int
    min_words: int


class CandidateOut(BaseModel):
    letter: str
    chance: float


class LookOut(BaseModel):
    candidates: list[CandidateOut]
    others: int
    others_chance: float
    attention: list[float]  # una por letra; con textos largos, solo las últimas que recuerda


class PieceOut(BaseModel):
    start: int
    end: int
    words: int


class CopyOut(BaseModel):
    words: int
    copied: float
    longest: int  # en palabras
    pieces: list[PieceOut]


class SampleOut(BaseModel):
    step: int
    per_100: int
    text: str  # solo lo que escribió, sin la frase de arranque


class Samples(BaseModel):
    start: str
    samples: list[SampleOut]


def look_out(look: Look) -> dict[str, Any]:
    return {
        "candidates": [
            {"letter": c.letter, "chance": round(c.chance, DECIMALS)} for c in look.candidates
        ],
        "others": look.others,
        "others_chance": round(look.others_chance, DECIMALS),
        "attention": [round(weight, DECIMALS) for weight in look.attention],
    }


def books_out(shelves: Sequence[Shelf], cfg: LensConfig) -> Books:
    """Las fichas de los modelos y los topes de las perillas: lo primero que pide la página."""
    low, high = LENS_TEMPERATURES
    return Books(
        books=[BookInfo(**shelf.lens.describe()) for shelf in shelves],
        temperature=TemperatureKnob(min=low, max=high, start=cfg.temperature),
        letters=cfg.letters,
        max_text=cfg.max_text,
        min_words=cfg.min_words,
    )


def first_visit(shelves: Sequence[Shelf], cfg: LensConfig) -> dict[str, Any]:
    """Todo lo que muestra la página al abrir, antes de que nadie toque nada.

    La demo online lo lleva guardado (`build_page.py`): mientras la API despierta, la página ya
    muestra algo de verdad. Es lo mismo que contestaría la API.
    """
    info = books_out(shelves, cfg)
    return {
        "books": info.model_dump(),
        "looks": {
            book.key: look_out(shelf.lens.look(book.start, temperature=cfg.temperature))
            for book, shelf in zip(info.books, shelves)
        },
        "samples": {
            book.key: _samples(shelf.samples).model_dump()
            for book, shelf in zip(info.books, shelves)
        },
    }


def create_app(
    shelves: Sequence[Shelf], cfg: LensConfig, allow_origins: Sequence[str] = ()
) -> FastAPI:
    """Arma la app con los modelos ya cargados (el primero es el que abre la página).

    `allow_origins`: las páginas de otros sitios que pueden usar la API (la de GitHub Pages).
    """
    app = FastAPI(
        title="quixote-gpt",
        summary="A lens on the next letter: what a small GPT expects, and where it looked.",
        # Dos hojas llenas (el control de copia manda la frase y lo escrito) y algo para el resto.
        # Lo que pesa más se rechaza sin leerlo: si no, un solo pedido llenaría la memoria.
        max_body_size=2 * LETTER_BYTES * cfg.max_text + 1024,
    )
    seats = BoundedSemaphore(cfg.writers)
    if allow_origins:
        # Solo lo que usa la página: leer (GET) y mandar textos (POST) en JSON. Sin cookies.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(allow_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    lenses = {shelf.lens.writer.source.key: shelf.lens for shelf in shelves}
    samples = {shelf.lens.writer.source.key: _samples(shelf.samples) for shelf in shelves}
    low, high = LENS_TEMPERATURES
    # La ficha se arma una sola vez: la vara honesta lee 20 pasajes del libro.
    books = books_out(shelves, cfg)

    class Head(BaseModel):
        layer: int = Field(ge=1)
        head: int = Field(ge=1)

    class LookRequest(BaseModel):
        """El texto de la hoja y las perillas con las que se lo mira."""

        book: str = Field(examples=[next(iter(lenses), "quixote-en")])
        text: str = Field(min_length=1, max_length=cfg.max_text, examples=["In a village of La M"])
        temperature: float = Field(default=cfg.temperature, ge=low, le=high)
        view: Head | None = Field(default=None, description="null: the average of every head")

    class WriteRequest(LookRequest):
        letters: int = Field(default=cfg.letters, ge=1, le=cfg.letters)
        seed: int | None = Field(default=None, ge=0, le=MAX_SEED, description="null: a new draw")

    class CopyRequest(BaseModel):
        book: str
        start: str = Field(max_length=cfg.max_text)  # lo que puso la persona (no se juzga)
        text: str = Field(max_length=cfg.max_text)  # lo que escribió el modelo

    def find(book: str) -> Lens:
        if book not in lenses:
            raise HTTPException(status_code=404, detail=f"no model for {book!r}")
        return lenses[book]

    def view_of(request: LookRequest) -> View:
        return None if request.view is None else (request.view.layer, request.view.head)

    def refuse(error: ValueError) -> HTTPException:
        """Un pedido que la lupa no puede contestar: 422, y qué letras no conoce si es por eso."""
        if isinstance(error, UnknownLetters):
            detail: Any = {"code": "unknown_letters", "letters": list(error.letters)}
        else:
            detail = str(error)
        return HTTPException(status_code=422, detail=detail)

    @app.get("/api/books")
    def list_books() -> Books:
        return books

    # Con "def" (no "async def"), FastAPI corre cada pedido en un hilo aparte: mientras el modelo
    # piensa, el mostrador sigue atendiendo.
    @app.post("/api/look")
    def look(request: LookRequest) -> LookOut:
        lens = find(request.book)
        try:
            seen = lens.look(request.text, temperature=request.temperature, view=view_of(request))
        except ValueError as error:
            raise refuse(error) from None
        return LookOut(**look_out(seen))

    @app.post("/api/write", response_class=StreamingResponse)
    def write(request: WriteRequest) -> StreamingResponse:
        lens = find(request.book)
        room = cfg.max_text - len(request.text)  # lo que queda de hoja
        seed = secrets.randbelow(MAX_SEED + 1) if request.seed is None else request.seed
        try:  # los errores saltan acá, antes de contestar "todo bien"
            steps = lens.write(
                request.text,
                min(request.letters, room),
                temperature=request.temperature,
                seed=seed,
                view=view_of(request),
            )
        except ValueError as error:
            raise refuse(error) from None
        if not seats.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="busy", headers={"Retry-After": "20"})

        def lines() -> Iterator[str]:
            for step in steps:
                line = {
                    "letter": step.letter,
                    "chance": round(step.chance, DECIMALS),
                    "rank": step.rank,
                    "look": look_out(step.look),
                }
                yield json.dumps(line, ensure_ascii=False) + "\n"

        # Que nadie en el camino (el proxy del servidor gratis) junte letras para mandarlas todas
        # al final ni las guarde.
        headers = {"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"}
        turn = Turn(lines(), media_type="application/x-ndjson", headers=headers)
        turn.seats = seats
        return turn

    @app.post("/api/copycheck")
    def copycheck(request: CopyRequest) -> CopyOut:
        report = find(request.book).check(request.start, request.text)
        return CopyOut(
            words=report.words,
            copied=report.copied,
            longest=report.longest_words,
            pieces=[PieceOut(start=p.start, end=p.end, words=p.words) for p in report.pieces],
        )

    @app.get("/api/samples/{book}")
    def learning(book: str) -> Samples:
        find(book)
        return samples[book]

    # La página va al final: lo que no es /api ni /docs, lo busca en static/ (index.html en /).
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="page")
    return app


def _samples(saved: dict[str, Any] | None) -> Samples:
    if saved is None:
        return Samples(start="", samples=[])
    start = saved["start"]
    return Samples(
        start=start,
        samples=[
            SampleOut(step=s["step"], per_100=s["per_100"], text=s["text"].removeprefix(start))
            for s in saved["samples"]
        ],
    )
