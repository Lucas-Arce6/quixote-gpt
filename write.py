"""Escribir con el GPT entrenado y controlar si copia el libro.

    python proyectos/p04_minigpt/write.py                                  # los dos Quijotes
    python proyectos/p04_minigpt/write.py --book quijote-es --set temperature=1.5 top_k=5
    python proyectos/p04_minigpt/write.py --book quijote-es --start "Dijo Sancho"
    python proyectos/p04_minigpt/write.py --sweep                          # barrido de temperaturas
    python proyectos/p04_minigpt/write.py --model checkpoints/p04/fierro-ultimo/fierro.pt

Carga el modelo de cada libro (de fábrica, los de `proyectos/p04_minigpt/models/`, los mismos que
usa la lupa), continúa la frase de arranque sorteando letra por letra (la temperatura y `top_k`
son las perillas del sorteo) y pasa lo que escribió por el control de "¿copia el libro?": los
pedazos que están tal cual en lo que estudió (entre corchetes), lo que se repite y las palabras
que no existen. Cada número va al lado de la vara honesta: el mismo número medido en pasajes de
verdad del libro que el modelo nunca vio (la pila de examen).

Con `--sweep` escribe la misma frase con varias temperaturas (varios textos por fila) y deja la
tabla y el gráfico de las barras en `runs/p04/escribir/`.
"""

import argparse
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from minigpt.books import (
    BOOKS,
    BOOKS_DIR,
    QUIXOTES,
    BookSource,
    writing_start,
)
from minigpt.config import WriteConfig, with_overrides
from minigpt.copycheck import (
    BookIndex,
    CopyReport,
    CopySummary,
    check,
    mark,
    passages,
    summarize,
)
from minigpt.device import pick_device
from minigpt.plots import plot_temperature_bars
from minigpt.sampling import generate, letter_chances
from minigpt.storage import Loaded, ModelFileError, load_model_and_book
from minigpt.text import split_stretches

MODELS_DIR = Path(__file__).resolve().parent / "models"
# El barrido: (temperatura, top_k, cómo se lee). Las seis primeras filas solo cambian la
# temperatura; las dos últimas muestran top_k: "siempre la favorita" y el delirio salvado.
SWEEP = (
    (0.2, 0, "muy prudente"),
    (0.5, 0, "prudente"),
    (0.8, 0, "de fábrica"),
    (1.0, 0, "tal cual apuesta"),
    (1.2, 0, "arriesgado"),
    (1.5, 0, "alocado"),
    (1.0, 1, "siempre la favorita"),
    (1.5, 5, "alocado, entre las 5 mejores"),
)
# Las barras de la temperatura: la frase de arranque y un comienzo de diálogo, donde el modelo
# duda entre varias letras (después de "Señor, " puede venir casi cualquier palabra).
BARS_ENDINGS = {"quijote-es": ": —Señor, ", "quixote-en": ', "Sancho, '}
BARS_TEMPERATURES = ((0.5, "prudente"), (1.0, "tal cual"), (1.5, "alocado"))
# Recita si su pedazo copiado más largo es más del doble que el del libro de verdad (en promedio).
RECITES = 2.0
EXAMPLE_LETTERS = 110  # cuánto se muestra de cada texto en la tabla del barrido


@dataclass
class Writer:
    """Un modelo listo para escribir, con su libro preparado para el control."""

    loaded: Loaded
    source: BookSource
    index: BookIndex  # lo que estudió (la pila de estudio): lo único que pudo memorizar
    exam: list[str]  # los tramos del examen: texto de verdad que el modelo nunca vio (la vara)
    device: torch.device

    @property
    def context(self) -> int:
        return self.loaded.model.block_size


@dataclass(frozen=True)
class Written:
    """Un texto escrito por el modelo y lo que encontró el control."""

    start: str
    text: str  # solo lo que escribió el modelo (sin la frase de arranque)
    report: CopyReport


def percent(value: float) -> str:
    return f"{round(value * 100)} %"


def decimal(value: float, places: int = 1) -> str:
    """Un número con decimales y coma, como se escribe en castellano."""
    return f"{value:.{places}f}".replace(".", ",")


def temperature_name(value: float) -> str:
    return decimal(value, 1)


def one_line(text: str) -> str:
    return text.replace("\n", " / ")


def say_now(*args: object) -> None:
    print(*args, flush=True)


def prepare(model_path: Path, books_dir: Path, device: torch.device) -> Writer:
    """Carga el modelo y prepara su libro: el índice de lo que estudió y la pila de examen.

    El libro sale de la ficha del modelo, y su huella tiene que coincidir (si no, el control
    compararía contra otro texto).
    """
    loaded, text = load_model_and_book(model_path, books_dir)
    train, _, test = split_stretches(loaded.vocab.encode(text))
    loaded.model.to(device)
    return Writer(
        loaded=loaded,
        source=BOOKS[loaded.card["book"]],
        index=BookIndex.from_texts(loaded.vocab.decode(stretch) for stretch in train),
        exam=[loaded.vocab.decode(stretch) for stretch in test],
        device=device,
    )


def judge(start: str, text: str, index: BookIndex, min_words: int) -> CopyReport:
    """El control de lo que escribió el modelo: sin la frase de arranque ni la palabra cortada.

    Si la frase termina en la mitad de una palabra ("Sanch") y el modelo la completa ("o dijo"),
    ese pedazo de palabra no se juzga. La última palabra tampoco: la letra 600 cae donde cae.
    """
    glued = bool(start) and bool(re.match(r"\w", start[-1]))
    return check(text, index, min_words=min_words, partial_head=glued, partial_tail=True)


def write_one(writer: Writer, start: str, cfg: WriteConfig, seed: int, **knobs: Any) -> Written:
    """Escribe `cfg.letters` letras después de `start` y las pasa por el control.

    `knobs` cambia la temperatura o `top_k` de este texto (el barrido).
    """
    temperature = knobs.get("temperature", cfg.temperature)
    top_k = knobs.get("top_k", cfg.top_k)
    vocab = writer.loaded.vocab
    ids = generate(
        writer.loaded.model,
        vocab.encode(start),
        cfg.letters,
        context=writer.context,
        temperature=temperature,
        top_k=top_k,
        generator=torch.Generator().manual_seed(seed),
    )
    text = vocab.decode(ids)
    return Written(start=start, text=text, report=judge(start, text, writer.index, cfg.min_words))


def control(writer: Writer, cfg: WriteConfig) -> CopySummary:
    """La vara honesta: el control en pasajes de verdad del libro, que el modelo nunca vio.

    Del mismo largo que lo que escribe el modelo, comparados con el mismo estudio. Están
    cortados en cualquier letra: las palabras a medias de los bordes no se juzgan.
    """
    reports = [
        check(p, writer.index, min_words=cfg.min_words, partial_head=True, partial_tail=True)
        for p in passages(writer.exam, cfg.control, cfg.letters)
    ]
    return summarize(reports)


def reading(written: CopyReport | CopySummary, honest: CopySummary) -> str:
    """Lo que dicen los números, comparados con el libro de verdad.

    - Recita: su pedazo copiado más largo es más del doble que el de los pasajes del libro, en
      promedio (en el barrido, promedio contra promedio). Se compara con el promedio y no con
      el máximo, porque el máximo crece con la cantidad de pasajes. Un poco más largo no alcanza:
      puede ser una frase hecha del libro ("I would have you know if you don't", 9 palabras).
    - Se pega al libro: copia más del doble que el libro de verdad.
    - Se repite: más de una de cada 10 palabras en tiras que ya había escrito (y el doble que el
      libro).
    - Inventa: más del doble de palabras que no están en el libro que el propio libro.
    """
    longest = written.longest_mean if isinstance(written, CopySummary) else written.longest_words
    signs = []
    if longest > RECITES * honest.longest_mean:
        signs.append("recita: tiene un pedazo copiado mucho más largo que cualquiera del libro")
    elif written.copied > 2 * honest.copied:
        signs.append("se pega al libro: copia más del doble que el libro de verdad")
    if written.repeated > max(0.1, 2 * honest.repeated):
        signs.append("se repite")
    if written.invented > 2 * honest.invented:
        signs.append("inventa palabras que no existen")
    return "; ".join(signs) if signs else "escribe a la manera del libro, sin copiarlo"


def model_label(card: dict[str, Any]) -> str:
    """Qué modelo es, en una línea: el paso guardado y su nota en el simulacro."""
    kept = "el último" if card.get("kept") == "last" else "el mejor"
    val = card.get("val") or {}
    return (
        f"{kept} de su entrenamiento (paso {card.get('best_step', '?')}, "
        f"{val.get('per_100', '?')} de cada 100 en el simulacro)"
    )


def comparison_rows(written: CopyReport, honest: CopySummary) -> list[tuple[str, str, str]]:
    """Las filas del control: lo que escribió el modelo al lado del libro de verdad."""
    return [
        ("Se repite", percent(written.repeated), percent(honest.repeated)),
        (
            f"Copiado (pedazos de {written.min_words} palabras o más)",
            percent(written.copied),
            percent(honest.copied),
        ),
        (
            "El pedazo copiado más largo",
            f"{written.longest_words} palabras",
            f"{decimal(honest.longest_mean)} en promedio, {honest.longest_max} el máximo",
        ),
        ("Palabras que no están en el libro", percent(written.invented), percent(honest.invented)),
    ]


def run_write(
    writer: Writer, start: str, cfg: WriteConfig, out: Path, say: Callable[..., None] = say_now
) -> Path:
    """Escribe un texto, lo controla, lo muestra y lo guarda en markdown. Devuelve el archivo."""
    written = write_one(writer, start, cfg, cfg.seed)
    honest = control(writer, cfg)
    report = written.report
    knobs = (
        f"temperatura {temperature_name(cfg.temperature)} · "
        f"{'todas las letras' if cfg.top_k == 0 else f'top_k {cfg.top_k}'} · semilla {cfg.seed} · "
        f"{cfg.letters} letras"
    )
    shown = start + mark(written.text, report)
    rows = comparison_rows(report, honest)
    verdict = reading(report, honest)

    say(f"\n{writer.source.title}: {model_label(writer.loaded.card)}")
    say(f"  {knobs}\n")
    say(shown)
    say("\n¿Copia el libro? (entre corchetes, lo que está tal cual en lo que estudió)")
    say(f"  {'':<42}{'lo que escribió':<18}el libro de verdad ({honest.texts} pasajes)")
    for name, mine, book in rows:
        say(f"  {name:<42}{mine:<18}{book}")
    if report.longest is not None:
        say(f"  el pedazo más largo: «{one_line(report.longest.text)}»")
    if report.invented_words:
        say(f"  inventadas: {', '.join(report.invented_words[:12])}")
    say(f"  Lectura: {verdict}.")

    lines = [
        f"# {writer.source.title}: lo que escribe el GPT",
        "",
        f"Modelo: {model_label(writer.loaded.card)}. {knobs[0].upper() + knobs[1:]}.",
        "",
        *(f"> {line}" if line else ">" for line in shown.split("\n")),
        "",
        "Entre corchetes, los pedazos de 4 palabras o más que están tal cual en lo que estudió.",
        "",
        f"| ¿Copia el libro? | Lo que escribió | El libro de verdad ({honest.texts} pasajes) |",
        "|---|---:|---:|",
        *(f"| {name} | {mine} | {book} |" for name, mine, book in rows),
        "",
        f"**Lectura:** {verdict}.",
        "",
    ]
    if report.invented_words:
        lines += [f"Palabras inventadas: {', '.join(report.invented_words)}.", ""]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{writer.source.key}-escrito.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def run_sweep(
    writer: Writer, start: str, cfg: WriteConfig, out: Path, say: Callable[..., None] = say_now
) -> Path:
    """La misma frase con cada fila de SWEEP, `cfg.samples` textos por fila, y la tabla."""
    honest = control(writer, cfg)
    seeds = range(cfg.seed, cfg.seed + cfg.samples)
    say(f"\n{writer.source.title}: {model_label(writer.loaded.card)}")
    say(f'  barrido de "{start}": {cfg.samples} textos de {cfg.letters} letras por fila\n')
    header = f"  {'temperatura':<46}{'se repite':>10}{'copiado':>9}{'el más largo':>14}"
    say(header + f"{'inventa':>9}")
    table = []
    for temperature, top_k, name in SWEEP:
        texts = [
            write_one(writer, start, cfg, seed, temperature=temperature, top_k=top_k)
            for seed in seeds
        ]
        summary = summarize([t.report for t in texts])
        label = f"{temperature_name(temperature)} ({name})"
        if top_k:
            label = f"{temperature_name(temperature)}, top_k {top_k} ({name})"
        table.append((label, summary, reading(summary, honest), texts[0].text))
        say(
            f"  {label:<46}{percent(summary.repeated):>10}{percent(summary.copied):>9}"
            f"{decimal(summary.longest_mean) + f' ({summary.longest_max})':>14}"
            f"{percent(summary.invented):>9}"
        )
    say(
        f"  {'el libro de verdad (examen)':<46}{percent(honest.repeated):>10}"
        f"{percent(honest.copied):>9}"
        f"{decimal(honest.longest_mean) + f' ({honest.longest_max})':>14}"
        f"{percent(honest.invented):>9}"
    )

    key = writer.source.key
    context = start + BARS_ENDINGS.get(key, " ")
    if set(context) - set(writer.loaded.vocab.chars):  # un libro sin rayas: solo la frase
        context = start
    ids = writer.loaded.vocab.encode(context)
    panels = [
        (
            f"{temperature_name(t)}: {name}",
            letter_chances(writer.loaded.model, ids, context=writer.context, temperature=t),
        )
        for t, name in BARS_TEMPERATURES
    ]
    bars = plot_temperature_bars(
        context, panels, writer.loaded.vocab, out / f"{key}-temperatura.png"
    )

    def cell(text: str) -> str:
        return one_line(text[:EXAMPLE_LETTERS]).replace("|", "\\|") + "…"

    lines = [
        f"# {writer.source.title}: la temperatura",
        "",
        (
            f"Modelo: {model_label(writer.loaded.card)}. Frase: «{start}». {cfg.samples} textos de "
            f"{cfg.letters} letras por fila (semillas {seeds[0]} a {seeds[-1]}); el ejemplo es el "
            "de la primera semilla. El libro de verdad: "
            f"{honest.texts} pasajes de la pila de examen, del mismo largo."
        ),
        "",
        f"![Las barras de la temperatura]({bars.name})",
        "",
        "| Temperatura | Se repite | Copiado | El más largo (máx.) | Inventa | Lectura | Ejemplo |",
        "|---|---:|---:|---:|---:|---|---|",
        *(
            f"| {label} | {percent(s.repeated)} | {percent(s.copied)} | "
            f"{decimal(s.longest_mean)} ({s.longest_max}) | {percent(s.invented)} | {read} | "
            f"{cell(example)} |"
            for label, s, read, example in table
        ),
        (
            f"| **El libro de verdad** | {percent(honest.repeated)} | {percent(honest.copied)} | "
            f"{decimal(honest.longest_mean)} ({honest.longest_max}) | {percent(honest.invented)} | "
            "la vara | |"
        ),
        "",
        (
            f"Se repite: palabras en tiras de {cfg.min_words} que ya había escrito en el mismo texto. "
            f"Copiado: palabras en pedazos de {cfg.min_words} o más que están tal cual en lo que "
            "estudió. El más largo: en palabras, el promedio (y el máximo) de los textos. Inventa: "
            "palabras que no están en lo que estudió."
        ),
        "",
    ]
    path = out / f"{key}-temperaturas.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    say(f"\n  Guardé la tabla en {path} y las barras en {bars}.")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="Escribir con el GPT y ver si copia el libro.")
    parser.add_argument(
        "--book", choices=[*BOOKS, "all"], default="all", help="all: los dos Quijotes"
    )
    parser.add_argument("--model", type=Path, help="otro modelo (el libro sale de su ficha)")
    parser.add_argument("--start", help="la frase de arranque (de fábrica, la de cada libro)")
    parser.add_argument(
        "--set",
        action="extend",
        nargs="+",
        default=[],
        metavar="campo=valor",
        help="tocar perillas, por ejemplo --set temperature=1.5 top_k=5 letters=300",
    )
    parser.add_argument("--sweep", action="store_true", help="barrido de temperaturas")
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/p04/escribir"))
    args = parser.parse_args(argv)

    try:
        cfg = with_overrides(WriteConfig(), args.set)
        device = pick_device(cfg.device)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(f"Perilla mal puesta: {err}") from None

    if args.model is not None:
        paths = [args.model]
    else:
        keys = list(QUIXOTES) if args.book == "all" else [args.book]
        paths = [args.models_dir / f"{key}.pt" for key in keys]
    for path in paths:
        try:
            writer = prepare(path, args.books_dir, device)
        except FileNotFoundError as err:
            raise SystemExit(
                f"Falta un archivo: {err}. Los modelos de models/ se guardan con "
                "train_gpt.py --models-dir; otro modelo se elige con --model."
            ) from None
        except (ModelFileError, ValueError) as err:
            raise SystemExit(f"No puedo usar ese modelo: {err}") from None
        start = args.start if args.start is not None else writing_start(writer.source.key)
        if not start:
            raise SystemExit("La frase de arranque no puede estar vacía: algo hay que continuar.")
        missing = sorted(set(start) - set(writer.loaded.vocab.chars))
        if missing:
            listed = ", ".join(f'"{letter}"' for letter in missing)
            raise SystemExit(
                f"La frase de arranque tiene letras que {writer.source.title} no usa: {listed}."
            )
        if args.sweep:
            run_sweep(writer, start, cfg, args.out)
        else:
            run_write(writer, start, cfg, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
