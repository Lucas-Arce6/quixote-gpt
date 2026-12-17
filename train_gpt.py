"""Entrenar el GPT de fábrica en la GPU, con fp16, y mirarlo aprender a escribir.

    python proyectos/p04_minigpt/train_gpt.py                       # los dos Quijotes (~25 min)
    python proyectos/p04_minigpt/train_gpt.py --book quijote-es     # uno solo (~12 min)
    python proyectos/p04_minigpt/train_gpt.py --book fierro         # el que se aprende de memoria
    python proyectos/p04_minigpt/train_gpt.py --set dropout=0 precision=fp32 block_size=64

Para cada libro: las varas de la etapa 1, el GPT de fábrica (`GPTConfig()`: 10,8 millones de
números) y la receta del "baby GPT" de nanoGPT (`FACTORY_TRAINING`). Mientras entrena muestra en
la consola la nota del simulacro y del estudio, y en los pasos de "aprendiendo a escribir" (más
seguidos al principio) cómo continúa la misma frase. Cada vez que el simulacro mejora, guarda el
modelo: queda el mejor, no el último.

Deja en `runs/p04/fabrica/` la curva (`curvas.png`), un resumen (`resumen.md`) y, por libro, su
ficha (`<libro>-ficha.json`) y sus muestras (`<libro>-muestras.json`, para el GIF y la lupa). El
modelo va a `checkpoints/p04/<libro>.pt`. Con `--models-dir` deja además una copia en fp16 para
la app (los modelos definitivos van a `proyectos/p04_minigpt/models/`).
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import torch

from minigpt.bigram import CountedBigram, Unigram
from minigpt.books import (
    BOOKS,
    BOOKS_DIR,
    QUIXOTES,
    WRITING_STARTS,
    BookSource,
    fingerprint,
    load_book,
)
from minigpt.config import GPTConfig, TrainConfig, split_overrides, with_overrides
from minigpt.device import pick_device
from minigpt.metrics import Score, evaluate, uniform_score
from minigpt.model import GPT, count_parameters
from minigpt.plots import CurvePanel, plot_training_curves
from minigpt.sampling import generate
from minigpt.storage import book_split, load_model, save_model
from minigpt.text import Vocab, split_three
from minigpt.training import EvalPoint, train, uses_fp16

# La receta del "baby GPT" de nanoGPT (Karpathy, MIT), con fp16 porque la 2060 no tiene bf16.
FACTORY_TRAINING = TrainConfig(
    steps=5000,
    batch_size=64,
    lr=1e-3,
    warmup_steps=100,  # 100 pasos para llegar al lr de a poco
    schedule="cosine",  # y después baja suave hasta min_lr en el paso 5.000
    min_lr=1e-4,
    weight_decay=0.1,  # freno a los pesos grandes (solo en las planillas)
    grad_clip=1.0,  # una corrección más grande que 1 se achica a 1
    precision="fp16",
    eval_every=250,
)
# La frase que continúa en "aprendiendo a escribir" (la misma que usa write.py): en los Quijotes
# no está tal cual en el libro, ver `minigpt/books.py`.
LEARNING_STARTS = WRITING_STARTS
# En qué momento del entrenamiento se guarda una muestra: más seguido al principio, cuando más
# cambia (con 5.000 pasos: 0, 25, 50, 100, 150, 200, 300... 4.000 y 5.000).
LEARNING_FRACTIONS = (0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.14, 0.2, 0.3, 0.4)
LEARNING_FRACTIONS += (0.6, 0.8, 1.0)
LEARNING_LETTERS = 200  # cuántas letras escribe en cada muestra
LEARNING_TEMPERATURE = 0.8  # un poco prudente: se lee mejor (la perilla es la etapa 4)
LEARNING_SEED = 0  # la misma en todas las muestras: así lo único que cambia es el modelo
FINAL_LETTERS = 400  # la muestra final, con el mejor modelo
KEEP = ("best", "last")  # qué modelo se guarda: el mejor en el simulacro o el último


def learning_steps(total: int) -> list[int]:
    """Los pasos de "aprendiendo a escribir" para un entrenamiento de `total` pasos."""
    return sorted({round(total * fraction) for fraction in LEARNING_FRACTIONS})


@dataclass
class TrainResult:
    """Todo lo que salió de un libro."""

    source: BookSource
    label: str  # "GPT de fábrica" o "GPT con perillas"
    scores: dict[str, Score]  # la vara de cada modelo en el simulacro, de peor a mejor
    history: list[EvalPoint]
    best: EvalPoint  # la medición del modelo guardado (el mejor, o el último con keep="last")
    samples: dict[str, Any]  # "aprendiendo a escribir": la frase y una muestra por momento
    final_sample: str  # lo que escribe el mejor modelo al final
    card: dict[str, Any]  # la ficha del modelo
    checkpoint: Path


def decimal(value: float, places: int = 2) -> str:
    """Un número con decimales y coma, como se escribe en castellano."""
    return f"{value:.{places}f}".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def clock(seconds: float) -> str:
    """Un tiempo para leer de un vistazo: "48 s" o "3 min 05 s"."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"


def one_line(text: str) -> str:
    """Un texto en un solo renglón (los saltos de línea como " / "), para la consola."""
    return text.replace("\n", " / ")


def write_sample(
    model: GPT, vocab: Vocab, start: str, letters: int, *, temperature: float, seed: int
) -> str:
    """La frase de arranque y cómo la continúa el modelo (siempre con el mismo sorteo)."""
    generator = torch.Generator().manual_seed(seed)
    ids = generate(
        model,
        vocab.encode(start),
        letters,
        context=model.block_size,
        temperature=temperature,
        generator=generator,
    )
    return start + vocab.decode(ids)


def score_dict(score: Score) -> dict[str, float]:
    return {"loss": round(score.loss, 4), "per_100": score.per_100}


def total_seconds(before: EvalPoint, now: EvalPoint, steps: int) -> float:
    """Cuánto va a tardar todo el entrenamiento, al ritmo entre dos mediciones de rutina.

    No sirve el promedio desde el arranque: al principio las fotos del álbum son muy seguidas y el
    modelo se guarda en cada medición, así que los primeros pasos parecen más lentos de lo que son
    (en la 2060 decía 21 minutos y fueron 13).
    """
    pace = (now.seconds - before.seconds) / (now.step - before.step)
    return now.seconds + pace * (steps - now.step)


def say_now(*args: object) -> None:
    """`print` que sale enseguida, también cuando la consola va a un archivo (un log largo)."""
    print(*args, flush=True)


def run_book(
    source: BookSource,
    text: str,
    train_cfg: TrainConfig,
    gpt_cfg: GPTConfig,
    *,
    checkpoints: Path,
    say: Callable[..., None] = say_now,
    keep: str = "best",
) -> TrainResult:
    """Entrena el GPT con un libro, guarda el mejor según el simulacro y junta las muestras.

    Con `keep="last"` guarda el último en vez del mejor: sirve para ver qué pasa si no se elige
    (con el Martín Fierro, un modelo que recita el libro).
    """
    if keep not in KEEP:
        raise ValueError(f'"keep" tiene que ser {" o ".join(KEEP)}, y llegó "{keep}"')
    vocab = Vocab.from_text(text)
    splits = split_three(vocab.encode(text))
    device = pick_device(train_cfg.device)
    say(f"\n{source.title}: {thousands(len(text))} letras, {vocab.size} distintas")

    def judge(model) -> Score:
        return evaluate(
            model.to(device), splits.val, train_cfg.batch_size, gpt_cfg.block_size, device
        )

    scores = {
        "al azar": uniform_score(vocab.size, len(splits.val) - 1),
        "la letra más común": judge(Unigram.from_ids(splits.train, vocab.size, smoothing=1.0)),
        "bigrama contado": judge(CountedBigram.from_ids(splits.train, vocab.size, smoothing=1.0)),
    }
    bigram = scores["bigrama contado"]
    say(
        f"  la vara a superar: el bigrama contado, {bigram.per_100} de cada 100 "
        f"· sorpresa {decimal(bigram.loss)}"
    )

    # La semilla, antes de construir el GPT: sus números iniciales se sortean al construirlo.
    torch.manual_seed(train_cfg.seed)
    model = GPT(vocab.size, gpt_cfg)
    label = "GPT de fábrica" if gpt_cfg == GPTConfig() else "GPT con perillas"
    parameters = count_parameters(model)
    say(
        f"  el {label}: {decimal(parameters / 1e6, 1)} millones de números ({gpt_cfg.n_layer} "
        f"bloques de {gpt_cfg.n_head} cabezas, {gpt_cfg.n_embd} de ancho, mira hasta "
        f"{gpt_cfg.block_size} letras atrás, dropout {decimal(gpt_cfg.dropout, 1)})"
    )
    if uses_fp16(train_cfg, device):
        precision = "fp16"
    elif train_cfg.precision == "fp16":
        precision = "fp32 (fp16 es solo para la GPU)"
    else:
        precision = "fp32"
    where = torch.cuda.get_device_name(device) if device.type == "cuda" else "la CPU"
    say(f"\nEntrenando en {where} con {precision}, {thousands(train_cfg.steps)} pasos:")

    start = LEARNING_STARTS.get(source.key, source.sample_start)
    moments = learning_steps(train_cfg.steps)
    checkpoint = checkpoints / f"{source.key}.pt"
    samples: list[dict[str, Any]] = []
    best: EvalPoint | None = None
    best_state: dict[str, torch.Tensor] = {}
    routine: EvalPoint | None = None  # la última medición de rutina (cada eval_every pasos)
    told_how_long = False

    def card_for(point: EvalPoint, seconds: float, kept: str) -> dict[str, Any]:
        """La ficha del modelo: todo lo necesario para saber qué es y de dónde salió."""
        return {
            "book": source.key,
            "title": source.title,
            "language": source.language,
            "fingerprint": fingerprint(text),
            "letters": len(text),
            "parameters": parameters,
            "gpt": asdict(gpt_cfg),
            "train": asdict(train_cfg),
            "best_step": point.step,  # el paso del modelo guardado
            "kept": kept,  # "best": el mejor en el simulacro; "last": el último
            "split": book_split(text),  # cómo se repartió en tres pilas (se comprueba al cargar)
            "steps": train_cfg.steps,
            "minutes": round(seconds / 60, 2),
            "val": score_dict(point.val),
            "study": score_dict(point.study) if point.study else None,
            "bigram": score_dict(bigram),
            "device": where,
            "precision": precision,
            "torch": str(torch.__version__),
            "trained_on": date.today().isoformat(),
            "learning_start": start,
        }

    def report(point: EvalPoint) -> None:
        nonlocal best, best_state, routine, told_how_long
        line = (
            f"  paso {point.step:>4} · simulacro {decimal(point.val.loss)} "
            f"({point.val.per_100} de cada 100) · estudio {decimal(point.study.loss)} "
            f"· {clock(point.seconds)}"
        )
        if best is None or point.val.loss < best.val.loss:
            best = point
            # Una copia en la CPU (la del modelo sigue cambiando) y otra en el disco: si el
            # entrenamiento se corta, queda el mejor hasta ahí.
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            # Mientras entrena se guarda siempre el mejor, también con keep="last": si se corta
            # antes del final, lo que queda es el mejor, y su ficha lo dice.
            save_model(checkpoint, model, vocab, card_for(point, point.seconds, "best"))
            line += " · guardado (el mejor hasta ahora)"
        say(line)
        if point.step in moments:
            written = write_sample(
                model,
                vocab,
                start,
                LEARNING_LETTERS,
                temperature=LEARNING_TEMPERATURE,
                seed=LEARNING_SEED,
            )
            samples.append(
                {
                    "step": point.step,
                    "seconds": round(point.seconds, 1),
                    "val_loss": round(point.val.loss, 4),
                    "per_100": point.val.per_100,
                    "text": written,
                }
            )
            say(f"         escribe: «{one_line(written[: len(start) + 100])}...»")
        if point.step > 0 and point.step % train_cfg.eval_every == 0:
            if routine is not None and not told_how_long and point.step < train_cfg.steps:
                told_how_long = True
                total = total_seconds(routine, point, train_cfg.steps)
                say(f"         (a este ritmo, unos {clock(total)} en total)")
            routine = point

    history = train(
        model,
        splits,
        train_cfg,
        block_size=gpt_cfg.block_size,
        on_eval=report,
        extra_steps=moments,
    )
    assert best is not None  # la medición del paso 0 siempre existe
    if keep == "last":
        saved = history[-1]  # el último, aunque haya empeorado
    else:
        saved = best
        model.load_state_dict(best_state)  # de vuelta al mejor, para la muestra final y la ficha
    card = card_for(saved, history[-1].seconds, keep)
    save_model(checkpoint, model, vocab, card)
    scores[f"{label} (paso {thousands(saved.step)})"] = saved.val

    say("\nLa vara en el simulacro (texto que ninguno usó para aprender):")
    for name, score in scores.items():
        say(f"  {name:<28} {score.per_100:>3} de cada 100 · sorpresa {decimal(score.loss)}")
    final = write_sample(
        model, vocab, start, FINAL_LETTERS, temperature=LEARNING_TEMPERATURE, seed=LEARNING_SEED
    )
    which = "el último" if keep == "last" else "el mejor"
    say(f"\nAsí escribe {which} (paso {thousands(saved.step)}):")
    say(f'  "{final}"')
    return TrainResult(
        source=source,
        label=label,
        scores=scores,
        history=history,
        best=saved,
        samples={
            "book": source.key,
            "start": start,
            "temperature": LEARNING_TEMPERATURE,
            "seed": LEARNING_SEED,
            "letters": LEARNING_LETTERS,
            "samples": samples,
        },
        final_sample=final,
        card=card,
        checkpoint=checkpoint,
    )


def write_json(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def table_cell(text: str) -> str:
    """Un texto para una celda de una tabla de markdown (sin saltos de línea ni barras)."""
    return one_line(text).replace("|", "\\|")


def write_summary(results: list[TrainResult], path: Path) -> Path:
    """Guarda en markdown la vara de cada libro, cómo aprendió a escribir y la curva."""
    lines = [
        "# El GPT de fábrica, entrenado",
        "",
        "![Curvas de estudio y simulacro](curvas.png)",
        "",
    ]
    for result in results:
        card = result.card
        lines += [
            f"## {result.source.title}",
            "",
            (
                f"{result.label}: {decimal(card['parameters'] / 1e6, 1)} millones de números, "
                f"{thousands(card['steps'])} pasos en {decimal(card['minutes'], 1)} min "
                f"({card['precision']}, {card['device']}). Guardado: el del paso "
                f"{thousands(card['best_step'])}, el mejor en el simulacro."
            ),
            "",
            "| Modelo | De cada 100 letras | Sorpresa |",
            "|---|---:|---:|",
            *(
                f"| {name} | {score.per_100} | {decimal(score.loss)} |"
                for name, score in result.scores.items()
            ),
            "",
            f'### Aprendiendo a escribir: "{result.samples["start"]}"',
            "",
            "| Paso | Sorpresa | Lo que escribe |",
            "|---:|---:|---|",
            *(
                f"| {thousands(s['step'])} | {decimal(s['val_loss'])} | {table_cell(s['text'])} |"
                for s in result.samples["samples"]
            ),
            "",
            "Lo que escribe el mejor al final:",
            "",
            *(f"> {line}" for line in result.final_sample.split("\n")),
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="Entrenar el GPT de fábrica.")
    parser.add_argument(
        "--book", choices=[*BOOKS, "all"], default="all", help="all: los dos Quijotes"
    )
    parser.add_argument(
        "--set",
        action="extend",
        nargs="+",
        default=[],
        metavar="campo=valor",
        help="tocar perillas, por ejemplo --set dropout=0 precision=fp32 steps=2000",
    )
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/p04/fabrica"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/p04"))
    parser.add_argument(
        "--models-dir", type=Path, help="dejar además una copia en fp16 para la app"
    )
    parser.add_argument(
        "--keep",
        choices=KEEP,
        default="best",
        help="best: guardar el mejor en el simulacro (de fábrica); last: el último",
    )
    args = parser.parse_args(argv)

    try:
        train_pairs, gpt_pairs = split_overrides(args.set, TrainConfig, GPTConfig)
        train_cfg = with_overrides(FACTORY_TRAINING, train_pairs)
        gpt_cfg = with_overrides(GPTConfig(), gpt_pairs)
        pick_device(train_cfg.device)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(f"Perilla mal puesta: {err}") from None

    keys = list(QUIXOTES) if args.book == "all" else [args.book]
    try:
        texts = {key: load_book(key, args.books_dir) for key in keys}
    except FileNotFoundError as err:
        raise SystemExit(f"Falta un libro: {err}") from None
    for key in keys:
        start = LEARNING_STARTS.get(key, BOOKS[key].sample_start)
        missing = sorted(set(start) - set(texts[key]))
        if missing:
            listed = ", ".join(f'"{letter}"' for letter in missing)
            raise SystemExit(
                f'La frase de arranque "{start}" tiene letras que {BOOKS[key].title} no usa: '
                f"{listed}."
            )

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for key in keys:
        result = run_book(
            BOOKS[key], texts[key], train_cfg, gpt_cfg, checkpoints=args.checkpoints, keep=args.keep
        )
        write_json(args.out / f"{key}-ficha.json", result.card)
        write_json(args.out / f"{key}-muestras.json", result.samples)
        if args.models_dir is not None:
            loaded = load_model(result.checkpoint)
            save_model(
                args.models_dir / f"{key}.pt", loaded.model, loaded.vocab, loaded.card, half=True
            )
            write_json(args.models_dir / f"{key}-muestras.json", result.samples)
        results.append(result)

    panels = [
        CurvePanel(
            r.source.title,
            r.history,
            r.scores["bigrama contado"].loss,
            r.best.step,
            batch_size=r.card["train"]["batch_size"],
        )
        for r in results
    ]
    plot_training_curves(panels, args.out / "curvas.png")
    summary = write_summary(results, args.out / "resumen.md")
    print(f"\nGuardé la curva, las fichas, las muestras y el resumen en {summary.parent}.")
    which = "el último" if args.keep == "last" else "el mejor"
    print(f"Los modelos ({which} de cada libro) están en {args.checkpoints}.")
    if args.models_dir is not None:
        print(f"Las copias en fp16 para la app están en {args.models_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
