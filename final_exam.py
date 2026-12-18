"""El examen final: la nota honesta de los modelos, en la pila que nadie miró.

    python proyectos/p04_minigpt/final_exam.py                    # los dos Quijotes
    python proyectos/p04_minigpt/final_exam.py --book quijote-es

Desde la etapa 1 el libro está repartido en tres pilas: el estudio (con el que aprende), el
simulacro (con el que se eligió el mejor momento del entrenamiento) y el examen. La nota del
simulacro es un poco optimista: el simulacro eligió el modelo y también lo califica, como
quedarse con el mejor de varios intentos. El examen no participó de ninguna decisión: es la nota
de verdad. Se toma una vez, al final, y se anota.

Para cada libro: las cuatro varas (al azar, la letra más común, el bigrama contado y el GPT de
`models/`, el mismo que usa la lupa) en el simulacro y en el examen. Deja la tabla en
`runs/p04/examen/`.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from minigpt.bigram import CountedBigram, Unigram
from minigpt.books import BOOKS, BOOKS_DIR, QUIXOTES, BookSource
from minigpt.config import DEVICES
from minigpt.device import pick_device
from minigpt.metrics import Score, evaluate, uniform_score
from minigpt.storage import ModelFileError, load_model_and_book
from minigpt.text import split_three

MODELS_DIR = Path(__file__).resolve().parent / "models"
BATCH_SIZE = 64  # pedazos por tanda al tomar la prueba (no cambia la nota, solo la velocidad)


@dataclass
class ExamResult:
    """La nota de cada modelo de un libro: (simulacro, examen)."""

    source: BookSource
    card: dict[str, Any]
    rows: dict[str, tuple[Score, Score]]


def decimal(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def grade(score: Score) -> str:
    """Una nota para leer: "64 · 1,16" (de cada 100 letras, cuántas adivina · la sorpresa)."""
    return f"{score.per_100} · {decimal(score.loss)}"


def gpt_label(card: dict[str, Any]) -> str:
    """El rótulo del GPT: el paso guardado, y si es el último (no el elegido por el simulacro)."""
    step = thousands(card.get("best_step", 0))
    return f"GPT (el último, paso {step})" if card.get("kept") == "last" else f"GPT (paso {step})"


def exam_book(model_path: Path, books_dir: Path, device: torch.device) -> ExamResult:
    """Toma el simulacro y el examen a las cuatro varas de un libro.

    Las varas se arman con el estudio, como en la etapa 3: ninguna vio el simulacro ni el examen.
    """
    loaded, text = load_model_and_book(model_path, books_dir)
    vocab = loaded.vocab
    splits = split_three(vocab.encode(text))
    block = loaded.model.block_size
    models = {
        "la letra más común": Unigram.from_ids(splits.train, vocab.size, smoothing=1.0),
        "bigrama contado": CountedBigram.from_ids(splits.train, vocab.size, smoothing=1.0),
        gpt_label(loaded.card): loaded.model,
    }
    rows = {
        "al azar": (
            uniform_score(vocab.size, len(splits.val) - 1),
            uniform_score(vocab.size, len(splits.test) - 1),
        )
    }
    for name, model in models.items():
        model.to(device)
        rows[name] = tuple(
            evaluate(model, pile, BATCH_SIZE, block, device) for pile in (splits.val, splits.test)
        )
    return ExamResult(source=BOOKS[loaded.card["book"]], card=loaded.card, rows=rows)


def write_summary(results: list[ExamResult], out: Path) -> Path:
    """La tabla del examen en markdown, y los números en JSON."""
    lines = [
        "# El examen final",
        "",
        "Cada nota es *de cada 100 letras, cuántas adivina a la primera · la sorpresa* (más bajo,",
        "mejor). El simulacro eligió el momento del entrenamiento que se guardó; el examen no",
        "participó de ninguna decisión: es la nota honesta.",
        "",
    ]
    numbers: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for result in results:
        lines += [
            f"## {result.source.title}",
            "",
            "| Modelo | Simulacro | Examen final |",
            "|---|---:|---:|",
            *(
                f"| {name} | {grade(val)} | {grade(test)} |"
                for name, (val, test) in result.rows.items()
            ),
            "",
        ]
        numbers[result.source.key] = {
            name: {
                pile: {"per_100": score.per_100, "loss": round(score.loss, 4)}
                for pile, score in (("val", val), ("test", test))
            }
            for name, (val, test) in result.rows.items()
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "examen.json").write_text(
        json.dumps(numbers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    path = out / "resumen.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="El examen final de los modelos.")
    parser.add_argument(
        "--book", choices=[*BOOKS, "all"], default="all", help="all: los dos Quijotes"
    )
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/p04/examen"))
    parser.add_argument("--device", choices=DEVICES, default="auto")
    args = parser.parse_args(argv)

    try:
        device = pick_device(args.device)
    except RuntimeError as err:
        raise SystemExit(f"No hay dónde hacer las cuentas: {err}") from None
    keys = list(QUIXOTES) if args.book == "all" else [args.book]
    results = []
    for key in keys:
        try:
            result = exam_book(args.models_dir / f"{key}.pt", args.books_dir, device)
        except FileNotFoundError as err:
            raise SystemExit(
                f"Falta un archivo: {err}. Los modelos de models/ se guardan con "
                "train_gpt.py --models-dir."
            ) from None
        except ModelFileError as err:
            raise SystemExit(f"No puedo usar ese modelo: {err}") from None
        print(f"\n{result.source.title}: el GPT guardado en el paso {result.card.get('best_step')}")
        print(f"  {'':<24}{'simulacro':>12}{'examen final':>16}")
        for name, (val, test) in result.rows.items():
            print(f"  {name:<24}{grade(val):>12}{grade(test):>16}")
        results.append(result)
    path = write_summary(results, args.out)
    print(f"\nGuardé la tabla en {path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
