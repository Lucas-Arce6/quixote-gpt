"""El bigrama de punta a punta: contar contra aprender, medido con la vara.

    python proyectos/p04_minigpt/bigram_demo.py                      # los dos Quijotes
    python proyectos/p04_minigpt/bigram_demo.py --book quijote-es    # uno solo
    python proyectos/p04_minigpt/bigram_demo.py --set lr=0.02 --set smoothing=0.1

Para cada libro: lo pasa a números, lo reparte en tres pilas, arma los modelos que cuentan (la
letra más común y el bigrama contado), entrena el bigrama que aprende y los mide a todos en el
simulacro contra el azar. Al final escribe un poco con el bigrama aprendido. Deja la planilla en
imagen (`planillas.png`) y un resumen (`resumen.md`) en `runs/p04/bigrama/`.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from minigpt.bigram import CountedBigram, LearnedBigram, Unigram, pair_shares
from minigpt.books import BOOKS, BOOKS_DIR, QUIXOTES, BookSource, load_book
from minigpt.config import BigramConfig, TrainConfig, split_overrides, with_overrides
from minigpt.device import pick_device
from minigpt.metrics import Score, evaluate, uniform_score
from minigpt.plots import plot_bigram_tables
from minigpt.sampling import generate
from minigpt.text import Vocab, split_three
from minigpt.training import EvalPoint, train

# Lo medido: con lr 0,1 el bigrama aprendido llega al contado en unos 300 pasos, y cada 25 pasos
# todavía se lo ve bajar. Más lento (lr 0,02) también llega, pero tarda unas 5 veces más.
BIGRAM_TRAINING = TrainConfig(steps=300, lr=0.1, eval_every=25)


@dataclass
class BookResult:
    """Todo lo que salió de un libro."""

    source: BookSource
    vocab: Vocab
    sizes: dict[str, int]  # cuántas letras tiene cada pila
    scores: dict[str, Score]  # la vara de cada modelo en el simulacro, de peor a mejor
    history: list[EvalPoint]  # cómo fue aprendiendo el bigrama que aprende
    sample: str  # lo que escribió el bigrama aprendido
    table: (
        torch.Tensor
    )  # qué letra vino después de cuál en el estudio (sin suavizar), para el dibujo


def decimal(value: float, places: int = 2) -> str:
    """Un número con decimales y coma, como se escribe en castellano."""
    return f"{value:.{places}f}".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def run_book(
    source: BookSource,
    text: str,
    train_cfg: TrainConfig,
    bigram_cfg: BigramConfig,
    say: Callable[..., None] = print,
) -> BookResult:
    """Arma, entrena y mide los modelos de un libro."""
    vocab = Vocab.from_text(text)
    splits = split_three(vocab.encode(text))
    sizes = {"estudio": len(splits.train), "simulacro": len(splits.val), "examen": len(splits.test)}
    say(f"\n{source.title}: {thousands(len(text))} letras, {vocab.size} distintas")
    say("  pilas: " + " · ".join(f"{name} {thousands(n)}" for name, n in sizes.items()))
    say("  (el examen no se mira hasta la etapa 4)")

    device = pick_device(train_cfg.device)

    def judge(model) -> Score:
        return evaluate(
            model.to(device), splits.val, train_cfg.batch_size, bigram_cfg.block_size, device
        )

    unigram = Unigram.from_ids(splits.train, vocab.size, bigram_cfg.smoothing)
    counted = CountedBigram.from_ids(splits.train, vocab.size, bigram_cfg.smoothing)
    scores = {
        "al azar": uniform_score(vocab.size, len(splits.val) - 1),
        "la letra más común": judge(unigram),
        "bigrama contado": judge(counted),
    }
    target = scores["bigrama contado"].loss

    say(
        f"\nAprendiendo la planilla corrigiendo (arranca en cero, lr {str(train_cfg.lr).replace('.', ',')}):"
    )

    def report(point: EvalPoint) -> None:
        say(
            f"  paso {point.step:>4} · sorpresa {decimal(point.val.loss)}"
            f" · contando: {decimal(target)}"
        )

    learned = LearnedBigram(vocab.size)
    history = train(learned, splits, train_cfg, block_size=bigram_cfg.block_size, on_eval=report)
    scores["bigrama aprendido"] = history[-1].val
    say(f"  ({decimal(history[-1].seconds, 1)} s)")

    say("\nLa vara en el simulacro (texto que ninguno usó para aprender):")
    for name, score in scores.items():
        say(f"  {name:<20} {score.per_100:>3} de cada 100 · sorpresa {decimal(score.loss)}")

    generator = torch.Generator().manual_seed(train_cfg.seed)
    written = generate(
        learned,
        vocab.encode(source.sample_start),
        bigram_cfg.sample_letters,
        context=1,  # el bigrama solo mira la última letra
        temperature=bigram_cfg.temperature,
        generator=generator,
    )
    sample = source.sample_start + vocab.decode(written)
    say("\nAsí escribe el bigrama aprendido:")
    say(f'  "{sample}"')
    table = pair_shares(splits.train, vocab.size)
    return BookResult(source, vocab, sizes, scores, history, sample, table)


def write_summary(results: list[BookResult], path: Path) -> Path:
    """Guarda en markdown la vara de cada libro y lo que escribió su bigrama."""
    lines = ["# El bigrama: contar contra aprender", ""]
    for result in results:
        sizes = ", ".join(f"{name} {thousands(n)}" for name, n in result.sizes.items())
        last = result.history[-1]
        lines += [
            f"## {result.source.title}",
            "",
            f"{thousands(sum(result.sizes.values()))} letras, {result.vocab.size} distintas.",
            f"Pilas: {sizes}.",
            "",
            "| Modelo | De cada 100 letras | Sorpresa |",
            "|---|---:|---:|",
            *(
                f"| {name} | {score.per_100} | {decimal(score.loss)} |"
                for name, score in result.scores.items()
            ),
            "",
            f"El bigrama aprendido entrenó {last.step} pasos en {decimal(last.seconds, 1)} s.",
            "",
            "Lo que escribió:",
            "",
            *(f"> {line}" for line in result.sample.split("\n")),
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="El bigrama: contar contra aprender.")
    parser.add_argument("--book", choices=[*BOOKS, "all"], default="all")
    parser.add_argument(
        "--set",
        action="extend",
        nargs="+",
        default=[],
        metavar="campo=valor",
        help="tocar perillas, por ejemplo --set lr=0.02 smoothing=0.1",
    )
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/p04/bigrama"))
    args = parser.parse_args(argv)

    try:
        train_pairs, bigram_pairs = split_overrides(args.set, TrainConfig, BigramConfig)
        train_cfg = with_overrides(BIGRAM_TRAINING, train_pairs)
        bigram_cfg = with_overrides(BigramConfig(), bigram_pairs)
        pick_device(train_cfg.device)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(f"Perilla mal puesta: {err}") from None

    keys = list(QUIXOTES) if args.book == "all" else [args.book]
    try:
        texts = {key: load_book(key, args.books_dir) for key in keys}
    except FileNotFoundError as err:
        raise SystemExit(f"Falta un libro: {err}") from None

    results = [run_book(BOOKS[key], texts[key], train_cfg, bigram_cfg) for key in keys]
    args.out.mkdir(parents=True, exist_ok=True)
    image = plot_bigram_tables(
        [(r.source.title, r.table, r.vocab) for r in results], args.out / "planillas.png"
    )
    summary = write_summary(results, args.out / "resumen.md")
    print(f"\nGuardé la planilla en {image} y el resumen en {summary}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
