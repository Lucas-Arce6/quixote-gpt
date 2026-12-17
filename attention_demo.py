"""El mini-GPT de punta a punta: entrenarlo un par de minutos y ver a dónde mira.

    python proyectos/p04_minigpt/attention_demo.py                       # los dos Quijotes
    python proyectos/p04_minigpt/attention_demo.py --book quijote-es     # uno solo
    python proyectos/p04_minigpt/attention_demo.py --phrase "Sancho comió pan" --layer 2
    python proyectos/p04_minigpt/attention_demo.py --set n_layer=6 n_head=6 n_embd=384 steps=500

Para cada libro: lo pasa a números y lo reparte en tres pilas, mide las varas de la etapa 1 (al
azar, la letra más común y el bigrama contado), arma un mini-GPT de bolsillo (`DEMO_GPT`) y mira
a dónde mira cada cabeza en una frase. Después lo entrena un par de minutos en la GPU y vuelve a
mirar. Al final, la vara
en el simulacro y lo que escribe. Deja los mapas (`atencion-<libro>.png`) y un resumen
(`resumen.md`) en `runs/p04/atencion/`.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from minigpt.bigram import CountedBigram, Unigram
from minigpt.books import BOOKS, BOOKS_DIR, QUIXOTES, BookSource, load_book
from minigpt.config import GPTConfig, TrainConfig, split_overrides, with_overrides
from minigpt.device import pick_device
from minigpt.metrics import Score, evaluate, uniform_score
from minigpt.model import GPT, count_parameters
from minigpt.plots import plot_attention_maps
from minigpt.sampling import generate
from minigpt.text import Vocab, split_three
from minigpt.training import EvalPoint, train

# Un GPT de bolsillo para entrenar un par de minutos: 4 bloques de 4 cabezas, 256 de ancho
# (3,3 millones de números). Lo medido en la 2060, fp32, 2 minutos: el de fábrica (10,8 millones,
# 500 pasos) se queda casi todo el tiempo en la meseta del bigrama (inglés: 2,31 contra 2,35); el
# de bolsillo da 1.000 pasos, despega en el paso 300 y llega a 1,36 (58 de cada 100). El de
# fábrica se entrena de verdad en la etapa 3, con fp16 y más tiempo.
DEMO_GPT = GPTConfig(n_layer=4, n_head=4, n_embd=256)
# Con lr 0,002 o 0,003 (sin calentamiento) el de fábrica bajó menos que con 0,001.
GPT_TRAINING = TrainConfig(steps=1000, lr=1e-3, eval_every=100)
# Frases cortas, con nombres que el libro repite mucho: en el mapa se ve a quién mira cada letra.
PHRASES = {"en": "said Don Quixote to Sancho Panza", "es": "dijo don Quijote a Sancho Panza"}
LAYER = 1  # qué bloque se dibuja (desde 1): el primero es el que más se deja leer
SAMPLE_LETTERS = 300  # cuántas letras escribe al final para ver cómo suena (temperatura 1)


@dataclass
class AttentionResult:
    """Todo lo que salió de un libro."""

    source: BookSource
    vocab: Vocab
    parameters: int  # cuántos números aprende el GPT
    scores: dict[str, Score]  # la vara de cada modelo en el simulacro, de peor a mejor
    history: list[EvalPoint]  # cómo fue aprendiendo el GPT
    sample: str  # lo que escribió el GPT ya entrenado
    phrase: str
    layer: int  # el bloque dibujado (desde 1)
    before: torch.Tensor  # a dónde miraba cada cabeza de ese bloque, recién nacido (H, T, T)
    after: torch.Tensor  # y después de entrenar (H, T, T)


def decimal(value: float, places: int = 2) -> str:
    """Un número con decimales y coma, como se escribe en castellano."""
    return f"{value:.{places}f}".replace(".", ",")


def thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


@torch.no_grad()
def look(model: GPT, ids: torch.Tensor, layer: int) -> torch.Tensor:
    """A dónde mira cada cabeza del bloque `layer` (desde 1) en la frase `ids`: `(H, T, T)`.

    Se mira con el modelo en modo examen (sin dropout: si no, el mapa cambiaría en cada pasada) y
    se lo deja como estaba.
    """
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        _, maps = model(ids[None].to(device), return_attention=True)
    finally:
        model.train(was_training)
    return maps[0, layer - 1].cpu()


def run_book(
    source: BookSource,
    text: str,
    train_cfg: TrainConfig,
    gpt_cfg: GPTConfig,
    *,
    phrase: str,
    layer: int,
    say: Callable[..., None] = print,
) -> AttentionResult:
    """Arma, entrena y mide el mini-GPT de un libro, y mira su atención antes y después."""
    vocab = Vocab.from_text(text)
    splits = split_three(vocab.encode(text))
    say(f"\n{source.title}: {thousands(len(text))} letras, {vocab.size} distintas")

    device = pick_device(train_cfg.device)

    def judge(model) -> Score:
        return evaluate(
            model.to(device), splits.val, train_cfg.batch_size, gpt_cfg.block_size, device
        )

    scores = {
        "al azar": uniform_score(vocab.size, len(splits.val) - 1),
        "la letra más común": judge(Unigram.from_ids(splits.train, vocab.size, smoothing=1.0)),
        "bigrama contado": judge(CountedBigram.from_ids(splits.train, vocab.size, smoothing=1.0)),
    }
    target = scores["bigrama contado"]
    say(
        f"  la vara a superar: el bigrama contado, {target.per_100} de cada 100 "
        f"· sorpresa {decimal(target.loss)}"
    )

    # La semilla, antes de construir el GPT: sus números iniciales se sortean al construirlo.
    torch.manual_seed(train_cfg.seed)
    model = GPT(vocab.size, gpt_cfg)
    parameters = count_parameters(model)
    say(
        f"  el mini-GPT: {decimal(parameters / 1e6, 1)} millones de números ({gpt_cfg.n_layer} "
        f"bloques de {gpt_cfg.n_head} cabezas, {gpt_cfg.n_embd} de ancho, mira hasta "
        f"{gpt_cfg.block_size} letras atrás)"
    )
    ids = vocab.encode(phrase)
    before = look(model, ids, layer)

    say(f"\nEntrenando en {device.type} (fp32), {train_cfg.steps} pasos:")

    def report(point: EvalPoint) -> None:
        say(
            f"  paso {point.step:>4} · sorpresa {decimal(point.val.loss)}"
            f" · bigrama: {decimal(target.loss)} · {point.seconds:>4.0f} s"
        )

    history = train(model, splits, train_cfg, block_size=gpt_cfg.block_size, on_eval=report)
    scores[f"mini-GPT ({history[-1].step} pasos)"] = history[-1].val
    after = look(model, ids, layer)

    say("\nLa vara en el simulacro (texto que ninguno usó para aprender):")
    for name, score in scores.items():
        say(f"  {name:<22} {score.per_100:>3} de cada 100 · sorpresa {decimal(score.loss)}")

    generator = torch.Generator().manual_seed(train_cfg.seed)
    written = generate(
        model,
        vocab.encode(source.sample_start),
        SAMPLE_LETTERS,
        context=gpt_cfg.block_size,
        generator=generator,
    )
    sample = source.sample_start + vocab.decode(written)
    say(f"\nAsí escribe el mini-GPT después de {history[-1].step} pasos:")
    say(f'  "{sample}"')
    return AttentionResult(
        source, vocab, parameters, scores, history, sample, phrase, layer, before, after
    )


def image_name(source: BookSource) -> str:
    return f"atencion-{source.key}.png"


def write_summary(results: list[AttentionResult], path: Path) -> Path:
    """Guarda en markdown la vara de cada libro, lo que escribió su GPT y su mapa."""
    lines = ["# La atención y el mini-GPT", ""]
    for result in results:
        last = result.history[-1]
        lines += [
            f"## {result.source.title}",
            "",
            (
                f"Mini-GPT de {decimal(result.parameters / 1e6, 1)} millones de números, "
                f"{last.step} pasos en {decimal(last.seconds / 60, 1)} min."
            ),
            "",
            "| Modelo | De cada 100 letras | Sorpresa |",
            "|---|---:|---:|",
            *(
                f"| {name} | {score.per_100} | {decimal(score.loss)} |"
                for name, score in result.scores.items()
            ),
            "",
            "Lo que escribió:",
            "",
            *(f"> {line}" for line in result.sample.split("\n")),
            "",
            f'A dónde mira cada cabeza del bloque {result.layer} en "{result.phrase}":',
            "",
            f"![Mapa de atención]({image_name(result.source)})",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # la consola de Windows no tiene todas las letras
    parser = argparse.ArgumentParser(description="La atención y el mini-GPT.")
    parser.add_argument("--book", choices=[*BOOKS, "all"], default="all")
    parser.add_argument(
        "--phrase", help="la frase del mapa (de fábrica, una por idioma: ver PHRASES)"
    )
    parser.add_argument("--layer", type=int, default=LAYER, help="qué bloque dibujar (desde 1)")
    parser.add_argument(
        "--set",
        action="extend",
        nargs="+",
        default=[],
        metavar="campo=valor",
        help="tocar perillas, por ejemplo --set steps=1000 n_layer=4 dropout=0",
    )
    parser.add_argument("--books-dir", type=Path, default=BOOKS_DIR)
    parser.add_argument("--out", type=Path, default=Path("runs/p04/atencion"))
    args = parser.parse_args(argv)

    try:
        train_pairs, gpt_pairs = split_overrides(args.set, TrainConfig, GPTConfig)
        train_cfg = with_overrides(GPT_TRAINING, train_pairs)
        gpt_cfg = with_overrides(DEMO_GPT, gpt_pairs)
        pick_device(train_cfg.device)
    except (ValueError, RuntimeError) as err:
        raise SystemExit(f"Perilla mal puesta: {err}") from None
    if not 1 <= args.layer <= gpt_cfg.n_layer:
        raise SystemExit(
            f"--layer {args.layer} no existe: el GPT tiene {gpt_cfg.n_layer} bloques "
            f"(del 1 al {gpt_cfg.n_layer})"
        )

    keys = list(QUIXOTES) if args.book == "all" else [args.book]
    try:
        texts = {key: load_book(key, args.books_dir) for key in keys}
    except FileNotFoundError as err:
        raise SystemExit(f"Falta un libro: {err}") from None

    default = {key: PHRASES[BOOKS[key].language] for key in keys}
    phrases = {key: default[key] if args.phrase is None else args.phrase for key in keys}
    for key, phrase in phrases.items():
        if not phrase:
            raise SystemExit("La frase del mapa está vacía: escribí al menos una letra.")
        if len(phrase) > gpt_cfg.block_size:
            raise SystemExit(
                f'La frase "{phrase}" tiene {len(phrase)} letras y el GPT mira como mucho '
                f"{gpt_cfg.block_size} (block_size): acortala o subí block_size."
            )
        missing = sorted(set(phrase) - set(texts[key]))
        if missing:
            listed = ", ".join(f'"{letter}"' for letter in missing)
            raise SystemExit(
                f"La frase del mapa tiene letras que {BOOKS[key].title} no usa: {listed}. "
                "Cambiá la frase con --phrase, o elegí el otro libro con --book."
            )

    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for key in keys:
        result = run_book(
            BOOKS[key], texts[key], train_cfg, gpt_cfg, phrase=phrases[key], layer=args.layer
        )
        steps = result.history[-1].step
        plot_attention_maps(
            result.phrase,
            [("Antes de entrenar", result.before), (f"Después de {steps} pasos", result.after)],
            args.out / image_name(result.source),
            title=result.source.title,
            layer=result.layer,
        )
        results.append(result)
    summary = write_summary(results, args.out / "resumen.md")
    print(f"\nGuardé los mapas y el resumen en {summary.parent}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
