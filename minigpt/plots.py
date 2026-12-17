"""Los gráficos del Proyecto 4.

`plot_bigram_tables` dibuja la planilla del bigrama: para cada letra (fila), cuántas veces de cada
100 vino después cada una de las otras (columna). Se lee como una tabla de doble entrada: la fila
de la "q" tiene una sola casilla oscura, la de la "u".

`plot_attention_maps` dibuja a dónde mira cada cabeza de atención en una frase: para cada letra
(fila), cuánto miró a cada una de las anteriores (columna). El triángulo de arriba queda en blanco:
es el futuro, y la atención nunca lo mira.

`plot_training_curves` dibuja cómo bajó la sorpresa mientras entrenaba, en el estudio y en el
simulacro: el gráfico para ver si aprende o memoriza.

`plot_temperature_bars` dibuja las chances de la próxima letra con distintas temperaturas: el
mismo modelo, el mismo texto, el dado más o menos cargado. Es un adelanto de la lupa.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: los gráficos se guardan como imagen

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

from minigpt.text import Vocab
from minigpt.theme import (
    ACCENT,
    FONT_FAMILY,
    INK,
    INK_RAMP,
    INK_SOFT,
    LAPIS,
    OCHRE,
    PAPER,
    ink_map,
)

# Las letras que se muestran: el espacio y las minúsculas, en el orden del abecedario. Las
# mayúsculas, los signos y las tildes también están en la planilla, pero no entran en el dibujo.
PLOT_LETTERS = " abcdefghijklmnñopqrstuvwxyz"
SPACE_SIGN = "␣"
NEWLINE_SIGN = "⏎"
COLOR_TICKS = (0, 1, 5, 20, 50, 100)  # "de cada 100 veces"
ATTENTION_TICKS = (0, 5, 20, 50, 100)  # "de cada 100 partes de su atención"


def bigram_axis_letters(vocab: Vocab) -> str:
    """Las letras de PLOT_LETTERS que el libro tiene, en ese orden."""
    return "".join(letter for letter in PLOT_LETTERS if letter in vocab.chars)


def plot_bigram_tables(tables: list[tuple[str, torch.Tensor, Vocab]], path: Path) -> Path:
    """Dibuja una planilla del bigrama por libro, lado a lado, y la guarda como PNG.

    Cada entrada es (título, probabilidades (V, V), vocabulario). Todas las planillas usan las
    mismas letras, en el mismo lugar, para poder compararlas fila por fila: una letra que un libro
    no tiene queda en blanco y se nombra abajo del título. El color usa una escala de raíz: así se
    distinguen también las parejas raras (1 o 5 de cada 100), no solo las muy comunes.
    """
    letters = "".join(
        letter
        for letter in PLOT_LETTERS
        if any(letter in bigram_axis_letters(vocab) for _, _, vocab in tables)
    )
    style = {
        "font.family": FONT_FAMILY,
        "text.color": INK,
        "axes.edgecolor": PAPER,
        "axes.labelcolor": INK_SOFT,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
    }
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=100)
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            1, len(tables), figsize=(7.4 * len(tables) + 1.2, 9.4), facecolor=PAPER, squeeze=False
        )
        mesh = None
        for ax, (title, probs, vocab) in zip(axes[0], tables, strict=True):
            mesh = _draw_table(ax, title, probs, vocab, letters, norm)
        fig.suptitle(
            "Qué letra viene después de cuál", x=0.04, y=0.975, ha="left", fontsize=20, color=INK
        )
        fig.text(
            0.04,
            0.925,
            "Cada fila es la letra de ahora; cada casilla, de cada 100 veces que apareció esa letra, "
            "cuántas vino después la de la columna.\nMás oscuro, más veces. La planilla entera "
            "también tiene mayúsculas y signos: acá se muestran solo las minúsculas y el espacio (␣).",
            ha="left",
            va="top",
            fontsize=10.5,
            color=INK_SOFT,
            linespacing=1.5,
        )
        fig.subplots_adjust(left=0.05, right=0.9, top=0.74, bottom=0.04, wspace=0.18)
        bar_ax = fig.add_axes((0.925, 0.2, 0.014, 0.45))
        bar = fig.colorbar(mesh, cax=bar_ax, ticks=COLOR_TICKS)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9.5, labelcolor=INK)
        bar.set_label("de cada 100 veces", color=INK_SOFT, fontsize=10, labelpad=8)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, facecolor=PAPER)
        plt.close(fig)
    return path


def _draw_table(ax, title: str, probs, vocab: Vocab, letters: str, norm: PowerNorm):
    """Una planilla: filas = la letra de ahora, columnas = la que viene después."""
    present = [letter in vocab.chars for letter in letters]
    index = [vocab.chars.index(letter) if ok else 0 for letter, ok in zip(letters, present)]
    per_100 = probs.detach().cpu().double()[index][:, index] * 100
    missing = torch.tensor(present).logical_not()
    per_100[missing, :] = float("nan")  # una letra que el libro no tiene: en blanco
    per_100[:, missing] = float("nan")
    cmap = ink_map().with_extremes(bad=PAPER)
    mesh = ax.pcolormesh(per_100.numpy(), cmap=cmap, norm=norm, edgecolors=PAPER, linewidth=0.8)

    names = [SPACE_SIGN if letter == " " else letter for letter in letters]
    ticks = [i + 0.5 for i in range(len(letters))]
    ax.set_xticks(ticks, names, fontsize=10)
    ax.set_yticks(ticks, names, fontsize=10)
    for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
        for label, ok in zip(labels, present, strict=True):
            label.set_color(INK if ok else INK_SOFT)
            label.set_alpha(1.0 if ok else 0.45)
    ax.set_xlim(0, len(letters))
    ax.set_ylim(len(letters), 0)  # la primera letra arriba, como en una tabla
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0, pad=4)
    ax.set_aspect("equal")
    ax.set_facecolor(PAPER)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_ylabel("la letra de ahora", fontsize=10.5, labelpad=6)
    ax.set_xlabel("la que viene después", fontsize=10.5, labelpad=6)

    notes = []
    if "q" in vocab.chars and "u" in vocab.chars and "q" in letters and "u" in letters:
        row, col = letters.index("q"), letters.index("u")
        ax.add_patch(
            Rectangle((col, row), 1, 1, fill=False, edgecolor=ACCENT, linewidth=2.2, zorder=3)
        )
        notes.append(
            f"En rojo: después de la «q», la «u» vino {per_100[row, col]:.0f} de cada 100 veces."
        )
    absent = [f"«{letter}»" for letter, ok in zip(letters, present) if not ok]
    if absent:
        listed = ", ".join(absent[:-1]) + " ni " + absent[-1] if len(absent) > 1 else absent[0]
        notes.append(f"En blanco: este libro no usa la {listed}.")
    ax.annotate(
        title,
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 78),
        textcoords="offset points",
        fontsize=14,
        color=INK,
        va="bottom",
    )
    ax.annotate(
        "\n".join(notes),
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 70),
        textcoords="offset points",
        fontsize=10,
        color=INK_SOFT,
        va="top",
        linespacing=1.45,
    )
    return mesh


def plot_attention_maps(
    phrase: str,
    moments: list[tuple[str, torch.Tensor]],
    path: Path,
    *,
    title: str,
    layer: int,
) -> Path:
    """Dibuja a dónde miró cada cabeza de un bloque en una frase, en uno o más momentos.

    `moments` son pares (nombre del momento, pesos `(cabezas, T, T)`), por ejemplo antes y después
    de entrenar: una fila de planillas por momento y una planilla por cabeza. En cada planilla, la
    fila es la letra que está adivinando la siguiente y la columna, la letra que miró; más oscuro,
    más miró. `layer` es el número del bloque (desde 1), solo para el título.
    """
    length = len(phrase)
    for name, maps in moments:
        if maps.ndim != 3 or maps.shape[1:] != (length, length):
            raise ValueError(
                f'el mapa "{name}" es de {tuple(maps.shape)} y la frase tiene {length} letras: '
                f"tiene que ser (cabezas, {length}, {length})"
            )
    heads = moments[0][1].shape[0]
    names = [SPACE_SIGN if letter == " " else letter for letter in phrase]
    ticks = [i + 0.5 for i in range(length)]
    font = 7 if length <= 32 else 5.5
    future = torch.ones(length, length, dtype=torch.bool).triu(diagonal=1)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=100)
    cmap = ink_map().with_extremes(bad=PAPER)
    style = {"font.family": FONT_FAMILY, "text.color": INK, "axes.edgecolor": PAPER}
    panel = 2.55
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            len(moments),
            heads,
            figsize=(panel * heads + 1.6, 0.9 * panel * len(moments) + 1.5),
            facecolor=PAPER,
            squeeze=False,
        )
        mesh = None
        for row, (moment, maps) in enumerate(moments):
            for head in range(heads):
                ax = axes[row][head]
                per_100 = maps[head].detach().float().cpu().double() * 100
                per_100[future] = float("nan")  # el futuro: en blanco
                mesh = ax.pcolormesh(
                    per_100.numpy(), cmap=cmap, norm=norm, edgecolors=PAPER, linewidth=0.3
                )
                ax.set_xlim(0, length)
                ax.set_ylim(length, 0)  # la primera letra arriba, como en una tabla
                ax.set_aspect("equal")
                ax.set_facecolor(PAPER)
                for side in ax.spines.values():
                    side.set_visible(False)
                ax.tick_params(length=0, pad=2, colors=INK_SOFT)
                bottom = row == len(moments) - 1
                ax.set_xticks(ticks, names if bottom else [], fontsize=font)
                ax.set_yticks(ticks, names if head == 0 else [], fontsize=font)
                if row == 0:
                    ax.set_title(f"cabeza {head + 1}", fontsize=10, color=INK_SOFT, pad=6)
                if head == 0:
                    ax.set_ylabel(moment, fontsize=11.5, color=INK, labelpad=8)
                if row == 0 and head == 0:
                    ax.text(
                        length * 0.97,
                        length * 0.06,
                        "el futuro:\nno lo mira",
                        ha="right",
                        va="top",
                        fontsize=8,
                        color=INK_SOFT,
                        style="italic",
                    )
        fig.suptitle(
            f"A dónde mira cada cabeza del bloque {layer} · {title}",
            x=0.02,
            y=0.985,
            ha="left",
            fontsize=15,
            color=INK,
        )
        fig.text(
            0.02,
            0.985 - 0.36 / fig.get_figheight(),
            "Cada fila es la letra que está adivinando la siguiente; cada columna, una letra que "
            "pudo mirar. Más oscuro, más la miró (de cada 100 partes de su atención).",
            ha="left",
            va="top",
            fontsize=9.5,
            color=INK_SOFT,
        )
        top = 1 - 1.0 / fig.get_figheight()
        bottom = 0.35 / fig.get_figheight()
        fig.subplots_adjust(left=0.06, right=0.93, top=top, bottom=bottom, wspace=0.08, hspace=0.1)
        bar_ax = fig.add_axes((0.945, 0.25, 0.01, 0.5))
        bar = fig.colorbar(mesh, cax=bar_ax, ticks=ATTENTION_TICKS)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8.5, labelcolor=INK)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, facecolor=PAPER)
        plt.close(fig)
    return path


@dataclass(frozen=True)
class CurvePanel:
    """Lo que dibuja una planilla de la curva: las mediciones de un entrenamiento."""

    title: str
    history: list  # las mediciones (EvalPoint), con la nota del estudio y la del simulacro
    bigram_loss: float  # la vara de la etapa 1, como línea de referencia
    best_step: int  # el paso del modelo guardado (la mejor nota en el simulacro)
    batch_size: int = 64  # cuántos pedazos corrige cada paso (para el eje)


def plot_training_curves(panels: list[CurvePanel], path: Path) -> Path:
    """Dibuja cómo bajó la sorpresa en el estudio y en el simulacro, una planilla por libro.

    Las dos curvas se miden igual (en modo examen, con pedazos del mismo largo), así que se pueden
    comparar: si el estudio sigue bajando y el simulacro se frena o sube, el modelo está
    memorizando. El bigrama contado queda como una línea punteada de referencia y el modelo
    guardado (el mejor en el simulacro) como un punto rojo. El tramo de arriba (el modelo recién
    nacido, que se sorprende como el azar) queda fuera del dibujo para que se vea el final.
    """
    for panel in panels:
        if not panel.history:
            raise ValueError(f'"{panel.title}" no tiene mediciones: no hay curva para dibujar')
    style = {
        "font.family": FONT_FAMILY,
        "text.color": INK,
        "axes.edgecolor": INK_SOFT,
        "axes.labelcolor": INK_SOFT,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            1, len(panels), figsize=(6.6 * len(panels) + 0.6, 5.6), facecolor=PAPER, squeeze=False
        )
        for ax, panel in zip(axes[0], panels, strict=True):
            _draw_curve(ax, panel)
        fig.suptitle(
            "Cómo aprende el GPT de fábrica", x=0.03, y=0.975, ha="left", fontsize=17, color=INK
        )
        fig.text(
            0.03,
            0.905,
            "La sorpresa ante la letra que vino de verdad (más abajo, mejor), en el estudio (texto "
            "con el que se corrige) y en el simulacro (texto que nunca vio).\nSi el estudio sigue "
            "bajando y el simulacro se frena o sube, está aprendiendo el libro de memoria.",
            ha="left",
            va="top",
            fontsize=9.5,
            color=INK_SOFT,
            linespacing=1.5,
        )
        fig.subplots_adjust(left=0.07, right=0.86, top=0.73, bottom=0.11, wspace=0.42)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, facecolor=PAPER)
        plt.close(fig)
    return path


def _comma(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def _thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _draw_curve(ax, panel: CurvePanel) -> None:
    """Una planilla: estudio y simulacro por paso, el bigrama y el mejor modelo."""
    points = panel.history
    steps = [p.step for p in points]
    val = [p.val.loss for p in points]
    study = [p.study.loss if p.study is not None else float("nan") for p in points]
    lowest = min(val + [s for s in study if not math.isnan(s)])
    top = max(panel.bigram_loss * 1.3, panel.bigram_loss + 0.6)
    bottom = max(0.0, lowest - 0.25)
    ax.set_facecolor(PAPER)
    ax.set_ylim(bottom, top)
    ax.set_xlim(0, steps[-1] * 1.02 if steps[-1] else 1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_SOFT)
    ax.grid(axis="y", color=INK_RAMP[0], alpha=0.35, linewidth=0.6)
    ax.tick_params(length=0, labelsize=9.5, pad=4)
    ax.xaxis.set_major_formatter(lambda x, _: _thousands(int(x)))
    ax.yaxis.set_major_locator(MultipleLocator(0.5 if top - bottom > 1.5 else 0.25))
    ax.yaxis.set_major_formatter(lambda y, _: _comma(y).rstrip("0").rstrip(","))
    ax.set_xlabel(
        f"paso (cada paso corrige una tanda de {panel.batch_size} pedazos)",
        fontsize=9.5,
        labelpad=6,
    )
    ax.set_ylabel("sorpresa", fontsize=9.5, labelpad=6)

    # El bigrama: la vara de la etapa 1, punteada y en tinta aguada (es contexto, no una serie).
    ax.axhline(panel.bigram_loss, color=INK_SOFT, linewidth=1.2, linestyle=(0, (2, 3)))
    ax.annotate(
        f"bigrama contado (etapa 1): {_comma(panel.bigram_loss)}",
        (1, panel.bigram_loss),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 4),
        textcoords="offset points",
        fontsize=8.5,
        color=INK_SOFT,
        ha="right",
        va="bottom",
    )
    ax.annotate(
        f"↑ recién nacido: {_comma(val[0])} (fuera del dibujo)",
        (0.07, 0.985),
        xycoords="axes fraction",
        fontsize=8.5,
        color=INK_SOFT,
        va="top",
    )
    ax.plot(steps, study, color=OCHRE, linewidth=2, solid_capstyle="round")
    ax.plot(steps, val, color=LAPIS, linewidth=2, solid_capstyle="round")

    # Nombres al final de cada línea, en tinta (el color lo lleva la línea), separados si se pisan.
    ends = sorted([(val[-1], "simulacro"), (study[-1], "estudio")])
    gap = (top - bottom) * 0.07
    if ends[1][0] - ends[0][0] < gap:
        middle = (ends[0][0] + ends[1][0]) / 2
        ends = [(middle - gap / 2, ends[0][1]), (middle + gap / 2, ends[1][1])]
    final = {"simulacro": val[-1], "estudio": study[-1]}
    for y, name in ends:
        ax.annotate(
            f"{name} {_comma(final[name])}",
            (1, y),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=9.5,
            color=INK,
            va="center",
            annotation_clip=False,
        )

    # El modelo guardado: el mejor del simulacro, un punto rojo con un anillo de papel.
    best = next((p for p in points if p.step == panel.best_step), None)
    if best is not None:
        ax.plot(
            best.step,
            best.val.loss,
            "o",
            markersize=8,
            color=ACCENT,
            markeredgecolor=PAPER,
            markeredgewidth=2,
            zorder=4,
        )
        ax.annotate(
            f"el guardado: paso {_thousands(best.step)}",
            (best.step, best.val.loss),
            xytext=(0, 12),
            textcoords="offset points",
            fontsize=8.5,
            color=INK,
            ha="right" if best.step > steps[-1] * 0.6 else "left",
            va="bottom",
        )
    ax.set_title(panel.title, loc="left", fontsize=12.5, color=INK, pad=10)


def _letter_name(letter: str) -> str:
    """Cómo se ve una letra en un gráfico: el espacio y el salto de línea, con un signo."""
    return {" ": SPACE_SIGN, "\n": NEWLINE_SIGN}.get(letter, letter)


def temperature_rows(
    chances_by_panel: list[torch.Tensor], vocab: Vocab, letters: int = 8
) -> list[tuple[str, list[float]]]:
    """Las filas del gráfico de la temperatura: las mismas letras en todas las planillas.

    Elige las `letters` letras con más chance en promedio (así ninguna planilla manda) y junta
    todas las demás en una última fila, "otras N": la que crece cuando el dado se calienta.
    Devuelve, por fila, el nombre de la letra y su chance en cada planilla (de 0 a 1).
    """
    stacked = torch.stack([c.float() for c in chances_by_panel])  # (planillas, V)
    order = stacked.mean(dim=0).argsort(descending=True).tolist()
    top, rest = order[:letters], order[letters:]
    rows = [(_letter_name(vocab.chars[i]), stacked[:, i].tolist()) for i in top]
    if rest:
        rows.append((f"otras {len(rest)}", stacked[:, rest].sum(dim=1).tolist()))
    return rows


def _percent(value: float) -> str:
    if value == 0:
        return "0"
    return "<1 %" if value < 0.01 else f"{round(value * 100)} %"


def plot_temperature_bars(
    context: str,
    panels: list[tuple[str, torch.Tensor]],
    vocab: Vocab,
    path: Path,
    letters: int = 8,
) -> Path:
    """Dibuja las chances de la próxima letra después de `context`, una planilla por temperatura.

    Cada planilla recibe un título ("0,5: prudente") y las chances de cada letra del vocabulario,
    ya cargadas con su temperatura (`sampling.letter_chances`). Las letras son las mismas en
    todas, en el mismo orden, así se ve cómo cambia cada barra.
    """
    if not panels:
        raise ValueError("hace falta al menos una planilla para dibujar")
    for title, chances in panels:
        if chances.shape != (vocab.size,):
            raise ValueError(
                f'"{title}": hay {chances.numel()} chances para {vocab.size} letras del vocabulario'
            )
    rows = temperature_rows([chances for _, chances in panels], vocab, letters)
    names = [name for name, _ in rows]
    widest = max(max(values) for _, values in rows)  # la misma escala en todas las planillas
    style = {"font.family": FONT_FAMILY, "text.color": INK}
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(3.3 * len(panels) + 0.9, 0.42 * len(rows) + 2.6),
            facecolor=PAPER,
            squeeze=False,
        )
        for col, (ax, (title, _)) in enumerate(zip(axes[0], panels, strict=True)):
            values = [row[1][col] for row in rows]
            colors = [INK_RAMP[3]] * len(values)
            if len(rows) > letters:
                colors[-1] = INK_RAMP[0]  # "las otras": contexto, más clara
            ypos = range(len(rows))
            ax.barh(ypos, values, color=colors, height=0.68)
            ax.set_facecolor(PAPER)
            ax.set_xlim(0, widest * 1.3)
            ax.set_ylim(len(rows) - 0.4, -0.6)
            ax.set_yticks(list(ypos))
            ax.set_yticklabels(names if col == 0 else [""] * len(names), fontsize=13)
            if col == 0 and len(rows) > letters:
                ax.get_yticklabels()[-1].set_fontsize(9.5)  # "otras 83": más chica, es el resto
                ax.get_yticklabels()[-1].set_color(INK_SOFT)
            ax.set_xticks([])
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color(INK_SOFT)
            ax.tick_params(length=0, pad=6)
            for y, value in zip(ypos, values, strict=True):
                ax.text(
                    value + widest * 0.03,
                    y,
                    _percent(value),
                    va="center",
                    fontsize=9.5,
                    color=INK_SOFT,
                )
            ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=8)
        shown = context[-40:].replace("\n", " / ")
        fig.suptitle(
            "La temperatura carga el dado", x=0.03, y=0.98, ha="left", fontsize=16, color=INK
        )
        fig.text(
            0.03,
            0.98 - 0.5 / fig.get_figheight(),
            f"¿Qué letra sigue a «…{shown}»? Las mismas apuestas del modelo, con el dado más o "
            "menos cargado:\nfrío, casi siempre la favorita; caliente, las chances se emparejan y "
            "pueden salir letras que no van.",
            ha="left",
            va="top",
            fontsize=9.5,
            color=INK_SOFT,
            linespacing=1.5,
        )
        top = 1 - 1.4 / fig.get_figheight()
        fig.subplots_adjust(left=0.08, right=0.98, top=top, bottom=0.04, wspace=0.18)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, facecolor=PAPER)
        plt.close(fig)
    return path
