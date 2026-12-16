"""Los gráficos del Proyecto 4.

`plot_bigram_tables` dibuja la planilla del bigrama: para cada letra (fila), cuántas veces de cada
100 vino después cada una de las otras (columna). Se lee como una tabla de doble entrada: la fila
de la "q" tiene una sola casilla oscura, la de la "u".

`plot_attention_maps` dibuja a dónde mira cada cabeza de atención en una frase: para cada letra
(fila), cuánto miró a cada una de las anteriores (columna). El triángulo de arriba queda en blanco:
es el futuro, y la atención nunca lo mira.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: los gráficos se guardan como imagen

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle

from minigpt.text import Vocab
from minigpt.theme import ACCENT, FONT_FAMILY, INK, INK_SOFT, PAPER, ink_map

# Las letras que se muestran: el espacio y las minúsculas, en el orden del abecedario. Las
# mayúsculas, los signos y las tildes también están en la planilla, pero no entran en el dibujo.
PLOT_LETTERS = " abcdefghijklmnñopqrstuvwxyz"
SPACE_SIGN = "␣"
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
