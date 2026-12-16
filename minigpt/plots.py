"""Los gráficos del Proyecto 4.

`plot_bigram_tables` dibuja la planilla del bigrama: para cada letra (fila), cuántas veces de cada
100 vino después cada una de las otras (columna). Se lee como una tabla de doble entrada: la fila
de la "q" tiene una sola casilla oscura, la de la "u".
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
