"""Los colores y la letra de los gráficos: "el copista aprendiz".

Papel claro y tinta oscura, como la página de un libro viejo. La rampa de tinta va del papel al
negro en un solo tono sepia (más oscuro = más veces), y el rojo es el de las mayúsculas pintadas
a mano en los manuscritos: se usa poco, solo para marcar lo que hay que mirar.

La rampa está validada con el script del skill dataviz (un solo tono, oscurece siempre, saltos
visibles entre pasos y el paso más claro se distingue del papel), y la tinta tiene contraste 14:1
sobre el papel.
"""

from matplotlib.colors import Colormap, LinearSegmentedColormap

PAPER = "#f5efe3"  # el papel
INK = "#2a1d13"  # la tinta: texto principal
INK_SOFT = "#6b5a48"  # la tinta aguada: texto secundario (5,8:1 sobre el papel)
ACCENT = "#a8322a"  # el rojo de las mayúsculas pintadas: solo para marcar
INK_RAMP = ("#c2a37a", "#9a774f", "#715336", "#4a3524", INK)  # del más claro al más oscuro
# Dos líneas que se comparan (la curva de entrenamiento): el azul de lapislázuli y el ocre de los
# manuscritos. Validados con el script de dataviz sobre el papel: los dos con color de verdad, se
# distinguen también con daltonismo (ΔE 21) y tienen contraste 3:1 con el papel.
LAPIS = "#1f6aa8"  # el simulacro: la que importa
OCHRE = "#a8742a"  # el estudio

FONT_FAMILY = "DejaVu Serif"  # provisoria: la definitiva llega con las maquetas de la etapa 5


def ink_map() -> Colormap:
    """La rampa de tinta: del papel (nada) a la tinta (mucho), en un solo tono."""
    return LinearSegmentedColormap.from_list("tinta", [PAPER, *INK_RAMP])
