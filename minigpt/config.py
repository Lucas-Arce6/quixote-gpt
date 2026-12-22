"""Todas las perillas del Proyecto 4 en un solo lugar.

Cada programa arranca de sus perillas de fábrica y se le pueden tocar desde la línea de comandos,
como en los otros proyectos:

    python proyectos/p04_minigpt/bigram_demo.py --set lr=0.02 --set smoothing=0.1

Hay una caja de perillas por tema: `TrainConfig` (cómo se entrena: pasos, tanda, velocidad de
aprendizaje), `BigramConfig` (lo propio del bigrama) y `GPTConfig` (la forma del mini-GPT).
`WriteConfig` y `LensConfig` son las de escribir (`write.py`) y las de la lupa (`lens.py`).
`split_overrides` reparte cada `campo=valor` a la caja que lo tiene.

`block_size` (cuántas letras tiene cada pedazo) vive en la caja del modelo y no en la del
entrenamiento: para el GPT es su memoria, lo más lejos que puede mirar atrás, y las tandas tienen
que ser de ese mismo largo. Si estuviera en dos cajas, `--set` cambiaría una sola.
"""

from dataclasses import dataclass, fields, replace

DEVICES = ("auto", "cpu", "cuda")
SCHEDULES = ("constant", "cosine")
PRECISIONS = ("fp32", "fp16")
LENS_TEMPERATURES = (0.1, 2.0)  # los topes de la perilla de temperatura en la lupa


@dataclass(frozen=True)
class TrainConfig:
    """Cómo se entrena un modelo que adivina la próxima letra.

    De fábrica, el lazo de las etapas 1 y 2: `lr` fijo, fp32 y sin recorte. La receta del GPT de
    fábrica (calentamiento, bajada, fp16, recorte) está en `train_gpt.py` (`FACTORY_TRAINING`).
    """

    steps: int = 5000  # cuántas tandas se corrigen
    batch_size: int = 64  # cuántos pedazos de libro por tanda
    lr: float = 1e-3  # el tamaño del paso al corregir: grande aprende rápido pero se pasa
    weight_decay: float = 0.0  # cuánto se achican los pesos en cada paso (freno a memorizar)
    eval_every: int = 250  # cada cuántos pasos se toma el simulacro
    seed: int = 0  # la semilla: misma semilla, mismas tandas
    device: str = "auto"  # "auto" (la GPU si hay), "cpu" o "cuda"
    # El calentamiento: en los primeros pasos el `lr` sube de a poco desde 0, como no salir a la
    # ruta en quinta con el motor frío. Recién nacido, el modelo da correcciones muy bruscas.
    warmup_steps: int = 0
    # "constant": el `lr` queda fijo. "cosine": después del calentamiento baja suave hasta
    # `min_lr` en el último paso (pasos largos al principio, finos al final, como estacionar).
    schedule: str = "constant"
    min_lr: float = 1e-4  # dónde termina la bajada (solo con schedule=cosine)
    # El recorte: si una corrección sale enorme (una tanda rara), se achica hasta este tamaño
    # antes de aplicarla. 0 = sin recorte.
    grad_clip: float = 0.0
    # "fp32": todas las cuentas con 32 bits. "fp16": las cuentas de cada paso con 16 bits, el
    # doble de rápido en la 2060 (solo en la GPU; en la CPU queda en fp32).
    precision: str = "fp32"

    def __post_init__(self) -> None:
        for name in ("steps", "batch_size", "eval_every"):
            _require(getattr(self, name) >= 1, name, "un entero de 1 para arriba", self)
        _require(self.lr > 0, "lr", "mayor que 0", self)
        _require(self.weight_decay >= 0, "weight_decay", "0 o más", self)
        _require(self.seed >= 0, "seed", "0 o más", self)
        _require(self.device in DEVICES, "device", " o ".join(DEVICES), self)
        _require(self.warmup_steps >= 0, "warmup_steps", "un entero de 0 para arriba", self)
        _require(self.schedule in SCHEDULES, "schedule", " o ".join(SCHEDULES), self)
        _require(self.min_lr >= 0, "min_lr", "0 o más", self)
        if self.schedule == "cosine":  # con el lr fijo, min_lr no se usa y no molesta
            _require(self.min_lr <= self.lr, "min_lr", f"como mucho lr ({self.lr})", self)
        _require(self.grad_clip >= 0, "grad_clip", "0 (sin recorte) o más", self)
        if self.precision == "bf16":
            raise ValueError(
                '"precision" no puede ser bf16: la RTX 2060 no lo tiene. Usá fp16 (o fp32).'
            )
        _require(self.precision in PRECISIONS, "precision", " o ".join(PRECISIONS), self)


@dataclass(frozen=True)
class BigramConfig:
    """Las perillas propias del bigrama (el modelo que mira solo la última letra)."""

    # Las veces de más que se cuenta cada pareja de letras, aunque nunca haya aparecido: así
    # ninguna pareja vale cero y una letra rara no deja su fila vacía (que daría NaN).
    smoothing: float = 1.0
    sample_letters: int = 300  # cuántas letras escribe al final para ver cómo suena
    temperature: float = 1.0  # menos de 1, más prudente; más de 1, más alocado
    # Cuántas letras tiene cada pedazo de las tandas. Al bigrama le da igual (mira una sola
    # letra), pero así sus tandas y su vara son iguales a las del GPT.
    block_size: int = 256

    def __post_init__(self) -> None:
        _require(self.smoothing > 0, "smoothing", "mayor que 0", self)
        _require(self.sample_letters >= 1, "sample_letters", "un entero de 1 para arriba", self)
        _require(self.temperature > 0, "temperature", "mayor que 0", self)
        _require(self.block_size >= 1, "block_size", "un entero de 1 para arriba", self)


@dataclass(frozen=True)
class GPTConfig:
    """La forma del mini-GPT. De fábrica, el "baby GPT" de nanoGPT: unos 10,8 millones de números.

    El vocabulario (cuántas letras distintas hay) no es una perilla: sale del libro.
    """

    block_size: int = 256  # la memoria: cuántas letras puede mirar para atrás (unas 45 palabras)
    n_layer: int = 6  # cuántos bloques apilados (cuántas veces se pregunta y se piensa)
    n_head: int = 6  # cuántas cabezas de atención por bloque, cada una mira por su lado
    n_embd: int = 384  # el ancho: cuántos números describen a cada letra mientras se piensa
    dropout: float = 0.2  # qué parte se tapa al azar mientras entrena (freno a memorizar)

    def __post_init__(self) -> None:
        for name in ("block_size", "n_layer", "n_head", "n_embd"):
            _require(getattr(self, name) >= 1, name, "un entero de 1 para arriba", self)
        _require(0 <= self.dropout < 1, "dropout", "de 0 a menos de 1", self)
        if self.n_embd % self.n_head:
            raise ValueError(
                f'"n_head" tiene que repartir el ancho en partes iguales: n_embd={self.n_embd} '
                f"no se divide en {self.n_head} cabezas. Probá con un n_head que divida a "
                f"{self.n_embd} (por ejemplo {_divisors_near(self.n_embd, self.n_head)})."
            )

    @property
    def head_size(self) -> int:
        """Cuántos números del ancho le tocan a cada cabeza."""
        return self.n_embd // self.n_head


@dataclass(frozen=True)
class WriteConfig:
    """Cómo escribe un modelo ya entrenado (`write.py`) y cómo se controla lo que escribe."""

    letters: int = 600  # cuántas letras escribe (unas 100 palabras)
    # Cuán cargado está el dado: menos de 1, prudente (se repite); 1, tal cual apuesta el
    # modelo; más de 1, alocado (inventa palabras). 0,8 se lee bien.
    temperature: float = 0.8
    top_k: int = 0  # sortear solo entre las k letras con más chance (0 = todas; 1 = la favorita)
    seed: int = 0  # la semilla del sorteo: la misma semilla escribe el mismo texto
    min_words: int = 4  # desde cuántas palabras seguidas un pedazo cuenta como copiado del libro
    samples: int = 5  # en el barrido, cuántos textos por fila (semillas seed, seed+1...)
    control: int = 20  # cuántos pasajes del libro de verdad forman la vara honesta
    device: str = "auto"  # "auto" (la GPU si hay), "cpu" o "cuda"

    def __post_init__(self) -> None:
        for name in ("letters", "min_words", "samples", "control"):
            _require(getattr(self, name) >= 1, name, "un entero de 1 para arriba", self)
        _require(self.temperature > 0, "temperature", "mayor que 0", self)
        _require(self.top_k >= 0, "top_k", "un entero de 0 (todas) para arriba", self)
        _require(self.seed >= 0, "seed", "0 o más", self)
        _require(self.device in DEVICES, "device", " o ".join(DEVICES), self)


@dataclass(frozen=True)
class LensConfig:
    """Las perillas de la lupa (`lens.py`, la app de la etapa 5)."""

    temperature: float = 0.8  # con cuál arranca la perilla de la página
    shown: int = 8  # cuántas candidatas se ven con su barra (las demás van juntas en una fila)
    letters: int = 240  # cuántas letras escribe cada "que siga"
    max_text: int = 4000  # el largo máximo de la hoja, en letras
    min_words: int = 4  # desde cuántas palabras seguidas un pedazo se subraya como copiado
    # Cuando el texto no entra en su memoria, cuántas letras viejas olvida de golpe. Con 1 olvida
    # de a una, como `write.py`, pero tiene que releer toda la página en cada letra (la hoja se
    # corrió y los apuntes no sirven). Olvidando de a muchas, relee una vez cada tanto.
    forget: int = 128
    # Cuántos cuadernos de apuntes guarda por modelo (unos 5 MB cada uno): lo que leyó hace poco,
    # para no releerlo. Con varias visitas a la vez conviene que haya uno para cada una.
    notebooks: int = 4
    # Cuántos "que siga" se atienden a la vez. A los demás se les contesta que prueben en un ratito:
    # con más, a cada visita le tocaría esperar varios segundos por letra.
    writers: int = 4
    device: str = "auto"  # "auto" (la GPU si hay), "cpu" o "cuda"

    def __post_init__(self) -> None:
        for name in ("shown", "letters", "max_text", "min_words", "forget", "notebooks", "writers"):
            _require(getattr(self, name) >= 1, name, "un entero de 1 para arriba", self)
        low, high = LENS_TEMPERATURES
        _require(low <= self.temperature <= high, "temperature", f"de {low} a {high}", self)
        _require(self.device in DEVICES, "device", " o ".join(DEVICES), self)


def _divisors_near(width: int, wanted: int) -> str:
    """Los divisores de `width` más cercanos a `wanted`, para sugerir un n_head que ande."""
    divisors = sorted(
        (d for d in range(1, width + 1) if width % d == 0), key=lambda d: abs(d - wanted)
    )
    return " o ".join(str(d) for d in sorted(divisors[:2]))


def _require(ok: bool, name: str, rule: str, cfg: object) -> None:
    if not ok:
        raise ValueError(f'"{name}" tiene que ser {rule}, y llegó "{getattr(cfg, name)}"')


def with_overrides[T](cfg: T, pairs: list[str]) -> T:
    """Devuelve una copia de `cfg` con algunas perillas cambiadas, a partir de textos "campo=valor".

    Convierte cada valor al tipo del campo (entero, número o texto), así "steps=20" queda como 20
    y "lr=0.1" como 0.1. Las perillas que no se nombran quedan como estaban.
    """
    types = {f.name: type(getattr(cfg, f.name)) for f in fields(cfg)}
    changes = {}
    for pair in pairs:
        name, raw = _split_pair(pair)
        if name not in types:
            raise ValueError(f'la perilla "{name}" no existe. Las que hay: {", ".join(types)}')
        try:
            changes[name] = types[name](raw)
        except ValueError:
            kind = {int: "un número entero", float: "un número"}.get(types[name], "un texto")
            raise ValueError(f'"{name}" tiene que ser {kind}, y llegó "{raw}"') from None
    return replace(cfg, **changes)


def split_overrides(pairs: list[str], *kinds: type) -> list[list[str]]:
    """Reparte los "campo=valor" entre varias cajas de perillas, según el nombre del campo.

    Devuelve una lista por caja, en el mismo orden. Una perilla que no está en ninguna da un error
    que lista todas las que hay. Dos cajas no pueden compartir una perilla (TypeError).
    """
    names = [{f.name for f in fields(kind)} for kind in kinds]
    for i, known in enumerate(names):
        for j in range(i + 1, len(kinds)):
            for name in sorted(known & names[j]):
                # Un error del programa, no de quien escribe --set: por eso no es ValueError.
                raise TypeError(
                    f'la perilla "{name}" está en {kinds[i].__name__} y en {kinds[j].__name__}: '
                    "--set cambiaría solo una y la otra quedaría vieja. Tiene que vivir en una caja."
                )
    groups: list[list[str]] = [[] for _ in kinds]
    for pair in pairs:
        name, _ = _split_pair(pair)
        home = next((i for i, known in enumerate(names) if name in known), None)
        if home is None:
            every = ", ".join(f.name for kind in kinds for f in fields(kind))
            raise ValueError(f'la perilla "{name}" no existe. Las que hay: {every}')
        groups[home].append(pair)
    return groups


def _split_pair(pair: str) -> tuple[str, str]:
    if "=" not in pair:
        raise ValueError(f'"{pair}": escribilo como campo=valor, por ejemplo lr=0.1')
    name, raw = (part.strip() for part in pair.split("=", 1))
    return name, raw
