"""El mini-GPT, pieza por pieza.

El bigrama de la etapa 1 adivina la próxima letra mirando solo la última. El GPT mira todas las
anteriores (hasta `block_size`), y la pieza que lo deja mirar atrás es la **atención**:

- **Una cabeza** (`causal_attention`): cada letra hace una *pregunta* ("¿qué me sirve para
  adivinar la que sigue?"), cada letra anterior muestra una *etiqueta* ("yo soy un espacio", "yo
  soy la q") y un *contenido* (lo que aporta si la eligen). Cuanto más se parecen la pregunta y
  la etiqueta, más contenido toma de esa letra. Y nunca mira las letras que todavía no se
  escribieron.
- **Varias cabezas** (`MultiHeadAttention`): varias atenciones a la vez, cada una con sus
  propias preguntas. Una puede aprender a mirar la letra anterior, otra el comienzo de la
  palabra, otra quién habla.
- **Pensar solo** (`FeedForward`): después de mirar a las demás, cada letra piensa por su
  cuenta con lo que juntó, con una red como la del Proyecto 2.
- **El bloque** (`Block`): mirar y después pensar, con atajos y normalización.
- **El GPT** (`GPT`): la ficha de cada letra y de su lugar, varios bloques apilados y la salida
  que da las barras de la próxima letra.

Cumple el mismo trato que todos los modelos del proyecto (ver `metrics.py`): recibe pedazos
`(B, T)` y devuelve cuánto apuesta a cada letra en cada posición `(B, T, V)`. Con
`return_attention=True` devuelve además a dónde miró cada cabeza de cada bloque: es lo que dibuja
el mapa de atención y lo que muestra la lupa.

Para escribir rápido hay una pieza más, **los apuntes** (`Memory`, lo que en los papers se llama
*KV cache*): las etiquetas y los contenidos de las letras ya leídas quedan anotados, y cada letra
nueva se piensa sola, mirando los apuntes, en vez de releer toda la página. Las apuestas son las
mismas.
"""

import torch
from torch import nn

from minigpt.config import GPTConfig


class Notes:
    """Los apuntes de un bloque: la etiqueta y el contenido de cada letra que ya leyó.

    El cuaderno se compra entero de entrada (`block_size` renglones) y se va llenando: agrandarlo
    con cada letra sería copiar todo de nuevo cada vez.
    """

    def __init__(self, block_size: int) -> None:
        self.block_size = block_size
        self.length = 0  # cuántas letras hay anotadas
        self._key = self._value = torch.empty(0)

    def add(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Anota las letras nuevas `(B, cabezas, T, tamaño)` y devuelve todas las anotadas."""
        if self.length == 0:
            batch, heads, _, size = key.shape
            self._key = key.new_empty(batch, heads, self.block_size, size)
            self._value = value.new_empty(batch, heads, self.block_size, size)
        end = self.length + key.shape[-2]
        self._key[:, :, self.length : end] = key
        self._value[:, :, self.length : end] = value
        self.length = end
        return self._key[:, :, :end], self._value[:, :, :end]

    def copy_start(self, other: "Notes", length: int) -> None:
        """Arranca con una copia de los primeros `length` renglones de otro cuaderno."""
        self._key, self._value = torch.empty_like(other._key), torch.empty_like(other._value)
        self._key[:, :, :length] = other._key[:, :, :length]
        self._value[:, :, :length] = other._value[:, :, :length]
        self.length = length


class Memory:
    """Los apuntes de todos los bloques (*KV cache*), para pensar solo las letras nuevas.

    Es un copista que, para escribir la letra 200, mira sus apuntes de las 199 anteriores en vez
    de releer la hoja desde el principio. Sirve mientras no cambie nada de lo anotado: cada letra
    tiene su lugar (la primera, la segunda...), así que si la hoja se corre hay que empezar un
    cuaderno nuevo.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        self.blocks = [Notes(cfg.block_size) for _ in range(cfg.n_layer)]

    @property
    def length(self) -> int:
        """Cuántas letras ya leyó."""
        return self.blocks[0].length

    def copy_start(self, other: "Memory", length: int) -> None:
        """Arranca con una copia de lo que otro cuaderno tiene de las primeras `length` letras."""
        for mine, theirs in zip(self.blocks, other.blocks):
            mine.copy_start(theirs, length)


def causal_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Una cabeza de atención: cada letra toma algo del contenido de las letras anteriores.

    Recibe, para cada letra, su pregunta, su etiqueta y su contenido: `(..., T, tamaño)` (las
    dimensiones de adelante pueden ser la tanda y las cabezas: la cuenta es la misma). Devuelve lo
    que juntó cada letra `(..., T, tamaño)` y cuánto miró a cada una `(..., T, T)`: en cada fila,
    la letra que pregunta; en cada columna, la que miró. Cada fila suma 1.

    Con apuntes (`Memory`) hay menos preguntas que etiquetas: preguntan solo las letras nuevas, que
    son las últimas, y miran todas las anotadas.
    """
    asking, looked_at, size = query.shape[-2], key.shape[-2], query.shape[-1]
    # Cuánto se parece cada pregunta a cada etiqueta: un número por pareja de letras. Se achica
    # según el tamaño para que, con cabezas más anchas, las comparaciones no se disparen y la
    # atención no quede toda en una sola letra desde el arranque.
    scores = query @ key.transpose(-2, -1) / size**0.5  # (..., T, T)
    # Nunca mirar el futuro: las casillas arriba de la diagonal (letras que todavía no se
    # escribieron) valen "menos infinito", y al pasar a proporciones quedan en 0.
    past = torch.ones(asking, looked_at, dtype=torch.bool, device=query.device)
    past = past.tril(looked_at - asking)
    scores = scores.masked_fill(~past, float("-inf"))
    weights = torch.softmax(scores, dim=-1)  # cada fila reparte 1 entre las letras que ve
    return weights @ value, weights  # cada letra se lleva una mezcla de los contenidos


class MultiHeadAttention(nn.Module):
    """Varias cabezas de atención en paralelo. Cada una mira por su lado y después se juntan.

    El ancho se reparte en partes iguales: con 384 de ancho y 6 cabezas, cada cabeza pregunta,
    etiqueta y aporta con 64 números. Todas las cabezas se calculan de una vez (es exactamente lo
    mismo que hacerlas una por una, ver los tests, pero en la GPU es 1,5 veces más rápido).
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        # Tres traductores: de lo que sabe cada letra a su pregunta, su etiqueta y su contenido.
        self.query = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.key = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.value = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)  # junta lo que trajo cada cabeza

    def forward(
        self, x: torch.Tensor, notes: Notes | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, T, ancho)` → lo que trajo la atención `(B, T, ancho)` y sus pesos `(B, cabezas, T, T)`.

        Con `notes`, `x` son solo las letras nuevas: se anotan y miran también a las de antes.
        """
        batch, length, width = x.shape

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            # (B, T, ancho) → (B, cabezas, T, ancho de cada cabeza): cada cabeza, su parte.
            return t.view(batch, length, self.n_head, width // self.n_head).transpose(1, 2)

        query = split_heads(self.query(x))
        key = split_heads(self.key(x))
        value = split_heads(self.value(x))
        if notes is not None:
            key, value = notes.add(key, value)
        out, weights = causal_attention(query, key, value)
        # Las cabezas otra vez una al lado de la otra: (B, T, ancho).
        out = out.transpose(1, 2).reshape(batch, length, width)
        return self.proj(out), weights


class FeedForward(nn.Module):
    """Pensar solo: cada letra pasa lo que juntó por una red como la del Proyecto 2.

    Una capa ancha (cuatro veces el ancho) con ReLU, la misma neurona del P2, y otra que vuelve al
    ancho. Acá las letras no se miran entre ellas: cada una piensa por su cuenta.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Un bloque: mirar a las demás letras (atención) y después pensar solo.

    Dos detalles que hacen que muchos bloques apilados aprendan bien:
    - **Atajos:** cada pieza no reemplaza lo que sabía la letra, le *suma* lo nuevo (`x + ...`).
      Como tomar apuntes en el margen en vez de reescribir la página: lo de antes sigue ahí.
    - **Normalización** (`LayerNorm`): antes de cada pieza, los números de cada letra se llevan a
      una escala pareja, para que ninguno se dispare de bloque en bloque.
    """

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(cfg.n_embd)
        self.attention = MultiHeadAttention(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.norm_thinking = nn.LayerNorm(cfg.n_embd)
        self.thinking = FeedForward(cfg)

    def forward(
        self, x: torch.Tensor, notes: Notes | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        looked, weights = self.attention(self.norm_attention(x), notes)
        x = x + self.drop(looked)  # atajo: lo que sabía, más lo que trajo de las otras letras
        x = x + self.thinking(self.norm_thinking(x))  # atajo: más lo que pensó solo
        return x, weights


class GPT(nn.Module):
    """El mini-GPT: adivina la próxima letra mirando hasta `block_size` letras para atrás."""

    def __init__(self, vocab_size: int, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # La ficha de cada letra: `n_embd` números que el modelo aprende ("la e es una vocal...").
        self.letter_embedding = nn.Embedding(vocab_size, cfg.n_embd)
        # La ficha de cada lugar: sin ella, "amor" y "roma" serían iguales para la atención.
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm_out = nn.LayerNorm(cfg.n_embd)
        self.out = nn.Linear(cfg.n_embd, vocab_size)  # las barras: cuánto apuesta a cada letra
        self.apply(_small_start)

    @property
    def block_size(self) -> int:
        """La memoria: cuántas letras puede mirar para atrás."""
        return self.cfg.block_size

    def forward(
        self, idx: torch.Tensor, return_attention: bool = False, memory: Memory | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Pedazos `(B, T)` → cuánto apuesta a cada letra en cada posición `(B, T, V)`.

        Con `return_attention=True` devuelve también a dónde miró cada cabeza de cada bloque:
        `(B, bloques, cabezas, T, T)`.

        Con `memory` (para escribir), `idx` son solo las letras nuevas, las que siguen a las que ya
        están en los apuntes: quedan anotadas para la próxima.
        """
        read = 0 if memory is None else memory.length
        length = read + idx.shape[1]
        if length > self.cfg.block_size:
            raise ValueError(
                f"el pedazo tiene {length} letras y el modelo mira como mucho {self.cfg.block_size} "
                "para atrás (block_size): cortalo, o usá un modelo con más memoria"
            )
        places = torch.arange(read, length, device=idx.device)
        x = self.drop(self.letter_embedding(idx) + self.position_embedding(places))
        maps = []
        for i, block in enumerate(self.blocks):
            x, weights = block(x, None if memory is None else memory.blocks[i])
            if return_attention:
                maps.append(weights)
        logits = self.out(self.norm_out(x))
        if return_attention:
            return logits, torch.stack(maps, dim=1)
        return logits


def _small_start(module: nn.Module) -> None:
    """Números iniciales chicos: recién nacido, el GPT apuesta casi parejo.

    Así arranca sorprendiéndose como el azar (4,5 con unas 90 letras), igual que el bigrama que
    aprende, y desde ahí baja. Es el sorteo de GPT-2 (desvío 0,02), sin su ajuste extra para
    modelos muy profundos (achicar más las salidas de cada bloque): con 6 bloques no hace falta.
    """
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    """Cuántos números aprende el modelo."""
    return sum(p.numel() for p in model.parameters())
