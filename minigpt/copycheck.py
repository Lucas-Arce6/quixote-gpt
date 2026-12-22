"""¿Copia el libro? El control honesto de lo que escribe el modelo.

Un modelo que se aprendió el libro de memoria escribe muy bien... porque recita. Para no presentar
como "inventado" algo copiado, cada texto pasa por este control, que mira tres cosas:

- **Copia:** los pedazos de 4 palabras o más seguidas que están tal cual en el libro (sin contar
  mayúsculas ni signos: "Señor, dijo" es lo mismo que "señor dijo") y el más largo de todos.
- **Se repite:** las tiras de 4 palabras que ya había escrito antes en el mismo texto. Es el
  síntoma de "de la de la de la", el de la temperatura baja.
- **Inventa:** las palabras que no aparecen nunca en el libro ("hóec", "cefbel"). Es el síntoma
  de la temperatura alta.

Ojo: hasta el libro "se copia" a sí mismo. Frases como "que no se le" o "respondió don Quijote"
aparecen mil veces. Por eso estos números solo dicen algo al lado de la vara honesta: los mismos
números medidos en texto de verdad del libro que el modelo nunca vio (la pila de examen). Si el
modelo copia como el libro, escribe a su manera; si copia mucho más, recita.
"""

import re
from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import numpy as np
import torch

# Una palabra: letras (con tildes y ñ) y números seguidos. Los signos y espacios las separan.
WORD = re.compile(r"\w+")
MIN_WORDS = 4  # desde cuántas palabras seguidas un pedazo cuenta como copiado


NO_WORD = -1  # el cartelito que separa dos tramos del libro: no es ninguna palabra


@dataclass(frozen=True)
class BookIndex:
    """El libro preparado para buscar rápido, como el índice alfabético del final de un manual.

    Cada palabra distinta (en minúscula y sin signos) tiene su número, y el índice dice en qué
    lugares del libro está. Para buscar una frase no hace falta recorrer el libro: alcanza con ir
    a los lugares donde está su palabra más rara y fijarse si las de al lado coinciden.
    """

    numbers: dict[str, int]  # el número de cada palabra distinta
    words: np.ndarray  # el libro entero, palabra por palabra, en números
    places: np.ndarray  # los lugares de todas las palabras, agrupados por palabra
    first: np.ndarray  # dónde arranca en `places` el grupo de cada palabra

    @classmethod
    def from_text(cls, text: str) -> "BookIndex":
        return cls.from_texts([text])

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "BookIndex":
        """El índice de varios tramos del libro, sin pegarlos entre sí.

        Entre tramo y tramo va un cartelito que no es ninguna palabra: ninguna búsqueda lo cruza.
        """
        numbers: dict[str, int] = {}
        row: list[int] = []
        for text in texts:
            row += [numbers.setdefault(word.lower(), len(numbers)) for word in WORD.findall(text)]
            row.append(NO_WORD)
        words = np.array(row, dtype=np.int32)
        # Los lugares ordenados por palabra: primero todos los de la 0, después los de la 1...
        places = np.argsort(words, kind="stable")
        first = np.searchsorted(words[places], np.arange(len(numbers) + 1))
        return cls(numbers=numbers, words=words, places=places, first=first)

    @property
    def vocabulary(self) -> AbstractSet[str]:
        """Todas las palabras distintas del libro."""
        return self.numbers.keys()

    def has(self, words: Sequence[str]) -> bool:
        """¿Están estas palabras, seguidas y en este orden, en algún lugar del libro?"""
        return not words or len(self.places_of(words)) > 0

    def places_of(self, words: Sequence[str]) -> np.ndarray:
        """En qué lugares del libro arrancan estas palabras, seguidas y en este orden."""
        nowhere = self.places[:0]
        wanted = [self.numbers.get(word.lower()) for word in words]
        if None in wanted:
            return nowhere  # hay una palabra que el libro no usa nunca
        # La más rara es la que deja menos lugares para revisar.
        rare = min(range(len(wanted)), key=lambda i: self._count(wanted[i]))
        starts = self.places[self.first[wanted[rare]] : self.first[wanted[rare] + 1]] - rare
        starts = starts[(starts >= 0) & (starts + len(wanted) <= len(self.words))]
        # De la última a la primera: `check` ya sabe que las de antes están, la nueva es la última.
        for i in reversed(range(len(wanted))):
            if not len(starts):
                break
            starts = starts[self.words[starts + i] == wanted[i]]
        return starts

    def followed_by(self, starts: np.ndarray, length: int, word: str) -> np.ndarray:
        """De esos lugares, en cuáles la tira de `length` palabras sigue con `word`."""
        number = self.numbers.get(word.lower())
        if number is None:
            return starts[:0]
        starts = starts[starts + length < len(self.words)]
        return starts[self.words[starts + length] == number]

    def _count(self, number: int) -> int:
        """Cuántas veces está una palabra en el libro."""
        return int(self.first[number + 1] - self.first[number])


@dataclass(frozen=True)
class Piece:
    """Un pedazo del texto que está tal cual en el libro."""

    start: int  # dónde empieza en el texto (en letras)
    end: int  # dónde termina (la letra de después)
    words: int  # cuántas palabras tiene
    text: str  # el pedazo, como está escrito en el texto


@dataclass(frozen=True)
class CopyReport:
    """Lo que encontró el control en un texto."""

    words: int  # cuántas palabras se juzgaron
    pieces: tuple[Piece, ...]  # los pedazos copiados (de `min_words` palabras o más)
    longest: Piece | None  # el pedazo más largo que está en el libro (aunque sea corto)
    copied: float  # de 0 a 1: la parte de las palabras que cae en algún pedazo copiado
    repeated: float  # de 0 a 1: la parte que cae en tiras que ya había escrito antes
    invented: float  # de 0 a 1: la parte de las palabras que no están en el libro
    invented_words: tuple[str, ...]  # las inventadas, una vez cada una, en orden
    min_words: int

    @property
    def longest_words(self) -> int:
        return self.longest.words if self.longest is not None else 0


def check(
    text: str,
    index: BookIndex,
    *,
    min_words: int = MIN_WORDS,
    partial_head: bool = False,
    partial_tail: bool = False,
) -> CopyReport:
    """Pasa un texto por el control: qué copió del libro, qué repitió y qué inventó.

    `partial_head` y `partial_tail` avisan que el texto puede estar cortado en la mitad de una
    palabra (al principio o al final): esa palabra a medias no se juzga, ni como copiada ni como
    inventada. Por ejemplo, las 600 letras que escribe el modelo terminan donde terminan.
    """
    if min_words < 1:
        raise ValueError(f'"min_words" tiene que ser un entero de 1 para arriba: "{min_words}"')
    found = list(WORD.finditer(text))
    if found and partial_head and found[0].start() == 0:
        found = found[1:]
    if found and partial_tail and found[-1].end() == len(text):
        found = found[:-1]
    words = [match.group().lower() for match in found]
    n = len(words)

    def piece(i: int, j: int) -> Piece:
        start, end = found[i].start(), found[j - 1].end()
        return Piece(start=start, end=end, words=j - i, text=text[start:end])

    # Para cada palabra, hasta dónde llega la tira más larga que arranca en ella y está en el
    # libro. Si la tira que arranca en la palabra 3 llega hasta la 9, la que arranca en la 4
    # llega por lo menos hasta la 9 también (es un pedazo de la anterior): por eso `end` nunca
    # vuelve atrás y alcanza con una búsqueda por palabra. Para estirar la tira no se busca de
    # nuevo: se mira, en los lugares donde ya estaba, si la palabra que sigue es la misma.
    pieces: list[Piece] = []
    longest: Piece | None = None
    copied = [False] * n
    end = 0
    for i in range(n):
        end = max(end, i)
        before = end
        places = index.places_of(words[i : end + 1]) if end < n else ()
        while len(places):
            end += 1
            places = index.followed_by(places, end - i, words[end]) if end < n else ()
        if end > i and (longest is None or end - i > longest.words):
            longest = piece(i, end)
        # Una tira nueva (no es la cola de la anterior) y bastante larga: un pedazo copiado.
        if end - i >= min_words and end > before:
            pieces.append(piece(i, end))
            for k in range(i, end):
                copied[k] = True

    # Lo que se repite: cada tira de `min_words` palabras que ya había aparecido antes en el texto.
    repeated = [False] * n
    seen: set[tuple[str, ...]] = set()
    for i in range(n - min_words + 1):
        run = tuple(words[i : i + min_words])
        if run in seen:
            for k in range(i, i + min_words):
                repeated[k] = True
        seen.add(run)

    invented = [match.group() for match, word in zip(found, words) if word not in index.vocabulary]
    return CopyReport(
        words=n,
        pieces=tuple(pieces),
        longest=longest,
        copied=sum(copied) / n if n else 0.0,
        repeated=sum(repeated) / n if n else 0.0,
        invented=len(invented) / n if n else 0.0,
        invented_words=tuple(dict.fromkeys(invented)),
        min_words=min_words,
    )


def mark(text: str, report: CopyReport, opening: str = "[", closing: str = "]") -> str:
    """El texto con los pedazos copiados entre corchetes (los que se pisan, en uno solo).

    Los Quijotes limpios no tienen corchetes: lo que aparece entre corchetes es siempre la marca.
    """
    spans: list[list[int]] = []
    for piece in report.pieces:  # vienen ordenados por dónde empiezan
        if spans and piece.start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], piece.end)
        else:
            spans.append([piece.start, piece.end])
    out, last = [], 0
    for start, end in spans:
        out += [text[last:start], opening, text[start:end], closing]
        last = end
    out.append(text[last:])
    return "".join(out)


def passages(stretches: str | Sequence[str], count: int, letters: int) -> list[str]:
    """`count` pasajes de `letters` letras, repartidos parejo entre los tramos del texto.

    Es la vara honesta: pedazos de texto de verdad, del mismo largo que lo que escribe el modelo.
    Cada pasaje sale de un solo tramo (nunca cruza de uno al siguiente). A cada tramo le tocan
    los pasajes parejo (los primeros, uno más si no se reparte justo), repartidos del principio
    al final del tramo; un tramo más corto que `letters` da un solo pasaje, entero.
    """
    if count < 1:
        raise ValueError(f'"count" tiene que ser un entero de 1 para arriba: "{count}"')
    texts = [stretches] if isinstance(stretches, str) else [t for t in stretches if t]
    out = []
    for i, text in enumerate(texts):
        share = count // len(texts) + (i < count % len(texts))
        if share == 0:
            continue
        if letters >= len(text):
            out.append(text)
            continue
        starts = torch.linspace(0, len(text) - letters, share).long().tolist()
        out += [text[start : start + letters] for start in starts]
    return out


@dataclass(frozen=True)
class CopySummary:
    """El promedio del control en varios textos (cada uno pesa lo mismo)."""

    texts: int
    copied: float
    repeated: float
    invented: float
    longest_mean: float  # el pedazo más largo, en promedio
    longest_max: int  # el pedazo más largo de todos


def summarize(reports: Sequence[CopyReport]) -> CopySummary:
    if not reports:
        raise ValueError("hace falta al menos un texto para sacar un promedio")
    count = len(reports)
    return CopySummary(
        texts=count,
        copied=sum(r.copied for r in reports) / count,
        repeated=sum(r.repeated for r in reports) / count,
        invented=sum(r.invented for r in reports) / count,
        longest_mean=sum(r.longest_words for r in reports) / count,
        longest_max=max(r.longest_words for r in reports),
    )
