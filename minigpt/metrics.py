"""La vara: con qué se mide a cualquier modelo que adivina la próxima letra.

Dos números, como el profe que corrige un dictado al revés (le dicta el principio y el alumno
tiene que adivinar cómo sigue):

- **De cada 100 letras, cuántas adivina a la primera** (`accuracy`): fácil de entender, pero
  injusto con el que duda bien. Si después de "Sanch" pone 90 % a la "o", y la que vino era otra,
  cuenta igual que si hubiera dicho cualquier cosa.
- **La sorpresa** (`loss`): cuánto se sorprendió con la letra que vino de verdad. Si le había dado
  mucha chance, poca sorpresa; si le había dado casi nada, mucha. Es la que el modelo usa para
  corregirse, y la que mejor separa a un modelo bueno de uno muy bueno.

Todos los modelos, del bigrama al GPT, cumplen el mismo trato: reciben pedazos de libro `(B, T)`
y devuelven, para cada posición, cuánto apuestan a cada letra `(B, T, V)`. Por eso esta misma
vara sirve para todos.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Score:
    """La nota de un modelo en una pila del libro."""

    accuracy: float  # de 0 a 1: la parte de las letras que adivinó a la primera
    loss: float  # la sorpresa promedio (0 = nunca se sorprende)
    letters: int  # cuántas letras se adivinaron

    @property
    def per_100(self) -> int:
        """De cada 100 letras, cuántas adivina a la primera."""
        return round(self.accuracy * 100)


def uniform_score(vocab_size: int, letters: int) -> Score:
    """La nota de adivinar al azar, calculada (no sorteada): la vara más baja de todas.

    Con V letras posibles acierta 1 de cada V, y su sorpresa es la de alguien que reparte las
    fichas parejo entre todas.
    """
    return Score(accuracy=1 / vocab_size, loss=math.log(vocab_size), letters=letters)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device | str,
) -> Score:
    """Le toma la prueba al modelo con todo `data`: cada letra desde la segunda, una sola vez.

    Recorre el texto en pedazos seguidos de `block_size` letras que no se pisan (a diferencia de
    las tandas, que se sortean): así la nota no depende de la suerte y siempre es la misma.
    """
    was_training = model.training
    model.eval()
    total_loss, correct, letters = 0.0, 0, 0

    def judge(starts: torch.Tensor, length: int) -> None:
        nonlocal total_loss, correct, letters
        positions = starts[:, None] + torch.arange(length)
        x, y = data[positions].to(device), data[positions + 1].to(device)
        logits = model(x)
        total_loss += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum"
        ).item()
        correct += (logits.argmax(dim=-1) == y).sum().item()
        letters += y.numel()

    # Los pedazos completos, de a `batch_size` por tanda; después, el pedazo corto que sobra.
    full = (len(data) - 1) // block_size
    starts = torch.arange(full) * block_size
    for batch in starts.split(batch_size):
        judge(batch, block_size)
    leftover = (len(data) - 1) - full * block_size
    if leftover:
        judge(torch.tensor([full * block_size]), leftover)
    model.train(was_training)
    return Score(accuracy=correct / letters, loss=total_loss / letters, letters=letters)
