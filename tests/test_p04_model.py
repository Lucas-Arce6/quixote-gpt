"""Tests del mini-GPT, pieza por pieza (en la CPU, con modelos de juguete)."""

import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from minigpt.bigram import CountedBigram
from minigpt.config import GPTConfig, TrainConfig
from minigpt.metrics import evaluate
from minigpt.model import GPT, Memory, MultiHeadAttention, causal_attention, count_parameters
from minigpt.sampling import generate
from minigpt.text import Vocab, split_three
from minigpt.training import train

TOY = GPTConfig(block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
VOCAB = 30


def newborn(cfg: GPTConfig = TOY, vocab_size: int = VOCAB, seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(vocab_size, cfg).eval()


def pieces(batch: int = 3, length: int = 12, seed: int = 1) -> torch.Tensor:
    return torch.randint(VOCAB, (batch, length), generator=torch.Generator().manual_seed(seed))


# --- Una cabeza -----------------------------------------------------------------------------


def test_one_head_never_looks_ahead():
    """Cambiar lo que viene después de una letra no cambia nada de lo que esa letra calculó."""
    gen = torch.Generator().manual_seed(0)
    query, key, value = (torch.randn(1, 10, 8, generator=gen) for _ in range(3))
    out, _ = causal_attention(query, key, value)
    # Las letras de la 6 en adelante muestran otra etiqueta y otro contenido.
    key2, value2 = key.clone(), value.clone()
    key2[:, 6:] = torch.randn(1, 4, 8, generator=gen)
    value2[:, 6:] = torch.randn(1, 4, 8, generator=gen)
    out2, _ = causal_attention(query, key2, value2)
    assert torch.allclose(out[:, :6], out2[:, :6], atol=1e-7)  # las primeras 6, iguales
    assert not torch.allclose(out[:, 6:], out2[:, 6:])  # las demás sí cambian


def test_attention_rows_add_up_and_skip_the_future():
    gen = torch.Generator().manual_seed(0)
    query, key, value = (torch.randn(2, 7, 5, generator=gen) for _ in range(3))
    _, weights = causal_attention(query, key, value)
    assert weights.shape == (2, 7, 7)
    # Cada letra reparte toda su atención (suma 1) entre ella y las anteriores.
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 7))
    future = torch.ones(7, 7, dtype=torch.bool).triu(diagonal=1)
    assert torch.all(weights[:, future] == 0)  # arriba de la diagonal: el futuro, nada
    assert torch.all(weights[:, 0, 0] == 1)  # la primera letra solo puede mirarse a sí misma


def test_similar_question_and_label_take_more():
    """La letra cuya etiqueta se parece a la pregunta es la que más aporta su contenido."""
    query = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [4.0, 0.0]]])
    key = torch.tensor([[[0.0, 4.0], [4.0, 0.0], [0.0, 0.0]]])
    value = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]])
    out, weights = causal_attention(query, key, value)
    assert weights[0, 2].argmax().item() == 1  # la tercera letra mira sobre todo a la segunda
    assert out[0, 2, 1] > 0.9  # y se lleva casi todo su contenido


# --- Varias cabezas -------------------------------------------------------------------------


def test_heads_together_equal_heads_alone():
    """Hacer todas las cabezas de una vez da lo mismo que hacer cada una sola y ponerlas lado a lado."""
    cfg = TOY
    torch.manual_seed(0)
    attention = MultiHeadAttention(cfg).eval()
    x = torch.randn(2, 9, cfg.n_embd)
    together, together_weights = attention(x)

    size = cfg.head_size
    outs, maps = [], []
    for h in range(cfg.n_head):
        part = slice(h * size, (h + 1) * size)  # la parte del ancho que le toca a esta cabeza
        query = x @ attention.query.weight[part].T
        key = x @ attention.key.weight[part].T
        value = x @ attention.value.weight[part].T
        out, weights = causal_attention(query, key, value)
        outs.append(out)
        maps.append(weights)
    alone = attention.proj(torch.cat(outs, dim=-1))
    assert torch.allclose(together, alone, atol=1e-6)
    assert torch.allclose(together_weights, torch.stack(maps, dim=1), atol=1e-6)


# --- El GPT entero --------------------------------------------------------------------------


def test_shapes():
    model = newborn()
    idx = pieces(batch=3, length=12)
    logits = model(idx)
    assert logits.shape == (3, 12, VOCAB)
    logits2, attention = model(idx, return_attention=True)
    assert torch.equal(logits, logits2)
    assert attention.shape == (3, TOY.n_layer, TOY.n_head, 12, 12)


def test_gpt_never_looks_ahead():
    model = newborn()
    idx = pieces(batch=2, length=TOY.block_size)
    changed = idx.clone()
    changed[:, 9:] = (changed[:, 9:] + 1) % VOCAB  # otras letras de la 10.ª en adelante
    before, after = model(idx), model(changed)
    assert torch.allclose(before[:, :9], after[:, :9], atol=1e-6)
    assert not torch.allclose(before[:, 9:], after[:, 9:])


def test_newborn_gpt_guesses_like_random():
    """Recién nacido apuesta casi parejo: su sorpresa es la del azar (la alarma de la etapa 1)."""
    model = newborn(replace(TOY, block_size=64), vocab_size=91)
    idx = torch.randint(91, (8, 64), generator=torch.Generator().manual_seed(2))
    logits = model(idx)
    surprise = F.cross_entropy(logits.reshape(-1, 91), idx.reshape(-1)).item()
    assert surprise == pytest.approx(math.log(91), abs=0.1)
    assert logits.std() < 0.3  # casi parejas (con el sorteo de PyTorch de fábrica daría 0,6)


def test_factory_size():
    """El tamaño de fábrica, con las 91 letras del Quijote en castellano: unos 10,8 millones."""
    model = GPT(91, GPTConfig())
    assert 10_700_000 < count_parameters(model) < 10_900_000
    assert model.block_size == 256


def test_too_long_piece_explains():
    model = newborn()
    with pytest.raises(ValueError, match="block_size"):
        model(pieces(batch=1, length=TOY.block_size + 1))


def test_same_seed_same_gpt():
    idx = pieces()
    assert torch.equal(newborn(seed=3)(idx), newborn(seed=3)(idx))
    assert not torch.equal(newborn(seed=3)(idx), newborn(seed=4)(idx))


def test_eval_mode_is_repeatable():
    """Con el dropout, en modo entrenamiento cada pasada sale distinta; en modo examen, no."""
    torch.manual_seed(0)
    model = GPT(VOCAB, replace(TOY, dropout=0.5))
    idx = pieces()
    model.train()
    assert not torch.equal(model(idx), model(idx))
    model.eval()
    assert torch.equal(model(idx), model(idx))


# Unas 3.000 letras: la misma frase repetida. Quien mire bastante atrás la puede seguir sin
# errores; quien mire una sola letra, no (después de "a" viene a veces "n", a veces " ", ...).
SMALL_TEXT = (
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que "
    "vivía un hidalgo de los de lanza en astillero, adarga antigua, rocín flaco y galgo "
    "corredor. "
) * 18


def test_gpt_learns_more_than_the_bigram():
    vocab = Vocab.from_text(SMALL_TEXT)
    splits = split_three(vocab.encode(SMALL_TEXT), chunk=50)
    cfg = replace(TOY, block_size=32)
    torch.manual_seed(0)
    model = GPT(vocab.size, cfg)
    fast = TrainConfig(steps=150, batch_size=16, lr=3e-3, eval_every=150, device="cpu")
    train(model, splits, fast, block_size=cfg.block_size)
    gpt = evaluate(model, splits.val, batch_size=16, block_size=cfg.block_size, device="cpu")
    bigram = CountedBigram.from_ids(splits.train, vocab.size, smoothing=1e-3)
    counted = evaluate(bigram, splits.val, batch_size=16, block_size=cfg.block_size, device="cpu")
    assert gpt.loss < counted.loss - 0.5  # mucho menos sorprendido que el bigrama
    assert gpt.per_100 > counted.per_100 + 20


def test_generate_with_gpt():
    model = newborn()
    start = pieces(batch=1, length=TOY.block_size + 5)[0]  # más largo que la memoria
    written = generate(
        model, start, 20, context=model.block_size, generator=torch.Generator().manual_seed(0)
    )
    assert written.shape == (20,)
    assert int(written.min()) >= 0 and int(written.max()) < VOCAB


# --- Los apuntes (KV cache) ------------------------------------------------------------------


def test_with_notes_it_bets_the_same():
    """Leer de a una letra con apuntes da lo mismo que releer toda la página cada vez."""
    model = newborn()
    idx = pieces(batch=2, length=TOY.block_size)
    memory = Memory(TOY)
    for end in range(1, TOY.block_size + 1):
        fresh, fresh_maps = model(idx[:, end - 1 : end], return_attention=True, memory=memory)
        full, full_maps = model(idx[:, :end], return_attention=True)
        assert memory.length == end
        assert torch.allclose(fresh[:, -1], full[:, -1], atol=1e-5)
        assert fresh_maps.shape == (2, TOY.n_layer, TOY.n_head, 1, end)  # la nueva mira a todas
        assert torch.allclose(fresh_maps[..., -1, :], full_maps[..., -1, :], atol=1e-5)


def test_several_new_letters_at_once_do_not_see_each_other_ahead():
    """De a varias (la primera lectura, por ejemplo): tampoco entre las nuevas se mira el futuro."""
    model = newborn()
    idx = pieces(batch=1, length=12)
    memory = Memory(TOY)
    first = model(idx[:, :5], memory=memory)
    second = model(idx[:, 5:], memory=memory)
    assert torch.allclose(torch.cat([first, second], dim=1), model(idx), atol=1e-5)


def test_notes_have_the_same_limit_as_the_memory():
    model = newborn()
    memory = Memory(TOY)
    model(pieces(batch=1, length=TOY.block_size), memory=memory)
    with pytest.raises(ValueError, match="block_size"):
        model(pieces(batch=1, length=1), memory=memory)
