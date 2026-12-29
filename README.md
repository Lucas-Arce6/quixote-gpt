# quixote-gpt

**A small GPT written from scratch in PyTorch that learned to write from *Don Quixote*, one letter
at a time. Type the start of a sentence and see which letters it expects next, how sure it is, and
where it looked.**

By **Lucas Arce** · [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [Live demo](https://lucas-arce6.github.io/quixote-gpt/) · [Resumen en español](#resumen-en-español)

- **It guesses 67 of every 100 letters** on pages it never saw; a model that only looks at the last
  letter gets 30. 10.8 million parameters, 14 minutes of training on an RTX 2060.
- **It writes instead of reciting:** 32 of every 100 words it writes are in runs of 4 or more copied
  from the book, against 27 for real passages of the novel.
- **It runs on a free server with a tenth of a CPU,** at about 22 letters per second, after a KV cache
  made it eight times faster.

![The lens: someone types "gate" and the letters the model expects next, hanging from the end of the sentence, change with each key. Then the model keeps writing on its own, letter by letter, while blue highlights show where it is looking, and at the end the pieces that are in the novel word for word get underlined](docs/media/the-lens.gif)

*Every letter is a draw. The model's bets hang from the end of the sentence, fainter when they are
less likely, and their chances are on the right; in blue, the letters it looked at before betting.
When it stops, the underlined pieces are the ones found word for word in the novel.*

**[▶ Try it in your browser](https://lucas-arce6.github.io/quixote-gpt/)**. The page opens
instantly; the model runs on a free server that falls asleep without visitors, so writing your own
text can take about 45 seconds the first time (the page tells you, and meanwhile shows a saved
example).

PyTorch on a GPU (RTX 2060, fp16 mixed precision) · FastAPI with streaming · Docker · GitHub
Actions · plain JavaScript.

## What it does

- **Shows the bets.** The model never picks a letter: it gives a chance to each of the 86 characters
  it knows (91 in Spanish), and then a die is rolled. The page shows the chances, the draw and the temperature that loads the die.
- **Shows where it looked.** The attention of its 36 heads, all together or one by one, painted
  over your own text.
- **Checks whether it copies.** Everything it writes is compared with the novel, and next to it is
  the honest yardstick: how much a real passage of the novel repeats the rest of the book.
- **Writes in two languages.** Two separate models with the same recipe: one learned from John
  Ormsby's English translation, the other from Cervantes' original.
- **Replays its training**, from random letters to sentences with the rhythm of the novel:

![The same opening continued at 16 moments of the training: random characters before learning, word-like syllables after a few hundred corrections, and readable sentences in the style of the novel at the end](docs/media/learning-to-write.gif)

## Results

All numbers come from the programs in this repo, run on my desktop (Intel i7-8700, RTX 2060 6 GB).
Each novel (about 2.1 million letters) is split into training, validation and test text. The
validation text picked which moment of the training to keep; the test text never chose anything, it
only reports the results.

### It guesses 67 of every 100 letters

| On text it never saw (test) | English | Spanish |
|---|---|---|
| Always the most common letter | 19 of 100 · 3.02 | 18 of 100 · 2.99 |
| Bigram: looks only at the last letter | 30 of 100 · 2.34 | 30 of 100 · 2.25 |
| **GPT, 10.8 million parameters, 14 minutes of training** | **67 of 100 · 1.09** | **64 of 100 · 1.17** |

*Letters guessed at the first try, and the loss (how surprised it was by the real letter; lower is
better). The demo page says 65 for English: that is the score on the validation text.*

### Does it write, or does it recite?

A model that memorized the book would write perfect Cervantes, so I measured it. At temperature
0.8, 32 of every 100 words the English model writes sit in runs of 4 or more words that are in the
book. That sounds like a lot until you give the same test to 20 real passages of the novel: 27 of
100, because books repeat their own set phrases ("said Sancho", "your worship"). In Spanish it is 27
against 21. So it leans on set phrases a bit more than Cervantes does, but it doesn't recite: the
longest copied run in the English texts was 9 words, against 11 for the novel itself.

To check that the test catches a model that does recite, I trained one on purpose: a book 11 times
shorter (*Martín Fierro*, the Argentine epic poem), kept at the end of its training instead of at
its best moment. It wrote 118 words in a row straight from the poem, and the test said so. The
details and the temperature sweep are in
[`docs/experiments/p04_escribir.md`](docs/experiments/p04_escribir.md) (in Spanish, like all my
notes).

### Eight times faster on a tenth of a CPU

The free server has 0.1 CPU and 512 MB of memory. I measured the app inside Docker with those same
limits, on my desktop, before publishing it, and it was not usable: 2 letters per second. The model
was reading the whole page again for every new letter. Keeping its notes between letters (a **KV cache**, what
production LLMs do) and replacing the search through the book with an inverted index fixed it without
touching the model:

| With 0.1 CPU and 512 MB | Before | After |
|---|---|---|
| Start-up | 89 s | 33 s |
| Bets for a text of 256 letters | 0.70 s | 0.10 s |
| Writing | 2.2 letters/s | 18.6 letters/s |
| Writing, once its memory is full | 1.4 letters/s | 18.9 letters/s |

The real server, measured after publishing it, came close: about 22 letters per second, and 42 seconds
to wake up after 19 minutes without visitors.

While the text fits in its memory (256 letters) it writes the same letters as before: 10 of 10 texts
per language, compared with the version without notes. Past that point the speed has a price: it
forgets 128 letters at once instead of one at a time, so the text takes another path. Forgetting one
at a time, it would drop to 1.3 letters per second.

With four people writing at once, each one got 1.8 letters per second because the requests got in
each other's way; answering them one at a time took it to 4. With eight visitors the memory kept
growing (468 MB and counting) until I limited the memory pools that Linux gives to each thread: now
it levels off at 378 MB.

### Knobs that mattered

- **Dropout is the main brake on memorizing.** Without it, the loss on unseen text bottoms out early
  (1.22) and ends at 2.95, while the training loss drops to 0.15.
- **The size was not the bottleneck.** A model with a third of the parameters ties with this one
  (1.15 against 1.16, one run each) when both learn from a single book.
- **fp16 halves the training time** (3.2 against 6.8 minutes for 1,000 steps) and gives the same loss.

## How it works

| Decision | Why |
|---|---|
| Letters, not words or tokens | The vocabulary fits on screen (86 letters), so the lens can show every bet, and there is no tokenizer to explain |
| The transformer is written from scratch, attention, blocks and KV cache included | The point was to understand each piece. The size and the training recipe are the ones of the character-level "baby GPT" in [nanoGPT](https://github.com/karpathy/nanoGPT); the code is not |
| The best step on validation text is the one that is kept (3,000 of 5,000) | From there on the model starts memorizing the novel, and the curve shows it |
| When the text is longer than its memory (256 letters), it forgets 128 at once | Dropping one letter at a time would invalidate the KV cache on every step. With 64 letters it already guesses as well as with 256 |
| The API streams one line of JSON per letter | You watch it write, and closing the connection stops the work |
| One model thinks at a time, and at most four people write at once | On a tenth of a CPU, parallel requests slow each other down more than waiting in line does. The fifth person is told to try again in a few seconds |
| The page on GitHub Pages, the API on Render's free plan | The page opens at once with a saved first visit, computed by the real model when the page is built, and waits for the API to wake up |
| Nothing visitors write is saved | No database, and the texts don't go to any log. The last few stay in memory, to answer faster, until newer ones push them out |

## What it is not

It is not a chatbot: it read one novel, it cannot answer questions, and what it writes keeps the
style better than the thread. It has 10.8 million parameters; GPT-3 has 175,000 million. And where
it looked is not why it bet: attention shows which letters were weighed, not the reasons.

## Run it

Python 3.13. Tested on Windows 11 with an RTX 2060 and on Linux in Docker (CPU only). The two
trained models and the books are in the repo.

```bash
git clone https://github.com/Lucas-Arce6/quixote-gpt.git
cd quixote-gpt
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux: source .venv/bin/activate
pip install -r requirements-ci.txt  # PyTorch for CPU (on a Mac: requirements.txt)

python lens.py                  # the lens, on http://127.0.0.1:8000
python write.py --sweep         # write at several temperatures and check for copies
python bigram_demo.py           # the starting point: a model that only looks at the last letter
python attention_demo.py        # a pocket GPT in a couple of minutes, and the maps of its heads
python train_gpt.py             # train the two models (about 14 minutes each on an RTX 2060)
python final_exam.py            # the table of results
python -m pytest -q             # the tests (the ones that measure the page need Chrome or Edge)
```

To train in reasonable time you need an NVIDIA GPU and PyTorch with CUDA:
[`requirements.txt`](requirements.txt) says how to install it.

Every setting lives in a dataclass and can be changed from the command line, for example
`python lens.py --set temperature=1.5`.

With Docker (CPU-only PyTorch, both models included):

```bash
docker build -t quixote-gpt .
docker run --rm -p 127.0.0.1:8000:8000 quixote-gpt
```

The online demo is the same image on Render ([`render.yaml`](render.yaml)) and a copy of the page
built by [`build_page.py`](build_page.py) on GitHub Pages
([`.github/workflows/page.yml`](.github/workflows/page.yml)).

## Built with Claude Code

I built it with [Claude Code](https://claude.com/claude-code) as my pair programmer, one stage at a
time. I chose what to build, ran every stage and read the results; Claude Code wrote the code
with its tests, and an independent review agent checked every stage before it was merged. Each
stage is a pull request:

1. [Text to numbers and the bigram](https://github.com/Lucas-Arce6/quixote-gpt/pull/1)
2. [Attention and the mini-GPT](https://github.com/Lucas-Arce6/quixote-gpt/pull/2)
3. [Training the full-size GPT on the GPU with fp16](https://github.com/Lucas-Arce6/quixote-gpt/pull/3)
4. [Writing with temperature, and checking whether it copies the book](https://github.com/Lucas-Arce6/quixote-gpt/pull/4)
5. [The lens](https://github.com/Lucas-Arce6/quixote-gpt/pull/5): the next-letter bets and where it looked
6. [Publishing it](https://github.com/Lucas-Arce6/quixote-gpt/pull/6): the KV cache, the online demo, CI and this README

The code comments and docstrings are in Spanish, my language; names are in English.

## What I learned

- "It copies 32% of the book" means nothing without a yardstick. The book copies 27% of itself.
- Measure where it will run, not where it was built. On my GPU the lens felt instant; with the
  limits of the free server it wrote 2 letters per second.
- A small model on a small text memorizes quickly. The loss on text it never saw is what tells you
  when to stop.
- Accuracy can hide memorizing: the model that recites guesses as many unseen letters as it did
  at its best moment (54 against 53 of 100), while its loss more than doubles. It is wrong with
  total confidence.

## Author

Lucas Arce, from Argentina. [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [GitHub](https://github.com/Lucas-Arce6)

My other projects:

- [neuroevolution-cars](https://github.com/Lucas-Arce6/neuroevolution-cars): 200 cars learn to drive with a genetic algorithm, in plain NumPy
- [digit-lens](https://github.com/Lucas-Arce6/digit-lens): draw a digit and see what a convolutional network sees (PyTorch, FastAPI, SQL)
- [rl-vs-evolution-cars](https://github.com/Lucas-Arce6/rl-vs-evolution-cars): the same car trained by evolution and by reinforcement learning (PPO)

## Resumen en español

**quixote-gpt** es un GPT chiquito, escrito desde cero en PyTorch, que aprendió a escribir leyendo
el *Quijote* letra por letra. La demo es una lupa: escribís el comienzo de una frase y ves qué
letras espera, qué tan seguro está y a dónde miró antes de apostar. Hay dos modelos con la misma
receta: uno leyó la traducción inglesa de Ormsby y el otro, el original de Cervantes.

En páginas que nunca vio adivina 67 de cada 100 letras en inglés y 64 en castellano (mirando solo
la última letra se llega a 30). Cada uno se entrenó en 14 minutos en una RTX 2060, en fp16.

Dos cosas que medí. **Si copia el libro:** 27 de cada 100 palabras que escribe en castellano están
en pedazos de 4 o más que figuran tal cual en la novela, pero un pasaje de verdad de Cervantes
comparte 21 de cada 100 con el resto del libro. Para probar que el control detecta a uno que recita,
entrené otro con el *Martín Fierro* hasta que se lo aprendió de memoria: escribió 118 palabras
seguidas del poema. **Y si anda en un servidor gratis:** con una décima de procesador escribía 2
letras por segundo, porque releía toda la hoja en cada letra. Con apuntes de lo ya leído (*KV
cache*, lo que usan los LLM de verdad) pasó a 18, con el mismo modelo.

No es un chat: leyó una sola novela y no puede contestar preguntas. Lo construí con Claude Code,
etapa por etapa, con tests y un pull request revisado en cada una.

## Sources and license

The code is under the MIT license, see [LICENSE](LICENSE). The texts are in the public domain and
come from [Project Gutenberg](https://www.gutenberg.org/): *Don Quixote* translated by John Ormsby
(1885), *Don Quijote* by Miguel de Cervantes, and *Martín Fierro* by José Hernández. The page is set
in Archivo, by Omnibus-Type, and IM Fell Double Pica, Igino Marini's revival of a 17th-century type;
both are under the SIL Open Font License, included next to each font.
