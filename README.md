# quixote-gpt

**Work in progress.** A small GPT written piece by piece in PyTorch and trained on a laptop-class
GPU (RTX 2060, fp16) to write like *Don Quixote*, twice: once on the English translation and once
on the original Spanish. Same novel, same network, two languages.

The demo is a lens on the next letter: type the start of a sentence and see which letters the
model expects next, how sure it is, and where its attention looked.

## Run the lens

With Python 3.13 and the versions in `requirements.txt`:

```
python lens.py
```

Or in Docker (CPU only, both models included):

```
docker build -t quixote-gpt .
docker run --rm -p 127.0.0.1:8000:8000 quixote-gpt
```

Then open http://127.0.0.1:8000.

PyTorch, FastAPI and Docker. Built stage by stage with
[Claude Code](https://claude.com/claude-code): each stage arrives as a reviewed pull request.

*En construcción: un mini-GPT que escribe el Quijote en inglés y en castellano.*
