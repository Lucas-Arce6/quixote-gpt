# quixote-gpt

**Work in progress.** A small GPT written piece by piece in PyTorch and trained on a laptop-class
GPU (RTX 2060, fp16) to write like *Don Quixote*, twice: once on the English translation and once
on the original Spanish. Same novel, same network, two languages.

The demo is a lens on the next letter: type the start of a sentence and see which letters the
model expects next, how sure it is, and where its attention looked.

PyTorch, FastAPI and Docker. Built stage by stage with
[Claude Code](https://claude.com/claude-code): each stage arrives as a reviewed pull request.

*En construcción: un mini-GPT que escribe el Quijote en inglés y en castellano.*
