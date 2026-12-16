# Etapa 1: del texto a números y el bigrama (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en el P1, el P2 y el
> P3) tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** los dos Quijotes (inglés y castellano) bajados, limpios y guardados en el proyecto;
el texto convertido en números y repartido en tres pilas; y el primer modelo que adivina la
próxima letra, el bigrama, hecho de dos maneras que llegan a lo mismo (contando y aprendiendo),
medido contra el azar y la letra más común, con su planilla en imagen y su texto.

**Arquitectura:** paquete `minigpt/` con piezas chicas: `books` (bajar y limpiar), `text` (letras
a números, pilas, tandas), `metrics` (la vara), `bigram` (los modelos que cuentan y el que
aprende), `training` (el lazo de entrenamiento que va a reusar el GPT), `sampling` (escribir) y
`plots` (la planilla). Dos programas: `get_book.py` y `bigram_demo.py`. Todos los modelos
cumplen el mismo trato: `forward(idx (B, T)) -> logits (B, T, V)`, así la vara, el lazo y la
escritura sirven igual para el bigrama de hoy y el GPT de la etapa 2.

**Stack:** Python 3.13, PyTorch 2.15.0+cu132, NumPy 2.5.5, matplotlib 3.11.2, pytest 9.2.0,
ruff 0.17.6. La descarga usa `urllib` (biblioteca estándar): ninguna dependencia nueva.

**Spec:** `proyectos/p04_minigpt/docs/diseno.md`

## Medido antes del plan (16/12, con los libros bajados en una carpeta aparte)
- Gutenberg #996 (inglés, Ormsby confirmado en el archivo) y #2000 (castellano): con las reglas
  de la tarea 2 quedan 2.152.177 y 2.066.108 letras, con 89 y 91 distintas. El inglés trae
  líneas de imágenes (`p007.jpg (150K)`, `Full Size`), comillas curvas y 172 guiones bajos de
  cursiva; el castellano usa "—" para los diálogos (6.915) y « ».
- El Martín Fierro (#14765 y #15066) da unas 188.000 letras: 11 veces menos que el Quijote. Va en
  la etapa 3 (sus reglas: no despegar líneas, sacar los números de estrofa).
- Vara en el simulacro (bloques de 10.000 letras, uno de cada 20): al azar 1 de 100; letra más
  común 19 (inglés) y 18 (castellano); bigrama contado 30 y 30, sorpresa 2,34 y 2,27. El bigrama
  aprendido llega a 0,01 del contado en 300 pasos con `lr=0.1` (tanda 64 × 256): 2,5 s en la GPU,
  7 s en la CPU.

## Restricciones globales
- Todo dentro de `proyectos/p04_minigpt/`. Nada importa de otros proyectos.
- Sin dependencias nuevas. `requirements.txt` del proyecto con versiones fijas: torch 2.15.0
  (comentario: en la compu, la de CUDA `+cu132` del índice de PyTorch, como el `requirements.txt`
  del taller), numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0, ruff 0.17.6.
- Perillas solo en dataclasses (`TrainConfig`, `BigramConfig`), con `--set campo=valor` como en
  los otros proyectos. Semillas con `torch.Generator().manual_seed(seed)`: en CPU, la misma
  semilla da exactamente lo mismo.
- Rutas con `pathlib`. Los libros viven en `proyectos/p04_minigpt/books/` (relativo al proyecto,
  no a donde se corre); los resultados en `runs/p04/` (relativo a donde se corre).
- Tests `tests/test_p04_<tema>.py`, en CPU, sin internet; todo el P4 en menos de un minuto.
  `python -m pytest -q` del taller entero tiene que seguir pasando.
- Programas con nombre propio (`get_book.py`, `bigram_demo.py`): ningún otro proyecto los usa.
- Código en inglés; comentarios, docstrings y mensajes en castellano rioplatense. Las cifras se
  dicen "de cada 100 letras, N" y "sorpresa" (la pérdida). Ruff limpio. Commits en castellano,
  terminados con la línea `Co-Authored-By` de la sesión.
- La pila de examen no se mira en esta etapa (se usa una sola vez, en la etapa 4).
- Dirección visual "el copista aprendiz": papel claro, tinta oscura. Los colores van en
  `minigpt/theme.py`, validados con el script del skill dataviz. Fuente provisional DejaVu Serif
  (viene con matplotlib) hasta las maquetas de la etapa 5.

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **Una letra que nunca tiene siguiente** (por ejemplo, un signo que aparece solo al final del
   libro): su fila del bigrama contado queda en cero y da `NaN`. El suavizado siempre es mayor que
   0. Test en la tarea 4 (`test_counted_bigram_never_nan`).
2. **Texto con una letra que el libro no tiene** ("ж", un emoji): `encode` tiene que decir cuál
   es, no tirar un `KeyError`. Test en la tarea 3 (`test_encode_unknown_letter_names_it`).
3. **Sin internet o Gutenberg que no responde:** mensaje claro con la dirección y cómo bajarlo a
   mano (`--from-file`), sin dejar un libro a medio escribir. Test en la tarea 2
   (`test_download_failure_explains_and_leaves_no_file`).
4. **Gutenberg cambia el archivo** (sin las marcas de inicio y fin, sin la primera frase, o con
   un tamaño raro): error que lo dice, nunca un libro mal cortado. Tests en la tarea 2
   (`test_clean_refuses_*`).
5. **La consola de Windows** con la salida a un pipe usa cp1252: imprimir el texto generado con
   letras raras no puede romper el programa. `main` reconfigura `sys.stdout` con
   `errors="replace"`. Test en la tarea 7 (`test_demo_survives_cp1252_stdout`).

---

### Task 1: la carpeta del proyecto y las perillas

**Archivos:**
- Crear: `proyectos/p04_minigpt/{pyproject.toml, requirements.txt, conftest.py, README.md,
  LICENSE, .gitignore}` (README, LICENSE y `.gitignore` iguales a los de `publico/quixote-gpt`)
- Crear: `minigpt/__init__.py` (docstring: qué hay en el paquete), `minigpt/config.py`,
  `minigpt/device.py`
- Test: `tests/test_p04_config.py`

**Interfaces:**
- Produce: `TrainConfig` (dataclass `frozen=True`): `steps: int = 5000`, `batch_size: int = 64`,
  `block_size: int = 256`, `lr: float = 1e-3`, `weight_decay: float = 0.0`, `eval_every: int =
  250`, `seed: int = 0`, `device: str = "auto"` (`"auto"`, `"cpu"` o `"cuda"`). Valida enteros y
  `lr` mayores que 0, `weight_decay >= 0`, `seed >= 0`, `device` entre los tres.
- Produce: `BigramConfig` (dataclass `frozen=True`): `smoothing: float = 1.0` (las veces de más
  que se cuenta cada pareja, para que ninguna valga cero), `sample_letters: int = 300`,
  `temperature: float = 1.0`. Valida `smoothing > 0`, `sample_letters >= 1`, `temperature > 0`.
- Produce: `with_overrides(cfg: T, pairs: list[str]) -> T` (el de la `Config` del P1, para
  cualquier dataclass: convierte al tipo del campo, mensajes que dicen qué perillas hay) y
  `split_overrides(pairs: list[str], *kinds: type) -> list[list[str]]` (reparte los
  `campo=valor` por nombre de campo; uno que no está en ninguna da `ValueError` con las perillas
  de todas).
- Produce: `pick_device(name: str) -> torch.device` (el del P2, con su mensaje si piden `cuda` y
  no hay GPU).

- [ ] **Paso 1:** `pyproject.toml` (`name = "quixote-gpt"`, `version = "0.1.0"`,
  `requires-python = ">=3.13"`, ruff `line-length = 100`, pytest `testpaths = ["tests"]`),
  `requirements.txt` (ver Restricciones), `conftest.py` como el del P3 (cada test en su carpeta
  temporal; que exista agrega la carpeta al path para `import minigpt` y los programas).
- [ ] **Paso 2: tests que fallan:** `test_defaults`, `test_overrides_parse_types`
  (`["lr=0.1", "steps=20", "device=cpu"]` da `0.1`, `20`, `"cpu"`), `test_invalid_values_explain`
  (`steps=0`, `lr=-1`, `device=gpu`, `smoothing=0`, `temperature=0`: `ValueError` que nombra la
  perilla), `test_split_sends_each_knob_home` (`["lr=0.1", "smoothing=0.5"]` con `TrainConfig,
  BigramConfig` da `[["lr=0.1"], ["smoothing=0.5"]]`), `test_unknown_knob_lists_all`,
  `test_auto_device_without_gpu_is_cpu` (con `torch.cuda.is_available` falso por monkeypatch).
- [ ] **Paso 3:** fallan. **Paso 4:** implementar. **Paso 5:** pasan. **Commit:** "P4 etapa 1:
  carpeta del proyecto y perillas".

### Task 2: bajar y limpiar los libros

**Archivos:** crear `minigpt/books.py`, `get_book.py`, `books/quixote_en.txt`,
`books/quijote_es.txt`; tests `tests/test_p04_books.py`, `tests/test_p04_get_book.py`

**Interfaces:**
- Produce: `BookSource` (dataclass `frozen=True`): `key`, `title`, `language` (`"en"`/`"es"`),
  `url`, `filename`, `first_words`, `sample_start`, `min_chars: int = 1_800_000`, `max_chars: int
  = 2_500_000`, `unwrap: bool = True`.
- Produce: `BOOKS: dict[str, BookSource]` con:
  - `"quixote-en"`: "Don Quixote (inglés)", `https://www.gutenberg.org/ebooks/996.txt.utf-8`,
    `quixote_en.txt`, `first_words="In a village of La Mancha"`, `sample_start="Don Quixote"`.
  - `"quijote-es"`: "Don Quijote (castellano)", `https://www.gutenberg.org/ebooks/2000.txt.utf-8`,
    `quijote_es.txt`, `first_words="En un lugar de la Mancha"`, `sample_start="Don Quijote"`.
- Produce: `BookFormatError(ValueError)`; `clean(raw: str, source: BookSource) -> str`;
  `fingerprint(text: str) -> str` (los primeros 12 caracteres del SHA-256, como la versión de la
  red del P2); `BOOKS_DIR` (la carpeta `books/` del proyecto); `load_book(key: str, books_dir:
  Path = BOOKS_DIR) -> str` (si falta: `FileNotFoundError` que dice "corré get_book.py").
- Produce: `get_book.download(url: str, timeout: float = 60) -> str` (con `User-Agent`
  `"quixote-gpt (single book download)"`), `get_book.fetch_book(source, dest_dir: Path,
  from_file: Path | None = None, force: bool = False) -> Path` y `get_book.main(argv=None) -> int`
  con `--book {quixote-en,quijote-es,all}` (de fábrica `all`), `--from-file`, `--force` y
  `--books-dir`.
- `clean`, en este orden: `\r\n` a `\n`, sin BOM, Unicode NFC; el cuerpo entre la línea `*** START
  OF` y la `*** END OF` (y cortado en "End of Project Gutenberg" si aparece); desde
  `first_words`; sin las líneas de imagen (`nombre.jpg`, `nombre.jpg (150K)`, `Full Size`); si
  `unwrap`, cada párrafo (separado por líneas vacías) en una línea, con un espacio entre palabras;
  sin `_`; comillas curvas a rectas (`’‘` a `'`, `“”` a `"`); espacio duro a espacio; termina en
  un solo `\n`. Si no hay marcas o no aparece `first_words`, o el largo queda fuera de
  `[min_chars, max_chars]`: `BookFormatError` en castellano que dice qué no encontró.
- `fetch_book` escribe primero `<archivo>.part` y recién al final lo renombra; si el archivo ya
  está y no hay `force`, no baja nada y lo dice. Imprime: letras, letras distintas, huella y las
  primeras 80 letras.

- [ ] **Paso 1: tests que fallan** (`test_p04_books.py`, con un Gutenberg de mentira armado en el
  test: encabezado, preliminares con "CHAPTER I", "In a village of La Mancha, the name\nof which",
  `p007.jpg (150K)`, `Full Size`, `_cursiva_`, `“comillas”`, `*** END OF` y licencia; con
  `min_chars=1` para el texto chico): `test_clean_starts_at_first_words`,
  `test_clean_drops_images_italics_and_curly_quotes`, `test_clean_unwraps_paragraphs`,
  `test_clean_keeps_paragraph_breaks`, `test_clean_refuses_missing_markers`,
  `test_clean_refuses_missing_first_words`, `test_clean_refuses_odd_size`,
  `test_fingerprint_is_short_and_stable`, `test_load_book_missing_says_how`.
- [ ] **Paso 2: tests que fallan** (`test_p04_get_book.py`, con `get_book.download` cambiado por
  monkeypatch, sin internet): `test_fetch_writes_clean_book`, `test_from_file_skips_download`,
  `test_existing_book_is_kept_without_force`,
  `test_download_failure_explains_and_leaves_no_file` (un `URLError`: `SystemExit` cuyo mensaje
  tiene la dirección y `--from-file`, y no queda ni el `.txt` ni el `.part`).
- [ ] **Paso 3: test del libro de verdad** (en `test_p04_books.py`):
  `test_real_books_are_clean` (para cada libro de `BOOKS` que esté en `books/`: arranca con
  `first_words`, largo dentro del rango, sin "Gutenberg", sin ".jpg", sin `_`; se saltea si el
  archivo no está).
- [ ] **Paso 4:** fallan. **Paso 5:** implementar. **Paso 6:** pasan.
- [ ] **Paso 7:** `python proyectos/p04_minigpt/get_book.py` (con internet; el OK de bajarlos es
  la aprobación del diseño): quedan `books/quixote_en.txt` (cerca de 2.152.000 letras) y
  `books/quijote_es.txt` (cerca de 2.066.000). Mirar el comienzo y el final de cada uno.
  `test_real_books_are_clean` pasa sin saltearse. **Commit:** "P4 etapa 1: bajar y limpiar los
  dos Quijotes" (con los dos libros).

### Task 3: letras a números, las tres pilas y las tandas

**Archivos:** crear `minigpt/text.py`; test `tests/test_p04_text.py`

**Interfaces:**
- Produce: `Vocab` (dataclass `frozen=True`): `chars: str` (las letras distintas, ordenadas);
  `Vocab.from_text(text) -> Vocab`; `size -> int`; `encode(text) -> torch.Tensor` (`long`, 1-D);
  `decode(ids: Iterable[int] | torch.Tensor) -> str`. Una letra que no está da `ValueError` que
  las nombra a todas, entre comillas y sin repetir.
- Produce: `SPLIT_CHUNK = 10_000` y `SPLIT_EVERY = 20` (constantes con comentario: de cada 20
  bloques de 10.000 letras, 18 al estudio, el 19.º al simulacro y el 20.º al examen; así las tres
  pilas tienen texto de todo el libro).
- Produce: `Splits` (dataclass): `train`, `val`, `test` (tensores 1-D; en los mensajes: estudio,
  simulacro, examen). `split_three(ids, chunk=SPLIT_CHUNK, every=SPLIT_EVERY) -> Splits`; si el
  simulacro o el examen quedan vacíos, `ValueError` "el texto es muy corto para tres pilas".
- Produce: `get_batch(data, batch_size, block_size, generator, device="cpu") -> tuple[Tensor,
  Tensor]`: `batch_size` ventanas al azar de `block_size` letras (`x`) y las mismas corridas una
  letra (`y`). Si `len(data) <= block_size`, `ValueError` que lo explica.

- [ ] **Paso 1: tests que fallan:** `test_encode_decode_round_trip` (con "¿Qué?—dijo Sancho"),
  `test_vocab_is_sorted_and_unique`, `test_encode_unknown_letter_names_it` ("ж" y "😀" en el
  mensaje), `test_splits_cover_the_book_without_overlap` (con `chunk=10, every=20` sobre
  `torch.arange(1000)`: juntando los bloques en su orden se recupera todo, sin repetidos),
  `test_split_proportions` (90/5/5 con tolerancia de un bloque), `test_short_text_refuses_split`,
  `test_batch_targets_are_next_letter` (`y[:, :-1] == x[:, 1:]` y `y` sale del texto),
  `test_batch_same_seed_same_batch`, `test_batch_needs_enough_text`.
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. **Commit:** "P4 etapa 1:
  letras a números, tres pilas y tandas".

### Task 4: la vara y los modelos que cuentan

**Archivos:** crear `minigpt/metrics.py`, `minigpt/bigram.py`; tests `tests/test_p04_metrics.py`,
`tests/test_p04_bigram.py`

**Interfaces:**
- Produce: `Score` (dataclass `frozen=True`): `accuracy: float` (de 0 a 1), `loss: float` (la
  sorpresa promedio, en nats), `letters: int`; `per_100 -> int` (`round(accuracy * 100)`).
- Produce: `uniform_score(vocab_size: int, letters: int) -> Score` (el azar: `1 / V` y `ln V`,
  calculado, no sorteado).
- Produce: `evaluate(model, data, batch_size, block_size, device) -> Score` (el mismo orden que
  `get_batch`): recorre todo `data`
  en ventanas seguidas que no se pisan y adivina cada letra desde la segunda (`letters ==
  len(data) - 1`), sin gradientes, con `model.eval()`.
- Produce: `count_pairs(ids, vocab_size) -> Tensor` (`(V, V)`, entero: cuántas veces la letra de
  la columna vino después de la de la fila).
- Produce: `Unigram(nn.Module)` con `Unigram.from_ids(ids, vocab_size, smoothing)`: da siempre las
  mismas barras (la frecuencia de cada letra), mire lo que mire. `CountedBigram(nn.Module)` con
  `from_ids(ids, vocab_size, smoothing)` y `probs -> Tensor (V, V)`: mira solo la última letra.
  Los dos devuelven `(B, T, V)` (logaritmos de las probabilidades) y piden `smoothing > 0`.

- [ ] **Paso 1: tests que fallan:** `test_uniform_score`, `test_evaluate_counts_every_letter_once`,
  `test_evaluate_matches_hand_count` (texto "abab..." con un `CountedBigram`: adivina 100 de
  cada 100 y la sorpresa coincide con la cuenta a mano), `test_count_pairs`,
  `test_counted_bigram_rows_sum_to_one`, `test_counted_bigram_never_nan` (una letra que solo
  aparece al final: su fila son probabilidades parejas, sin `NaN`), `test_unigram_ignores_context`,
  `test_smoothing_must_be_positive`.
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. **Commit:** "P4 etapa 1: la
  vara y los modelos que cuentan".

### Task 5: aprender corrigiendo y escribir

**Archivos:** modificar `minigpt/bigram.py`; crear `minigpt/training.py`, `minigpt/sampling.py`;
tests `tests/test_p04_training.py`, `tests/test_p04_sampling.py`

**Interfaces:**
- Consume: `TrainConfig`, `pick_device`, `Splits`, `get_batch`, `evaluate`, `Score`.
- Produce: `LearnedBigram(nn.Module)`: `LearnedBigram(vocab_size)`, una tabla `nn.Embedding(V, V)`
  que arranca en cero (adivina al azar en el paso 0); `probs() -> Tensor (V, V)`.
- Produce: `EvalPoint` (dataclass `frozen=True`): `step: int`, `train_loss: float | None`
  (promedio de las tandas desde la medición anterior; `None` en el paso 0), `val: Score`,
  `seconds: float`.
- Produce: `train(model, splits, cfg: TrainConfig, on_eval: Callable[[EvalPoint], None] | None =
  None) -> list[EvalPoint]`: AdamW con `cfg.lr` y `cfg.weight_decay`, tandas de `get_batch` con
  `torch.Generator().manual_seed(cfg.seed)`, mide el simulacro en el paso 0, cada `eval_every` y
  al final. Mueve el modelo a `pick_device(cfg.device)`. Sin fp16 todavía (llega en la etapa 3).
- Produce: `generate(model, start: Tensor, letters: int, *, context: int, temperature: float =
  1.0, generator: torch.Generator) -> Tensor` (solo las letras nuevas): mira las últimas
  `context` letras, divide por la temperatura, sortea con `torch.multinomial` y el `generator`.

- [ ] **Paso 1: tests que fallan** (en CPU, con un texto chico de unas 3.000 letras y
  `split_three(ids, chunk=50)`):
  `test_learned_starts_at_random_guess` (sorpresa del paso 0 = `ln V`),
  `test_learned_reaches_counted` (después de entrenar, su sorpresa en el estudio queda a menos de
  0,02 de la del `CountedBigram` con `smoothing=1e-3`, y no por debajo de ella menos 0,001: el
  contado es lo mejor posible), `test_train_history_steps` (pasos 0, `eval_every`, ... y el
  último), `test_same_seed_same_history`.
- [ ] **Paso 2: tests que fallan:** `test_generate_length_and_vocab`,
  `test_generate_same_seed_same_text`, `test_generate_bad_temperature`,
  `test_low_temperature_picks_favorite` (con `temperature=1e-3` sale siempre la letra más
  probable).
- [ ] **Paso 3:** fallan. **Paso 4:** implementar. **Paso 5:** pasan. **Commit:** "P4 etapa 1:
  aprender corrigiendo y escribir".

### Task 6: la planilla del bigrama en imagen

**Archivos:** crear `minigpt/theme.py`, `minigpt/plots.py`; test `tests/test_p04_plots.py`

**Interfaces:**
- Produce: en `theme.py`, `PAPER`, `INK`, `INK_SOFT`, `ACCENT` (colores) y `FONT_FAMILY =
  "DejaVu Serif"`; `ink_map() -> matplotlib.colors.Colormap` (de papel a tinta, un solo tono).
- Produce: `PLOT_LETTERS = " abcdefghijklmnñopqrstuvwxyz"` y `plot_bigram_tables(tables:
  list[tuple[str, Tensor, Vocab]], path: Path) -> Path`: una planilla por libro, lado a lado
  (título, probabilidades `(V, V)`, vocabulario). Filas = la letra de ahora, columnas = la que
  viene, solo las de `PLOT_LETTERS` que el libro tiene (el espacio se muestra como "␣"); cada fila
  muestra "de cada 100 veces"; la celda q→u marcada con `ACCENT`. Título "Qué letra viene después
  de cuál" y una línea que explica cómo se lee.

- [ ] **Paso 1:** leer el skill dataviz antes de escribir el gráfico; elegir la paleta y validarla
  con su script (contraste de la tinta sobre el papel y escala de un solo tono).
- [ ] **Paso 2: tests que fallan:** `test_plot_writes_png` (dos planillas, PNG de más de 10 KB),
  `test_plot_skips_missing_letters` (un vocabulario sin "ñ" no rompe y muestra una fila menos).
- [ ] **Paso 3:** fallan. **Paso 4:** implementar. **Paso 5:** pasan; mirar la imagen y corregir
  hasta que se lea de un vistazo. **Commit:** "P4 etapa 1: la planilla del bigrama".

### Task 7: el programa del bigrama

**Archivos:** crear `bigram_demo.py`; modificar `.vscode/launch.json` (raíz); test
`tests/test_p04_bigram_demo.py`

**Interfaces:**
- Consume: todo lo anterior.
- Produce: `BIGRAM_TRAINING = TrainConfig(steps=300, lr=0.1, eval_every=25)` (lo medido: llega al
  contado en unos 300 pasos y en el paso 25 todavía se ve bajar; se ajusta en el paso 4 si no se
  ve así).
- Produce: `BookResult` (dataclass): `source`, `vocab`, `sizes: dict[str, int]` (estudio,
  simulacro, examen), `scores: dict[str, Score]` (claves `"al azar"`, `"la letra más común"`,
  `"bigrama contado"`, `"bigrama aprendido"`, en ese orden), `history: list[EvalPoint]`,
  `sample: str`, `counted_probs: Tensor`.
- Produce: `run_book(source, text, train_cfg, bigram_cfg, say=print) -> BookResult`;
  `write_summary(results, path)` (markdown: la tabla de la vara por libro y los textos);
  `main(argv=None) -> int` con `--book {quixote-en,quijote-es,all}` (de fábrica `all`), `--set`
  (repartido entre `TrainConfig` y `BigramConfig`), `--books-dir` y `--out` (de fábrica
  `runs/p04/bigrama`). Deja `planillas.png` y `resumen.md`. Una perilla mala o un libro que falta
  terminan con `SystemExit` y el mensaje, sin traceback.
- Lo que imprime, por libro: título, letras y letras distintas, tamaño de las tres pilas; mientras
  aprende, una línea por medición ("paso 25 · sorpresa 2,61 · contando: 2,34"); la vara en el
  simulacro (una fila por clave de `scores`: "N de cada 100" y la sorpresa); y el texto del
  bigrama aprendido (`sample_letters` letras desde `sample_start`, con la semilla).

- [ ] **Paso 1: tests que fallan** (con dos libros de mentira de unas 220.000 letras en
  `--books-dir`, `--set steps=10 batch_size=4 block_size=16 eval_every=5 device=cpu`):
  `test_demo_writes_image_and_summary`, `test_demo_prints_the_four_rows` (las cuatro claves y "de
  cada 100"), `test_demo_one_book`, `test_bad_knob_exits_cleanly` (`smoothing=0` y `nope=1`),
  `test_missing_book_exits_cleanly`, `test_demo_survives_cp1252_stdout` (stdout de mentira en
  cp1252 con `errors="strict"` y un libro con "ж" y "😀": el programa termina bien).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan. Correrlo de verdad:
  `python proyectos/p04_minigpt/bigram_demo.py` y comprobar los números medidos (al azar 1; letra
  más común 19 y 18; contado y aprendido 30 de cada 100, sorpresa 2,34 y 2,27 con diferencia de
  menos de 0,02). Botones en `launch.json`: "Mini-GPT: bajar los libros", "Mini-GPT: el bigrama"
  y "Mini-GPT: el bigrama con perillas (--set)". **Commit:** "P4 etapa 1: el programa del
  bigrama".

### Task 8: verificación
- [ ] `ruff check .` y `ruff format --check .` limpios en `proyectos/p04_minigpt`;
  `python -m pytest proyectos/p04_minigpt -q` en menos de un minuto; `python -m pytest -q` (el
  taller entero) pasa.
- [ ] La planilla queda en `docs/etapa1-bigrama.png` y los números de la vara, para el tour, en el
  resumen del commit. **Commit:** "P4 etapa 1: verificación y planilla".

### Task 9: el PR de la etapa en `quixote-gpt`
- [ ] `python herramientas/exportar.py p04_minigpt quixote-gpt`; en `publico/quixote-gpt`, rama
  `etapa-1`, commit "Stage 1: text to numbers and the bigram", push y PR en inglés (qué trae,
  cómo probarlo, la vara medida, resultado de los tests).
- [ ] Revisión con el plugin code-review y el agente `revisor`, como comentarios del PR; lo que
  encuentren se arregla en el taller y se vuelve a exportar. El merge espera el OK de Lucas,
  después del chequeo de la etapa.
