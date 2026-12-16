# Etapa 2: la atención y el mini-GPT, pieza por pieza (plan de implementación)

> **Para agentes:** ejecución nativa (como en la etapa 1), tarea por tarea, con tests primero.
> Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** el mini-GPT escrito por nosotros en PyTorch, pieza por pieza y cada una con su
test: una cabeza de atención (que nunca mira el futuro), varias cabezas, el bloque y el GPT
entero. Un entrenamiento corto en la GPU (un par de minutos por libro) que ya le gana al bigrama,
y el mapa de atención de una frase antes y después de entrenar.

**Arquitectura:** `minigpt/model.py` con `causal_attention` (una cabeza: preguntas, etiquetas y
contenidos), `MultiHeadAttention`, `FeedForward`, `Block` y `GPT`. El GPT cumple el mismo trato
que el bigrama (`forward(idx (B, T)) -> logits (B, T, V)`), así el lazo, la vara y la escritura
de la etapa 1 sirven sin cambios; con `return_attention=True` devuelve además a dónde miró cada
cabeza de cada capa `(B, capas, cabezas, T, T)`, que es lo que dibuja el mapa y lo que va a
mostrar la lupa. Programa nuevo: `attention_demo.py`.

**Stack:** el mismo de la etapa 1 (Python 3.13, PyTorch 2.15.0+cu132, matplotlib 3.11.2, pytest
9.2.0, ruff 0.17.6). Ninguna dependencia nueva.

**Spec:** `proyectos/p04_minigpt/docs/diseno.md` (sección "El mini-GPT").

## Medido antes del plan (16/12, RTX 2060, tanda 64 × 256 letras, 91 letras distintas)
Dos maneras de armar las cabezas, con el tamaño de fábrica (6 bloques, 6 cabezas, 384 de ancho:
10,81 millones de números) y uno chico (4 × 4 × 256: 3,27 millones):

| Cabezas | 6×6×384 fp32 | 6×6×384 fp16 | 4×4×256 fp32 | 4×4×256 fp16 |
|---|---|---|---|---|
| Una por una (una lista de cabezas) | 327 ms · 2,90 GB | 205 ms · 3,72 GB | 117 ms | 75 ms |
| Todas de una vez (repartiendo el ancho) | 292 ms · 2,86 GB | 133 ms · 2,33 GB | 107 ms | 55 ms |

**Decisión de Claude:** todas las cabezas de una vez. En fp16 (la etapa 3) es 1,5 veces más
rápido y gasta 1,4 GB menos (11 minutos de entrenamiento en vez de 17). Para que se siga viendo
"una cabeza", la cuenta de una cabeza es una función aparte (`causal_attention`) y un test prueba
que las cabezas juntas dan exactamente lo mismo que cada cabeza sola, puestas lado a lado.

## Cambio durante la ejecución: la demo entrena un GPT de bolsillo
Medido con el programa terminado (fp32, 2060): el GPT de fábrica (10,8 millones) da unos 500
pasos en 2 minutos y medio, y en ese tiempo **se queda en la meseta del bigrama**: en castellano
despega en el paso 300 y llega a 1,91 (42 de cada 100), pero en inglés termina en 2,31 contra
2,35 del bigrama (31 de cada 100). Subir el `lr` sin calentamiento empeora (0,002: 2,36; 0,003:
2,39). Un GPT de bolsillo (4 bloques, 4 cabezas, 256 de ancho: 3,3 millones) da 1.000 pasos en 2
minutos, despega en el paso 300 y llega a 1,36 en inglés (58 de cada 100). **Decisión de
Claude:** `attention_demo.py` entrena el de bolsillo (`DEMO_GPT`, 1.000 pasos); `GPTConfig()`
sigue siendo el de fábrica, que se entrena de verdad en la etapa 3 con fp16 y más tiempo. "El
grande en el mismo tiempo" queda como perilla (`--set n_layer=6 n_head=6 n_embd=384 steps=500`).

## Decisiones de Claude (Lucas delega lo técnico; revisalas)
- **`block_size` vive en una sola caja.** Hoy está en `TrainConfig`, pero es la memoria del modelo:
  pasa a `GPTConfig` (y a `BigramConfig` para el bigrama, al que le da igual: es el largo de sus
  pedazos). `train()` lo recibe aparte (`block_size=`), igual que `evaluate` y `generate`
  (`context=`). Así `--set block_size=128` cambia el modelo y sus tandas a la vez, y nunca una
  sola (lo pidió la revisión de la etapa 1).
- **La red de "pensar solo" usa ReLU**, la misma neurona de la red del P2 (GPT-2 usa GELU, una
  ReLU redondeada; a este tamaño no cambia nada y así es la misma pieza que ya conoce).
- **Sin dropout adentro de la atención**: solo a la salida de cada pieza y en la entrada (como el
  "baby GPT" de nanoGPT, menos una perilla escondida). La perilla es una sola: `dropout`.
- **Pesos iniciales chicos** (normal con desvío 0,02, como GPT-2): el GPT recién nacido apuesta
  casi parejo y su sorpresa es la del azar (4,51 en castellano). Es la alarma de la etapa 1: si un
  modelo recién nacido da otra cosa, algo está roto. Test.
- **La salida no comparte números con la entrada** (GPT-2 sí, *weight tying*): con 91 letras son
  35.000 números de 10,8 millones, y así cada pieza es una sola cosa.
- **En esta etapa se entrena en fp32** (sin `autocast`): fp16, el calentamiento del `lr` y el
  mejor modelo guardado son la etapa 3. El entrenamiento corto del programa se ajusta con lo
  medido para que tarde un par de minutos por libro (ver Task 4).
- **El mapa**: para una frase corta, una planilla por cabeza (fila = la letra que adivina,
  columna = la letra que miró, más oscuro = más miró), las cabezas de una capa en una fila "antes
  de entrenar" y otra "después". El triángulo de arriba queda en blanco: es el futuro. Qué capa
  se muestra de fábrica se elige mirando los mapas (perilla `--layer`). Misma paleta de tinta de
  la etapa 1.

## Restricciones globales (las de la etapa 1, más estas)
- Todo dentro de `proyectos/p04_minigpt/`. Sin dependencias nuevas.
- Atención calculada a mano (no `F.scaled_dot_product_attention`), para poder devolver sus pesos.
- Tests en CPU con modelos de juguete; todo el P4 en menos de un minuto. Nada de entrenar de
  verdad en los tests.
- El programa llama `torch.manual_seed(seed)` antes de construir el GPT (los pesos iniciales se
  sortean al construirlo; `train()` ya fija el dropout).
- La pila de examen sigue sin mirarse (etapa 4).

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **Mirar el futuro.** Si la máscara está corrida un lugar o se aplica después del promedio, el
   modelo "adivina" la letra que ya ve y la sorpresa baja muchísimo sin que escriba mejor. Tests:
   cambiar letras posteriores no cambia nada de las anteriores, en una cabeza y en el GPT entero.
2. **Cabezas mezcladas.** Al repartir el ancho entre cabezas, un `view` en el orden equivocado
   mezcla números de cabezas distintas y todo sigue andando, peor. Test: juntas = sueltas.
3. **Pedazo más largo que la memoria.** La tabla de posiciones tiene `block_size` filas: con un
   pedazo más largo, error que lo dice (no un `IndexError` de PyTorch). `generate` ya recorta a
   `context`.
4. **El mapa en modo entrenamiento.** Con el dropout prendido el mapa cambia en cada corrida: el
   mapa se toma con el modelo en modo examen (`eval`) y se devuelve como estaba.
5. **Letras que el libro no tiene en la frase del mapa** (`--phrase`): mensaje claro, sin traceback.

---

### Task 1: `block_size` a una sola caja y `GPTConfig`

**Archivos:** modificar `minigpt/config.py`, `minigpt/training.py`, `bigram_demo.py`,
`tests/test_p04_config.py`, `tests/test_p04_training.py`, `tests/test_p04_bigram_demo.py`.

- Produce: `GPTConfig(block_size=256, n_layer=6, n_head=6, n_embd=384, dropout=0.2)`; valida
  enteros de 1 para arriba, `n_embd` divisible por `n_head` (el mensaje dice cuánto le toca a cada
  cabeza) y `0 <= dropout < 1`.
- `TrainConfig` pierde `block_size`; `BigramConfig` lo gana (256). `train(model, splits, cfg, *,
  block_size, on_eval=None)`.
- [ ] Tests que fallan: `test_gpt_defaults`, `test_gpt_invalid_values_explain` (`n_head=5`,
  `dropout=1`, `n_layer=0`), `test_block_size_lives_in_one_box` (`split_overrides` con
  `TrainConfig` y `GPTConfig`, y con `TrainConfig` y `BigramConfig`, no da TypeError).
- [ ] Implementar, adaptar los tests de la etapa 1, todo pasa. **Commit:** "P4 etapa 2: block_size
  en una sola caja y GPTConfig".

### Task 2: el mini-GPT pieza por pieza

**Archivos:** crear `minigpt/model.py`, `tests/test_p04_model.py`.

- Produce: `causal_attention(query, key, value) -> (out, weights)` (sirve para una cabeza o para
  todas: las cuentas van en las dos últimas dimensiones); `MultiHeadAttention(cfg)`,
  `FeedForward(cfg)`, `Block(cfg)` (cada uno devuelve también los pesos de su atención si es
  atención); `GPT(vocab_size, cfg)` con `forward(idx, return_attention=False)`,
  `block_size` y `count_parameters(model)`.
- [ ] Tests que fallan:
  - `test_one_head_never_looks_ahead` y `test_gpt_never_looks_ahead` (cambiar letras posteriores
    no cambia las salidas anteriores).
  - `test_attention_rows_add_up_and_skip_the_future` (cada fila suma 1; arriba de la diagonal, 0;
    la primera letra solo se mira a sí misma).
  - `test_heads_together_equal_heads_alone` (las cabezas juntas = cada cabeza sola con su parte
    de los pesos, puestas lado a lado).
  - `test_shapes` (logits `(B, T, V)`; atención `(B, capas, cabezas, T, T)`).
  - `test_newborn_gpt_guesses_like_random` (sorpresa a menos de 0,1 del azar).
  - `test_factory_size` (tamaño de fábrica con 91 letras: entre 10,7 y 10,9 millones).
  - `test_too_long_piece_explains` (ValueError que nombra `block_size`).
  - `test_same_seed_same_gpt` y `test_eval_mode_is_repeatable` (en modo examen, sin dropout, dos
    pasadas dan lo mismo).
  - `test_gpt_learns_more_than_the_bigram` (con un GPT de juguete y el texto repetido de la etapa
    1, en CPU: en pocos cientos de pasos baja bastante más que el bigrama contado, porque mira
    más de una letra para atrás).
  - `test_generate_with_gpt` (escribe con `generate(..., context=block_size)`, aunque el comienzo
    sea más largo que la memoria).
- [ ] Implementar con comentarios en las partes centrales (la pregunta, la etiqueta y el
  contenido; la máscara; los atajos). Pasan. **Commit:** "P4 etapa 2: el mini-GPT pieza por
  pieza".

### Task 3: el mapa de atención en imagen

**Archivos:** modificar `minigpt/plots.py`; test en `tests/test_p04_plots.py`.

- Produce: `plot_attention_maps(phrase, before, after, path, *, title, layer, after_label)` donde
  `before` y `after` son `(cabezas, T, T)`. Una fila por momento, una planilla por cabeza; el
  futuro en blanco y señalado en la primera planilla.
- [ ] Tests que fallan: `test_attention_plot_writes_png`, `test_attention_plot_rejects_wrong_size`
  (la frase y los mapas no coinciden: ValueError).
- [ ] Implementar; mirar la imagen y corregir hasta que se lea de un vistazo (letras legibles en
  los dos ejes). **Commit:** "P4 etapa 2: el mapa de atención".

### Task 4: el programa `attention_demo.py`

**Archivos:** crear `attention_demo.py`, `tests/test_p04_attention_demo.py`; modificar
`.vscode/launch.json` (raíz).

- Produce: `GPT_TRAINING` (un `TrainConfig` corto, medido: un par de minutos por libro en la 2060)
  y `run_book(source, text, train_cfg, gpt_cfg, phrase, layer, say=print) -> AttentionResult`;
  `main(argv=None) -> int` con `--book {quixote-en,quijote-es,all}` (de fábrica `all`),
  `--phrase` (de fábrica una por idioma), `--layer` (de fábrica la que mejor se lea), `--set`
  (repartido entre `TrainConfig` y `GPTConfig`), `--books-dir`, `--out` (de fábrica
  `runs/p04/atencion`). Deja `atencion-<libro>.png` y `resumen.md`.
- Lo que imprime por libro: el tamaño del GPT (millones de números), la vara de las varas de la
  etapa 1 (al azar, letra más común, bigrama contado), una línea por medición ("paso 200 ·
  sorpresa 2,05 · bigrama: 2,27 · 48 s"), la tabla con el mini-GPT abajo y lo que escribe.
- [ ] Tests que fallan (libros de mentira, GPT de juguete en CPU): `test_demo_writes_maps_and_summary`,
  `test_demo_prints_the_table`, `test_demo_one_book`, `test_bad_knob_exits_cleanly`
  (`n_head=5`, `nope=1`), `test_phrase_with_unknown_letter_exits_cleanly`,
  `test_phrase_longer_than_memory_exits_cleanly`, `test_layer_out_of_range_exits_cleanly`,
  `test_demo_survives_cp1252_stdout`.
- [ ] Implementar. Correrlo de verdad en la GPU con los dos libros y anotar la vara; elegir la capa
  de fábrica mirando los mapas. Botones "Mini-GPT: la atención" y "Mini-GPT: la atención con
  perillas (--set)". **Commit:** "P4 etapa 2: el programa de la atención".

### Task 5: verificación
- [ ] `ruff check .` y `ruff format --check .` limpios; `python -m pytest proyectos/p04_minigpt -q`
  en menos de un minuto; `python -m pytest -q` del taller entero pasa.
- [ ] El mapa queda en `docs/etapa2-atencion.png`. **Commit:** "P4 etapa 2: verificación y mapa".

### Task 6: el PR de la etapa en `quixote-gpt`
- [ ] `python herramientas/exportar.py p04_minigpt quixote-gpt`; en `publico/quixote-gpt`, rama
  `etapa-2`, commit "Stage 2: attention and the mini-GPT", push y PR en inglés (qué trae, cómo
  probarlo, la vara medida, los tests).
- [ ] Revisión con el plugin code-review y el agente `revisor`, como comentarios del PR; lo que
  encuentren se arregla en el taller y se vuelve a exportar. El merge espera el OK de Lucas,
  después del chequeo de la etapa.
