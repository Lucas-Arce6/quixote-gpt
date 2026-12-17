# Etapa 3: entrenarlos en la GPU con fp16 (plan de implementación)

> **Para agentes:** ejecución nativa (como en las etapas 1 y 2), tarea por tarea, con tests
> primero. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** entrenar de verdad el GPT de fábrica (`GPTConfig()`: 6 bloques, 6 cabezas, 384 de
ancho, 256 letras de memoria, 10,8 millones de números) en la RTX 2060, con fp16, para los dos
Quijotes. Mientras entrena se ve la vara en el simulacro y cómo escribe; se guarda el mejor modelo
según el simulacro y las muestras de "aprendiendo a escribir" (el GIF del README). Al final, la
curva de estudio contra simulacro y la ficha de cada modelo. Perillas medidas: tamaño, memoria,
dropout, el Martín Fierro (se lo aprende de memoria) y fp16 contra fp32.

**Arquitectura:** el lazo de `minigpt/training.py` suma el calentamiento y la bajada del `lr`,
fp16 (`torch.autocast` y `GradScaler`), el recorte de la corrección y la nota del estudio en modo
examen. `minigpt/storage.py` guarda y carga un modelo con su ficha (lo van a usar `write.py` en la
etapa 4 y la lupa en la 5). `minigpt/plots.py` suma la curva. Programa nuevo: `train_gpt.py`.

**Stack:** el de las etapas 1 y 2 (Python 3.13, PyTorch 2.15.0+cu132, matplotlib 3.11.2, pytest
9.2.0, ruff 0.17.6). Ninguna dependencia nueva.

**Spec:** `docs/diseno.md` (secciones "Entrenar" y "Etapas").

## Decisiones de Claude (Lucas delega lo técnico; revisalas)
- **La receta del "baby GPT" de nanoGPT**, la referencia pública del diseño: `lr` 0,001 con 100
  pasos de calentamiento y bajada suave (coseno) hasta 0,0001 en el último paso, 5.000 pasos,
  tandas de 64 × 256, freno a los pesos grandes (`weight_decay` 0,1, solo en las planillas: no en
  los sesgos ni en las normalizaciones) y recorte de la corrección a 1 (`grad_clip`). Se confirma
  midiendo.
- **Las perillas nuevas no cambian las etapas 1 y 2.** De fábrica, `TrainConfig` sigue siendo el
  de antes (`lr` fijo, fp32, sin recorte): el bigrama y la atención dan lo mismo que ya se midió.
  La receta de arriba es `FACTORY_TRAINING`, en `train_gpt.py`.
- **fp16 solo en la GPU.** En la CPU (los tests) entrena en fp32 y lo dice. Un test con la GPU
  (se saltea si no hay) prueba que fp16 entrena.
- **La nota del estudio se toma en modo examen**, sobre un pedazo fijo del estudio del mismo largo
  que el simulacro (repartido por todo el libro). La sorpresa promedio de las tandas tiene el
  dropout prendido y sale más alta: no se puede comparar con el simulacro, y el síntoma de
  memorizar ("el estudio baja y el simulacro sube") necesita las dos curvas medidas igual.
- **El mejor modelo se guarda cada vez que mejora el simulacro** (`checkpoints/p04/<libro>.pt`,
  fp32): si se corta a la mitad, queda el mejor hasta ahí. Los modelos de la app van en fp16 a
  `models/` solo con `--models-dir` (los definitivos, al final de la etapa).
- **"Aprendiendo a escribir"**: una muestra en pasos más seguidos al principio, cuando más cambia
  (0, 25, 50, 100, 150, 200, 300, 400, 500, 700, 1.000, 1.500, 2.000, 3.000, 4.000 y 5.000). La
  misma semilla en todas (así lo único que cambia es el modelo, no el sorteo), 200 letras,
  temperatura 0,8 (un poco prudente: se lee mejor; la perilla es la etapa 4). La frase de arranque
  no está tal cual en el libro: "The knight turned to his squire and said" y "El caballero se
  volvió a su escudero y dijo".
- **El Martín Fierro**: La Ida (#14765) y La Vuelta (#15066) en un solo libro, en verso (sin pegar
  renglones), sin los números de estrofa, los números de canto ni el "FIN". `--book all` siguen
  siendo los dos Quijotes; el Fierro se pide por nombre.
- **El reparto en tres pilas se adapta al largo del libro:** bloques de 10.000 letras si el libro
  da para cinco vueltas de 20 bloques (los Quijotes: queda igual que antes); si es más corto, el
  bloque se achica (el Fierro: unos 1.900). Con bloques de 10.000 el Fierro no llegaba ni a una
  vuelta y el examen quedaba vacío.

## Restricciones globales
- Todo dentro de `proyectos/p04_minigpt/`. Sin dependencias nuevas.
- Tests en CPU con modelos de juguete y libros de mentira, salvo el test de fp16 (GPU, de un par
  de segundos). Todo el P4 en menos de un minuto.
- La pila de examen sigue sin mirarse (etapa 4).
- Checkpoints en `checkpoints/p04/`, corridas en `runs/p04/`, resúmenes en
  `experimentos/p04_entrenar.md`.

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **El `lr` de la bajada.** Calentamiento corrido un paso, o un coseno que termina por debajo
   del mínimo. Test con los números del calendario (paso 0, fin del calentamiento, mitad, final).
2. **fp16 que no corrige.** Si el `GradScaler` se salta todos los pasos (la cuenta se pasa de
   rango) el error no baja y no hay error visible. El test de la GPU exige que la sorpresa baje.
3. **El recorte antes de desescalar.** Con fp16 la corrección está multiplicada: recortarla sin
   `unscale_` antes la deja casi en cero.
4. **El freno a los pesos en los sesgos y normalizaciones.** Test: los grupos del optimizador.
5. **El mejor modelo y no el último.** La muestra final, la ficha y las copias de la app usan el
   mejor del simulacro. Test: el guardado coincide con el paso de la mejor nota.
6. **Cargar en otra máquina.** El modelo de la app se guarda en fp16 y se carga en fp32 en la CPU,
   sin `pickle` de objetos propios (`weights_only=True`).

---

### Task 1: perillas nuevas y el lazo con fp16
**Archivos:** `minigpt/config.py`, `minigpt/training.py`, `minigpt/text.py`, tests de config,
training y text.
- `TrainConfig`: `warmup_steps=0`, `schedule="constant"` (o `"cosine"`), `min_lr=1e-4`,
  `grad_clip=0.0` (0 = sin recorte), `precision="fp32"` (o `"fp16"`). Validaciones con mensaje.
- `learning_rate(step, cfg)`, `uses_fp16(cfg, device)`, grupos del optimizador,
  `train(..., extra_steps=())` y `EvalPoint` con `study` y `lr`. `sample_pile` en `text.py` y
  `split_three` con bloque adaptado.
- [ ] Tests que fallan; implementar; pasan. **Commit:** "P4 etapa 3: el lazo con fp16,
  calentamiento y bajada".

### Task 2: guardar y cargar un modelo con su ficha
**Archivos:** crear `minigpt/storage.py`, `tests/test_p04_storage.py`.
- `save_model(path, model, vocab, card, *, half=False)` y `load_model(path) -> Loaded` (modelo en
  modo examen y fp32, vocabulario y ficha).
- [ ] Tests: ida y vuelta da las mismas apuestas; en fp16 pesa la mitad y apuesta casi igual;
  archivo roto o de otra cosa explica. **Commit:** "P4 etapa 3: guardar y cargar un modelo".

### Task 3: la curva
**Archivos:** `minigpt/plots.py`, `tests/test_p04_plots.py`.
- `plot_training_curves(panels, path)`: estudio y simulacro por paso, el bigrama como línea de
  referencia y el mejor modelo marcado. Mirar la imagen y corregir.
- [ ] **Commit:** "P4 etapa 3: la curva de estudio contra simulacro".

### Task 4: el Martín Fierro
**Archivos:** `minigpt/books.py`, `get_book.py`, tests de books y get_book.
- [ ] Partes (`BookPart`), limpieza del verso, `QUIXOTES` para `--book all`; bajarlo y mirarlo.
  **Commit:** "P4 etapa 3: el Martín Fierro".

### Task 5: el programa `train_gpt.py`
**Archivos:** crear `train_gpt.py`, `tests/test_p04_train_gpt.py`; `.vscode/launch.json`.
- [ ] Tests con libros de mentira y un GPT de juguete; implementar; correrlo de verdad con los dos
  libros. Botones "Mini-GPT: entrenar el de fábrica" y "... con perillas (--set)".
  **Commit:** "P4 etapa 3: el programa de entrenamiento".

### Task 6: perillas medidas, modelos definitivos y tour
- [ ] Perillas en castellano con el agente `experimentador`: tamaño, memoria, dropout, el Fierro,
  fp32. Resumen en `experimentos/p04_entrenar.md`.
- [ ] Modelos definitivos a `models/` con `--models-dir`. Tour en `docs/tour-etapa-3.md` y la
  curva en `docs/etapa3-curvas.png`.
- [ ] `ruff`, tests del P4 y del taller. **Commit:** "P4 etapa 3: verificación, perillas y tour".

### Task 7: el PR de la etapa en `quixote-gpt`
- [ ] Exportar, rama `etapa-3`, PR en inglés, revisión (code-review y `revisor`) como comentarios.
  El merge espera el OK de Lucas, después del chequeo.
