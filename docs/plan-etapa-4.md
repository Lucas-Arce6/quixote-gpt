# Etapa 4: escribir (temperatura, sorteo y "¿copia el libro?") (plan de implementación)

> **Para agentes:** ejecución nativa (como en las etapas 1 a 3), tarea por tarea, con tests
> primero. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** que los dos GPT de fábrica (los de `models/`) escriban con las perillas del sorteo
(temperatura y `top_k`), que cada texto pase por el control de "¿copia el libro?" al lado de una
vara honesta (el propio libro contra sí mismo) y que se tome, una sola vez, el examen final (la
tercera pila, que nadie miró hasta ahora).

**Arquitectura:** `minigpt/sampling.py` suma `top_k` y las chances de la próxima letra después
del sorteo. `minigpt/copycheck.py` (nuevo) busca en el libro los pedazos copiados, lo que se
repite y las palabras que no existen. `minigpt/plots.py` suma las barras de la temperatura.
Programas nuevos: `write.py` (escribir y el barrido de temperaturas) y `final_exam.py` (el
examen). `train_gpt.py` suma `--keep last` (guardar el último en vez del mejor), para tener un
modelo que recita y ver que el control lo detecta.

**Stack:** el de las etapas 1 a 3. Ninguna dependencia nueva.

**Spec:** `docs/diseno.md` (secciones "Escribir", "¿Copia el libro?" y "Etapas").

## Lo medido antes de decidir (castellano, 5 textos de 600 letras por fila, en la 2060)
- Escribir 600 letras con el de fábrica en la GPU: unos 4 segundos (7 ms por letra).
- Texto de verdad del libro que el modelo nunca vio (20 pasajes de la pila de examen), comparado
  con el estudio: 23 % de sus palabras están en pedazos de 4 palabras o más que también están en
  el estudio, el pedazo más largo tiene 5,5 palabras en promedio (9 el máximo) y 5 % de las
  palabras no aparecen en el estudio (nombres y palabras raras). Con 3 palabras, 51 %; con 6, 4 %.
- El modelo: a 0,2 se repite ("¿quién sois, o quién sois, o quién sois?") y 60 % cae en pedazos
  del libro; a 0,8, 27 % (como el libro), el más largo 6 palabras, 1,7 % de palabras inventadas;
  a 1,5, 2 % copiado y 19 % de palabras que no existen ("hóec", "cefbel").

## Decisiones de Claude (Lucas delega lo técnico; revisalas)
- **"¿Copia el libro?" se mide por palabras**, sin mayúsculas ni signos ("Señor, dijo" es igual a
  "señor dijo"): así no se escapa una copia por una coma. Un pedazo copiado es una tira de 4
  palabras o más seguidas que está tal cual en el libro (la perilla `min_words`).
- **Se compara con lo que estudió** (la pila de estudio, el 90 % del libro): es lo único que pudo
  haber memorizado. La página de la etapa 5 usa el mismo índice.
- **La vara honesta: el libro contra sí mismo.** Hasta Cervantes "se copia": frases como "que no
  se le" o "respondió don Quijote" están mil veces. Por eso cada número del control va al lado del
  mismo número medido en pasajes de la pila de examen (texto real que el modelo nunca vio), del
  mismo largo, contra el mismo estudio. Si el modelo copia como el libro, escribe a su manera; si
  tiene un pedazo más largo que cualquiera del libro o copia el doble, recita.
- **Tres síntomas, tres números:** se repite (tiras de 4 palabras que ya escribió en el mismo
  texto: "de la de la de la"), copia (contra el estudio) e inventa (palabras que no están en el
  estudio). La temperatura los mueve: baja = se repite, alta = inventa.
- **Lo que se juzga es lo que escribió el modelo**: la frase de arranque no cuenta y las palabras
  cortadas en los bordes (la letra 600 cae en el medio de una palabra) se descartan.
- **`top_k=0` son todas las letras**; `top_k=1` es "siempre la favorita" (no importa la
  temperatura). Con temperatura alta, `top_k` chico salva el delirio: corta las letras locas.
- **De fábrica, temperatura 0,8, 600 letras y semilla 0**, en `WriteConfig` (con `--set`). La
  frase de arranque es la de "aprendiendo a escribir" (no está en el libro): se muda de
  `train_gpt.py` a `minigpt/books.py` (`WRITING_STARTS`) para que la usen los dos programas.
- **El barrido de temperaturas** (`write.py --sweep`): 0,2 / 0,5 / 0,8 / 1,0 / 1,2 / 1,5, más
  "siempre la favorita" (`top_k=1`) y "1,5 pero entre las 5 mejores"; 5 textos por fila (semillas
  0 a 4) y la fila del libro de verdad (20 pasajes). Deja la tabla en markdown y las barras de la
  temperatura en PNG.
- **El examen final** (`final_exam.py`): las cuatro varas (azar, la letra más común, el bigrama y
  el GPT de `models/`, el que va a la app) en el simulacro y en el examen, para los dos libros. Se
  corre una vez y se anota.
- **`--keep last`** en `train_gpt.py`: guarda el último modelo en vez del mejor. Con el Martín
  Fierro (`--book fierro --set steps=3000 --keep last`) da el modelo que recita: la prueba de que
  el control detecta una copia de verdad.

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **Pedazos que cruzan palabras.** "la mancha" no puede contar como copia de "la manchada":
   la búsqueda es por palabras enteras (con espacios a los dos lados).
2. **La frase de arranque contando como copia** o la palabra cortada del final como inventada.
3. **`top_k` que deja afuera a la favorita** o que con empate deja más de k.
4. **El examen que se cuela en el estudio** del índice o en las varas: las varas se arman con el
   estudio, como en la etapa 3.
5. **Un modelo que no es de ese libro:** la huella del libro de la ficha tiene que coincidir.

---

### Task 1: `top_k` y las chances después del sorteo
**Archivos:** `minigpt/sampling.py`, `tests/test_p04_sampling.py`.
- [x] `chances(logits, temperature, top_k)`, `letter_chances(model, ids, ...)` y `generate(...,
  top_k=0)`. **Commit:** "P4 etapa 4: top_k y las chances del sorteo".

### Task 2: el control de "¿copia el libro?"
**Archivos:** crear `minigpt/copycheck.py`, `tests/test_p04_copycheck.py`.
- [x] `BookIndex`, `check(...) -> CopyReport`, `summarize`, `mark` y `passages`.
  **Commit:** "P4 etapa 4: el control de ¿copia el libro?".

### Task 3: perillas de escribir y las barras de la temperatura
**Archivos:** `minigpt/config.py`, `minigpt/books.py`, `minigpt/plots.py` y sus tests.
- [x] `WriteConfig`, `WRITING_STARTS`, `plot_temperature_bars`. Mirar la imagen y corregir.

### Task 4: `write.py`
**Archivos:** crear `write.py`, `tests/test_p04_write.py`; `.vscode/launch.json`.
- [x] Escribir un texto y el barrido, con libros y modelos de juguete en los tests. Botones
  "Mini-GPT: escribir", "... con perillas (--set)" y "... barrido de temperaturas".

### Task 5: `final_exam.py` y `--keep last`
**Archivos:** crear `final_exam.py`, `tests/test_p04_final_exam.py`; `train_gpt.py` y su test.
- [x] El examen con modelos de juguete; `--keep last` guarda el último paso. Botón "Mini-GPT: el
  examen final".

### Task 6: correrlo de verdad, perillas y tour
- [x] `write.py` y `--sweep` con los dos libros, el examen, el Fierro que recita. Resumen en
  `experimentos/p04_escribir.md`, tour en `docs/tour-etapa-4.md`.
- [x] `ruff`, tests del P4 y del taller. **Commit:** "P4 etapa 4: verificación, perillas y tour".

### Task 7: el PR de la etapa en `quixote-gpt`
- [x] Exportar, rama `etapa-4`, PR en inglés, revisión (code-review y `revisor`) como comentarios.
  El merge espera el OK de Lucas, después del chequeo.
