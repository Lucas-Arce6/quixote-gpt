# P4 etapa 4: escribir (temperatura, sorteo y "¿copia el libro?") y el examen final

Fecha: 2026-12-17. Scripts: `proyectos/p04_minigpt/write.py` y `final_exam.py` (GPU RTX 2060).
Modelos: los de `proyectos/p04_minigpt/models/` (el GPT de fábrica de la etapa 3, guardado en el
paso 3.000, en fp16). Logs y tablas en `runs/p04/escribir/` y `runs/p04/examen/`.

## El examen final (la pila que nadie miró desde la etapa 1)

| Modelo | Inglés: simulacro | Inglés: examen | Castellano: simulacro | Castellano: examen |
|---|---:|---:|---:|---:|
| Al azar | 1 · 4,45 | 1 · 4,45 | 1 · 4,51 | 1 · 4,51 |
| La letra más común | 19 · 3,01 | 19 · 3,02 | 18 · 3,01 | 18 · 2,99 |
| Bigrama contado | 30 · 2,35 | 30 · 2,34 | 30 · 2,27 | 30 · 2,25 |
| **GPT de fábrica (paso 3.000)** | 65 · 1,13 | **67 · 1,09** | 64 · 1,16 | **64 · 1,17** |

De cada 100 letras, cuántas adivina a la primera · la sorpresa. La ventaja del simulacro por haber
elegido el modelo es más chica que la diferencia entre pedazos del libro: en inglés el examen
salió mejor que el simulacro. Tarda 11 segundos los dos libros.

## El barrido de temperaturas

5 textos de 600 letras por fila (semillas 0 a 4), frase "El caballero se volvió a su escudero y
dijo" / "The knight turned to his squire and said". "El libro de verdad": 20 pasajes de 600
letras de la pila de examen, contra la misma pila de estudio. Copiado = palabras en pedazos de 4
o más que están tal cual en el estudio; se repite = en tiras de 4 que ya escribió en el mismo
texto; inventa = palabras que no están en el estudio. Unos 3 minutos por libro.

| Temperatura | ES: se repite · copiado · más largo (máx.) · inventa | EN: se repite · copiado · más largo (máx.) · inventa |
|---|---|---|
| 0,2 | 13 % · 60 % · 7,2 (9) · 0 % | 9 % · 66 % · 6,6 (8) · 0 % |
| 0,5 | 1 % · 44 % · 6,0 (7) · 1 % | 1 % · 52 % · 6,6 (8) · 0 % |
| **0,8 (de fábrica)** | 1 % · 27 % · 5,2 (6) · 2 % | 1 % · 32 % · 6,2 (9) · 1 % |
| 1,0 | 0 % · 13 % · 4,0 (5) · 4 % | 0 % · 26 % · 5,6 (7) · 2 % |
| 1,2 | 0 % · 10 % · 4,2 (5) · 7 % | 0 % · 9 % · 4,0 (5) · 6 % |
| 1,5 | 0 % · 2 % · 3,6 (4) · 19 % | 0 % · 4 % · 3,6 (5) · 14 % |
| 1,0 con top_k=1 | 23 % · 73 % · 7,0 (7) · 0 % | 55 % · 96 % · 8,0 (8) · 0 % |
| 1,5 con top_k=5 | 0 % · 21 % · 4,8 (6) · 5 % | 0 % · 16 % · 4,6 (5) · 4 % |
| **El libro de verdad** | 0 % · 21 % · 5,3 (8) · 4 % | 0 % · 27 % · 5,7 (11) · 2 % |

**Lectura:**

- Fría (0,2 y `top_k=1`): se repite ("¿quién sois, o quién sois, o quién sois?", "el de la
  Mancha, el de la Mancha") y se pega a las frases más comunes del libro, pero sin pedazos largos:
  no recita, da vueltas por el camino más trillado.
- 0,8 y 1,0 copian como el libro contra sí mismo o menos: escriben a su manera.
- Caliente (1,5): una de cada 5 palabras no existe en castellano.
- `top_k=5` a 1,5 deja los cuatro números casi iguales a los del libro de verdad: variedad sin
  delirio.
- En inglés copia un poco más que el libro a 0,8 (32 % contra 27 %): las frases hechas de la
  traducción ("said Sancho", "your worship"). Un texto suelto (semilla 0) tuvo un pedazo de 9
  palabras, "I would have you know if you don't": una frase hecha, no una recitación. Por eso
  "recita" pide más del doble del pedazo más largo del libro (en promedio), no solo pasar el
  máximo.

## El que recita: el Martín Fierro guardado al final

`train_gpt.py --book fierro --set steps=3000 --keep last` (11,1 min, en paralelo con el barrido):
el mejor fue el paso 600 (simulacro 1,54, 53 de cada 100) y el último, el guardado, quedó en
simulacro 3,57 (54 de cada 100) y estudio 0,24 (96 de cada 100). Con `write.py --model
checkpoints/p04/fierro-ultimo/fierro.pt` a 0,8 escribe el canto I tal cual desde "No tengo
cuándo acabar": **118 palabras seguidas copiadas, 100 % del texto**, contra 3 % copiado y 3,4
palabras de pedazo más largo (promedio) en el libro de verdad. Lectura: "recita".

La nota "de cada 100" casi no cambia (53 → 54) mientras la sorpresa se triplica: el memorizado
le erra con toda la seguridad. La sorpresa es la que separa.

## Detalle de la revisión que cambió números

Antes de la revisión, el índice y los pasajes se armaban con las pilas pegadas (los tramos del
libro uno detrás del otro): en cada unión aparecía una "frase" que el libro no tiene. Con el
índice y los pasajes tramo por tramo, el libro de verdad en castellano pasó de 23 % a 21 % de
copiado y de 5 % a 4 % de inventadas; en el Fierro (tramos de unas 1.900 letras) la diferencia
es más grande.
