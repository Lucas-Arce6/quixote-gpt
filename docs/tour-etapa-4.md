# Tour de la etapa 4: escribir (temperatura, sorteo y "¿copia el libro?")

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y qué
síntoma da si anda mal.

![Las chances de la próxima letra después de "—Señor, ", con tres temperaturas](etapa4-temperatura.png)

**La idea de la etapa:** el GPT de la etapa 3 sabe apostar a la próxima letra. Para escribir, tira
un dado cargado con esas apuestas, agrega la letra que salió y vuelve a empezar. Esta etapa suma
las dos perillas del dado (la temperatura y `top_k`), un control honesto de si lo que escribe es
inventado o copiado del libro, y la nota de verdad: el examen final, la pila que nadie miró desde
la etapa 1.

## El examen final (la nota honesta)

| Modelo | Inglés: simulacro | Inglés: **examen** | Castellano: simulacro | Castellano: **examen** |
|---|---:|---:|---:|---:|
| Al azar | 1 · 4,45 | 1 · 4,45 | 1 · 4,51 | 1 · 4,51 |
| La letra más común | 19 · 3,01 | 19 · 3,02 | 18 · 3,01 | 18 · 2,99 |
| Bigrama contado | 30 · 2,35 | 30 · 2,34 | 30 · 2,27 | 30 · 2,25 |
| **GPT de fábrica (paso 3.000)** | 65 · 1,13 | **67 · 1,09** | 64 · 1,16 | **64 · 1,17** |

(de cada 100 letras, cuántas adivina a la primera · la sorpresa)

El simulacro eligió qué momento del entrenamiento se guardaba, así que su nota podía salir un poco
optimista. El examen no participó de ninguna decisión. Resultado: en castellano, casi igual (1,16
contra 1,17); en inglés, **el examen salió mejor** (1,09). La ventaja del simulacro por haber
elegido es más chica que la diferencia entre un pedazo del libro y otro: hay capítulos más fáciles
de adivinar que otros. Esa es la nota que va al README: **67 y 64 de cada 100 letras de texto que
nunca vio**.

## 1. El dado cargado: la temperatura (`minigpt/sampling.py`, `chances`)
- **Qué hace:** antes de tirar el dado, estira o aplasta las diferencias entre las apuestas. Es
  como el carácter de quien escribe:
  - **Fría (0,2 a 0,5): prudente.** La favorita se lleva casi todo (en la imagen de arriba, la "e"
    pasa de 24 % a 49 %). Escribe correcto pero siempre lo mismo, y termina en un loop.
  - **1: tal cual apuesta el modelo.**
  - **Caliente (1,5): alocado.** Las chances se emparejan: "las otras 83 letras" pasan de 18 % a
    33 %, y salen letras que no van. Inventa palabras.
- **Recibe → devuelve:** las apuestas crudas del modelo para la próxima letra → la chance de cada
  letra en el sorteo (suman 100 %).
- **Perilla:** `temperature` en `WriteConfig` (0,8 de fábrica: un poco prudente, se lee mejor).
- **Síntoma si anda mal:** "escribe siempre lo mismo" (`de la de la de la`) = muy fría, subila.
  "Escribe palabras que no existen" = muy caliente, bajala (o usá `top_k`).

## 2. Sacar las caras locas del dado: `top_k` (`chances`)
- **Qué hace:** deja en el dado solo las k letras que más apuesta; las demás no pueden salir. Es
  pedirle a alguien que elija entre sus 5 primeras ideas, nunca la número 40. Con `top_k=1` sale
  siempre la favorita (y no importa la temperatura). Con 0, todas.
- **Perilla:** `top_k` (0 de fábrica).
- **Para qué sirve:** combinado con una temperatura alta, da variedad sin delirio: el dado se
  empareja, pero solo entre letras razonables (ver la tabla del barrido).
- **Síntoma si anda mal:** `top_k=1` escribe el mismo texto con cualquier semilla y cae en loops
  enseguida.

## 3. Escribir letra por letra (`generate`)
- **Qué hace:** el lazo de siempre (desde la etapa 1): el modelo mira las últimas 256 letras, da
  sus apuestas, se carga el dado, se tira, se agrega la letra y vuelta a empezar. 600 letras son
  600 vueltas: unos 4 segundos en tu GPU.
- **La semilla:** el dado es de mentira, sale de una lista de números al azar que arranca en la
  semilla. La misma semilla con las mismas perillas escribe el mismo texto, letra por letra.
- **Perillas:** `letters` (600), `seed` (0) y la frase de arranque (`--start`).

## 4. Las barras de la próxima letra (`letter_chances` y `plot_temperature_bars`)
- **Qué hace:** es el adelanto de la lupa de la etapa 5: para un texto, las letras candidatas con
  su barra, con el dado ya cargado. La imagen de arriba es eso, con tres temperaturas.
- **Recibe → devuelve:** el modelo y un texto → la chance de cada letra (el gráfico, con
  `write.py --sweep`).

## 5. ¿Copia el libro? (`minigpt/copycheck.py`, `check`)
- **Qué hace:** busca en lo que estudió el modelo (la pila de estudio) cada tira de palabras de lo
  que escribió. Mira por palabras enteras, sin mayúsculas ni signos: "Señor, dijo" es lo mismo
  que "señor dijo", y "la manch" no aparece dentro de "la mancha". Para no buscar cada tira desde
  cero, avanza como una oruga: la cola nunca va para atrás (si desde la palabra 3 lo copiado llega
  hasta la 9, desde la 4 llega por lo menos hasta la 9).
- **Recibe → devuelve:** un texto y el índice del libro → tres números y sus ejemplos:
  - **Copiado:** la parte de las palabras que cae en pedazos de 4 palabras o más que están tal
    cual en el libro, y el pedazo más largo. En la consola van entre corchetes.
  - **Se repite:** la parte que cae en tiras de 4 palabras que ya había escrito en el mismo texto.
  - **Inventa:** las palabras que no están en el libro ("maldicias", "hóec").
- **Ojo con los bordes:** no se juzga la frase de arranque (la puso uno, no el modelo) ni la
  palabra cortada del final (la letra 600 cae donde cae).
- **Perilla:** `min_words` (4).

## 6. La vara honesta: el libro contra sí mismo (`control` en `write.py`)
- **Qué hace:** ¿27 % copiado es mucho? Depende: hasta Cervantes "se copia". Frases como "que no
  se le" o "respondió don Quijote" están mil veces. Entonces cada número va al lado del mismo
  número medido en **20 pasajes de verdad del libro que el modelo nunca vio** (la pila de
  examen), del mismo largo, contra el mismo estudio y con los mismos bordes. Es la comparación
  justa: si el modelo copia como el libro, escribe a su manera; si copia mucho más, recita.
- **Detalle que encontró la revisión:** las pilas son tramos del libro pegados (18 bloques de
  estudio, uno de simulacro, uno de examen...). Si se buscan frases en la pila pegada, la última
  palabra de un tramo y la primera del siguiente forman una "frase" que el libro no tiene. Por eso
  el índice y los pasajes van tramo por tramo (`split_stretches`).

## 7. La lectura (`reading` en `write.py`)
- **Qué hace:** pasa los números a una frase, siempre comparando con el libro de verdad:
  - **Recita:** su pedazo copiado más largo es más del doble que el de los pasajes del libro (en
    promedio). Un poco más largo no alcanza: puede ser una frase hecha (en inglés salió una de 9
    palabras: "I would have you know if you don't").
  - **Se pega al libro:** copia más del doble que el libro.
  - **Se repite** y **inventa palabras**, con la misma idea.
  - Si no pasa nada de eso: "escribe a la manera del libro, sin copiarlo".

## 8. El examen final (`final_exam.py`)
- **Qué hace:** les toma la prueba a las cuatro varas en el simulacro y en el examen, con los
  modelos de `models/` (los mismos que va a usar la lupa). Se corre una vez y se anota (arriba).
- **Ojo:** antes de tomar el examen comprueba que el libro sea el mismo con el que entrenó (la
  huella) y que el reparto en tres pilas sea el mismo (desde esta etapa va en la ficha). Si no,
  el examen podría tener texto que el modelo estudió.

## 9. Guardar el último en vez del mejor (`train_gpt.py --keep last`)
- **Qué hace:** de fábrica se guarda el mejor momento según el simulacro. Con `--keep last` se
  guarda el último, aunque haya empeorado. Sirve para ver por qué conviene elegir: el Martín
  Fierro entrenado 3.000 pasos y guardado al final **recita** (ver abajo).
- **Ojo:** mientras entrena igual guarda el mejor (por si se corta), y su ficha lo dice.

## 10. Los programas (`write.py` y `final_exam.py`)
- `write.py`: los dos Quijotes escriben y pasan por el control. Con `--sweep`, el barrido de
  temperaturas (5 textos por fila) y las barras. Con `--model`, cualquier modelo guardado (el
  libro sale de su ficha). Botones de VS Code: "Mini-GPT: escribir", "... con perillas (--set)" y
  "... barrido de temperaturas".
- `final_exam.py`: la tabla de arriba. Botón "Mini-GPT: el examen final".

## Lo medido: la temperatura (castellano)

La misma frase ("El caballero se volvió a su escudero y dijo"), 5 textos de 600 letras por fila
(semillas 0 a 4). La última fila es la vara: 20 pasajes de verdad del libro que el modelo nunca
vio. El detalle, con un ejemplo por fila, en `docs/experiments/p04_escribir.md`.

| Temperatura | Se repite | Copiado | El más largo (máx.) | Inventa | Lectura | Cómo arranca |
|---|---:|---:|---:|---:|---|---|
| 0,2 (muy prudente) | **13 %** | **60 %** | 7,2 (9) | 0 % | se pega al libro; se repite | `—Señor, ¿quién sois el que dices, o quién sois, o quién sois, quién sois?` |
| 0,5 (prudente) | 1 % | 44 % | 6,0 (7) | 1 % | se pega al libro | `—Señor, ¿no te ha de haber de ser así, porque no podrá haber menester...` |
| **0,8 (de fábrica)** | 1 % | 27 % | 5,2 (6) | 2 % | escribe a la manera del libro | `—«Y que creo que se vio que Lotario le acabó sobre el cuerpo...` |
| 1,0 (tal cual) | 0 % | 13 % | 4,0 (5) | 4 % | escribe a la manera del libro | `—«Y que creo no menos se ha de echar ruego, así en este punto...` |
| 1,2 (arriesgado) | 0 % | 10 % | 4,2 (5) | 7 % | escribe a la manera del libro | `—«Y que, puesto que deseaba Lotario, ruin prisión de nadie...` |
| 1,5 (alocado) | 0 % | 2 % | 3,6 (4) | **19 %** | inventa palabras | `—«Y que, repantida por el Cd laer, norte soy, viendo, ciego...` |
| 1,0 con `top_k=1` (siempre la favorita) | **23 %** | **73 %** | 7,0 (7) | 0 % | se pega al libro; se repite | `—Señor, el de la Mancha, el de la Mancha, el de la Mancha...` |
| 1,5 con `top_k=5` | 0 % | 21 % | 4,8 (6) | 5 % | escribe a la manera del libro | `—Señor, ¿esa cosa en vientre vuestros pastoras? —No, por cierto —replicó don Quijote—...` |
| **El libro de verdad** | 0 % | 21 % | 5,3 (8) | 4 % | la vara | |

Cómo se lee, de arriba para abajo:
- **Fría, se repite y se pega a las frases más comunes del libro.** No recita (ningún pedazo largo
  de verdad: 9 palabras como mucho), pero siempre elige el camino más trillado y da vueltas en
  círculo. Es el "de la de la de la" del diseño, visto con números.
- **0,8 y 1 escriben como el libro:** copian lo mismo o menos que el propio Cervantes contra sí
  mismo (21 %), y sus pedazos más largos son del largo de los del libro.
- **Caliente, inventa:** a 1,5, una de cada 5 palabras no existe ("cefbel", "hóec").
- **`top_k` salva el delirio:** a 1,5 con `top_k=5`, los cuatro números quedan casi iguales a los
  del libro de verdad. Y `top_k=1` es la temperatura más fría de todas: el peor loop.

En inglés pasa lo mismo (copia un poco más: 32 % a 0,8 contra 27 % del libro, por las frases
hechas de la traducción, como "said Sancho" o "your worship").

## El Martín Fierro que recita

El Fierro entrenado 3.000 pasos y guardado al final (`--keep last`, 11 minutos), con la misma
frase de arranque a 0,8:

```
Aquí me pongo a cantar
[No tengo cuándo acabar
Y me envejezco cantando:
Las coplas me van brotando
Como agua de manantial.

Con la guitarra en la mano
Ni las moscas se me arriman, ...
```

**Recita el canto I tal cual: 118 palabras seguidas, el 100 % del texto entre corchetes.** El
libro contra sí mismo copia 3 % y su pedazo más largo tiene 3,4 palabras en promedio. La lectura
dice "recita". Es lo que el control tiene que atrapar, y lo atrapa.

Y una trampa de la vara que se ve acá: en el simulacro el Fierro memorizado sigue acertando **54
de cada 100** letras (en su mejor momento, el paso 600, acertaba 53), pero su sorpresa pasó de
1,54 a **3,57**. Cuando le erra, le erra con toda la seguridad: apostó todo a la letra del verso que se
sabe de memoria. "De cada 100" no lo ve; la sorpresa sí. Por eso se elige el mejor modelo por la
sorpresa.

## Para que pruebes vos (botón "Mini-GPT: escribir con perillas (--set)")

1. `--book quijote-es --set temperature=0.2` y después `--set temperature=1.5`: la misma frase,
   el mismo dado. Mirá "se repite" en el primero e "inventadas" en el segundo.
2. `--book quijote-es --set temperature=1.5 top_k=5`: el mismo dado caliente, pero solo entre las
   5 mejores. ¿Siguen apareciendo palabras que no existen?
3. `--model checkpoints/p04/fierro-ultimo/fierro.pt`: el que recita. Mirá los corchetes.
