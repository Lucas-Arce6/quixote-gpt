# Tour de la etapa 2: la atención y el mini-GPT

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y qué
síntoma da si anda mal.

![A dónde mira cada cabeza del primer bloque, antes y después de entrenar](etapa2-atencion.png)

**La idea de la etapa:** el bigrama de la etapa 1 adivina mirando solo la última letra, y con eso
llega a 30 de cada 100. Para adivinar mejor hay que mirar más atrás: la "u" después de la "q" la
sabe cualquiera, pero que después de "don Qui" viene "jote" lo sabe solo quien mira varias letras
atrás. La pieza
que deja mirar atrás es la **atención**. Esta etapa arma el GPT con ella, pieza por pieza, lo
entrena un par de minutos en tu GPU y muestra a dónde mira. Lo medido en tu compu, en el simulacro
(texto que ningún modelo usó para aprender):

| Modelo | Mira atrás | Inglés: de cada 100 · sorpresa | Castellano: de cada 100 · sorpresa |
|---|---|---|---|
| Al azar | nada | 1 · 4,45 | 1 · 4,51 |
| La letra más común | nada | 19 · 3,01 | 18 · 3,01 |
| Bigrama contado (etapa 1) | 1 letra | 30 · 2,35 | 30 · 2,27 |
| **Mini-GPT de bolsillo, 1.000 pasos (2 min)** | 256 letras | **58 · 1,36** | **57 · 1,39** |
| El de fábrica, entrenado de verdad (etapa 3, 13 min) | 256 letras | 65 · 1,13 | 64 · 1,16 |

Casi duplica al bigrama en dos minutos. Y escribe palabras de verdad: "Don Quijote, y se quedó
debe ser por el duque tiener a su así en barbero lo que por parte que te certa, todo Sancho...".
El bigrama escribía "Don Quijotemirose que crapon fije deselede".

**El GPT de la demo es uno de bolsillo** (4 bloques de 4 cabezas, 256 de ancho: 3,3 millones de
números). El de fábrica (6 × 6 × 384: 10,8 millones) es tres veces más lento por paso y en dos
minutos todavía no despegó (ver las perillas): ese se entrena en la etapa 3, con fp16 y once
minutos. Las piezas son las mismas; cambian cuántas y de qué ancho.

**Lo que se ve en el entrenamiento** (castellano, una línea cada 100 pasos): la sorpresa en el
simulacro arranca en 4,65 (casi el azar) y en 100 pasos baja a 2,33... y ahí **se planta**: en el paso 200 da 2,26, justo
lo del bigrama. En el paso 300 **despega** (2,11) y ya no para: 1,85, 1,70, 1,60... hasta 1,39 en
el 1.000. Es la imagen de la etapa: primero aprende lo que se aprende mirando una sola letra
(es lo más fácil) y se queda un rato ahí; después descubre para qué sirve mirar más atrás.

## 1. Una cabeza de atención (`minigpt/model.py`, `causal_attention`)
- **Qué hace:** es una biblioteca chica. Cada letra llega con una **pregunta** ("¿qué me sirve
  para adivinar la que sigue?"); cada letra anterior tiene un **lomo** con su etiqueta ("soy un
  espacio", "soy una d") y un **contenido** (lo que aporta si la eligen). La letra compara su
  pregunta con todos los lomos: cuanto más se parecen, más contenido se lleva de ese libro. Lo que
  se lleva es una mezcla: 60 partes de uno, 30 de otro, 10 de un tercero. Y la regla de oro:
  **nunca mira el futuro**. Es un dictado: no podés mirar lo que el profe todavía no dictó. Las
  letras de más adelante están, pero tapadas.
- **Recibe → devuelve:** para cada letra, su pregunta, su etiqueta y su contenido (64 números cada
  uno, en el tamaño de fábrica) → lo que juntó cada letra, y **el mapa**: cuánto miró cada letra a
  cada una de las anteriores (cada fila reparte 100 partes; arriba de la diagonal, siempre 0).
- **Perilla:** ninguna propia: sus números (cómo pregunta, etiqueta y aporta) los aprende. Su
  tamaño sale de `n_embd / n_head` (384 / 6 = 64).
- **Síntoma si anda mal:** si la tapa del futuro estuviera corrida un lugar, el modelo vería la
  letra que tiene que adivinar: la sorpresa bajaría muchísimo y escribiría igual de mal (es como
  copiarse en el examen). Hay dos tests que cambian las letras de más adelante y comprueban que lo
  de antes no cambia nada; los rompimos a propósito y saltaron.

## 2. Varias cabezas (`MultiHeadAttention`)
- **Qué hace:** varios lectores (seis en el de fábrica, cuatro en el de bolsillo) leen la misma
  frase a la vez, cada uno buscando otra cosa: uno mira
  la letra anterior, otro dónde empezó la palabra, otro una letra en particular. Después juntan lo
  que encontró cada uno. El ancho se reparte: con 384 números por letra y 6 cabezas, cada cabeza
  pregunta y aporta con 64 (en el de bolsillo, 4 cabezas de 64). En la imagen de arriba se ve cómo
  se especializaron en el primer bloque: recién nacidas, las cuatro miran parejo hacia atrás (el
  degradé); después de entrenar, la **cabeza 2** mira casi siempre la letra misma (la diagonal:
  hace de bigrama), la **1** las dos o tres últimas, la **3** a veces la anterior y la **4** parece
  quedarse en el comienzo de la palabra (las columnas oscuras dentro de "Quijote" y "Sancho").
- **Recibe → devuelve:** lo que sabe cada letra (384 números en el de fábrica) → lo que trajeron
  las cabezas, juntas otra vez en 384, y un mapa por cabeza.
- **Perilla:** `n_head` (6). Tiene que repartir el ancho en partes iguales: `n_head=5` con 384 da
  un error que sugiere 4 o 6.
- **Síntoma si anda mal:** todas las cabezas se calculan de una vez (es 1,5 veces más rápido en tu
  GPU, medido). Si al repartir el ancho se mezclaran números de cabezas distintas, todo seguiría
  andando, solo que peor, y nadie se daría cuenta. Un test compara las cabezas juntas con cada
  cabeza hecha sola: tienen que dar exactamente lo mismo.

## 3. Pensar solo (`FeedForward`)
- **Qué hace:** después de la reunión (la atención), cada letra vuelve a su escritorio y piensa
  con lo que juntó. Es una red como la del Proyecto 2, con la misma neurona (ReLU): una capa ancha
  (4 veces el ancho: 1.536 en el de fábrica) y otra que vuelve al ancho. Acá las letras no se miran entre ellas.
- **Recibe → devuelve:** lo que sabe cada letra → lo que pensó (del mismo tamaño).
- **Perilla:** `n_embd` (el ancho) y `dropout`.
- **Síntoma si anda mal:** sin esta pieza el modelo junta información pero no la combina: aprende
  mucho más lento. Es donde están dos tercios de los números del modelo.

## 4. El bloque (`Block`)
- **Qué hace:** una ronda de "mirar a las demás" (atención) y "pensar solo". Con dos detalles que
  dejan apilar muchos bloques:
  - **Atajos:** cada pieza no reemplaza lo que sabía la letra: le **suma** lo nuevo. Es tomar
    apuntes en el margen en vez de reescribir la página: lo de antes sigue ahí.
  - **Normalización:** antes de cada pieza, los números de cada letra se llevan a una escala
    pareja (como bajar el volumen de todos los micrófonos al mismo nivel), para que ninguno se
    dispare de bloque en bloque.
- **Recibe → devuelve:** lo que sabe cada letra → lo mismo, enriquecido, y los mapas de sus
  cabezas.
- **Perillas:** `dropout` (0,2: en cada tanda tapa al azar 2 de cada 10 números, para que no
  dependa de ninguno; es el freno a memorizar, que se usa de verdad en la etapa 3).
- **Síntoma si anda mal:** sin atajos ni normalización, con 6 bloques apilados la corrección no
  llega bien a los primeros y el error baja muy lento o nada.

## 5. El GPT (`GPT` y `GPTConfig`)
- **Qué hace:** arma todo. Cada letra entra con dos **fichas**: la de qué letra es (384 números
  que aprende: "la e es una vocal, va mucho después de la q...") y la de **en qué lugar** está
  (sin ella, "amor" y "roma" serían iguales para la atención, que no sabe de orden). Después pasa
  por 6 bloques y la salida da **las barras**: cuánto apuesta a cada una de las 91 letras.
  Cumple el mismo trato que el bigrama, así que el lazo de entrenamiento, la vara y la escritura
  de la etapa 1 sirven sin cambios.
- **Recibe → devuelve:** pedazos de hasta 256 letras → para cada letra, las barras de la que
  sigue. Con `return_attention=True`, también los 36 mapas (6 bloques × 6 cabezas).
- **Perillas** (en `GPTConfig`): `n_layer` (6 bloques), `n_head` (6), `n_embd` (384),
  `block_size` (256: la memoria, unas 45 palabras) y `dropout` (0,2). De fábrica, el "baby GPT"
  de nanoGPT: 10,8 millones de números.
- **Síntoma si anda mal:** recién nacido apuesta casi parejo: tiene que sorprenderse como el azar
  (4,65 contra 4,51 en castellano; un poco más porque sus números iniciales no son exactamente
  cero). Si un GPT recién nacido diera 2 o 8, algo estaría roto. Si le das un pedazo más largo que su memoria, dice
  "cortalo o usá un modelo con más memoria" en vez de un error raro.

## 6. `block_size` en una sola caja (`minigpt/config.py` y `train`)
- **Qué hace:** en la etapa 1 el largo de los pedazos estaba en las perillas del entrenamiento.
  Ahora es la memoria del modelo, así que vive en su caja (`GPTConfig`, y `BigramConfig` para el
  bigrama, al que le da igual). El entrenamiento lo recibe de ahí.
- **Perilla:** `block_size`.
- **Síntoma si anda mal:** si estuviera en dos cajas, `--set block_size=128` cambiaría una sola:
  el modelo tendría memoria para 128 y las tandas vendrían de 256 (error), o al revés (mira menos
  de lo que podría). El programa se niega a arrancar si dos cajas comparten una perilla.

## 7. El entrenamiento corto y la vara
- **Qué hace:** el mismo lazo de la etapa 1 (tanda, apuesta, sorpresa, corrección), en fp32
  (fp16 llega en la etapa 3), 1.000 pasos en unos 2 minutos por libro. Lo interesante es **cómo
  baja**: la meseta en el nivel del bigrama y el despegue en el paso 300 (arriba).
- **Perillas:** `steps` (1.000), `lr` (0,001), `batch_size` (64), `eval_every` (100), `seed`,
  `device`. La forma del GPT de la demo está en `DEMO_GPT` (`attention_demo.py`) y se toca con
  las mismas perillas de `GPTConfig`.
- **Síntoma si anda mal:** "el error no baja": `lr` demasiado grande (salta) o demasiado chico (se
  arrastra); ver las perillas abajo.

## 8. El mapa de atención (`look` en `attention_demo.py` y `plot_attention_maps`)
- **Qué hace:** le pasa una frase al GPT y dibuja, para cada cabeza de un bloque, a dónde miró
  cada letra. Fila = la letra que está adivinando la siguiente; columna = la letra que miró; más
  oscuro, más miró. El triángulo de arriba en blanco es el futuro. Se mira dos veces: recién
  nacido (todas las cabezas miran parejo hacia atrás: un degradé) y después de entrenar (cada una
  se especializó). El inglés deja su propio mapa (`docs/etapa2-atencion-en.png`).
- **Recibe → devuelve:** el GPT, la frase y el bloque → `atencion-<libro>.png`.
- **Perillas:** `--phrase` (tu frase; tiene que usar letras del libro y entrar en la memoria) y
  `--layer` (qué bloque; de fábrica el 1, el que más se deja leer: el 4 mira mucho más
  repartido, porque mezcla lo que ya juntaron los bloques de abajo).
- **Síntoma si anda mal:** el mapa se toma en modo examen (sin dropout): si no, cambiaría en cada
  corrida. Y ojo con lo que dice: muestra **a dónde miró** cada cabeza, no **por qué** decidió. Una
  cabeza puede mirar mucho una letra y que lo que trajo de ahí pese poco en la decisión.

## 9. El programa (`attention_demo.py`)
- **Qué hace:** junta todo para uno o los dos libros: las varas de la etapa 1, el GPT recién
  nacido, el mapa de antes, el entrenamiento con una línea cada 50 pasos, el mapa de después, la
  tabla y lo que escribe. Deja los mapas y un resumen en `runs/p04/atencion/`.
- **Perillas:** todas las de `TrainConfig` y `GPTConfig` con `--set`, más `--book`, `--phrase` y
  `--layer`. En VS Code: "Mini-GPT: la atención" y "Mini-GPT: la atención con perillas (--set)".
- **Síntoma si anda mal:** una perilla mal puesta, una frase con letras que el libro no tiene o
  un `--layer` que no existe terminan con un mensaje en castellano, sin la pila de errores.

## Perillas para tocar
Medido en tu compu con el Quijote en castellano (detalle en `docs/experiments/p04_atencion.md`).
Usá el botón "Mini-GPT: la atención con perillas (--set)" y escribí lo de cada fila.

| Qué escribir | Qué tocás | Qué pasa |
|---|---|---|
| `--book quijote-es --set lr=0.01` | `lr` diez veces más grande | **Se planta en el bigrama:** 2,34 y 30 de cada 100 a los 1.000 pasos, escribe sopa de letras. Es el síntoma "el error no baja" por pasarse de largo |
| `--book quijote-es --set lr=0.0001` | `lr` diez veces más chico | **Se arrastra:** recién despega al final, 2,01 y 38 de cada 100 |
| `--set n_layer=6 n_head=6 n_embd=384 steps=500 eval_every=50` | el GPT de fábrica, en el mismo tiempo | **Más grande no es mejor con poco tiempo:** castellano 1,91 (42 de cada 100), inglés 2,31 (31: casi el bigrama). Cada paso le cuesta tres veces más y la meseta le dura más |
| `--book quijote-es --layer 4` | dibujar el último bloque | Un mapa mucho más repartido y difícil de leer; la nota no cambia (1,39) |

Para mirar tu propia frase: `--book quijote-es --phrase "Sancho comió pan"` (letras del libro,
hasta 256).
