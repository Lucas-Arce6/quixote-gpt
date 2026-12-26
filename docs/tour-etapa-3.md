# Tour de la etapa 3: entrenar el GPT de fábrica en la GPU

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y qué
síntoma da si anda mal.

![Cómo bajó la sorpresa en el estudio y en el simulacro, en los dos Quijotes](etapa3-curvas.png)

**La idea de la etapa:** en la etapa 2 armamos el GPT pieza por pieza y uno de bolsillo ya le
ganaba al bigrama en dos minutos. El de fábrica (10,8 millones de números, tres veces más) en ese
tiempo ni despegaba. Esta etapa lo entrena de verdad: unos trece minutos por libro en tu 2060, con las
cuatro mañas que usa todo el que entrena modelos de lenguaje (calentar, bajar el paso al final,
fp16 y recortar las correcciones locas), y guardando el mejor momento, no el último. Lo medido en
tu compu, en el simulacro (texto que ningún modelo usó para aprender):

| Modelo | Inglés: de cada 100 · sorpresa | Castellano: de cada 100 · sorpresa |
|---|---|---|
| Al azar | 1 · 4,45 | 1 · 4,51 |
| La letra más común | 19 · 3,01 | 18 · 3,01 |
| Bigrama contado (etapa 1) | 30 · 2,35 | 30 · 2,27 |
| Mini-GPT de bolsillo, 1.000 pasos (etapa 2, 2 min) | 58 · 1,36 | 57 · 1,39 |
| **GPT de fábrica, 5.000 pasos (13 min), guardado en el paso 3.000** | **65 · 1,13** | **64 · 1,16** |

De 58 a 65 parece poco, pero las últimas letras son las difíciles: las fáciles ("después de
`qu` viene `e`") ya las sabía el de bolsillo. Lo que se nota es al leerlo: el de fábrica arma
diálogos con raya, nombres del libro y frases que casi tienen sentido.

**Cómo se lee la curva de arriba** (es la misma forma en los dos libros):
- **Pasos 0 a 100, el calentamiento:** baja de golpe de 4,6 (el azar) a 2,3. Es el bigrama: aprende
  qué letra suele seguir a cuál. En castellano se queda un rato plantado ahí (2,29 en el paso 100).
- **Pasos 200 a 1.000, el despegue:** empieza a usar la atención para mirar atrás y baja de 2 a
  1,25. Es cuando aparecen las palabras.
- **Pasos 1.000 a 3.000, el afinado:** baja despacito, de 1,25 a 1,13. Las dos curvas casi juntas.
- **Pasos 3.000 a 5.000, empieza a memorizar:** el estudio sigue bajando (0,90 → 0,75) y el
  simulacro sube un poquito (1,13 → 1,16 en inglés, 1,16 → 1,20 en castellano). Por eso se guardó
  el del paso 3.000 (el punto rojo) y no el último. Con un libro de 2 millones de letras pasa
  despacio; con el Martín Fierro, 11 veces más chico, pasa enseguida (ver perillas).

## 1. El calendario del `lr`: calentar y bajar (`minigpt/training.py`, `learning_rate`)
- **Qué hace:** el `lr` es el tamaño de cada corrección. En vez de dejarlo fijo, sigue un
  calendario, como manejar en la ruta:
  - **Calentamiento** (los primeros 100 pasos): arranca en 0 y sube parejo hasta 0,001. Recién
    nacido, el modelo apuesta cualquier cosa y sus primeras correcciones son bruscas: es no salir
    en quinta con el motor frío.
  - **Bajada** (del paso 100 al 5.000): baja suave, como una loma, hasta 0,0001 en el último paso.
    Al principio conviene corregir en grande (está lejos); al final, en fino (está cerca), como
    estacionar: los últimos centímetros se hacen despacio.
- **Recibe → devuelve:** el número de paso y las perillas → el `lr` de ese paso. Se ve en cada
  medición (`lr` en la ficha y en `EvalPoint`).
- **Perillas** (`TrainConfig`): `warmup_steps` (100), `schedule` (`cosine`; `constant` lo deja
  fijo), `lr` (la cima, 0,001) y `min_lr` (el final, 0,0001).
- **Síntoma si anda mal:** sin calentamiento y con `lr` alto, se planta en el bigrama (lo viste en
  la etapa 2 con `lr=0.01`). Sin bajada, la sorpresa del final "tiembla" alrededor de un valor en
  vez de asentarse.

## 2. fp16: cuentas con la mitad de los dígitos (`precision`, `torch.autocast` y `GradScaler`)
- **Qué hace:** cada número de la red se puede guardar con 32 dígitos binarios (fp32) o con 16
  (fp16). Con 16 las cuentas salen el doble de rápido en tu 2060 y ocupan la mitad. Es medir con
  una regla en centímetros en vez de milímetros: para casi todo alcanza. Dos cuidados:
  - **Solo las cuentas van en fp16.** Los pesos del modelo se guardan en fp32, y las cuentas
    delicadas (las sumas largas, las proporciones de la atención) PyTorch las deja en fp32 solo.
  - **El `GradScaler` (la lupa):** las correcciones de cada paso son números chiquitísimos, y en
    fp16 muchos se redondearían a cero ("se pierden por debajo de la regla"). Por eso agranda la
    sorpresa antes de repartir la culpa (como multiplicar por mil), y antes de corregir la vuelve
    a achicar. Si en un paso algún número se pasó de rango, saltea ese paso y usa una lupa más
    chica.
  - La 2060 no tiene **bf16** (el formato que usan las placas nuevas): pedirlo da un error que lo
    dice.
- **Recibe → devuelve:** lo mismo que el lazo de siempre; cambia cuán rápido y cuánta memoria.
- **Perilla:** `precision` (`fp16` de fábrica en `train_gpt.py`; `fp32` para comparar). En la
  CPU siempre es fp32 y la consola lo avisa.
- **Síntoma si anda mal:** "el error no baja con fp16 y con fp32 sí": la lupa se está salteando
  todos los pasos. Hay un test que entrena en fp16 en tu GPU y exige que el error baje.

## 3. El recorte de las correcciones (`grad_clip`)
- **Qué hace:** de vez en cuando una tanda rara pide una corrección enorme. El recorte es un
  limitador de velocidad: si la corrección es más grande que 1, la achica entera hasta 1, sin
  cambiarle la dirección. Ojo con el orden: primero se le saca la lupa de fp16 (si no, se recorta
  una corrección agrandada y queda casi en cero).
- **Perilla:** `grad_clip` (1,0; 0 lo apaga).
- **Síntoma si anda mal:** sin recorte, un pico suelto en la curva de estudio que tarda en
  bajar. Con un recorte muy chico, aprende muy lento.

## 4. El freno a los pesos grandes (`weight_decay` y `optimizer_groups`)
- **Qué hace:** en cada paso achica un poquito todos los pesos de las planillas, como un resorte
  que tira hacia cero. Un peso solo crece si de verdad sirve. Es un freno a memorizar: para
  aprenderse el libro de memoria hacen falta pesos muy grandes y muy precisos.
- **Recibe → devuelve:** el modelo → dos grupos de números para el optimizador: las planillas
  (con freno) y los sesgos y normalizaciones (sin freno: ajustan escalas, frenarlos estorba).
- **Perilla:** `weight_decay` (0,1 en `train_gpt.py`).

## 5. La nota del estudio, medida igual que el simulacro (`study_sample`)
- **Qué hace:** para ver si memoriza hay que comparar dos notas: la del texto con el que estudia y
  la del que nunca vio. Pero la sorpresa de las tandas de estudio se mide con el dropout prendido
  (tapando 2 de cada 10 números): sale peor de lo que es y no se puede comparar. Por eso, en cada
  medición, se le toma al modelo un **simulacro hecho con el estudio**: un pedazo fijo del estudio,
  del mismo largo que el simulacro, repartido por todo el libro, en modo examen.
- **Recibe → devuelve:** la pila de estudio → el mismo pedazo de siempre (20 tramos seguidos).
- **Síntoma si anda mal:** si las dos curvas se midieran distinto, podrías ver "el estudio peor
  que el simulacro" (imposible si memoriza) o no ver la separación cuando aparece.

## 6. Guardar el mejor, no el último (`minigpt/storage.py` y `report` en `train_gpt.py`)
- **Qué hace:** cada vez que el simulacro mejora, saca una foto del modelo y la guarda: como en el
  P2, la foto de la mejor época. Si después empeora (empieza a memorizar), la foto queda. Se guarda
  como un frasco con la etiqueta pegada: los números, el diccionario de letras, la forma del
  modelo y la **ficha** (libro y su huella, pasos, minutos, nota, placa, fp16 o fp32).
- **Recibe → devuelve:** el modelo y su ficha → `checkpoints/p04/<libro>.pt`. Con `--models-dir`,
  además una copia en fp16 (pesa la mitad: unos 22 MB) para la lupa de la etapa 5.
- **Síntoma si anda mal:** si se guardara el último, el Martín Fierro quedaría con el modelo que
  ya se aprendió el libro de memoria (ver perillas). Un test entrena un modelo que mejora y después
  empeora, y comprueba que lo guardado es el del mejor momento.
- **Ojo:** la nota del guardado es un poco optimista, porque el simulacro eligió el modelo y
  también lo califica (como quedarse con el mejor de varios intentos). Para la nota honesta está la
  tercera pila, el examen, que nadie miró todavía: se usa en la etapa 4.

## 7. Aprendiendo a escribir (`learning_steps` y las muestras)
- **Qué hace:** es el álbum de fotos de un chico aprendiendo a escribir: siempre el mismo dictado,
  en distintos momentos. En 16 pasos del entrenamiento (más seguidos al principio, cuando más
  cambia: 0, 25, 50, 100... 4.000 y 5.000) el modelo continúa la misma frase, siempre con la misma
  suerte en el sorteo: lo único que cambia es el modelo. La frase no está tal cual en el libro
  ("El caballero se volvió a su escudero y dijo"), así no la puede recitar de memoria.
- **Recibe → devuelve:** el modelo en ese momento → 200 letras, guardadas con el paso y la nota en
  `<libro>-muestras.json` (para el GIF del README y la lupa) y una línea en la consola.
- **Perillas:** la frase (`LEARNING_STARTS`), la temperatura (0,8: un poco prudente; la perilla
  de verdad es la etapa 4).

**El álbum, en castellano** (la misma frase y la misma suerte; solo cambia el modelo):

| Paso | Sorpresa | Lo que escribe después de "El caballero se volvió a su escudero y dijo" |
|---:|---:|---|
| 0 | 4,59 | `mÍÁP«Há" úMÁr1p?nhfSX)qñJTá -CdL-ñerà` (letras al azar) |
| 25 | 2,62 | `ma q caque cr pan s Xe deseledd l eri derue stenanoeposan` (ya pone espacios y vocales) |
| 200 | 2,10 | `mirose que crepan sestad sel de laeri derua suras yenosa` (palabras cortas: que, de, sel) |
| 400 | 1,61 | `: — Señor, ¿depíncia —respondió don Quijote—, y soyendo que del mucho...` (¡el diálogo!) |
| 1.000 | 1,26 | `: — Señor, creyendo mi deseo, de tercerar a todas sepulturas que ha visto cruel contento...` |
| 3.000 | 1,16 | `: — «Y que creo que se vio que Lotario le acabó sobre el cuerpo alguna vencimiento con ella...` |

Fijate el orden en que aprende: primero el ritmo (letras y espacios), después las palabras
cortas, después la puntuación del diálogo (`— Señor, ... —respondió don Quijote—`) y al final los
nombres del libro (Lotario, Sancho) y frases largas. En inglés pasa lo mismo: en el paso 500 ya
escribe `"This is, Sancho, the castle may tell the father..."`. Las 16 fotos de cada libro están
en `runs/p04/fabrica/resumen.md`.

## 8. La curva (`plot_training_curves`)
- **Qué hace:** dibuja la sorpresa en el estudio (ocre) y en el simulacro (azul) en cada medición,
  con el bigrama como línea punteada y el modelo guardado como un punto rojo. El arranque (4,5,
  el azar) queda arriba, fuera del dibujo, para que se vea el final.
- **Cómo se lee:** las dos bajan juntas = aprende. El estudio sigue bajando y el simulacro se
  frena o sube = memoriza. El punto rojo está donde el simulacro tocó fondo.

## 9. El Martín Fierro (`books.py` y `get_book.py --book fierro`)
- **Qué hace:** La Ida y La Vuelta, juntas en un libro, en verso (cada verso en su renglón), sin
  los números de estrofa ni de canto: 187.599 letras, 11 veces menos que un Quijote. El reparto en
  tres pilas se adapta: con bloques de 10.000 letras el Fierro no llegaba ni a una vuelta (el
  examen quedaba vacío), así que el bloque se achica a unas 1.900.
- **Ojo:** su simulacro es chico (unas 9.400 letras, cinco pasajes): diferencias de centésimos
  entre dos mediciones vecinas no significan nada. Lo que vale es la forma de la curva.
- **Perilla:** `--book fierro` (`--book all` siguen siendo los dos Quijotes).

## 10. El programa (`train_gpt.py`)
- **Qué hace:** junta todo para uno o los dos libros: las varas, el GPT de fábrica, el
  entrenamiento con una línea por medición (y la muestra en los pasos del álbum), el mejor modelo
  guardado, la tabla y lo que escribe al final. Deja la curva, las fichas, las muestras y un
  resumen en `runs/p04/fabrica/`.
- **Perillas:** todas las de `TrainConfig` y `GPTConfig` con `--set`, más `--book`, `--out`,
  `--checkpoints` y `--models-dir`. En VS Code: "Mini-GPT: entrenar el de fábrica" y "Mini-GPT:
  entrenar con perillas (--set)".
- **Síntoma si anda mal:** una perilla mal puesta o una frase con letras que el libro no tiene
  terminan con un mensaje en castellano, sin la pila de errores.

## Perillas medidas (castellano, salvo el Fierro)

Una corrida por perilla, con la misma semilla. El detalle está en `docs/experiments/p04_entrenar.md`.

| Perilla | Minutos | El mejor (paso · nota) | Simulacro al final | Estudio al final | Lectura |
|---|---:|---|---:|---:|---|
| De fábrica | 13,7 | 3.000 · 64 · 1,16 | 1,20 | 0,74 | Memoriza un poco al final |
| `--book fierro` | 13,9 | 500 · 51 · 1,54 | **4,08** | **0,23** | Se aprende el libro de memoria |
| `dropout=0` | 13,8 | 1.250 · 62 · 1,22 | **2,95** | **0,15** | Sin freno memoriza el Quijote también |
| `steps=3000` | 8,4 | 3.000 · 64 · 1,15 | 1,15 | 0,90 | Lo mismo en 8 minutos |
| `block_size=64` | 4,4 | 5.000 · 62 · 1,21 | 1,21 | 1,07 | Mirar menos atrás cuesta un poco |
| El de bolsillo (`n_layer=4 n_head=4 n_embd=256`) | 5,8 | 4.750 · 64 · 1,15 | 1,15 | 0,98 | ¡Empata con el grande! |
| `steps=1000` fp16 / fp32 | 3,2 / 6,8 | 1.000 · 60 · 1,28 | 1,28 | 1,19 | Misma nota, fp16 tarda la mitad |

Lo más lindo es el **Martín Fierro**: en el paso 3.000 su muestra ya no inventa, **recita** el
canto I tal cual ("No tengo cuándo acabar / Y me envejezco cantando: / Las coplas me van brotando
/ Como agua de manantial.", renglones 59 a 62 del libro). Es el síntoma de memorizar visto con los
ojos: el estudio en 0,23 (se sabe el libro) y el simulacro en 4,08 (con texto nuevo, casi como el
azar). Guardar el mejor salva el del paso 500, que todavía inventa versos.

Y una sorpresa: **el de bolsillo empata con el de fábrica**. Con 2 millones de letras, 10,8
millones de números sobran: el grande se aprende el libro antes de exprimirlo. El chico casi no
memoriza (su mejor es el paso 4.750) y escribe tres veces más rápido: lo tenemos en cuenta para la
demo online.

### Para que pruebes vos (botón "Mini-GPT: entrenar con perillas (--set)")

1. `--book fierro --set steps=1500` (unos 4 minutos): mirá cómo el simulacro baja unos cientos de
   pasos y después sube, y lo que escribe en el paso 1.500. ¿Inventa o recita?
2. `--book quijote-es --set steps=1000 precision=fp32` (unos 7 minutos) contra lo mismo con
   `precision=fp16` (unos 3): la misma nota, el doble de rápido.
3. Si te quedan ganas: `--book quijote-es --set dropout=0 steps=2500` (unos 7 minutos): sin freno,
   el estudio y el simulacro se separan mucho antes que en la curva de fábrica.
