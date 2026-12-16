# Tour de la etapa 1: del texto a números y el bigrama

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y qué
síntoma da si anda mal.

![Qué letra viene después de cuál, en los dos Quijotes](etapa1-bigrama.png)

**La idea de la etapa:** un GPT hace una sola cosa: adivinar la próxima letra. Antes de armarlo
hace falta el piso que tiene que superar, y la vara para medirlo. Esta etapa arma las dos cosas
con el modelo más simple que adivina: el **bigrama**, que mira solo la última letra. Lo hace de
dos maneras que llegan a lo mismo: **contando** todo el libro una vez, y **aprendiendo**,
corrigiéndose tanda por tanda con el mismo lazo que va a usar el GPT. Lo medido en tu compu, en el
simulacro (100.000 letras por libro que ningún modelo usó para aprender):

| Modelo | Mira atrás | Inglés: de cada 100 · sorpresa | Castellano: de cada 100 · sorpresa |
|---|---|---|---|
| Al azar | nada | 1 · 4,45 | 1 · 4,51 |
| La letra más común | nada | 19 · 3,01 | 18 · 3,01 |
| Bigrama contado | 1 letra | 30 · 2,35 | 30 · 2,27 |
| Bigrama aprendido (300 pasos, menos de 1 s) | 1 letra | 30 · 2,35 | 30 · 2,28 |
| El mini-GPT (etapa 2) | 256 letras | ¿? | ¿? |

## 1. Los libros (`minigpt/books.py` y `get_book.py`)
- **Qué hace:** baja los dos Quijotes de Gutenberg y les saca todo lo que no es la novela: el
  encabezado, la licencia del final, los prólogos, los nombres de las imágenes y las cursivas.
  También pega los renglones de cada párrafo, que en papel venían cortados a 70 letras. Es sacarle
  el envoltorio y las etiquetas a lo que se va a cocinar: si el modelo lee "p007.jpg (150K)",
  después lo escribe.
- **Recibe → devuelve:** la dirección de Gutenberg (o un archivo bajado a mano con `--from-file`)
  → `books/quixote_en.txt` y `books/quijote_es.txt`, un párrafo por renglón. Al terminar muestra
  las letras, las letras distintas y la **huella** (un código que cambia si cambia una sola letra).
- **Perillas:** `--book` (cuál), `--force` (bajarlo de nuevo aunque ya esté).
- **Síntoma si anda mal:** si Gutenberg cambia el archivo (sin las marcas de inicio y fin, sin "En
  un lugar de la Mancha" o con un tamaño raro), se niega con un mensaje que dice qué no encontró,
  en vez de guardar un libro mal cortado. Sin internet, explica cómo bajarlo a mano. Nunca deja un
  libro a medio escribir: escribe en un `.part` y recién al final le pone el nombre.

## 2. El diccionario de letras (`minigpt/text.py`, `Vocab`)
- **Qué hace:** la red no lee letras, lee números. El diccionario le da un número a cada letra
  distinta del libro, en orden: el salto de párrafo es el 0, el espacio el 1, y después los
  signos, las mayúsculas, las minúsculas y las tildes. El inglés tiene 86 letras distintas y el castellano 91 (por la ñ, las
  tildes, ¿ y ¡).
- **Recibe → devuelve:** `encode`: texto → una tira de números; `decode`: la tira de números →
  texto.
- **Perilla:** ninguna: el diccionario sale del libro.
- **Síntoma si anda mal:** si le piden escribir una letra que el libro no tiene (una "ж", un
  emoji), dice cuál es en vez de romperse con un error raro.

## 3. Las tres pilas (`split_three`)
- **Qué hace:** reparte el libro como en el Proyecto 2: **estudio** (con lo que aprende),
  **simulacro** (para ver si va bien) y **examen** (una sola vez, al final del proyecto). Corta el
  libro en bloques de 10.000 letras (unas 4 páginas) y los reparte como cartas: de cada 20, 18 al
  estudio, uno al simulacro y uno al examen. Así las tres pilas tienen principio, medio y final
  del libro.
- **Recibe → devuelve:** la tira de números del libro → las tres pilas (en el inglés: 1.952.006,
  100.000 y 100.000 letras).
- **Perilla:** el tamaño de los bloques y cada cuántos se reparte (constantes, no `--set`).
- **Síntoma si anda mal:** si el simulacro saliera de un solo lugar del libro (por ejemplo, los
  últimos capítulos), mediría si el modelo conoce *esos* capítulos y no si aprendió a escribir.
  Con un texto demasiado corto para tres pilas, avisa.

## 4. Las tandas (`get_batch`)
- **Qué hace:** saca pedazos del estudio al azar, cada uno con su "respuesta" al lado: el mismo
  pedazo corrido una letra. Un pedazo de 256 letras son 256 preguntas de "¿qué letra sigue?" a la
  vez: después de "D", "o"; después de "Do", "n"; y así.
- **Recibe → devuelve:** la pila, cuántos pedazos y de qué largo, y la semilla → los pedazos `x` y
  las respuestas `y`.
- **Perillas:** `batch_size` (cuántos pedazos por tanda, 64) y `block_size` (cuántas letras cada
  uno, 256). Para el bigrama el largo casi no importa (mira una letra); para el GPT, `block_size`
  va a ser lo más lejos que puede mirar atrás.
- **Síntoma si anda mal:** si la respuesta no estuviera corrida justo una letra, el modelo
  aprendería a adivinar otra cosa (por ejemplo, la letra de ahora, que es trivial) y la sorpresa
  bajaría muchísimo sin que escriba mejor. Hay un test que lo vigila.

## 5. La vara (`minigpt/metrics.py`)
- **Qué hace:** le toma la prueba a cualquier modelo con todo el simulacro, letra por letra, y da
  dos números. **De cada 100 letras, cuántas adivina a la primera**, fácil de entender. Y la
  **sorpresa**: cuánto se sorprendió con la letra que vino de verdad. Si le había dado mucha chance,
  poca sorpresa; si casi nada, mucha. La sorpresa es la que el modelo usa para corregirse, y premia
  al que duda bien: si duda entre "o" y "a" y vino una de esas dos, se sorprende poco aunque haya
  errado la primera.
- **Recibe → devuelve:** un modelo y una pila → la nota (de cada 100, sorpresa y cuántas letras
  juzgó).
- **Perilla:** ninguna: la vara tiene que ser la misma para todos. Recorre la pila en pedazos
  seguidos (no al azar), así la nota no depende de la suerte.
- **Síntoma si anda mal:** las referencias fijas sirven de alarma. Al azar tiene que dar 1 de cada
  100 y sorpresa 4,45 (inglés): si un modelo recién nacido da otra cosa, algo está roto. Si la
  sorpresa del simulacro baja mucho más que la del estudio, desconfiá: lo normal es al revés.

## 6. La letra más común (`Unigram`)
- **Qué hace:** no mira nada. Siempre apuesta lo mismo: mucho al espacio y a la "e", poco a la
  "z". Es el que contesta "e" sin escuchar la pregunta.
- **Recibe → devuelve:** cualquier pedazo → la misma apuesta en todas las posiciones.
- **Perilla:** `smoothing` (ver la ficha siguiente).
- **Síntoma si anda mal:** es la vara de "no entender nada pero conocer el idioma": 19 de cada
  100. Un modelo que no la supera no aprendió a mirar atrás.

## 7. El bigrama contado (`CountedBigram`)
- **Qué hace:** una planilla de "después de esta letra, qué vino cuántas veces", armada contando
  todo el estudio una vez. Es la imagen de arriba: la fila de la "q" tiene una sola casilla oscura,
  la "u"; la fila del espacio dice con qué letras empiezan las palabras. Para adivinar, mira la
  última letra y lee su fila.
- **Recibe → devuelve:** pedazos → para cada posición, la fila de la última letra.
- **Perilla:** `smoothing` (1 de fábrica): las fichas de más que se ponen en cada casilla antes
  de contar, para que ninguna pareja valga cero. Sin eso, una pareja que nunca apareció en el
  estudio pero sí en el simulacro sería una sorpresa infinita.
- **Síntoma si anda mal:** con `smoothing` en 0, una letra que nunca tuvo siguiente (un signo que
  aparece solo al final) deja su fila vacía y la cuenta da `NaN` ("no es un número"). Por eso la
  perilla no acepta 0. Con `smoothing` muy grande, la planilla se aplana y se parece al azar.

## 8. El bigrama que aprende y el lazo (`LearnedBigram` y `minigpt/training.py`)
- **Qué hace:** la misma planilla, pero no se cuenta: se aprende. Arranca toda en cero (apuesta
  parejo, como el azar: sorpresa 4,45) y repite el lazo que va a usar el GPT. Saca una tanda,
  apuesta, mide la sorpresa y corre cada casilla un poquito para sorprenderse menos. En 300 tandas
  (menos de un segundo en tu GPU) llega a la planilla contada.
- **Recibe → devuelve:** el modelo, las pilas y las perillas → el modelo entrenado y las
  mediciones del simulacro (paso, sorpresa del estudio, nota del simulacro, segundos).
- **Perillas:** `lr` (0,1: el tamaño del poquito), `steps` (300), `eval_every` (25),
  `batch_size`, `block_size`, `seed`, `device`.
- **Síntoma si anda mal:** si el `lr` es muy chico, baja lento y no llega en 300 pasos; si es muy
  grande, salta y queda por encima del contado. Si el aprendido quedara claramente *por debajo*
  del contado (con `smoothing` casi en 0) en el estudio, habría un error: contar es lo mejor que
  puede hacer un bigrama con esas letras.

## 9. Escribir (`minigpt/sampling.py`)
- **Qué hace:** agrega una letra por vez. No elige siempre la favorita: tira un dado cargado con
  sus apuestas. Si después de "q" le da 95 % a la "u", casi siempre sale "u", pero a veces sale
  otra cosa, y eso le da variedad.
- **Recibe → devuelve:** el modelo, un comienzo ("Don Quijote") y cuántas letras → las letras
  nuevas.
- **Perillas:** `temperature` (1): menos de 1 carga más el dado hacia la favorita (prudente,
  termina repitiéndose); más de 1 lo empareja (alocado, salen letras que no van).
  `sample_letters` (300).
- **Síntoma si anda mal:** el bigrama escribe "sopa de letras con ritmo"
  ("Don Quijotemirose que crapon fije deselede..."): palabras cortas, espacios donde van, ninguna
  palabra real larga. Eso es lo esperable con una letra de memoria. Si escribiera frases del
  libro, algo estaría mirando más atrás de lo que debe.

## 10. La planilla en imagen (`pair_shares`, `minigpt/plots.py` y `minigpt/theme.py`)
- **Qué hace:** dibuja qué letra vino después de cuál en el estudio de los dos libros, lado a
  lado, con las mismas filas y columnas para compararlas. Dibuja el libro tal cual, **sin** las
  fichas de suavizado: esas son para que el modelo no se sorprenda infinito, no para mostrar. Papel claro y tinta: más oscuro, más veces. La escala
  es de raíz para que se vean también las parejas raras (1 o 5 de cada 100). El rojo marca q→u.
  El castellano deja en blanco la "k" y la "w" porque el Quijote no las usa.
- **Recibe → devuelve:** las planillas → `planillas.png`.
- **Perilla:** ninguna desde la línea de comandos. Los colores viven en `theme.py`, probados con
  un validador de paletas (un solo tono que oscurece siempre).
- **Síntoma si anda mal:** si la fila de la "q" no tuviera una sola casilla oscura, la planilla
  estaría mal armada (filas y columnas cruzadas). Esto pasó de verdad: la primera versión dibujaba
  la planilla suavizada y decía que en inglés la "u" vino 95 de cada 100 veces después de la "q".
  En el libro son 1.514 de 1.514: el 5 que faltaba era la ficha regalada a cada una de las 86
  letras. La revisión lo encontró y ahora hay un test que lo vigila.

## 11. El programa (`bigram_demo.py`)
- **Qué hace:** junta todo para uno o los dos libros. Muestra las pilas, la curva del bigrama que
  aprende al lado del contado, la tabla de la vara y lo que escribe. Deja la imagen y un resumen
  en `runs/p04/bigrama/`.
- **Perillas:** todas las anteriores con `--set` (`lr`, `steps`, `smoothing`, `temperature`,
  `sample_letters`, `seed`, `device`...), y `--book` para uno solo. En VS Code: "Mini-GPT: el
  bigrama" y "Mini-GPT: el bigrama con perillas (--set)".
- **Síntoma si anda mal:** una perilla mal escrita o un libro que falta terminan con un mensaje
  en castellano, sin la pila de errores de Python.
