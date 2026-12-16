# Proyecto 4: mini-GPT que escribe el Quijote en inglés y en castellano (diseño)

Aprobado por Lucas el 16/12/2026. Plan de cada etapa: `docs/plan-etapa-N.md`.

Lo que eligió Lucas: la "foto" del proyecto es **la lupa de la próxima letra** (la demo),
**"aprendiendo a escribir"** es el GIF del README, y el modelo **escribe en los dos idiomas**: el
mismo libro en inglés y en castellano, dos modelos con el mismo código, con el inglés de fábrica
en la demo y el GIF, porque apunta a trabajos del exterior. Lo que decidió Claude (Lucas delega lo
técnico; revisalo): armar el GPT pieza por pieza en PyTorch, el Quijote como libro (la traducción
inglesa y el original), letras en vez de pedazos de palabras, que la lupa también escriba ("que
siga"), cómo se mide, el control de "¿copia el libro?", el tamaño del modelo, que los libros
limpios viajen con el proyecto, la página en inglés y castellano, la dirección visual, las etapas
y el nombre provisorio del repo. Las decisiones de Claude están marcadas "(decisión de Claude)".

## Para qué
Un modelo de la misma familia que ChatGPT (un *transformer* que adivina la próxima letra), chico,
escrito pieza por pieza en PyTorch y entrenado en la RTX 2060 con el Quijote, **dos veces**: con
la traducción inglesa y con el original en castellano. Cada modelo escribe texto nuevo "a la
manera de Cervantes" en su idioma: palabras y frases con el tono del libro, inventadas por él. La
historia para afuera: **la misma novela, la misma red, dos idiomas**. Dos objetivos, como siempre:
1. Que Lucas entienda a nivel "buen mecánico" cómo funciona un modelo de lenguaje, sin
   matemática: letras a números, adivinar la próxima, la atención (mirar para atrás), el bloque,
   el entrenamiento y la temperatura (el sorteo). Y qué tocar si "el error no baja", "se aprende
   el libro de memoria" o "escribe siempre lo mismo".
2. Que quede como ejemplo real para empleadores: un transformer escrito desde cero (no sacado de
   una librería), entrenado en GPU con fp16, una app con FastAPI y Docker, y un repo con un PR
   revisado por etapa. Y una respuesta con demo propia a la pregunta típica de entrevista:
   "¿cómo funciona un LLM?". Pensado para trabajos del exterior: todo lo que lee un empleador
   (README, código, PRs, la demo y el post) va en inglés, el modelo de fábrica escribe en inglés
   para que lo pueda juzgar cualquiera, y el de castellano muestra que Lucas es bilingüe.

**La foto del proyecto (elegida por Lucas): la lupa de la próxima letra.** Escribís el comienzo de
una frase y la página muestra:
- las letras que el modelo cree que pueden seguir, con una barra cada una (las más probables);
- a dónde miró para decidir: las letras anteriores resaltadas, más fuerte donde más miró (la
  atención);
- la perilla de temperatura y el botón **"que siga"** (decisión de Claude): escribe letra por letra
  y en cada una se ve el sorteo, las candidatas y cuál salió;
- un selector de libro: *Don Quixote* (inglés, el de fábrica) o *Don Quijote* (castellano).

```
In a village of La Manch_
   a  ███████████████ 91%
   e  █ 4%
   o  ▏ 2%
```

**El GIF del README (elegido por Lucas): aprendiendo a escribir**, con el modelo en inglés. La
misma frase de arranque continuada por el modelo en distintos momentos del entrenamiento: al
principio letras al azar, después espacios y palabras cortas, después palabras reales, al final
frases con tono de Cervantes. Una barra para mover el tiempo. Las muestras se guardan mientras
entrenan los dos modelos; en la página es una sección aparte, al lado de la lupa, con el mismo
selector de libro.

**Quién ve qué idioma** (decisión de Claude): los ejemplos de los tours y de los chequeos usan el
modelo en castellano, porque Lucas aprende en castellano; los del README, la demo, el GIF y el
post usan el de inglés.

**La idea central, en criollo:** el modelo juega un solo juego, "adiviná la próxima letra".
Leyendo el Quijote una y otra vez corrige sus errores (lo mismo que la red de números del P2).
Para adivinar bien, cada letra le "pregunta" a las anteriores cuáles le sirven: la "u" después de
la "q", el final de un verbo que depende de quién habla tres palabras atrás. Eso es la atención.
Para escribir, adivina, sortea una letra según las barras, la agrega al texto y vuelve a empezar.
La temperatura decide cuán arriesgado es el sorteo.

## Objetivos, no-objetivos y lo que sería un fracaso
**Objetivos**
- Un mini-GPT escrito por nosotros, pieza por pieza, cada pieza con su test (por ejemplo: la
  atención nunca mira letras que todavía no se escribieron).
- Entrenado en la RTX 2060 con fp16 en minutos. Medido el 15/12 con un modelo de prueba de 10,8
  millones de números: 129 ms por paso, 5.000 pasos en 11 minutos, 2,4 GB de la GPU.
- Medido con números contra varas simples, en los dos idiomas: al azar, "siempre la letra más
  común" y el bigrama. La cifra que se lee: **"de cada 100 letras de texto que nunca estudió,
  cuántas adivina a la primera"**.
- La lupa andando en la compu (FastAPI) y en Docker. Demo online, GIF y post con OK explícito, en
  la última etapa.
- Un control honesto de cuánto copia del libro.

**No es**
- Un ChatGPT: no responde preguntas, no sigue instrucciones y no sabe nada fuera del Quijote.
  Inventa texto con el estilo del libro.
- Hugging Face (es el Proyecto 5) ni entrenar en Colab.
- Pedazos de palabras (el *tokenizer* BPE de GPT-2 y ChatGPT): se explica en el tour y en la guía
  de entrevista, no se construye.
- Otros libros, salvo el Martín Fierro como perilla (ver Etapa 3).
- Un modelo que mezcle los dos idiomas: son dos modelos separados, cada uno con su libro y su
  vocabulario, entrenados con el mismo código y las mismas perillas.
- Un frontend con framework: HTML, CSS y JavaScript a mano, sin compilar, como el P2.

**Sería un fracaso aunque ande**
- Presentar como "inventado" un texto que en realidad es copia del libro.
- Decir que la atención "explica por qué decidió". Muestra a dónde miró cada cabeza, no el
  porqué. Los textos de la página y del README lo dicen así (como en el P3, no exagerar).
- Decir que "entiende el inglés" o compararlo con ChatGPT sin aclarar la escala: 10 millones de
  números contra cientos de miles de millones, un libro contra internet.
- Que uno de los dos idiomas quede como agregado de segunda: los dos se miden con la misma vara y
  se muestran con el mismo cuidado.
- Que parezca "IA genérica": fondo oscuro con neón, degradés violetas, tablero de plantilla.
- Que Lucas no sepa qué tocar si el error no baja, si se aprende el libro de memoria o si escribe
  "de la de la de la".

## Restricciones
- Python 3.13 del `.venv`, Windows 11, PyTorch 2.15 con CUDA 13.2 (instalado en el P2). **GPU RTX
  2060 de 6 GB:** fp16 con `torch.autocast` y `GradScaler`; no tiene bf16.
- **Sin dependencias nuevas** en las etapas 1 a 5: alcanza con lo que ya está en el `.venv` (torch,
  numpy, matplotlib, fastapi, uvicorn y httpx para los tests). Docker ya está instalado. Si la
  demo online necesitara correr el modelo en el navegador (etapa 6), eso sería una dependencia
  nueva y se le pregunta a Lucas.
- **Los libros limpios viajan con el proyecto** (decisión de Claude). `get_book.py` baja una vez
  cada archivo de Project Gutenberg:
  - *Don Quixote* en inglés: eBook #996 (`https://www.gutenberg.org/ebooks/996.txt.utf-8`,
    2,3 MB), la traducción de John Ormsby (1885) según el catálogo; se confirma al bajarlo.
  - *Don Quijote* en castellano: eBook #2000 (`https://www.gutenberg.org/ebooks/2000.txt.utf-8`,
    2,1 MB).

  Comprueba que cada uno es el Quijote (tamaño razonable y que contiene "In a village of La
  Mancha" o "En un lugar de la Mancha"), le saca el encabezado y la licencia de Project Gutenberg
  y despega las líneas cortadas a 70 letras (cada párrafo queda en una línea). El texto limpio
  arranca en el primer capítulo: se sacan los preliminares (en castellano, la tasa, la
  dedicatoria, el prólogo y los versos "de cabo roto", que tienen palabras cortadas a la mitad;
  en inglés, el prólogo del traductor); se confirma mirando cada archivo en la etapa 1. Se guardan
  en `books/quixote_en.txt` y `books/quijote_es.txt`, **dentro del repo**: son dominio público,
  sin nada de Gutenberg adentro, y así la app, Docker, la CI y la demo online los tienen sin bajar
  nada (el control de "¿copia el libro?" los necesita mientras la app anda). La huella (SHA-256)
  del libro va en la ficha de cada modelo entrenado. **Aprobar este diseño es el OK para
  bajarlos.** El Martín Fierro (#14765 y #15066) se baja igual, recién en la etapa 3. El README
  dice de dónde salió cada texto. Los tests usan un texto chico propio.
- **La carpeta `proyectos/p04_minigpt/` es autocontenida**, con su paquete `minigpt/`. Los
  programas tienen nombre propio: `train.py` y `serve.py` ya los usan el P1 y el P2, y pytest se
  confunde (ver Estructura).
- Perillas en dataclasses: `GPTConfig` (la forma del modelo) y `TrainConfig` (el entrenamiento),
  con `--set nombre=valor` como en el P1 y el P3. Semillas fijas. En los tests (CPU) la misma
  semilla da exactamente lo mismo; en la GPU da casi lo mismo, porque algunas cuentas de la GPU
  no salen idénticas hasta el último decimal (se aclara en el tour).
- Checkpoints en `checkpoints/p04/`, corridas en `runs/p04/`, resúmenes en `experimentos/p04_*.md`.
- **Los dos modelos de la app van en el repo** solo cuando son los definitivos (fin de la etapa
  3), en fp16 (unos 22 MB cada uno con 10 millones de números), como el `cnn.pt` del P2. Si
  quedan más grandes o hay que reentrenarlos varias veces, van como archivos adjuntos de un
  *release* de GitHub en vez de en git.
- **Tests rápidos:** todo el P4 en menos de un minuto, en CPU, con modelos de juguete y el texto
  chico. Nada de entrenar de verdad en los tests.
- **Git y pull requests**, como en el P2 y el P3: se trabaja en el taller, en la rama del hilo. El
  proyecto tiene su repo propio, **privado hasta la etapa de publicar**:
  `Lucas-Arce6/quixote-gpt` (nombre provisorio en inglés, porque apunta afuera; se puede
  cambiar), con su copia en `publico/quixote-gpt`. Se crea privado apenas Lucas aprueba este
  diseño (aprobarlo es el OK). Al cerrar cada etapa: `herramientas/exportar.py p04_minigpt
  quixote-gpt` en una rama `etapa-N`,
  un PR con la revisión como comentarios (plugin code-review y el agente `revisor`) y merge con el
  OK de Lucas. En el taller, la rama del hilo pasa a `main` con el mismo OK.
- **Referencia pública:** la receta del modelo es la del "baby GPT" de nanoGPT (Andrej Karpathy,
  licencia MIT), la más conocida para aprender. El código es nuestro, escrito para este repo, y el
  README lo cita.

## Enfoques considerados
**1. Cómo se arma el GPT**

| Enfoque | A favor | En contra |
|---|---|---|
| **Pieza por pieza en PyTorch** (elegido) | Se ve el cerebro por dentro, como el NumPy del P1; cada pieza tiene su test; la lupa saca la atención de adentro sin trucos | Más código propio (unas 300 líneas) |
| El GPT-2 de Hugging Face, entrenado desde cero | Menos código y es el estándar de la industria | Las piezas quedan en una caja cerrada; Hugging Face ya es el protagonista del P5 |
| Las piezas de fábrica de PyTorch (`nn.TransformerDecoderLayer`) | Punto medio: el GPT lo armamos nosotros | La atención viene hecha: se pierde justo la pieza más importante para entender y para la lupa |

**2. Qué es una "ficha" (token) para el modelo**

| Enfoque | A favor | En contra |
|---|---|---|
| **Letras** (elegido) | Unos 100 símbolos; nunca hay una palabra desconocida; la lupa se lee de un vistazo; es lo que pide la etapa 1 | Tiene que aprender a deletrear; 256 letras de memoria son unas 45 palabras |
| Pedazos de palabras (BPE, como GPT-2 y ChatGPT) | Mejor texto con el mismo cómputo | Hay que escribir o instalar el tokenizer; la lupa muestra pedazos raros ("ió", " agu") |
| Palabras enteras | Fácil de entender | Vocabulario enorme; no puede inventar palabras ni manejar las raras |

**3. En qué idioma escribe el modelo** (elegido por Lucas)

| Enfoque | A favor | En contra |
|---|---|---|
| Solo en castellano, todo lo demás en inglés | Diferente a los tutoriales | Un empleador de afuera no puede juzgar lo que escribe |
| Solo en inglés | Cualquiera lo lee y lo juzga | Pierde lo bilingüe |
| **Los dos: el mismo libro en inglés y en castellano, el inglés de fábrica** (elegido) | "La misma novela, la misma red, dos idiomas"; el de afuera juzga el inglés y se ve que Lucas es bilingüe | Dos entrenamientos (otros 11 minutos) y algunos tests más |

**4. Qué libro** (decisión de Claude)

| Enfoque | A favor | En contra |
|---|---|---|
| **El Quijote, en la traducción inglesa y en el original** (elegido) | El tamaño justo para un modelo de 10 millones de números (2,3 y 2,1 MB); el mismo libro en los dos idiomas; reconocible en cualquier país | Lenguaje de otra época ("vuestra merced", "your worship"): el modelo escribe así, y se aclara |
| Shakespeare | El ejemplo clásico para un GPT por letras | Es el de todos los tutoriales (el "tiny Shakespeare"): parecería copiado; y no tiene versión original en castellano |
| El Martín Fierro con La Vuelta | Verso gauchesco, propio de Argentina | Unas 11 veces más corto (medido: 188.000 letras): se lo aprende de memoria (como el campeón del P1 con su pista). Queda como perilla |

**5. Dónde piensa la lupa**

| Enfoque | A favor | En contra |
|---|---|---|
| **En el servidor (FastAPI), como el P2** (elegido para la app local y Docker) | Un solo código del modelo, en Python; es lo que piden los avisos | La demo online gratis (Render, 0,1 de procesador) puede quedar lenta: se mide en la etapa 6 |
| En el navegador | Demo instantánea y gratis para siempre | El modelo escrito otra vez en JavaScript, o una librería nueva |

## Cómo funciona (decidido)
- **De texto a números** (`minigpt/text.py`): el vocabulario son las letras distintas del libro
  (mayúsculas, tildes, ñ, signos), cada una con su número. Cada libro tiene el suyo (el inglés casi
  no tiene tildes; el castellano tiene ñ, ¿ y ¡). `encode` y `decode`, con un test de ida y
  vuelta. El texto se reparte en **tres pilas, como en el P2** (decisión de Claude): estudio
  (90%), simulacro (5%, para elegir el mejor modelo mientras entrena) y examen final (5%, se mira
  una sola vez al final). Se reparte en bloques del libro, no en letras sueltas, para que no se
  cuele texto de una pila en otra.
- **La vara** (`minigpt/metrics.py`): el número oficial del entrenamiento es la pérdida (la
  "sorpresa" promedio del modelo ante la letra que vino de verdad), pero el que se muestra es **de
  cada 100 letras, cuántas adivina a la primera**. Siempre al lado de tres varas: al azar, siempre
  la letra más común (el espacio) y el bigrama. Una tabla con las cuatro, para los dos idiomas, en
  el README.
- **El bigrama** (etapa 1, `minigpt/bigram.py`): adivina la próxima letra mirando solo la última.
  Se hace de dos maneras que tienen que llegar a lo mismo: **contando** (una planilla de "qué letra
  viene después de cuál", sin entrenar nada) y **aprendiendo** con el lazo de entrenamiento de
  PyTorch (una tabla de números que se corrige sola). Así el lazo de entrenamiento se conoce con
  el modelo más simple posible. Escribe "sopa de letras con forma de palabras". Las planillas de
  los dos idiomas se dibujan lado a lado (las letras más comunes, para que se lea): la "q" seguida
  de "u" en las dos, la "ñ" solo en una.
- **El mini-GPT** (etapa 2, `minigpt/model.py`):
  - **Una cabeza de atención:** cada letra hace una pregunta, cada letra anterior muestra una
    etiqueta y un contenido; cuanto más se parecen la pregunta y la etiqueta, más contenido toma de
    esa letra. **Nunca mira el futuro**: test de que cambiar letras posteriores no cambia lo que
    adivinó para las anteriores.
  - **Varias cabezas** en paralelo (cada una puede fijarse en algo distinto), **el bloque**
    (atención, después "pensar solo" con una red como la del P2, con atajos y normalización) y
    **el GPT** (la ficha de cada letra y de su posición, N bloques apilados y la salida que da las
    barras).
  - La atención se calcula a mano (no con la función rápida de PyTorch), así se pueden devolver
    sus pesos a la lupa (`return_attention=True`). Medido: igual entrena en 11 minutos.
  - **Tamaño de fábrica** (decisión de Claude, se confirma en la etapa 3): el "baby GPT" de
    nanoGPT para Shakespeare por letras: 6 bloques, 6 cabezas, 384 de ancho, 256 letras de
    memoria, dropout 0,2. Unos 10,8 millones de números. Perillas: `n_layer`, `n_head`,
    `n_embd`, `block_size`, `dropout`.
- **Entrenar** (etapa 3, `minigpt/training.py` y `train_gpt.py --book quixote-en|quijote-es`): los
  dos modelos con las mismas perillas, para que la comparación sea pareja. AdamW con calentamiento
  y bajada del `lr`, fp16 con autocast y `GradScaler`, tandas de 64. Cada tanto: la vara en el simulacro,
  la frase de arranque continuada por el modelo impresa en la consola (lo ves aprender en vivo) y
  guardada para "aprendiendo a escribir" (más seguido al principio, cuando más cambia). Se guarda
  el mejor modelo según el simulacro. Al final, el gráfico de estudio contra simulacro (matplotlib)
  y la ficha del modelo (su `GPTConfig`, la huella del libro, pasos, tiempo y vara). Sin ventana:
  la consola y los PNG alcanzan.
  - **El síntoma clave:** si el error de estudio baja y el del simulacro sube, se está aprendiendo
    el libro de memoria. Perillas: más dropout, modelo más chico o cortar antes (por eso se guarda
    el mejor del simulacro).
- **Escribir** (etapa 4, `minigpt/sampling.py` y `write.py`): temperatura (cerca de 0, siempre la
  más probable, y aparecen los loops; 1, tal cual; más de 1, delirio) y `top_k` (sortear solo
  entre las k mejores). Con semilla, para repetir un texto. Cada letra nueva vuelve a pasar todo
  el contexto por el modelo (lo simple: medido 69 ms por 256 letras en un solo núcleo); la memoria
  de lo ya calculado (*KV cache*) se suma solo si la demo online la necesita.
- **¿Copia el libro?** (etapa 4, `minigpt/copycheck.py`) (decisión de Claude): para un texto
  generado, el pedazo más largo que aparece tal cual en el libro de su idioma y los pedazos
  copiados de 4 palabras o más. Sale en `write.py` y la página los subraya ("esto está en el libro").
- **La lupa** (etapa 5, `lens.py` y `minigpt/app/`): FastAPI sirve la página y responde tres
  pedidos: las candidatas y la atención para un texto, la escritura de "que siga" (cada letra con
  sus candidatas y cuál salió) y las muestras de "aprendiendo a escribir", cada pedido con el
  libro elegido (el inglés de fábrica). La atención se muestra con un selector de capa y cabeza;
  cuál se ve de fábrica se elige mirando ejemplos. El control de "¿copia el libro?" lee el libro
  de `books/` del idioma elegido. Docker como el P2: `python:3.13-slim`, PyTorch de CPU, los dos
  modelos y los dos libros adentro de la imagen.
- **Idioma de la página** (decisión de Claude, como el P2): inglés y castellano, según el idioma
  del navegador, con un botón para cambiarlo. Es aparte del selector de libro: alguien puede leer
  la página en inglés y mirar el modelo en castellano. Lo que traduce son los títulos, las
  explicaciones y las aclaraciones honestas (que la atención no es el porqué, la escala contra
  ChatGPT).
- **La demo online** (etapa 6): primero Render gratis, como el P2. Los dos modelos juntos ocupan
  unos 90 MB de memoria (entran en los 512 MB de Render). Con lo medido (69 ms por consulta en un
  núcleo entero), en el 0,1 de procesador de Render la lupa tardaría cerca de 0,7 s y "que siga"
  bastante más. La vara: **la lupa responde en menos de medio segundo y "que siga"
  escribe al menos 10 letras por segundo** una vez despierta. Si no llega: memoria de lo ya
  calculado, un modelo más chico para la demo o el modelo en el navegador (con el OK de Lucas si
  pide una dependencia nueva).

## Etapas (reemplazan las del ROADMAP)
1. **Del texto a números y el bigrama:** bajar y limpiar los dos Quijotes, letras a números, las
   tres pilas, las varas, el bigrama contado y aprendido (llegan a lo mismo), las planillas de los
   dos idiomas en imagen y su texto.
2. **La atención y el mini-GPT:** una cabeza, varias, el bloque y el GPT, cada pieza con su test.
   Un entrenamiento corto (un par de minutos) que ya le gana al bigrama, y el mapa de atención de
   una frase antes y después de entrenar.
3. **Entrenarlos en la GPU con fp16:** los dos modelos, con la curva, las muestras en vivo, el
   mejor modelo guardado y "aprendiendo a escribir". Perillas: tamaño, memoria (contexto),
   dropout, el Martín Fierro (se lo aprende de memoria) y fp16 contra fp32.
4. **Escribir: temperatura y sorteo:** `write.py`, temperatura, `top_k`, "¿copia el libro?" y la
   tabla final de la vara con el examen, para los dos idiomas.
5. **La lupa: app con FastAPI y Docker:** la página (lupa, "que siga" y "aprendiendo a escribir"),
   tests de la API y la imagen de Docker.
6. **Publicarlo:** repo público, README en inglés con resumen en español, GIF de "aprendiendo a
   escribir" en inglés (y uno de la lupa), demo online, post de LinkedIn y práctica de entrevista. Nada
   público sin el OK de Lucas.

Como en el P3, el diseño y la etapa 1 van en el mismo hilo; desde la etapa 2, un hilo por etapa.

## Estructura
```
proyectos/p04_minigpt/
  minigpt/          text.py, metrics.py, bigram.py, model.py, training.py, sampling.py,
                    copycheck.py, storage.py y app/ (FastAPI y la página)
  books/            quixote_en.txt y quijote_es.txt limpios (y el Martín Fierro, para la perilla)
  models/           los dos modelos de la app, cuando sean los definitivos
  tests/            test_p04_<tema>.py
  docs/             este diseño, los planes y los tours por etapa
  get_book.py       etapa 1: bajar y limpiar los libros (--book quixote-en, quijote-es, fierro)
  bigram_demo.py    etapa 1: el bigrama contado y aprendido, sus planillas y su texto
  attention_demo.py etapa 2: el mapa de atención de una frase
  train_gpt.py      etapa 3: entrenar en la GPU (--book)
  write.py          etapa 4: escribir con temperatura y ver qué copió
  lens.py           etapa 5: la app de la lupa
  conftest.py       cada test en su carpeta temporal, como en los otros proyectos
```
Con su `pyproject.toml`, `requirements.txt` (versiones fijas), `Dockerfile`, `README.md`,
`LICENSE` (MIT, Lucas Arce) y `.gitignore`, porque `exportar.py` reemplaza todo el repo menos
`.git`. Nombres de código en inglés; comentarios y docstrings en español. Cada programa suma su
botón en `.vscode/launch.json`.

## Dirección visual (para que no parezca IA genérica)
**"El copista aprendiz"** (decisión de Claude; Lucas ve maquetas antes de la etapa 5): una página
de libro. Papel claro, tinta oscura, una tipografía de libro con licencia libre para el texto (del
estilo de EB Garamond; nada de Inter ni Roboto). Las candidatas como notas al margen, la atención
como resaltador sobre las letras anteriores (un solo color en intensidades, validado con el script
de dataviz), lo copiado del libro subrayado y "aprendiendo a escribir" como borradores apilados con
su número de paso. Los gráficos de matplotlib (la planilla del bigrama, las curvas, los mapas de
atención) usan la misma paleta. Se diseña con los skills frontend-design y dataviz, y cada
pantalla se revisa con una captura.

## Lo que queda para quien construye
- La limpieza fina del texto (qué símbolos raros se unifican) y el corte exacto de las tres pilas.
- Los valores de entrenamiento (`lr`, pasos, calentamiento) que lleguen bien en minutos, y el
  tamaño final, medido.
- Las frases de arranque de "aprendiendo a escribir" en cada idioma y en qué pasos se guardan.
  Ojo: "In a village of La Mancha" y "En un lugar de la Mancha" son la primera línea de cada libro
  limpio y el modelo las puede tener de memoria; es más honesta una frase que no esté tal cual en
  el libro.
- Qué capa y cabeza muestra la lupa de fábrica, y cuántas candidatas.
- La forma exacta de los pedidos de la API.
- Para la demo online: memoria de lo ya calculado o modelo más chico, según lo que mida la etapa 6.
