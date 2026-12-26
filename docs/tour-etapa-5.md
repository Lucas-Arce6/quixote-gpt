# Tour de la etapa 5: la lupa

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y qué
síntoma da si anda mal.

![La lupa, después de sortear una letra](etapa5-lupa.png)

**La idea de la etapa:** el modelo es el mismo de la etapa 4, no aprendió nada nuevo. Lo nuevo es la
ventanita de la cocina: antes veías el plato servido (el texto), ahora ves cómo se prepara cada
letra.

Son tres capas, cada una con su trabajo: **la lupa** piensa (`minigpt/lens.py`), **el mostrador**
atiende pedidos (`minigpt/app/main.py`) y **la página** dibuja (`minigpt/app/static/`). Si algo anda
mal, lo primero es saber en cuál de las tres está.

## 1. Las apuestas (`minigpt/lens.py`, `Lens.look`)
- **Qué hace:** para el texto de la hoja, pregunta al modelo qué letra sigue y ordena las respuestas
  de la más probable a la menos. Es la pizarra de las apuestas antes de la carrera.
- **Recibe → devuelve:** un texto, la temperatura y qué cabeza mirar → las 8 letras favoritas con su
  chance, cuánto suman las demás y a dónde miró.
- **Perillas:** `temperature` (el control de la página) y `shown` (cuántas barras, 8 de fábrica).
- **Síntoma si anda mal:** las barras no cambian al mover la temperatura, o no suman 100 %.

## 2. A dónde miró (la atención)
- **Qué hace:** pinta de azul las letras que la última letra miró para apostar. Son 36 cabezas, o
  sea, 36 lectores con resaltador. La página muestra el promedio; con la grilla elegís uno solo.
- **Lo que se ve:** hay especialistas. En inglés, la cabeza 2 de la capa 1 mira siempre la letra
  anterior; la 5 de la capa 2 mira a unas 145 letras. Nadie les dio ese trabajo.
- **Ojo:** dice a dónde miró, no por qué decidió. Es ver los ojos de alguien, no su pensamiento.
- **Síntoma si anda mal:** el azul cae una letra corrida. Es el error más fácil de cometer acá, y
  por eso tiene sus propios tests (textos largos, la última letra, una cabeza sola).

## 3. Que siga (`Lens.write`)
- **Qué hace:** el mismo lazo de la etapa 4 en cámara lenta: mira, apuesta, tira el dado, agrega la
  letra. Cada letra llega con las apuestas que había antes de tirar.
- **Recibe → devuelve:** un texto, cuántas letras y la semilla → las letras de a una, cada una con su
  chance y su puesto (1 = era la favorita).
- **Perillas:** `letters` (240 por vez), la temperatura y la semilla (con la misma, escribe lo mismo
  que `write.py`: hay un test que los compara).
- **Síntoma si anda mal:** "Frenar" no frena. Si cerrás la página, el modelo también para: hay un
  test con un servidor de verdad.

## 4. Lo que copió, subrayado (`Lens.check`)
- **Qué hace:** usa el control de la etapa 4 y subraya en ocre los pedazos de 4 palabras o más que
  están tal cual en el libro, al lado de la vara: cuánto se copia el libro a sí mismo. Juzga lo
  último que escribió de corrido: lo que escribiste vos no cuenta como copia suya.
- **Perilla:** `min_words` (4).
- **Síntoma:** si queda todo subrayado, el modelo recita. Probalo con el Martín Fierro (abajo).

## 5. Las letras que no conoce (`tidy` y `UnknownLetters`)
- **Qué hace:** el modelo solo conoce las letras de su libro (86 en inglés, 91 en castellano). Las
  comillas curvas del teléfono se cambian por las del libro; un emoji no tiene arreglo, y la página
  lo marca en rojo en vez de inventar.
- **Síntoma si anda mal:** "no conoce" una letra común. Seguro falta un arreglo en `tidy`.

## 6. La memoria corta de la lupa (`lru_cache` en `Lens`)
- **Qué hace:** recuerda los últimos 64 textos que pensó. Mover la temperatura es leer la misma
  respuesta con otros anteojos: no hace falta volver a preguntarle al modelo.
- **Síntoma si anda mal:** el control de temperatura va a los tirones, o la memoria de la compu
  crece sin parar. Esto último lo encontró la revisión: sin GPU, guardaba con cada texto los mapas
  enteros (9 MB) en vez de la última fila. Es como querer guardar una foto carnet y quedarse con
  el álbum. Hay un test que lo vigila.

## 7. El mostrador (`minigpt/app/main.py`, FastAPI)
- **Qué hace:** recibe los pedidos de la página, revisa que vengan bien y se los pasa a la lupa. Si
  vienen mal, contesta 422 ("esto no lo puedo leer") sin molestar al modelo.
- **Para mirar:** con la app abierta, http://127.0.0.1:8000/docs muestra cada ventanilla y deja
  probarlas.
- **Perilla:** `max_text` (4.000 letras por hoja).
- **Síntoma:** 422 = el pedido está mal; 500 = se rompió algo adentro (la página dice "contestó con
  un error" y la terminal cuenta cuál); "la app no contesta" = `lens.py` no está corriendo.

## 8. La página (`minigpt/app/static/`)
- **Qué hace:** HTML, CSS y JavaScript a mano, sin librerías. La hoja son dos láminas encimadas: atrás
  un espejo del texto con los colores, adelante un cuadro transparente donde escribís.
- **Síntoma si anda mal:** los colores no caen justo sobre las letras (las dos láminas se
  desalinearon), o aparece la respuesta de un texto que ya borraste. Para eso último, cada pedido
  nuevo cancela al anterior, y una respuesta vieja que llega igual se descarta.

## 9. La caja (`Dockerfile`)
- **Qué hace:** la app con su Python, sus librerías, los dos modelos y los dos libros, para que ande
  igual en cualquier compu. Es lo que se sube a internet en la etapa 6.
- **Detalle:** PyTorch solo CPU (sin GPU adentro) y sin matplotlib. Usa menos de 400 MB de memoria.
- **Síntoma:** en tu compu anda y en la caja no: falta copiar un archivo o una librería. Hay tests
  que lo revisan sin tener Docker.

## Lo medido

**Cuánto texto necesita** (de cada 100 letras de examen, cuántas adivina viendo más o menos texto):

| Letras que ve | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|
| Inglés | 56 | 65 | 67 | 67 |
| Castellano | 50 | 63 | 64 | 64 |

Con dos o tres palabras ya sabe casi todo lo que va a saber: la memoria de 256 le queda grande para
adivinar la próxima letra.

**El dado:** a 0,8 sale la favorita 3 de cada 4 veces. El Martín Fierro que recita saca la favorita
**240 de 240**, con 99,9 % de chance: así se ve memorizar.

**Velocidad:** 240 letras con toda la lupa tardan 2 segundos en la GPU y 5 en la CPU.

El detalle, en `docs/experiments/p04_lupa.md`.

## Para que pruebes vos

1. **La temperatura.** Con la frase de arranque, llevala a 0,2 y después a 1,5. Mirá las barras y
   tocá "Que siga" en cada una.
2. **Las cabezas.** En inglés, capa 1 cabeza 2 y después capa 2 cabeza 5, con una frase larga.
3. **El que recita.** Botón "Mini-GPT: la lupa con perillas (--set)" y escribí
   `--model checkpoints/p04/fierro-ultimo/fierro.pt`. Elegí el Martín Fierro y tocá "Que siga".
