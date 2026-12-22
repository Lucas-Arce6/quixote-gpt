# P4 etapa 6: la lupa en un servidor gratis (velocidad, visitas a la vez y perillas)

Fecha: 2026-12-19 y 2026-12-22. La imagen de Docker del proyecto con los límites del plan gratis de
Render: `docker run --cpus=0.1 --memory=512m -e OMP_NUM_THREADS=1` (una décima de procesador, 512 MB,
un hilo). Es una imitación en la compu (i7-8700). Lo medido en el servidor de verdad está al final.

## De la etapa 5 a la demo

| | Etapa 5 | Con apuntes e índice |
|---|---:|---:|
| Arrancar | 89 s | 29 a 34 s |
| Las apuestas de un texto de 40 letras | 0,19 s | 0,09 s |
| Las apuestas de un texto de 256 letras | 0,70 s | 0,10 s |
| "Que siga", desde 40 letras | 2,2 por segundo | 18,6 por segundo |
| "Que siga", con la memoria llena | 1,4 por segundo | 18,9 por segundo |

En la página se ve a unas 12 por segundo: `app.js` las muestra a un ritmo que se pueda mirar.
Mientras el texto entra en su memoria (256 letras) escribe lo mismo que sin apuntes: 10 de 10 textos
por idioma. Después se separan (la primera letra distinta cae entre la 258 y la 353), porque la lupa
olvida de a 128 y `write.py` de a una.

## Varias visitas a la vez

Cada una pide las apuestas de tres textos y después 240 letras.

| Visitas | Pensando todas juntas | En fila (`THINKING`, de a una) |
|---|---|---|
| 1 | 17,2 por segundo | 17,6 |
| 2 | 6,3 cada una | 7,9 cada una (medido con un solo libro) |
| 4 | 1,8 cada una (134 s en total) | 3,9 cada una (63 s en total) |

Con una décima de procesador, pensar varias a la vez es peor que hacer fila: se interrumpen entre
ellas. Con cuatro escribiendo, las apuestas de otra pueden tardar casi un segundo. La memoria llegó
como mucho a 393 MB de los 512.

**Más visitas que lugares.** Ocho a la vez, con distintos topes de cuántas escriben (`writers`):

| Lugares | Cada una | Memoria pico, primera tanda y segunda |
|---|---:|---|
| 6 | 2,6 por segundo | 464 MB |
| 4 | 4,0 por segundo | 428 y 468 MB |
| 4, con `MALLOC_ARENA_MAX=2` (de fábrica) | 4,1 por segundo | 348 y 370 MB |

A las que no entran se les contesta "ocupado" (429) y la página lo dice. Sin el ajuste de la última
fila la memoria crecía en cada tanda: Linux le arma a cada hilo su propio depósito y casi no lo
devuelve. Con dos depósitos para todos se aplana: 340, 357, 365, 374, 377 y 378 MB en seis tandas
seguidas.

**El control de copia con un pasaje largo.** Pegar 4.000 letras del libro costaba 908 ms de un
procesador entero (unos 9 s en el servidor gratis), porque por cada palabra comparaba de nuevo todas
las anteriores. Ahora sigue desde donde estaba: 5 ms, con el mismo resultado.

## Las perillas

| Perilla | Desde 40 letras | Con la memoria llena | Lectura |
|---|---:|---:|---|
| `forget=128` (de fábrica) | 18,6 por segundo | 18,8 | Cuando no entra más, olvida 128 letras de golpe |
| `forget=1` | 8,3 | **1,3** | Olvida de a una: los apuntes no sirven y relee todo en cada letra |

`notebooks` (cuántos cuadernos de apuntes se guardan) casi no se nota: con dos visitas escribiendo
en el mismo libro, 7,9 por segundo cada una con 4 cuadernos y 7,1 con 1. Mientras alguien escribe
tiene su cuaderno en la mano, no en el estante; los guardados sirven para volver a un texto anterior.

**El portero (`--allow-origin`).** Sin esa opción, la página de otro sitio no puede usar la API: el
navegador frena la respuesta. La página no se entera del motivo, así que muestra lo mismo que con el
servidor dormido ("se está despertando"); la pista está en F12 → Console: "blocked by CORS policy".

## En el servidor de verdad (22/12/2026, Render, plan gratis, región virginia)

| | Imitación en la compu | Render |
|---|---:|---:|
| Despertar, desde el pedido hasta la respuesta | 26 a 34 s (solo arrancar) | 42 s (una vez, tras 19 minutos sin visitas) |
| "Que siga", 200 letras desde 40 | 18,6 por segundo | 21,8 (inglés) y 22,8 (castellano) |
| Las apuestas de un texto de 40 letras | 0,09 s | 0,3 a 0,5 s, con el viaje por internet |
| Memoria después de escribir en los dos idiomas | | 338 MB de los 512 |

La imitación acertó: el servidor escribe un poco más rápido y tarda más en despertar, porque Render
además tiene que traer la caja y prenderla. No se midió con varias visitas a la vez en Render.
