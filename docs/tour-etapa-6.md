# Tour de la etapa 6: publicarlo

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y qué
síntoma da si anda mal.

![La lupa escribiendo](media/the-lens.gif)

**La idea de la etapa:** el modelo sigue siendo el mismo. Lo nuevo es que ande fuera de casa: en un
servidor gratis con una décima de procesador, que además se duerme cuando nadie lo visita. Es pasar
de cocinar en tu casa a atender un local.

## 1. Los apuntes (`minigpt/notebooks.py` y `Memory` en `minigpt/model.py`)
- **Qué hace:** antes, para escribir cada letra el modelo releía la hoja entera. Ahora toma apuntes
  de lo que ya leyó y lee solo la letra nueva. Es estudiar con resumen en vez de releer el libro
  antes de cada pregunta. En la industria se llama *KV cache* y lo usan todos los LLM.
- **Recibe → devuelve:** el texto → las mismas apuestas y los mismos mapas de antes, más rápido.
  Mientras la hoja entra en su memoria, escribe lo mismo con apuntes que sin ellos.
- **Perilla:** `forget` (128). Cuando la hoja no entra en su memoria de 256 letras, olvida 128 de
  golpe. Con 1 olvida de a una, los apuntes no sirven y vuelve la lentitud.
- **Síntoma si anda mal:** escribe distinto con apuntes que sin ellos. Hay tests que comparan las
  dos maneras.

## 2. La fila (`THINKING`, en `minigpt/notebooks.py`)
- **Qué hace:** aunque haya varias visitas, el modelo piensa de a una letra por vez, en orden. Con
  un solo cocinero, cuatro pedidos a la vez salen más rápido si hace uno y después el otro.
- **Lo medido:** con cuatro visitas, de 1,8 letras por segundo cada una a 4.
- **Perilla:** `writers` (4): cuántos pueden tener al modelo escribiendo a la vez. Al quinto le dice
  "probá en unos segundos". Es como las mesas del local: mejor esperar afuera que comer a las tres
  horas.
- **Síntoma si anda mal:** con varias visitas, todo se arrastra mucho más de lo que se espera.

## 3. La página y la API, separadas (`build_page.py` y `render.yaml`)
- **Qué hace:** la página vive en GitHub Pages (la vidriera, siempre abierta) y el modelo en Render
  (la cocina, en otra cuadra). `build_page.py` arma la vidriera y le anota dónde está la cocina;
  `render.yaml` es la receta para levantar la cocina: la misma caja de Docker de la etapa 5.
- **Síntoma si anda mal:** la página abre, pero nunca llegan apuestas nuevas: tiene mal anotada la
  dirección, o la cocina no arrancó.

## 4. El portero (`--allow-origin`, CORS)
- **Qué hace:** el navegador no deja que una página use la API de otro sitio, salvo que la API diga
  "a esta la conozco". Es la lista de invitados: hay una sola página anotada.
- **Ojo:** frena a otras páginas web, no a un programa. No es una contraseña. Por eso la API tiene
  además un tope de tamaño: un pedido gigante se rechaza sin leerlo (error 413).
- **Síntoma si anda mal:** la página dice "se está despertando" para siempre, aunque la API ande. En
  F12 → Console aparece "blocked by CORS policy".

## 5. La primera visita guardada y el despertador (`first-visit.json` y `minigpt/app/static/app.js`)
- **Qué hace:** Render duerme el modelo a los 15 minutos sin visitas y despertarlo tarda unos 42
  segundos (medido). Mientras, la página muestra una respuesta de verdad que se guardó al armarla
  (los platos de muestra en la vidriera) y avisa. Golpea la puerta cada 5 segundos y, cuando
  contesta, sigue con lo que escribiste.
- **Perillas:** `WAKE_NOTICE_MS` (cuándo avisa) y `WAKE_GIVE_UP_MS` (cuándo se rinde: 3 minutos).
- **Síntoma si anda mal:** se queda en blanco al abrir (falta `first-visit.json`), o el cartel no se
  va nunca (la API no arranca, o el portero no la deja pasar).

## 6. Los inspectores (`.github/workflows/`)
- **Qué hacen:** `tests.yml` corre todos los tests en una computadora de GitHub en cada pull request:
  prueba que ande en una máquina que no es la tuya. `page.yml` arma la página y la publica; mientras
  el repo sea privado, no hace nada.
- **Síntoma:** una cruz roja al lado del commit. Entrá y mirá qué test falló.

## Lo medido, con los límites del servidor gratis

| | Antes | Ahora |
|---|---:|---:|
| Arrancar | 89 s | unos 30 s |
| "Que siga" | 2 letras por segundo | 18 por segundo |
| Memoria, con ocho visitas (tope 512 MB) | 468 MB y subiendo | 378 MB y estable |

La memoria subía porque Linux le arma a cada pedido su propio depósito y casi no lo devuelve
(`MALLOC_ARENA_MAX`, en el `Dockerfile`). El síntoma habría sido un servidor que se reinicia solo
cuando entra gente. El detalle, en `docs/experiments/p04_publicar.md`.

## Para que pruebes vos

1. **La demo en tu compu.** Botón "Mini-GPT: la demo online en la compu": prende las dos partes.
   Cuando ande, cortá la API (la terminal de `lens.py`), escribí una letra y mirá el cartel.
2. **El portero cerrado.** Botón "Perilla: el mini-GPT con el portero cerrado". La API anda, pero la
   página no la puede usar. Buscá el motivo en F12 → Console.
3. **Sin apuntes útiles.** Botón "Mini-GPT: la lupa con perillas (--set)" con `--set forget=1`. En tu
   GPU casi no se nota. En el servidor gratis, con la hoja llena, baja de 18 letras por segundo a 1.
