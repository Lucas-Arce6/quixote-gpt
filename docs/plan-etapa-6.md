# Etapa 6: publicarlo (plan de implementación)

> **Para agentes:** ejecución nativa (como en las etapas 1 a 5), tarea por tarea, con tests
> primero. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** dejar el proyecto listo para mostrar: la lupa online (el inglés de fábrica), un README
en inglés con resumen en español, el GIF "aprendiendo a escribir" y uno de la lupa, los tests en
GitHub Actions y el PR de la etapa en `quixote-gpt`. Hacer público el repo, prender la demo y
publicar el post, **solo con el OK de Lucas**.

**Arquitectura:** la de digit-lens (P2). La página vive en GitHub Pages (gratis, abre al instante) y
la API en Render (gratis, se duerme a los 15 minutos sin visitas). `build_page.py` arma la página y
le escribe la dirección de la API; `render.yaml` es la receta de la API: la misma imagen de Docker.

**Stack:** nada nuevo. PyTorch de CPU, FastAPI, Docker, GitHub Actions; ffmpeg y el Chromium de
Playwright (ya instalados) para los GIF.

**Spec:** `docs/diseno.md` ("La demo online": la lupa contesta en menos de medio segundo y "que
siga" escribe al menos 10 letras por segundo) y `ROADMAP.md` ("Cómo se publica cada proyecto").

## Lo medido antes de decidir (Docker con los límites de Render gratis: 0,1 de procesador, 512 MB)

| | Etapa 5 | Con apuntes |
|---|---:|---:|
| Arrancar | 89 s | 33 s |
| La lupa, 40 letras | 0,19 s | 0,09 s |
| La lupa, 256 letras | 0,70 s | 0,10 s |
| "Que siga", desde 40 letras | 2,2 por segundo | 18,6 por segundo |
| "Que siga", con la memoria llena | 1,4 por segundo | 18,9 por segundo |

La imagen se armó de cero (sin nada guardado de antes) en 1 min 43 s.

## Decisiones técnicas
- **Apuntes (*KV cache*) en vez de un modelo más chico.** El de bolsillo empata en la nota, pero la
  demo mostraría otro modelo que el README. Con apuntes el modelo es el mismo, escribe las mismas
  letras mientras la hoja entra en su memoria (10 de 10 textos por idioma) y es lo que hacen los LLM.
- **Cuando la hoja no entra en su memoria, olvida 128 letras de golpe** y no de a una: si se corre
  la hoja, los apuntes no sirven. Recuerda siempre entre 129 y 256, y en la etapa 5 se midió que con
  64 ya acierta igual. Perilla: `forget` (con 1 vuelve a olvidar de a una).
- **El control de "¿copia el libro?" busca con un índice de palabras** (como el del final de un
  manual) y no recorriendo el libro: dice lo mismo, 20 veces más rápido. Era la mitad del arranque.
- **La página no espera con las manos vacías.** Al armarla se guarda la primera visita (las fichas,
  las apuestas de la frase inicial y "cómo aprendió a escribir"): mientras la API despierta, la
  página ya muestra algo real y avisa que falta para poder escribir.
- **Sin dependencias nuevas** y sin el modelo en el navegador: habría que escribirlo otra vez en
  JavaScript, y no se vería la API.

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **Los apuntes de una visita en el texto de otra** (varios pedidos a la vez).
2. **La página dormida:** que un pedido quede esperando para siempre, o que lo guardado se muestre
   como si fuera la respuesta a otro texto.
3. **La memoria de Render (512 MB)** con varias visitas a la vez.
4. **Exagerar en el README o el post:** la atención no es el porqué, la escala contra GPT-3, y el
   modelo copia frases cortas tanto como el propio libro.
5. **Algo privado en el repo que se va a hacer público** (rutas, mails, notas de Lucas).

---

- [x] **Task 1:** probar la imagen de Docker de cero y medirla con los límites de Render.
- [x] **Task 2:** apuntes: `Memory` en `model.py`, `notebooks.py`, la lupa y el índice de palabras.
- [x] **Task 3:** la API deja pasar a la página (`--allow-origin`), `render.yaml` y sus tests.
- [x] **Task 4:** `build_page.py`, la primera visita guardada y la página mientras la API despierta.
- [x] **Task 5:** probar las dos partes en la compu, con la API en Docker con los límites de Render.
- [x] **Task 6:** los GIF ("aprendiendo a escribir" y la lupa) y la captura.
- [x] **Task 7:** README en inglés con resumen en español.
- [x] **Task 8:** CI (`tests.yml`, `page.yml`, `requirements-ci.txt`).
- [ ] **Task 9:** revisión (agente `revisor` y code-review), tour, perillas, guía de entrevista,
  borrador del post y PR. Después, con el OK de Lucas: repo público, Render y Pages.
