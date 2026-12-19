# Etapa 5: la lupa, app con FastAPI y Docker (plan de implementación)

> **Para agentes:** ejecución nativa (como en las etapas 1 a 4), tarea por tarea, con tests
> primero. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** la foto del proyecto. Una página donde escribís el comienzo de una frase y ves qué
letras cree el modelo que pueden seguir, a dónde miró para decidirlo y cómo cambia el dado con la
temperatura; con "que siga" escribe letra por letra mostrando cada sorteo. Inglés de fábrica y
castellano con un botón. Corre en la compu y en Docker.

**Arquitectura:** tres capas que no se mezclan. `minigpt/lens.py` (la lupa: texto → candidatas y
atención, sin saber nada de HTTP), `minigpt/app/main.py` (FastAPI: revisa los pedidos y se los pasa
a la lupa) y `minigpt/app/static/` (la página, HTML, CSS y JavaScript a mano). `lens.py` es el
programa que la levanta. `minigpt/writer.py` junta lo que usaban `write.py` y ahora también la app
(el modelo con su libro y la vara honesta), sin matplotlib, para que la imagen de Docker sea chica.

**Stack:** FastAPI y uvicorn (los del P2, ya instalados). Ninguna dependencia nueva.

**Spec:** `docs/diseno.md` (secciones "La lupa", "Idioma de la página" y "Dirección visual").

## Lo medido antes de decidir (256 letras, con la atención de las 36 cabezas)
- Adivinar una letra: 8 ms en la RTX 2060 y 21 a 28 ms en la CPU (6 núcleos).
- En la primera capa hay cabezas con un trabajo clarísimo: en castellano, la 1 mira siempre la
  letra anterior y la 4 las dos o tres de antes. De la capa 4 en adelante ninguna tiene un oficio
  fácil de nombrar: la página no les inventa uno.

## Decisiones de Claude (Lucas delega lo técnico; revisalas)
- **De fábrica se ve el promedio de las 36 cabezas** ("todas juntas") y una grilla de 6 × 6 para
  mirar una sola. Elegir una cabeza linda de fábrica sería mostrar la más vistosa, no la verdad.
- **La temperatura la carga el servidor**, con la misma función `chances` de la etapa 4: una sola
  cuenta, la que tiene tests. Para que mover la perilla sea instantáneo, la lupa recuerda lo último
  que pensó el modelo (las apuestas crudas): cambiar la temperatura o la cabeza no lo hace pensar
  de nuevo.
- **"Que siga" llega letra por letra** (una línea de JSON por letra) mientras el modelo escribe:
  no hay que esperar al final y se puede frenar. La página las muestra a un ritmo que se pueda
  mirar, aunque la GPU sea más rápida. También hay "una letra más" (un solo sorteo) y se puede
  elegir una candidata a mano con un clic.
- **Una letra que el libro no usa** (la "k" en castellano, un emoji) no tiene número: la API
  contesta 422 y dice cuáles son; la página las marca y lo explica. Las comillas curvas y las
  tildes "en dos partes" se arreglan solas, igual que cuando se limpió el libro.
- **"¿Copia el libro?"** usa el mismo control de la etapa 4, contra lo que estudió, y va al lado
  de la vara honesta (el libro contra sí mismo).
- **La nota que muestra la página es la del simulacro**, que es la que viaja en la ficha del modelo
  (65 y 64 de cada 100). El examen final dio 67 y 64: no exagera.
- **`lens.py --model`** cambia el modelo de un libro o suma otro (el Martín Fierro que recita).

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. **El resaltado corrido:** que la atención caiga una letra al costado, sobre todo con textos de
   más de 256 letras (la memoria se corre) o con saltos de línea.
2. **Respuestas viejas que pisan a las nuevas** en la página, al escribir rápido, cambiar de libro
   o frenar "que siga".
3. **"Que siga" distinto de `write.py`:** con la misma semilla tienen que escribir lo mismo.
4. **La imagen de Docker sin algo que la app importa** (matplotlib no va).
5. **Accesibilidad:** teclado, contraste sobre el resaltado, movimiento reducido.

---

- [x] **Task 1:** `minigpt/writer.py`: mudar `Writer`, `prepare`, `judge` y `control` de `write.py`.
- [x] **Task 2:** `LensConfig` y `minigpt/lens.py`: `look`, `write`, `check`, con sus tests.
- [x] **Task 3:** `minigpt/app/main.py`: la API (libros, mirar, que siga, copia, muestras).
- [x] **Task 4:** la página (lupa, "que siga", "aprendiendo a escribir", inglés y castellano).
- [x] **Task 5:** `lens.py`, botones de VS Code, `Dockerfile` y sus tests; probar la imagen.
- [ ] **Task 6:** revisión (agente `revisor` y code-review), tour, perillas medidas, PR.
