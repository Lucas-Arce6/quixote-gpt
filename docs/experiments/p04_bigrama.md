# P4 etapa 1: las perillas del bigrama

Fecha: 2026-12-16. Script: `proyectos/p04_minigpt/bigram_demo.py --book quijote-es --set ...`
(el Quijote en castellano, GPU). De fábrica: `lr=0.1`, 300 pasos, `smoothing=1`, `temperature=1`.
Notas en el simulacro (100.000 letras). Los logs completos están en `runs/p04/perillas/`.

## De fábrica
El bigrama contado da 30 de cada 100 con sorpresa 2,27. El aprendido da 30 de cada 100 con 2,28: llega al contado en unos 100 pasos.

## `lr`: el tamaño del poquito que se corrige en cada tanda

| `lr` | Paso 25 | Paso 100 | Paso 300 | Lectura |
|---|---|---|---|---|
| 0,01 | 4,13 | 3,24 | 2,44 | Muy chico: a los 300 pasos sigue bajando y no llegó |
| **0,1** | 2,44 | 2,29 | **2,28** | Llega al contado (2,27) |
| 1 | 2,36 | 2,32 | 2,32 | Baja rapidísimo y se planta arriba: se pasa de largo |

Con `lr=0,01` la planilla todavía está casi pareja, y escribe letras raras que no van: "t7f]4Sa de poce5beí".

## `smoothing`: las fichas de regalo en cada casilla del bigrama contado

| `smoothing` | Contado | Aprendido | Lectura |
|---|---|---|---|
| 0,01 | 2,29 | 2,28 | Las parejas que no estaban en el estudio pero aparecen en el simulacro sorprenden muchísimo |
| **1** | **2,27** | 2,28 | El punto dulce |
| 100 | 2,39 | 2,28 | Aplana la planilla: se acerca al azar |

El aprendido no cambia, porque el suavizado es solo del que cuenta.

## `temperature`: qué tan cargado está el dado al escribir
La vara no cambia: la temperatura solo toca la escritura.

- **0,5** (prudente): "Don Quijote co se que co pon s s po se dede te pon ro e pras y pose cie co ale vide para do la dosera...". Solo usa las sílabas más comunes y se repite.
- **1** (de fábrica): "Don Quijotemirose que crapon fije deselede l eri derue strasosenosan hed lo que po, pars uque...". Una sopa de letras que tiene el ritmo del castellano.
- **1,5** (alocado): "Don Quijotemibr«Háqueñortabn fiXI. Diáledd y eri ieruiestrasosepobancied Go que po...". Aparecen mayúsculas, números y signos donde no van.
