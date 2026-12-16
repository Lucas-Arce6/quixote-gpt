# P4 etapa 2: el mini-GPT en un par de minutos y sus perillas

Fecha: 2026-12-16. Script: `proyectos/p04_minigpt/attention_demo.py` (GPU RTX 2060, fp32, semilla
0). De fábrica en la demo: GPT de bolsillo (4 bloques, 4 cabezas, 256 de ancho, 256 letras de
memoria, dropout 0,2: 3,3 millones de números), 1.000 pasos, `lr=0.001`, tandas de 64.
Notas en el simulacro (100.000 letras por libro). Los logs están en `runs/p04/atencion/`,
`runs/p04/perillas/` y `runs/p04/ajuste/`.

## De fábrica, los dos libros

| Modelo | Inglés: de cada 100 · sorpresa | Castellano: de cada 100 · sorpresa |
|---|---|---|
| Al azar | 1 · 4,45 | 1 · 4,51 |
| La letra más común | 19 · 3,01 | 18 · 3,01 |
| Bigrama contado | 30 · 2,35 | 30 · 2,27 |
| **Mini-GPT de bolsillo, 1.000 pasos** | **58 · 1,36** (1 min 58 s) | **57 · 1,39** (2 min 3 s) |

La curva tiene una **meseta**: los primeros 200 pasos llega justo al nivel del bigrama (castellano:
2,33 en el paso 100, 2,26 en el 200) y se queda ahí. En el paso 300 despega (2,11) y no para:
1,85 en el 400, 1,70 en el 500. Primero aprende lo que se aprende mirando una letra; después
descubre para qué sirve mirar más atrás.

Escribe palabras reales y frases con ritmo: "Don Quijote, y se quedó debe ser por el duque tiener
a su así en barbero lo que por parte que te certa, todo Sancho...". El bigrama escribía "Don
Quijotemirose que crapon fije deselede".

## El tamaño: el de fábrica en el mismo tiempo

`--set n_layer=6 n_head=6 n_embd=384 steps=500 eval_every=50` (10,8 millones de números, unos
2 min 45 s por libro):

| | Inglés | Castellano |
|---|---|---|
| Paso 300 | 2,34 | 2,26 |
| Paso 500 | **2,31 (31 de cada 100)** | **1,91 (42 de cada 100)** |

El grande es tres veces más lento por paso: en el mismo tiempo da la mitad de pasos y la meseta le
dura más. En inglés termina casi en el bigrama (2,31 contra 2,35). Por eso la demo usa el de
bolsillo: el grande se entrena de verdad en la etapa 3, con fp16 (1,5 veces más rápido, medido) y
11 minutos.

## `lr`: el tamaño del paso al corregir (castellano, GPT de bolsillo)

| `lr` | Paso 300 | Paso 600 | Paso 1.000 | Lectura |
|---|---|---|---|---|
| 0,0001 | 2,30 | 2,22 | 2,01 (38 de cada 100) | Muy chico: se arrastra; recién despega al final |
| **0,001** | 2,11 | 1,60 | **1,39 (57)** | De fábrica |
| 0,01 | 2,40 | 2,38 | 2,34 (30) | Muy grande: se planta en el bigrama y no despega |

Con `lr=0.01` escribe igual que el bigrama ("Don Quijotemie se que crapon fere deselede"): es el
síntoma "el error no baja". Con el GPT de fábrica (inglés, 500 pasos) también: `lr=0.002` 2,36 y
`lr=0.003` 2,39, peor que 0,001 (2,31). Sin calentamiento (etapa 3) no conviene subirlo.

## `--layer`: qué bloque se dibuja

El bloque 1 es el que mejor se lee (`docs/etapa2-atencion.png`): una cabeza mira las dos o tres
últimas letras, otra casi siempre la letra misma, otra a veces la anterior y otra parece quedarse en el
comienzo de la palabra. El bloque 4 (`runs/p04/perillas/bloque-4/`) mira mucho más repartido:
mezcla lo que ya juntaron los bloques de abajo, y a ojo no se lee. El mapa muestra a dónde miró
cada cabeza, no por qué decidió.
