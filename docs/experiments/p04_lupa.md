# P4 etapa 5: la lupa (apuestas, atención, memoria y velocidad)

Fecha: 2026-12-18. Pieza: `proyectos/p04_minigpt/minigpt/lens.py` (GPU RTX 2060). Modelos: los de
`proyectos/p04_minigpt/models/` (paso 3.000). Frases: "The knight raised his lance against the g" y
"El caballero levantó la lanza contra el g" (no están en el libro).

## La temperatura, en las barras

| Temperatura | Inglés | Castellano |
|---|---|---|
| 0,2 | r 86 % · o 11 % · a 3 % | o 99 % · r 1 % |
| **0,8 (de fábrica)** | r 43 % · o 26 % · a 18 % · i 5 % · l 4 % | o 57 % · r 18 % · a 11 % · i 6 % · e 4 % |
| 1,5 | r 29 % · o 22 % · a 18 % · i 9 % · l 8 % | o 34 % · r 19 % · a 14 % · i 10 % · e 8 % |

Las favoritas no cambian de orden: cambia cuánto se lleva cada una. A 0,8, escribiendo 1.200 letras
(5 semillas), sale la favorita 76 de cada 100 veces en inglés y 74 en castellano: una de cada
cuatro letras es "una sorpresa" del dado.

## A dónde miran las 36 cabezas

Promedio de 60 pasajes de examen de 256 letras: qué parte de su atención pone la última letra según
la distancia.

| Quién | Ella misma | 1 a 4 letras atrás | 5 a 32 | Más de 32 |
|---|---:|---:|---:|---:|
| Promedio de las 36, inglés | 4 % | 33 % | 39 % | 23 % |
| Promedio de las 36, castellano | 4 % | 29 % | 37 % | 29 % |
| Inglés, capa 1 cabeza 2 | 0 % | **100 %** (la letra anterior) | 0 % | 0 % |
| Castellano, capa 1 cabeza 1 | 0 % | **100 %** (la letra anterior) | 0 % | 0 % |
| Inglés, capa 2 cabeza 5 | 0 % | 2 % | 12 % | **86 %** (a 145 letras, en promedio) |
| Castellano, capa 2 cabeza 3 | 0 % | 1 % | 9 % | **89 %** (a 156 letras, en promedio) |

- Las dos primeras capas tienen especialistas: tres cabezas de la capa 1 miran casi solo las
  últimas letras (en los dos idiomas) y otras miran lejísimos. De la capa 3 en adelante las cabezas
  se reparten más: sobre todo entre 5 y 32 letras, o sea, las últimas palabras.
- Nadie les asignó esos puestos: cada entrenamiento los repartió en cabezas distintas.

## Cuánto le sirve tener más texto atrás

1.500 letras de examen, la misma letra a adivinar con más o menos texto antes (acierta a la primera,
de cada 100):

| Letras que ve | 4 | 16 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| Inglés | 56 | 65 | 67 | 67 | 67 |
| Castellano | 50 | 63 | 64 | 64 | 64 |

Con 16 letras (dos o tres palabras) ya está casi todo. De 64 para arriba no acierta más: mira lejos,
pero para la próxima letra le cambia poco. Es una pista para el futuro: la memoria de 256 le queda
grande a este modelo para esta tarea.

## El que recita, bajo la lupa

`--model checkpoints/p04/fierro-ultimo/fierro.pt`, "Aquí me pongo a cantar", 240 letras a 0,8: salió
la favorita **240 de 240 veces**, con 99,9 % de chance en promedio. Las 47 palabras están tal cual en
el libro, en un solo pedazo. Una sola barra llena, letra tras letra: así se ve memorizar.

## Velocidad y tamaño

| | GPU (RTX 2060) | CPU (i7-8700) |
|---|---:|---:|
| 240 letras con toda la lupa, inglés | 1,7 s | 5,2 s |
| 240 letras con toda la lupa, castellano | 2,0 s | 5,2 s |

En Docker (solo CPU), con los dos modelos cargados: 342 MB de memoria al arrancar y 379 después de
escribir 720 letras (240 letras, 5 segundos). La imagen ocupa 1,64 GB en
disco (377 MB comprimida).
