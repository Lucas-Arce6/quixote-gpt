# P4 etapa 3: el GPT de fábrica entrenado de verdad, y sus perillas

Fecha: 2026-12-17. Script: `proyectos/p04_minigpt/train_gpt.py` (GPU RTX 2060, semilla 0). De
fábrica: GPT de 6 bloques, 6 cabezas, 384 de ancho, 256 letras de memoria, dropout 0,2 (10,8
millones de números); 5.000 pasos, tandas de 64, `lr` 0,001 con 100 pasos de calentamiento y
bajada suave hasta 0,0001, freno a los pesos 0,1, recorte 1,0, fp16. Notas en el simulacro
(100.000 letras por libro); "estudio" es la misma medida hecha con un pedazo fijo del estudio.
Logs en `runs/p04/fabrica/` y `runs/p04/perillas/` (una corrida por perilla, una sola semilla:
diferencias de 0,01 son ruido).

## De fábrica, los dos libros

| Modelo | Inglés: de cada 100 · sorpresa | Castellano: de cada 100 · sorpresa |
|---|---|---|
| Al azar | 1 · 4,45 | 1 · 4,51 |
| La letra más común | 19 · 3,01 | 18 · 3,01 |
| Bigrama contado (etapa 1) | 30 · 2,35 | 30 · 2,27 |
| Mini-GPT de bolsillo, 1.000 pasos (etapa 2) | 58 · 1,36 | 57 · 1,39 |
| **GPT de fábrica, guardado en el paso 3.000** | **65 · 1,13** (13,1 min) | **64 · 1,16** (13,7 min) |

Del paso 3.000 al 5.000 el estudio sigue bajando (0,90 → 0,75) y el simulacro sube un poco
(inglés 1,13 → 1,16, castellano 1,16 → 1,20): empieza a memorizar. Se guarda el del 3.000.

## Las perillas (castellano, salvo el Fierro)

| Corrida | Qué cambia | Minutos | Mejor paso | Simulacro en el mejor | Simulacro al final | Estudio al final |
|---|---|---:|---:|---|---:|---:|
| De fábrica | nada | 13,7 | 3.000 | 64 · 1,16 | 1,20 | 0,74 |
| `--book fierro` | libro 11 veces más chico | 13,9 | 500 | 51 · 1,54 | **4,08** | **0,23** |
| `dropout=0` | sin tapar números al estudiar | 13,8 | 1.250 | 62 · 1,22 | **2,95** | **0,15** |
| `steps=3000` | la bajada termina en el 3.000 | 8,4 | 3.000 | 64 · 1,15 | 1,15 | 0,90 |
| `block_size=64` | mira 64 letras atrás, no 256 | 4,4 | 5.000 | 62 · 1,21 | 1,21 | 1,07 |
| `n_layer=4 n_head=4 n_embd=256` | el de bolsillo (3,3 M) con esta receta | 5,8 | 4.750 | 64 · 1,15 | 1,15 | 0,98 |
| `steps=1000` (fp16) | | 3,2 | 1.000 | 60 · 1,28 | 1,28 | 1,19 |
| `steps=1000 precision=fp32` | | 6,8 | 1.000 | 60 · 1,28 | 1,28 | 1,19 |

**Lectura:**

- **El Martín Fierro se aprende el libro de memoria.** Con 187.599 letras, el simulacro toca fondo
  en el paso 500 (1,54) y después sube sin parar: 2,03 en el 1.000, 3,26 en el 2.000, 4,08 al
  final, casi como el azar (4,45). El estudio baja a 0,23: se sabe el libro. En el paso 3.000 la
  muestra **recita** el canto I tal cual: "No tengo cuándo acabar / Y me envejezco cantando: / Las
  coplas me van brotando / Como agua de manantial." (renglones 59 a 62 del libro). Guardar el
  mejor salva el del paso 500, que inventa versos propios: "y a miedo aunque verdar cuando al
  ñuego / se pregué había un hoyo".
- **El dropout es el freno más importante.** Sin él, en el Quijote pasa lo mismo que en el Fierro,
  más despacio: el mejor es el del paso 1.250 (1,22) y al final el simulacro llega a 2,95 con el
  estudio en 0,15.
- **Cortar en 3.000 da lo mismo en 8 minutos** (1,15 contra 1,16; con una semilla es un empate).
  El de fábrica sigue en 5.000 a propósito: la curva muestra el síntoma de memorizar y el guardado
  lo resuelve solo.
- **El tamaño no es el cuello de botella con este libro.** El de bolsillo (3,3 M) con la misma
  receta empata con el de fábrica (1,15) en 5,8 minutos y casi no memoriza (su mejor es el paso
  4.750). Un modelo más grande memoriza antes: con 2 millones de letras, 10,8 M de números sobran.
  Para la demo online (etapa 6, CPU lenta) es un candidato: tres veces más rápido al escribir.
- **Menos memoria, un poco peor:** con 64 letras atrás llega a 1,21 (62) y todavía bajaba en el
  último paso. Es tres veces más rápido por paso.
- **fp16 = fp32 en la nota, mitad de tiempo:** a los 1.000 pasos dan exactamente 1,28 (60) los
  dos; fp16 tardó 3,2 minutos y fp32 6,8.

## Arreglos que salieron de las corridas

- El aviso "a este ritmo, unos N min en total" decía 21 minutos y fueron 13: lo calculaba en el
  paso 25 con el promedio desde el arranque, y al principio el álbum de muestras es muy seguido y
  el modelo se guarda en cada medición. Ahora usa el ritmo entre dos mediciones de rutina (pasos
  250 y 500): 13,5 minutos.
