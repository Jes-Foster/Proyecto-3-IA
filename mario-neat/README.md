# MarI/O en Python — NEAT jugando Super Mario Bros.

Port a Python del algoritmo **NEAT** del famoso script de SethBling (*MarI/O*),
con el emulador NES en Python (`nes-py` / `gym-super-mario-bros`), gráficas en
vivo con **Matplotlib** y gestión del proyecto con **uv**.

Todo el proyecto (código, ROM, checkpoints, gráficas y logs) vive en esta
carpeta.

---

## 1. Instalación

```bash
cd mario-neat
uv sync
```

`uv` crea el entorno e instala todo (Python 3.12, `nes-py`, `numpy<2`,
`matplotlib`…). No hace falta nada más.

La ROM se busca en este orden:

1. variable de entorno `MARIO_ROM`
2. `roms/super-mario-bros.nes` (ya está copiada)
3. `~/Downloads/Super Mario Bros. (Japan, USA).nes`

---

## 2. Uso rápido

```bash
# entrenar (15 procesos en paralelo, gráfica en vivo)
uv run mario-neat train --workers 15 --plot live

# continuar desde el último checkpoint
uv run mario-neat train --workers 15 --resume

# ver jugar al mejor genoma guardado
uv run mario-neat watch

# dibujar la red neuronal del mejor genoma
uv run mario-neat viz

# regenerar la gráfica del entrenamiento
uv run mario-neat plot --file
```

Opciones útiles de `train`:

| opción | descripción |
|---|---|
| `--population 300` | tamaño de la población (por defecto 300, como MarI/O) |
| `--generations N` | parar tras N generaciones |
| `--workers N` | procesos en paralelo (cada uno con su emulador) |
| `--plot live\|file\|off` | gráfica en ventana, solo PNG o nada |
| `--render` | mostrar el juego en una ventana (fuerza 1 worker) |
| `--realtime` | con `--render`, jugar a 60 fps reales |
| `--resume` | continuar desde `data/checkpoints/latest.pkl` |
| `--seed 1234` | semilla aleatoria |

---

## 3. Cómo funciona (idéntico a MarI/O)

* **Entradas (170)**: rejilla de 13×13 tiles alrededor de Mario leída de la RAM
  del NES (`$0500`), más un sesgo. Enemigos dentro del recuadro valen `-1`,
  bloques `1`, monedas/bloques especiales `0.5`.
* **Salidas (6)**: A, B, Arriba, Abajo, Izquierda, Derecha. La red decide cada
  5 frames, como el script original.
* **Aptitud**: `x_max - frames/2`, con `+1000` si se supera `x > 3186`
  (la bandera del 1-1). Episodio termina al morir o por el *timeout* adaptativo
  (`TimeoutConstant = 20`, `timeoutBonus = frames/4`).
* **NEAT**: genes con innovación global, especiación por distancia
  (`DeltaDisjoint`, `DeltaWeights`, `DeltaThreshold`), cruce, mutación de punto,
  de enlace, de nodo, enable/disable y tasas de mutación adaptativas.
  Todos los hiperparámetros están en `src/mario_neat/config.py`.

El código es un port directo del Lua: `src/mario_neat/neat.py`.

---

## 4. Estructura

```
mario-neat/
├── roms/super-mario-bros.nes      # ROM local
├── src/mario_neat/
│   ├── config.py                  # hiperparámetros (MarI/O)
│   ├── neat.py                    # NEAT: genomas, especies, mutaciones
│   ├── sensors.py                 # RAM -> 169 tiles + sesgo (NumPy)
│   ├── env.py                     # emulador, episodios, botones
│   ├── trainer.py                 # bucle de generaciones + multiproceso
│   ├── plot.py                    # panel en vivo y mapa de la red
│   └── cli.py                     # comandos train / watch / viz / plot
└── data/
    ├── checkpoints/latest.pkl     # población completa (para --resume)
    ├── checkpoints/best.pkl       # mejor individuo
    ├── logs/fitness.png           # gráfica de evolución
    ├── logs/metrics.csv           # métricas por generación
    ├── logs/train.log             # salida del entrenamiento
    └── best_network.png           # red del mejor genoma
```

## 5. Qué mirar mientras entrena

* Ventana **“MarI/O — entrenamiento”** con cuatro paneles: aptitud
  (mejor/media/récord), distancia máxima recorrida frente a la meta del 1-1,
  especies/población y complejidad del mejor genoma.
* `data/logs/train.log` con una línea por generación.
* `data/best_network.png` se regenera cada vez que hay un nuevo récord.
* Al acabar (o con Ctrl+C) todo queda guardado; `--resume` continúa.

## 6. Para entrenar más niveles

`config.TargetLevel = (mundo, etapa)` y `config.LevelClearX` (posición de la
bandera) definen el objetivo. Para jugar mundos completos hay que quitar el
límite de nivel único (`SuperMarioBrosEnv(target=None)`) y adaptar la aptitud;
el resto del algoritmo no cambia.

> Nota: la ROM de Super Mario Bros. tiene copyright. Este proyecto usa
> únicamente la copia local que ya tenías en el equipo, con fines educativos.
