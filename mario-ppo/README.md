# mario-ppo

PPO **desde cero** (PyTorch, sin librerías de RL) que aprende a jugar
**Super Mario Bros 1-1** en NES con `stable-retro`, usando la pantalla como
observación y un panel de gráficas en vivo con Matplotlib.



---

## 1. Requisitos e instalación

- Linux, Python 3.12 y [`uv`](https://docs.astral.sh/uv/).
- `ffmpeg` en el PATH (solo para `watch --record out.mp4`).
- ROM de Super Mario Bros (NES) del usuario, con md5
  `811b027eaf99c2def7b933c5208636de`, en `roms/super-mario-bros.nes`.

```bash
cd mario-ppo
uv sync
```

Dependencias principales (ver `pyproject.toml`):

- `stable-retro==1.0.2` (import `stable_retro as retro`)
- `torch==2.10.0+cpu` desde el índice CPU oficial de PyTorch
- `numpy`, `matplotlib`, `pillow`, `imageio`, `imageio-ffmpeg`, `tqdm`

La primera ejecución enlaza automáticamente la ROM dentro de la integración
`stable-retro` (`SuperMarioBros-Nes-v0/rom.nes`).

### Cores: QuickNES (por defecto) y fceumm

El proyecto incluye en `cores/`:

- `quicknes_libretro.so` (core rápido)
- `quicknes.json` (metadatos, **no** se copia a stable-retro)
- `Level1-1-quicknes.state` (savestate del inicio del 1-1 específico de QuickNES)

`--core quicknes` (por defecto) lo activa en cada proceso (incluidos los
workers) sin cambiar el core por defecto global de stable-retro:

```python
retro.data.RetroEmulator.load_core_info(meta_json)
retro.data.EMU_INFO["Nes"] = meta_json["Nes"]
retro.data.EMU_CORES["Nes"] = "quicknes_libretro.so"
```

Los savestates son específicos del core. Con QuickNES se crea el entorno con
`state=None`, se hace `env.reset()` y se carga el savestate con
`env.em.set_state(...)`. Con `fceumm` se usa el `state="Level1-1"` de la
integración. Si QuickNES no estuviera disponible se cae automáticamente a
fceumm.

### GPU / ROCm

El equipo tiene una **AMD RX 7900 XT** y ROCm 7.16 (`gfx1100`). Se intentó
instalar PyTorch ROCm 7.0 (wheel `torch-2.10.0+rocm7.0`, 4,5 GiB), pero la
descarga no terminó dentro del timebox de 10 minutos. Por tanto:

- `torch.cuda.is_available()` → **False**
- El entrenamiento y la inferencia corren en **CPU**.
- Para usar ROCm más adelante: instalar el wheel ROCm y comprobar
  `torch.cuda.is_available()`. El código usa `torch.device("cuda")` si está
  disponible, así que funcionaría sin cambios.

---

## 2. Comandos

### Entrenar

```bash
# Entrenamiento (panel en vivo, reanuda el último checkpoint si se indica)
uv run mario-ppo train --updates 1000 --workers 5 --plot live

# Reanudar explícitamente
uv run mario-ppo train --updates 0 --workers 5 --plot live --resume checkpoints/last.pt

# Elegir core (quicknes por defecto)
uv run mario-ppo train --core fceumm --workers 4 --plot file
```

Opciones útiles: `--updates N` (0 = infinito), `--workers 1..6`,
`--steps-per-env 256`, `--epochs 4`, `--batch-size 256`, `--lr 2.5e-4`,
`--ent-coef 0.01`, `--reward-scale 0.01`, `--plot live|file|off`,
`--resume [ruta]`, `--auto-resume`, `--init-from ruta`, `--reset-critic`,
`--seed`.

Estabilización del entrenamiento:

- La recompensa definida (dx, -25, +1000) se registra tal cual en el panel,
  pero internamente se multiplica por `--reward-scale` (0.01) antes de GAE y
  del valor. Así los retornos son pequeños y la pérdida de valor no domina el
  tronco compartido con la política.
- `--ent-coef` permite subir la entropía (la corrida estabilizada usa 0.02)
  para evitar el colapso a una política determinista que se queda atascada.
- `--init-from` carga solo los pesos de un checkpoint con optimizador nuevo y
  logs nuevos; `--reset-critic` reinicia la cabeza de valor (útil al cambiar
  la escala de recompensa).

Entrenamiento largo en segundo plano:

```bash
cd mario-ppo
setsid nohup uv run mario-ppo train --updates 0 --workers 5 \
  --steps-per-env 256 --plot live --core quicknes --resume checkpoints/last.pt \
  --ent-coef 0.02 --lr 1.5e-4 --reward-scale 0.01 \
  > logs/train.log 2>&1 < /dev/null &
```

### Ver las gráficas

- Con el entrenamiento en marcha (`--plot live`) el panel Tk se actualiza
  cada iteración y también se guarda en **`logs/panel.png`**.
- Para abrir/actualizar el PNG manualmente:

```bash
uv run mario-ppo plot          # regenera logs/panel.png desde los logs
xdg-open logs/panel.png        # abrir la imagen
```

Paneles: recompensa por episodio, x máxima alcanzada, duración del episodio y
pérdidas/entropía de PPO.

### Verlo jugar

```bash
# Mejor modelo, ventana a 60 fps (QuickNES)
uv run mario-ppo watch --checkpoint checkpoints/best.pt

# Grabar mp4
uv run mario-ppo watch --checkpoint checkpoints/best.pt --record out.mp4

# Ver N episodios con fceumm
uv run mario-ppo watch --checkpoint checkpoints/best.pt --core fceumm --episodes 2
```

`watch` mantiene el ritmo a 60 fps, decide una acción cada 4 frames y muestra
la ventana del emulador. Por defecto **muestrea** la política (así reproduce el
comportamiento con el que el agente llegó a la bandera); con `--deterministic`
usa `argmax`.

---

## 3. Diseño

### Observación

- Frame RGB del emulador (240×224) → **gris 84×84** (PIL, bilineal).
- **Pila de 4 frames** (se mantiene en el proceso principal).
- **Frame-skip 4**: la misma acción se repite 4 frames y las recompensas se
  acumulan.
- Normalización a `[0,1]` en el proceso de PyTorch.

### Acciones

El core usa 9 botones `MultiBinary`
(`['B', None, 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A']`).
La política elige entre 12 combinaciones útiles que se traducen a ese vector:
NOOP, RIGHT, RIGHT+A, RIGHT+B, RIGHT+A+B, A, LEFT, LEFT+A, LEFT+B, LEFT+A+B,
DOWN, UP.

### Recompensa (por paso de agente, es decir, cada 4 frames)

- `dx` = progreso en x (`ram[0x6D]*256 + ram[0x86]`).
- Pequeño castigo temporal: `-0.01`.
- El bloque progreso+tiempo se recorta a `[-15, 15]`.
- Muerte (`ram[0x0E]` ∈ {0x06, 0x0B}): **-25**.
- Nivel terminado (`x > 3186` o `ram[0x0770] == 2`): **+1000**.

### PPO

- CNN: Conv(4→32,8,4) → Conv(32→64,4,2) → Conv(64→64,3,1) → FC 512 →
  cabezas de política (12) y valor (1).
- GAE (`γ=0.99`, `λ=0.95`), clipping `0.2`, valor `0.5`, entropía `0.01`
  (configurable con `--ent-coef`), ventajas normalizadas, `4` epochs,
  gradient clipping `0.5`, Adam `2.5e-4`.
- Rollout fijo de `256` pasos por entorno.
- **4–6 procesos de entorno** (multiprocessing `spawn`), un entorno por worker.
  El máximo permitido es 6.

La corrida que quedó en segundo plano usa QuickNES, 5 workers, `lr=1.5e-4`,
`ent_coef=0.02` y `reward_scale=0.01`, inicializada desde el mejor actor de
una primera fase (`phase1/`). Esa primera fase sirvió para validar el pipeline
y llegó a un récord de x=1798, pero mostró colapso de entropía; por eso se
añadieron el escalado de recompensa y la entropía configurable.

---

## 4. Rendimiento medido

Medido en este equipo con el NEAT ocupando CPU en paralelo (cifras variables):

| Core | µs/frame (solo emulación) | fps emulación | Entrenamiento 5 workers |
|------|--------------------------|---------------|--------------------------|
| QuickNES | ~77 µs | ~13.000 | ~400–970 pasos/s (1.600–3.900 fps) |
| fceumm | ~177 µs | ~5.600 | ~395–470 pasos/s (1.600–1.900 fps) |

QuickNES es ~2,3× más rápido en emulación pura y ~1,5× en el bucle completo de
entrenamiento. Un “paso/s” cuenta pasos de agente (4 frames de emulador cada
uno); los fps equivalen a pasos/s × 4.

**Resultado de la corrida actual:** con QuickNES, 5 workers y la fase
estabilizada, el agente alcanzó la bandera en **2 episodios** (récord
**x=3187**, x de bandera = 3186) tras unos **67.000 pasos de agente**.

---

## 5. Ficheros y checkpoints

```
mario-ppo/
├── roms/super-mario-bros.nes       # ROM del usuario (md5 verificado)
├── cores/                          # QuickNES + savestate del 1-1
├── src/mario_ppo/
│   ├── env.py                      # entorno, cores, frames, recompensas
│   ├── model.py                    # CNN actor-crítico
│   ├── ppo.py                      # rollout, GAE, PPO y checkpoints
│   ├── plotting.py                 # panel Matplotlib + métricas JSONL
│   ├── watch.py                    # ver jugar / grabar mp4
│   ├── plot.py                     # regenerar panel
│   └── cli.py                      # comandos train/watch/plot
├── checkpoints/
│   ├── best.pt                     # mejor por x máxima
│   └── last.pt                     # último
├── phase1/                         # archivo de la primera fase (demo)
│   ├── logs/
│   └── checkpoints/
└── logs/
    ├── panel.png                   # panel actualizado
    ├── episodes.jsonl              # una línea por episodio
    ├── iterations.jsonl            # una línea por iteración
    ├── train_state.json            # resumen legible
    └── train.log                   # salida del entrenamiento en background
```

Cada checkpoint guarda modelo, optimizador, iteración, pasos totales, récord
de x y configuración. `best.pt` se actualiza en cuanto se supera el récord de
x, incluso dentro de un episodio sin terminar.

```bash
# reanudar
uv run mario-ppo train --resume checkpoints/last.pt
```

---

## 6. Notas

- No se descargó ninguna ROM de internet.
- No se modifica, mueve ni detiene nada de `mario-neat`; solo se copiaron
  ficheros de core/savestate a `mario-ppo/cores/` y el `.so` al venv local.
- Todo el entrenamiento es headless (sin ventana del emulador); solo el panel
  Matplotlib es visible (`--plot live`) y `watch` abre la ventana del juego.
