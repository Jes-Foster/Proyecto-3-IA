# Proyecto-3-IA
PROYECTO MARIO IA — PPO  

CONTENIDO
---------

mario-neat/
    Port a Python del algoritmo NEAT de MarI/O (SethBling) con emulación
    real (stable-retro / QuickNES).
    - src/mario_neat/   : config, neat, sensors, env, trainer, plot, cli
    - retro_train.py    : entrenador con stable-retro + QuickNES + vídeo
    - cores/            : quicknes_libretro.so + quicknes.json (compilados)
    - data/retro/       : checkpoints (mejor y último), savestate del 1-1,
                          métricas CSV, logs y panel de la red
    - README.md         : explicación completa

mario-ppo/
    Agente PPO con CNN (PyTorch) entrenado con QuickNES.
    - src/mario_ppo/    : env, model, ppo, plotting, watch, cli
    - checkpoints/      : best.pt (mejor por x) y last.pt (último)
    - logs/             : panel.png, train.log, iteraciones y episodios (JSONL)
    - cores/            : QuickNES + savestate del 1-1
    - README.md

REQUISITOS
----------
- Linux, Python 3.12 y "uv" (https://docs.astral.sh/uv/)

ROM (NO incluida por derechos de autor)
---------------------------------------
Este paquete no incluye la ROM de Super Mario Bros. Coloca tu copia como:

    mario-ppo/roms/super-mario-bros.nes

CÓMO EJECUTAR
-------------

NEAT:
    cd mario-neat
    uv sync
    uv run --with stable-retro python retro_train.py --resume \
        --save-dir data/retro --workers 16 --core quicknes --plot live
    uv run --with stable-retro python retro_train.py --watch --core quicknes

PPO:
    cd mario-ppo
    uv sync
    uv run mario-ppo watch --checkpoint checkpoints/best.pt --core quicknes
    uv run mario-ppo train --workers 5 --core quicknes --plot live

RESULTADOS PRINCIPALES
----------------------
PPO  : 11463 iteraciones, 14.67 M pasos, 43 481 episodios,
       37 022 victorias (85,2 % global; 96,6 % en los últimos 500),
       mejor x = 3188, 7.47 h de cómputo.

NOTAS
-----
- QuickNES se compiló desde libretro/QuickNES_Core. El .so se copia solo a
  la carpeta de stable-retro al arrancar. Si usas otro entorno, cópialo a
  <site-packages>/stable_retro/cores/.
- Los savestates son específicos de cada core: usa
  data/retro/Level1-1-quicknes.state con QuickNES (no lo borres).
- No se incluyen los entornos virtuales (.venv): se recrean con "uv sync".
========================================================================
