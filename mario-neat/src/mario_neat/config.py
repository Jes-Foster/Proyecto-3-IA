"""Hiperparámetros de MarI/O (NEAT) para Super Mario Bros.

Los valores son los del script original de SethBling (MarI/O).
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- ROM / rutas
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Busca la ROM en este orden:
#   1. variable de entorno MARIO_ROM
#   2. roms/super-mario-bros.nes dentro del proyecto
#   3. la copia original en ~/Downloads
_ROM_CANDIDATES = [
    os.environ.get("MARIO_ROM", ""),
    str(PROJECT_ROOT / "roms" / "super-mario-bros.nes"),
    str(Path.home() / "Downloads" / "Super Mario Bros. (Japan, USA).nes"),
]


def rom_path() -> str:
    """Devuelve la ruta de la ROM de Super Mario Bros."""
    for candidate in _ROM_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise FileNotFoundError(
        "No encontré la ROM. Copia 'Super Mario Bros. (Japan, USA).nes' a "
        f"{PROJECT_ROOT / 'roms' / 'super-mario-bros.nes'} o define MARIO_ROM."
    )


DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
LOG_DIR = DATA_DIR / "logs"

# ---------------------------------------------------------------- E/S del juego
# Orden exacto del script original: A, B, Up, Down, Left, Right
BUTTON_NAMES = ["A", "B", "Up", "Down", "Left", "Right"]
BUTTON_LABELS = ["A", "B", "Arriba", "Abajo", "Izquierda", "Derecha"]

# Mapa de botón -> bit del joypad de NES
BUTTON_BITS = {
    "A": 0x01,
    "B": 0x02,
    "Select": 0x04,
    "Start": 0x08,
    "Up": 0x10,
    "Down": 0x20,
    "Left": 0x40,
    "Right": 0x80,
}

# ---------------------------------------------------------------- Entradas
BoxRadius = 6
InputSize = (BoxRadius * 2 + 1) * (BoxRadius * 2 + 1)  # 169
Inputs = InputSize + 1  # + sesgo (bias)
Outputs = len(BUTTON_NAMES)  # 6

# ---------------------------------------------------------------- NEAT
Population = 300
DeltaDisjoint = 2.0
DeltaWeights = 0.4
DeltaThreshold = 1.0

StaleSpecies = 15

MutateConnectionsChance = 0.35
PerturbChance = 0.90
CrossoverChance = 0.75
LinkMutationChance = 2.5
NodeMutationChance = 0.70
BiasMutationChance = 0.55
StepSize = 0.12
DisableMutationChance = 0.4
EnableMutationChance = 0.2

MaxNodes = 1_000_000

# ---------------------------------------------------------------- Fitness
TimeoutConstant = 20
# En el nivel 1-1 la bandera está en x ~ 3186
LevelClearX = 3186
LevelClearBonus = 1000
TargetLevel = (1, 1)  # mundo, etapa
