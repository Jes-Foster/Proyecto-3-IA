"""Conexión con el emulador NES y ejecución de un episodio de un genoma."""
from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass
from typing import Optional

from . import config as C
from .neat import Genome, evaluate_network, generate_network
from .sensors import MarioSensors


def _load_smb_env():
    """Importa gym_super_mario_bros silenciando el aviso de gym."""
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        import gym_super_mario_bros.smb_env as smb_env
    # la librería busca 'super-mario-bros.nes' dentro de su paquete;
    # la redirigimos a la ROM del usuario.
    smb_env.rom_path = lambda lost_levels, rom_mode: C.rom_path()
    return smb_env


def make_env(render: bool = False):
    """Crea el entorno de Super Mario Bros (siempre desde el inicio del 1-1)."""
    smb_env = _load_smb_env()
    env = smb_env.SuperMarioBrosEnv(target=C.TargetLevel)
    if render:
        env.render()  # abre la ventana (pyglet)
    return env


@dataclass
class EpisodeResult:
    fitness: float
    rightmost: int
    frames: int
    cleared: bool
    time: float


def action_mask(buttons: list[bool]) -> int:
    """Convierte las 6 salidas booleanas en el byte del joypad de NES."""
    mask = 0
    for name, pressed in zip(C.BUTTON_NAMES, buttons):
        if pressed:
            mask |= C.BUTTON_BITS[name]
    if buttons[4] and buttons[5]:  # izquierda + derecha
        mask &= ~(C.BUTTON_BITS["Left"] | C.BUTTON_BITS["Right"])
    if buttons[2] and buttons[3]:  # arriba + abajo
        mask &= ~(C.BUTTON_BITS["Up"] | C.BUTTON_BITS["Down"])
    return mask


class MarioWorker:
    """Mantiene un emulador y evalúa genomas (uno por episodio)."""

    def __init__(self, render: bool = False, realtime: bool = False,
                 max_frames: int = 20000) -> None:
        self.env = make_env(render=render)
        self.sensors = MarioSensors()
        self.render = render
        self.realtime = realtime
        self.max_frames = max_frames

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    def play(self, genome: Genome) -> EpisodeResult:
        """Juega un episodio completo y devuelve la aptitud (fitness)."""
        env = self.env
        env.reset()
        network = generate_network(genome)
        ram = env.ram

        frames = 0
        rightmost = 0
        timeout = C.TimeoutConstant
        buttons: list[bool] = [False] * C.Outputs
        cleared = False
        start = time.perf_counter()

        while True:
            # MarI/O decide cada 5 frames
            if frames % 5 == 0:
                buttons = evaluate_network(network, self.sensors.read(ram))
            action = action_mask(buttons)

            _, _, done, info = env.step(action)
            frames += 1

            x = int(ram[0x6D]) * 0x100 + int(ram[0x86])
            if x > rightmost:
                rightmost = x
                timeout = C.TimeoutConstant
            timeout -= 1

            if self.render:
                env.render()
                if self.realtime:
                    time.sleep(1 / 60)

            timeout_bonus = frames / 4
            if timeout + timeout_bonus <= 0 or frames >= self.max_frames:
                break
            if done:
                cleared = bool(info.get("flag_get", False))
                break

        fitness = rightmost - frames / 2
        if rightmost > C.LevelClearX:
            fitness += C.LevelClearBonus
        if fitness == 0:
            fitness = -1

        genome.rightmost = rightmost
        genome.frames = frames
        genome.cleared = cleared
        genome.fitness = fitness
        return EpisodeResult(fitness, rightmost, frames, cleared, time.perf_counter() - start)


def best_genome(pool) -> Optional[Genome]:
    best = None
    for species in pool.species:
        for genome in species.genomes:
            if genome.fitness > 0 and (best is None or genome.fitness > best.fitness):
                best = genome
    return best
