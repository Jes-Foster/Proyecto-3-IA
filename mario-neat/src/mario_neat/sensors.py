"""Lectura del estado del juego desde la RAM del NES (idéntico a MarI/O).

Convierte un recuadro de 13x13 tiles alrededor de Mario en las 169 entradas
de la red, más el sesgo.
"""
from __future__ import annotations

import numpy as np

from . import config as C


class MarioSensors:
    """Sensor de tiles + enemigos. Vectorizado con NumPy (rápido)."""

    def __init__(self, box_radius: int = C.BoxRadius) -> None:
        self.radius = box_radius
        n = box_radius * 2 + 1
        # Mismo orden que el Lua: dy exterior, dx interior.
        offsets = [(dx, dy) for dy in range(-box_radius * 16, box_radius * 16 + 1, 16)
                   for dx in range(-box_radius * 16, box_radius * 16 + 1, 16)]
        self.dx = np.array([o[0] for o in offsets], dtype=np.int32)
        self.dy = np.array([o[1] for o in offsets], dtype=np.int32)
        assert len(offsets) == C.InputSize == n * n

        self.mario_x = 0
        self.mario_y = 0

    # ------------------------------------------------------------------ RAM
    def positions(self, ram: np.ndarray) -> None:
        self.mario_x = int(ram[0x6D]) * 0x100 + int(ram[0x86])
        self.mario_y = int(ram[0x03B8]) + 16

    def read(self, ram: np.ndarray) -> np.ndarray:
        self.positions(ram)

        x = self.mario_x + self.dx + 8
        y = self.mario_y + self.dy - 16

        page = (x // 256) % 2
        subx = (x % 256) // 16
        suby = (y - 32) // 16
        addr = 0x500 + page * 13 * 16 + suby * 16 + subx

        valid = (suby >= 0) & (suby < 13)
        safe_addr = np.where(valid, addr, 0x500)
        tiles = np.where(valid, ram[safe_addr].astype(np.int16), 0)

        values = np.zeros(C.Inputs, dtype=np.float64)
        tiles_v = values[: C.InputSize]
        tiles_v[tiles != 0] = 1.0
        tiles_v[(tiles == 0xC2) | (tiles == 0xC3)] = 0.5
        # MarI/O ignora los tiles por debajo del suelo
        tiles_v[(self.mario_y + self.dy) >= 0x1B0] = 0.0

        # enemigos (5 ranuras)
        cell_x = self.mario_x + self.dx
        cell_y = self.mario_y + self.dy
        for slot in range(5):
            if int(ram[0x0F + slot]) == 0:
                continue
            ex = int(ram[0x6E + slot]) * 0x100 + int(ram[0x87 + slot])
            ey = int(ram[0xCF + slot]) + 24
            hit = (np.abs(ex - cell_x) <= 8) & (np.abs(ey - cell_y) <= 8)
            tiles_v[hit] = -1.0

        values[-1] = 1.0  # sesgo (bias)
        return values
