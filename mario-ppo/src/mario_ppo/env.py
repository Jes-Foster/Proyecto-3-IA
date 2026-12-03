"""Entorno Super Mario Bros 1-1 envuelto para PPO.

Un worker = un proceso con su propia instancia de stable-retro.
La observacion que viaja al proceso principal es un unico frame gris 84x84;
el apilado de 4 frames se hace en el proceso principal para reducir el
trafico por los pipes.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

# Orden de botones del core de stable-retro:
# ['B', None, 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A']
BUTTONS = ["B", None, "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A"]

ACTION_NAMES = [
    "NOOP",
    "RIGHT",
    "RIGHT+A",
    "RIGHT+B",
    "RIGHT+A+B",
    "A",
    "LEFT",
    "LEFT+A",
    "LEFT+B",
    "LEFT+A+B",
    "DOWN",
    "UP",
]


def _action(right: int = 0, left: int = 0, up: int = 0, down: int = 0,
            b: int = 0, a: int = 0) -> np.ndarray:
    v = np.zeros(9, dtype=np.int8)
    v[0] = b
    v[4] = up
    v[5] = down
    v[6] = left
    v[7] = right
    v[8] = a
    return v


ACTION_VECTORS = np.stack([
    _action(),                              # 0 NOOP
    _action(right=1),                       # 1 RIGHT
    _action(right=1, a=1),                  # 2 RIGHT+A (salto)
    _action(right=1, b=1),                  # 3 RIGHT+B (correr)
    _action(right=1, a=1, b=1),             # 4 RIGHT+A+B (correr y saltar)
    _action(a=1),                           # 5 A
    _action(left=1),                        # 6 LEFT
    _action(left=1, a=1),                   # 7 LEFT+A
    _action(left=1, b=1),                   # 8 LEFT+B
    _action(left=1, a=1, b=1),              # 9 LEFT+A+B
    _action(down=1),                        # 10 DOWN
    _action(up=1),                          # 11 UP
]).astype(np.int8)

# Direccion de memoria de la RAM de SMB
ADDR_PLAYER_STATE = 0x000E
ADDR_X_HI = 0x006D
ADDR_X_LO = 0x0086
ADDR_FALLING = 0x00B5
ADDR_LEVEL_END = 0x0770

FLAG_X = 3186
DEATH_STATES = (0x06, 0x0B)  # dead / dying


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def rom_path() -> Path:
    env_rom = os.environ.get("MARIO_ROM")
    if env_rom:
        return Path(env_rom).expanduser().resolve()
    return project_root() / "roms" / "super-mario-bros.nes"


def ensure_rom_integration() -> Path:
    """Copia/enlaza la ROM del usuario dentro de la integracion stable-retro."""
    import stable_retro as retro

    integ = Path(retro.__file__).parent / "data" / "stable" / "SuperMarioBros-Nes-v0"
    integ.mkdir(parents=True, exist_ok=True)
    dest = integ / "rom.nes"
    src = rom_path()
    if not src.exists():
        raise FileNotFoundError(
            f"No existe la ROM en {src}. Copiala a mario-ppo/roms/ "
            "(md5 esperado: 811b027eaf99c2def7b933c5208636de)."
        )
    if not dest.exists():
        try:
            dest.symlink_to(src)
        except OSError:
            dest.write_bytes(src.read_bytes())
    return dest


QUICKNES_CORE = "quicknes_libretro.so"
FCEUMM_CORE = "fceumm_libretro.so"
QUICKNES_STATE = "Level1-1-quicknes.state"


def core_dir() -> Path:
    return project_root() / "cores"


def _first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def quicknes_assets():
    """Devuelve (so_local, json, savestate) o None si no estan disponibles."""
    local = _first_existing([core_dir() / QUICKNES_CORE,
                             "/tmp/opencode/quicknes/QuickNES_Core/quicknes_libretro.so"])
    meta = _first_existing([core_dir() / "quicknes.json",
                            project_root().parent / "mario-neat" / "cores" / "quicknes.json"])
    state = _first_existing([
        core_dir() / QUICKNES_STATE,
        project_root().parent / "mario-neat" / "data" / "retro" / QUICKNES_STATE,
    ])
    if local is None or meta is None:
        return None
    return local, meta, state


def quicknes_available() -> bool:
    return quicknes_assets() is not None


def load_quicknes_state() -> bytes | None:
    assets = quicknes_assets()
    if assets is None or assets[2] is None:
        return None
    return assets[2].read_bytes()


def configure_core(core: str) -> str:
    """Activa el core NES en ESTE proceso (importante: cada worker lo llama)."""
    import stable_retro as retro

    if core != "quicknes":
        retro.data.EMU_CORES["Nes"] = FCEUMM_CORE
        return "fceumm"

    assets = quicknes_assets()
    if assets is None:
        print("[warn] QuickNES no disponible; usando fceumm", flush=True)
        retro.data.EMU_CORES["Nes"] = FCEUMM_CORE
        return "fceumm"

    so, meta_path, _state = assets
    # El .so debe estar en la carpeta de cores de stable-retro.
    cores = Path(retro.__file__).parent / "cores"
    cores.mkdir(parents=True, exist_ok=True)
    dest = cores / QUICKNES_CORE
    if not dest.exists():
        shutil.copyfile(so, dest)
        dest.chmod(0o755)
    # NO se copia quicknes.json: init_core_info lo haria core por defecto global.
    meta = json.loads(meta_path.read_text())
    retro.data.RetroEmulator.load_core_info(json.dumps(meta))
    retro.data.EMU_INFO["Nes"] = meta["Nes"]
    retro.data.EMU_CORES["Nes"] = QUICKNES_CORE
    return "quicknes"


def make_retro_env(render_mode: str | None = None, core: str = "quicknes"):
    """Crea el entorno. Devuelve (env, core_real).

    QuickNES necesita state=None + set_state; fceumm usa el savestate
    Level1-1 de la integracion.
    """
    import stable_retro as retro

    ensure_rom_integration()
    requested = core if core in ("quicknes", "fceumm") else "quicknes"
    if requested == "quicknes" and not quicknes_available():
        print("[warn] no se encontro QuickNES; se usa fceumm", flush=True)
        requested = "fceumm"
    core_real = configure_core(requested)

    try:
        env = retro.make(
            "SuperMarioBros-Nes-v0",
            state=None if core_real == "quicknes" else "Level1-1",
            inttype=retro.data.Integrations.STABLE,
            render_mode=render_mode,
        )
        if core_real == "quicknes":
            env.reset()  # arranca el core; el estado real se carga despues
        return env, core_real
    except Exception as exc:
        if core_real == "quicknes":
            print(f"[warn] fallo QuickNES ({exc}); fallback a fceumm", flush=True)
            configure_core("fceumm")
            env = retro.make(
                "SuperMarioBros-Nes-v0",
                state="Level1-1",
                inttype=retro.data.Integrations.STABLE,
                render_mode=render_mode,
            )
            return env, "fceumm"
        raise


def reset_env(env, core: str):
    """Reinicia al inicio del 1-1 segun el core; devuelve el frame RGB."""
    if core == "quicknes":
        state = load_quicknes_state()
        if state is None:
            raise FileNotFoundError(
                "Falta cores/Level1-1-quicknes.state para reiniciar QuickNES."
            )
        env.em.set_state(state)
        img = env.get_screen(apply_rotation=True)
        env.img = img  # necesario para env.render() en modo human
        return img
    obs, _ = env.reset()
    return obs


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """RGB 240x224 -> gris 84x84 uint8."""
    from PIL import Image

    return np.asarray(
        Image.fromarray(frame).convert("L").resize((84, 84), Image.BILINEAR),
        dtype=np.uint8,
    )


def mario_x(ram: np.ndarray) -> int:
    return int(ram[ADDR_X_HI]) * 256 + int(ram[ADDR_X_LO])


def worker(conn, worker_id: int, frame_skip: int = 4, max_episode_steps: int = 3000,
           core: str = "quicknes"):
    """Proceso de entorno.

    Protocolo:
      envia ("ready", frame)
      recibe accion int (o None para salir)
      envia ("step", frame, reward, done, ep_stats, x, max_x)
    """
    import random

    np.random.seed(1000 + worker_id)
    random.seed(1000 + worker_id)

    env, core_real = make_retro_env(render_mode=None, core=core)
    obs = reset_env(env, core_real)

    state = {
        "ep_reward": 0.0,
        "ep_steps": 0,
        "max_x": mario_x(env.get_ram()),
        "prev_x": mario_x(env.get_ram()),
    }

    conn.send(("ready", preprocess_frame(obs), core_real))

    try:
        while True:
            cmd = conn.recv()
            if cmd is None:
                break
            action = int(cmd)
            total_reward = 0.0
            done = False
            died = False
            won = False
            x = state["prev_x"]

            for _ in range(frame_skip):
                obs, _r, terminated, truncated, _info = env.step(ACTION_VECTORS[action])
                ram = env.get_ram()
                x = mario_x(ram)
                player_state = int(ram[ADDR_PLAYER_STATE])
                fall = int(ram[ADDR_FALLING])

                if x > state["max_x"]:
                    state["max_x"] = x

                # Recompensa de progreso + pequeno castigo temporal.
                dx = float(x - state["prev_x"])
                state["prev_x"] = x
                total_reward += dx - 0.01

                if player_state in DEATH_STATES:
                    died = True
                if int(ram[ADDR_LEVEL_END]) == 2 or x > FLAG_X:
                    won = True

                if terminated or truncated or died or won:
                    done = True
                    break

            total_reward = float(np.clip(total_reward, -15.0, 15.0))
            if died:
                total_reward = -25.0
            if won:
                total_reward += 1000.0

            state["ep_reward"] += total_reward
            state["ep_steps"] += 1
            ep_stats = None

            if done or state["ep_steps"] >= max_episode_steps:
                ep_stats = {
                    "worker": worker_id,
                    "reward": float(state["ep_reward"]),
                    "length": int(state["ep_steps"]),
                    "max_x": int(state["max_x"]),
                    "end_x": int(x),
                    "win": bool(won),
                    "died": bool(died),
                }
                obs = reset_env(env, core_real)
                x = mario_x(env.get_ram())
                state = {
                    "ep_reward": 0.0,
                    "ep_steps": 0,
                    "max_x": x,
                    "prev_x": x,
                }
                done = True

            conn.send((
                "step",
                preprocess_frame(obs),
                total_reward,
                done,
                ep_stats,
                int(x),
                int(state["max_x"]),
            ))
    finally:
        try:
            env.close()
        except Exception:
            pass
        conn.close()


class Stacker:
    """Mantiene la pila de 4 frames por worker en el proceso principal."""

    def __init__(self, n_workers: int, stack_size: int = 4):
        self.n = n_workers
        self.k = stack_size
        self.stack = np.zeros((n_workers, stack_size, 84, 84), dtype=np.uint8)

    def reset_worker(self, w: int, frame: np.ndarray):
        self.stack[w, :] = frame

    def push(self, w: int, frame: np.ndarray):
        self.stack[w, :-1] = self.stack[w, 1:]
        self.stack[w, -1] = frame

    def get(self) -> np.ndarray:
        return self.stack
