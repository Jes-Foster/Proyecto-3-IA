#!/usr/bin/env python
"""Entrenamiento alternativo de MarI/O usando stable-retro (libretro) en vez de nes-py.

Es el mismo algoritmo NEAT y las mismas entradas/fitness; solo cambia el emulador,
que aquí va 2-4x más rápido. Se ejecuta SIN tocar el .venv del proyecto:

    uv run --with stable-retro python retro_train.py --workers 3

Usa sus propios datos (no pisa los del entrenamiento principal):
    data/checkpoints_retro/   data/logs/metrics_retro.csv   data/logs/fitness_retro.png
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

import stable_retro as retro  # noqa: E402
from mario_neat import config as C
from mario_neat import neat
from mario_neat.plot import Dashboard, draw_network
from mario_neat.sensors import MarioSensors

ROOT = Path(__file__).resolve().parent
GAME = "SuperMarioBros-Nes-v0"
STATE = "Level1-1"
INTEG = retro.data.Integrations.STABLE

CORES_DIR = ROOT / "cores"
QUICKNES_JSON = CORES_DIR / "quicknes.json"
QUICKNES_SO = "quicknes_libretro.so"
QUICKNES_STATE = ROOT / "data" / "retro" / "Level1-1-quicknes.state"

RETRO_DIR = ROOT / "data" / "retro"
CKPT = RETRO_DIR / "checkpoints"
LOGS = RETRO_DIR / "logs"
METRICS = LOGS / "metrics_retro.csv"

# orden de botones del core NES de libretro
BTN_INDEX = {"b": 0, "select": 2, "start": 3, "up": 4, "down": 5,
             "left": 6, "right": 7, "a": 8}


def setup_rom() -> None:
    """Enlaza la ROM del proyecto dentro de la integración de stable-retro."""
    integ = Path(retro.__file__).parent / "data" / "stable" / GAME
    rom = integ / "rom.nes"
    if rom.exists():
        return
    src = Path(C.rom_path())
    try:
        rom.symlink_to(src)
    except OSError:
        shutil.copyfile(src, rom)


def setup_core(core: str = "fceumm") -> None:
    """Activa QuickNES sin cambiar el core por defecto de stable-retro."""
    if core != "quicknes":
        return
    # el .so debe estar en la carpeta de cores de stable-retro
    destino = Path(retro.__file__).parent / "cores" / QUICKNES_SO
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CORES_DIR / QUICKNES_SO, destino)
    meta = QUICKNES_JSON.read_text()
    retro.data.RetroEmulator.load_core_info(meta)
    retro.data.EMU_INFO["Nes"] = json.loads(meta)["Nes"]
    retro.data.EMU_CORES["Nes"] = QUICKNES_SO


def make_env(core: str = "fceumm", render_mode=None):
    setup_core(core)
    env = retro.make(GAME, state=STATE if core == "fceumm" else None,
                     inttype=INTEG, render_mode=render_mode)
    env.reset()
    return env


def _boot_until_level(env, max_frames: int = 6000) -> np.ndarray:
    """Enciende la consola hasta dejar el 1-1 listo para jugar.

    Cuidado: hay un instante en la pantalla de título con mode=1, Mario en
    x=40 y estado normal, pero el nivel todavía no ha cargado. Se exige que
    la condición se mantenga 10 frames seguidos y que el reloj marque 400.
    """
    start = np.zeros(9, dtype=np.uint8)
    start[3] = 1  # START
    nop = np.zeros(9, dtype=np.uint8)
    env.reset()  # el primer reset del core no siempre deja el juego estable

    good = 0
    for i in range(max_frames):
        env.em.set_button_mask(start if i % 30 < 4 else nop, 0)
        env.em.step()
        ram = env.get_ram()
        x = int(ram[0x6D]) * 0x100 + int(ram[0x86])
        ok = (int(ram[0x0770]) == 1 and int(ram[0x0E]) == 8 and x > 32
              and int(ram[0x07F8]) == 4 and int(ram[0x07F9]) == 0
              and int(ram[0x07FA]) == 0)
        good = good + 1 if ok else 0
        if good >= 10:
            break

    for _ in range(20):
        env.em.set_button_mask(nop, 0)
        env.em.step()
    return env.get_ram()


def ensure_start_state(env, core: str = "fceumm", force: bool = False) -> bytes:
    """Devuelve (o crea) el savestate del inicio del 1-1 para `env`."""
    if core != "quicknes":
        return env.em.get_state()
    if QUICKNES_STATE.exists() and not force:
        return QUICKNES_STATE.read_bytes()
    ram = _boot_until_level(env)
    state = env.em.get_state()
    QUICKNES_STATE.parent.mkdir(parents=True, exist_ok=True)
    QUICKNES_STATE.write_bytes(state)
    print(f"[i] savestate de QuickNES creado en {QUICKNES_STATE} "
          f"(modo={int(ram[0x0770])}, x={int(ram[0x6D]) * 256 + int(ram[0x86])})",
          flush=True)
    return state


class RamReader:
    """Lee sólo los 2 KB bajos de RAM (donde vive todo lo que usamos).

    `env.get_ram()` concatena 10 bloques (10 KB) en cada frame; esto lo hace
    ~8x más barato.
    """

    def __init__(self, env) -> None:
        self.env = env
        blocks = env.data.memory.blocks
        self.keys = [k for k in sorted(blocks) if k < 0x800]
        if not self.keys:
            raise RuntimeError("no encuentro los bloques de RAM bajos")

    def read(self) -> np.ndarray:
        blocks = self.env.data.memory.blocks
        return np.frombuffer(b"".join(blocks[k] for k in self.keys), dtype=np.uint8)


def _mask(buttons: list[bool]) -> np.ndarray:
    out = np.zeros(9, dtype=np.uint8)
    for name, pressed in zip(C.BUTTON_NAMES, buttons):
        if pressed:
            out[BTN_INDEX[name.lower()]] = 1
    if buttons[4] and buttons[5]:  # izquierda + derecha
        out[BTN_INDEX["left"]] = out[BTN_INDEX["right"]] = 0
    if buttons[2] and buttons[3]:  # arriba + abajo
        out[BTN_INDEX["up"]] = out[BTN_INDEX["down"]] = 0
    return out


class RetroWorker:
    """Un emulador libretro que evalúa genomas (misma lógica que env.py)."""

    def __init__(self, core: str = "fceumm") -> None:
        setup_rom()
        self.core = core
        self.env = make_env(core)
        self.start_state = ensure_start_state(self.env, core)
        self.env.em.set_state(self.start_state)
        self.sensors = MarioSensors()
        self.ram_reader = RamReader(self.env)
        self.max_frames = 20000

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def play(self, genome: neat.Genome) -> dict:
        env = self.env
        env.em.set_state(self.start_state)
        network = neat.generate_network(genome)

        ram = self.ram_reader.read()
        frames = 0
        rightmost = 0
        timeout = C.TimeoutConstant
        buttons: list[bool] = [False] * C.Outputs
        cleared = False
        mask = np.zeros(9, dtype=np.uint8)

        while True:
            if frames % 5 == 0:
                buttons = neat.evaluate_network(network, self.sensors.read(ram))
                mask = _mask(buttons)

            env.em.set_button_mask(mask, 0)
            env.em.step()
            frames += 1
            ram = self.ram_reader.read()

            x = int(ram[0x6D]) * 0x100 + int(ram[0x86])
            if x > rightmost:
                rightmost = x
                timeout = C.TimeoutConstant
            timeout -= 1

            if int(ram[0x0770]) == 2 or rightmost > C.LevelClearX:
                cleared = True
                break
            # muerte: animación de muerte o cayendo por un hueco
            if int(ram[0x000E]) in (0x06, 0x0B) or int(ram[0x00B5]) > 1:
                break

            if timeout + frames / 4 <= 0 or frames >= self.max_frames:
                break

        fitness = rightmost - frames / 2
        if rightmost > C.LevelClearX:
            fitness += C.LevelClearBonus
        if fitness == 0:
            fitness = -1

        genome.fitness = fitness
        genome.rightmost = rightmost
        genome.frames = frames
        genome.cleared = cleared
        return {"fitness": fitness, "rightmost": rightmost, "frames": frames,
                "cleared": cleared}


# ---------------------------------------------------------------- multiproceso
_W: Optional[RetroWorker] = None


def _init(core: str = "fceumm") -> None:
    global _W
    _W = RetroWorker(core)


def _eval(genome):
    assert _W is not None
    return _W.play(genome)


def evaluate(genomes: List[neat.Genome], workers: int, local: Optional[RetroWorker],
             executor: Optional[ProcessPoolExecutor]) -> List[dict]:
    if executor is None:
        assert local is not None
        return [local.play(g) for g in genomes]
    return list(executor.map(_eval, genomes, chunksize=1))


# ---------------------------------------------------------------- persistencia
FIELDS = ["generation", "best", "mean", "best_ever", "rightmost", "cleared",
          "species", "population", "frames_mean", "genes", "elapsed", "fps"]


def save_pool(pool: neat.Pool, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(pool, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_pool(path: Path) -> neat.Pool:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def append_metrics(row: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    new = not METRICS.exists()
    with open(METRICS, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


MAX_RATES = {"connections": 1.0, "link": 4.0, "bias": 2.0, "node": 2.0,
             "enable": 1.0, "disable": 1.0, "step": 0.5}


def apply_mutation_boost(pool: neat.Pool, factor: float) -> int:
    """Multiplica las tasas de mutación de todos los genomas (con topes)."""
    n = 0
    for species in pool.species:
        for genome in species.genomes:
            for key, rate in list(genome.mutation_rates.items()):
                value = rate * factor
                cap = MAX_RATES.get(key)
                genome.mutation_rates[key] = min(value, cap) if cap else value
            n += 1
    return n


def mean_rates(pool: neat.Pool) -> str:
    acc: dict = {}
    total = 0
    for species in pool.species:
        for genome in species.genomes:
            total += 1
            for key, rate in genome.mutation_rates.items():
                acc[key] = acc.get(key, 0.0) + rate
    if not total:
        return ""
    keys = ("link", "node", "bias", "connections", "step")
    return ", ".join(f"{k}={acc.get(k, 0.0) / total:.2f}" for k in keys)


def best_genome(pool: neat.Pool) -> Optional[neat.Genome]:
    cands = [g for s in pool.species for g in s.genomes]
    if pool.best_ever is not None:
        cands.append(pool.best_ever)
    return max(cands, key=lambda g: g.fitness) if cands else None


# ------------------------------------------------------------------ principal
def main() -> int:
    global RETRO_DIR, CKPT, LOGS, METRICS

    ap = argparse.ArgumentParser(description="MarI/O con stable-retro")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--population", type=int, default=C.Population)
    ap.add_argument("--plot", choices=["live", "file", "off"], default="file")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mutation-boost", type=float, default=0.0,
                    help="multiplica las tasas de mutación de la población al cargar (p. ej. 1.5)")
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="checkpoint del que continuar (p. ej. data/checkpoints/latest.pkl)")
    ap.add_argument("--save-dir", type=str, default=None,
                    help="carpeta donde guardar (por defecto data/retro)")
    ap.add_argument("--core", choices=["fceumm", "quicknes"], default="fceumm",
                    help="core de emulación (quicknes es ~3.5x más rápido)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--watch", action="store_true", help="solo ver jugar al mejor")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--record", type=str, default=None,
                    help="grabar la simulación en un .mp4")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="1 = 60 fps reales, 0 = velocidad máxima")
    ap.add_argument("--headless", action="store_true",
                    help="sin ventana (solo consola/vídeo)")
    args = ap.parse_args()

    setup_rom()
    if args.save_dir:
        RETRO_DIR = Path(args.save_dir).resolve()
        CKPT = RETRO_DIR / "checkpoints"
        LOGS = RETRO_DIR / "logs"
        METRICS = LOGS / "metrics_retro.csv"
    ckpt = CKPT / "latest.pkl"
    random.seed(args.seed)

    if args.watch:
        if args.checkpoint:
            src = Path(args.checkpoint)
        else:
            src = ckpt
        if not src.exists():
            print(f"[!] no hay checkpoint en {src}")
            return 1
        pool = load_pool(src)
        genome = best_genome(pool)
        if genome is None:
            print("[!] el checkpoint no tiene genomas")
            return 1
        print(f"[i] checkpoint: {src}")
        print(f"[i] generación {pool.generation} · récord {pool.max_fitness:.0f} · "
              f"genoma a reproducir: aptitud {genome.fitness:.0f}")

        env = make_env(args.core, render_mode=None if args.headless else "human")
        state = ensure_start_state(env, args.core)
        env.em.set_state(state)
        sensors = MarioSensors()
        reader = RamReader(env)
        net = neat.generate_network(neat.copy_genome(genome))

        writer = None
        if args.record:
            import subprocess
            out = Path(args.record)
            out.parent.mkdir(parents=True, exist_ok=True)
            h, w, _ = env.em.get_screen().shape
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "60", "-i", "-",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]
            writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            print(f"[i] grabando vídeo en {out}")

        runs = 0
        max_runs = 1 if args.runs <= 0 else args.runs
        try:
            while runs < max_runs:
                env.em.set_state(state)
                ram = reader.read()
                frames = rightmost = 0
                timeout = C.TimeoutConstant
                masks = np.zeros(9, dtype=np.uint8)
                titled = False
                t0 = time.perf_counter()
                while True:
                    if frames % 5 == 0:
                        masks = _mask(neat.evaluate_network(net, sensors.read(ram)))
                    env.em.set_button_mask(masks, 0)
                    env.em.step()
                    frames += 1
                    ram = reader.read()
                    if writer is not None:
                        writer.stdin.write(np.ascontiguousarray(env.em.get_screen()).tobytes())
                    if not args.headless:
                        # render() pinta self.img, que solo se actualiza en step();
                        # como avanzamos con em.step() hay que refrescarlo a mano.
                        env.img = env.get_screen(apply_rotation=True)
                        env.render()
                        if not titled and env.viewer is not None:
                            try:
                                env.viewer.window.set_caption("MarI/O - stable-retro")
                            except Exception:
                                pass
                            titled = True
                    if args.speed > 0:
                        target = t0 + frames / 60.1 / args.speed
                        delay = target - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)

                    x = int(ram[0x6D]) * 0x100 + int(ram[0x86])
                    if x > rightmost:
                        rightmost, timeout = x, C.TimeoutConstant
                    timeout -= 1

                    if frames == 1 or frames % 300 == 0:
                        secs = (int(ram[0x07F8]) * 100 + int(ram[0x07F9]) * 10
                                + int(ram[0x07FA]))
                        print(f"   frame {frames:5d} | x {rightmost:4d} | "
                              f"tiempo {secs:3d}s | monedas {int(ram[0x07ED])}", flush=True)

                    if (rightmost > C.LevelClearX or int(ram[0x0770]) == 2
                            or int(ram[0x000E]) in (0x06, 0x0B)
                            or int(ram[0x00B5]) > 1 or timeout + frames / 4 <= 0):
                        break
                runs += 1
                cleared = rightmost > C.LevelClearX or int(ram[0x0770]) == 2
                fitness = rightmost - frames / 2 + (C.LevelClearBonus if cleared else 0)
                print(f"  partida {runs}: x {rightmost:4d} | frames {frames:5d} | "
                      f"aptitud {fitness:.1f}" + ("  ¡NIVEL COMPLETADO!" if cleared else ""),
                      flush=True)
                if cleared:
                    for _ in range(90):  # un poco de la animación final
                        env.em.set_button_mask(np.zeros(9, dtype=np.uint8), 0)
                        env.em.step()
                        if writer is not None:
                            writer.stdin.write(
                                np.ascontiguousarray(env.em.get_screen()).tobytes())
                        if not args.headless:
                            env.render()
                    break
        except KeyboardInterrupt:
            print("\n[!] simulación interrumpida")
        finally:
            if writer is not None:
                writer.stdin.close()
                writer.wait()
                print(f"[i] vídeo guardado en {args.record}")
            env.close()
        return 0

    if args.checkpoint:
        src = Path(args.checkpoint)
        pool = load_pool(src)
        print(f"[i] continuando la población de {src} (gen {pool.generation}, "
              f"récord {pool.max_fitness:.0f})", flush=True)
    elif args.resume and ckpt.exists():
        pool = load_pool(ckpt)
        print(f"[i] reanudando gen {pool.generation} desde {ckpt}", flush=True)
    else:
        pool = neat.Pool(population=args.population)
        for _ in range(args.population):
            neat.add_to_species(pool, neat.basic_genome(pool))
        if METRICS.exists():
            METRICS.unlink()

    if args.mutation_boost and args.mutation_boost != 1.0:
        n = apply_mutation_boost(pool, args.mutation_boost)
        print(f"[i] mutación ×{args.mutation_boost:g} aplicada a {n} genomas "
              f"({mean_rates(pool)})", flush=True)

    worker: Optional[RetroWorker] = None
    executor: Optional[ProcessPoolExecutor] = None
    if args.workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn"),
            initializer=_init, initargs=(args.core,))
    else:
        worker = RetroWorker(args.core)

    dash = None
    if args.plot != "off":
        try:
            dash = Dashboard(live=args.plot == "live", path=LOGS / "fitness_retro.png")
        except Exception:
            dash = Dashboard(live=False, path=LOGS / "fitness_retro.png")

    start = pool.generation
    print("=" * 74)
    print("  MarI/O con stable-retro (libretro)")
    print(f"  ROM: {C.rom_path()}")
    print(f"  {args.workers} emulador(es) · población {pool.population} · core {args.core}")
    print("=" * 74, flush=True)

    try:
        while args.generations is None or pool.generation - start < args.generations:
            t0 = time.perf_counter()
            genomes = [g for s in pool.species for g in s.genomes]
            results = evaluate(genomes, args.workers, worker, executor)
            elapsed = time.perf_counter() - t0

            for g in genomes:
                g.fitness = 0
            for g, r in zip(genomes, results):
                g.fitness = r["fitness"]
                g.rightmost = r["rightmost"]
                g.frames = r["frames"]
                g.cleared = r["cleared"]

            total_frames = sum(r["frames"] for r in results)
            best = max(genomes, key=lambda g: g.fitness)
            if best.fitness > pool.max_fitness:
                pool.max_fitness = best.fitness
                pool.best_ever = neat.copy_genome(best)
                pool.best_ever.fitness = best.fitness
                save_pool(pool, CKPT / "best.pkl")
                try:
                    draw_network(best, RETRO_DIR / "best_network.png",
                                 title=f"stable-retro — gen {pool.generation} — "
                                       f"aptitud {best.fitness:.1f}")
                except Exception:
                    pass

            row = {
                "generation": pool.generation,
                "best": round(best.fitness, 1),
                "mean": round(sum(r["fitness"] for r in results) / len(results), 1),
                "best_ever": round(pool.max_fitness, 1),
                "rightmost": max(r["rightmost"] for r in results),
                "cleared": sum(1 for r in results if r["cleared"]),
                "species": len(pool.species),
                "population": len(genomes),
                "frames_mean": round(total_frames / len(results), 0),
                "genes": sum(1 for g in best.genes if g.enabled),
                "elapsed": round(elapsed, 1),
                "fps": round(total_frames / elapsed) if elapsed else 0,
            }
            pool.history.append(row)
            append_metrics(row)
            print(f"Gen {row['generation']:4d} | mejor {row['best']:8.1f} | "
                  f"media {row['mean']:8.1f} | x={row['rightmost']:4d} | "
                  f"especies {row['species']:3d} | {row['fps']:5d} fps totales | "
                  f"{elapsed:5.1f}s" + ("  ¡NIVEL COMPLETADO!" if row["cleared"] else ""),
                  flush=True)

            neat.new_generation(pool)
            save_pool(pool, ckpt)
            if dash is not None:
                dash.update(pool.history,
                            f"stable-retro · gen {row['generation']} · {row['fps']} fps · "
                            f"{args.workers} emuladores")
    except KeyboardInterrupt:
        print("\n[!] interrumpido, guardando…", flush=True)
    finally:
        save_pool(pool, ckpt)
        if executor is not None:
            executor.shutdown(cancel_futures=True)
        if worker is not None:
            worker.close()
        if dash is not None:
            dash.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
