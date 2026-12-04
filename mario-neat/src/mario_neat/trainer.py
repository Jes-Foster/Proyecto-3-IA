"""Bucle de entrenamiento: evalúa la población, evoluciona y guarda resultados."""
from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from . import config as C
from . import neat
from .env import EpisodeResult, MarioWorker
from .neat import Genome, Pool
from .plot import Dashboard, draw_network

# ------------------------------------------------------------------ workers
_WORKER: Optional[MarioWorker] = None


def _worker_init() -> None:
    global _WORKER
    _WORKER = MarioWorker(render=False)


def _worker_eval(genome: Genome) -> EpisodeResult:
    assert _WORKER is not None
    return _WORKER.play(genome)


# ------------------------------------------------------------------ checkpoints
def save_pool(pool: Pool, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(pool, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_pool(path: Path) -> Pool:
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ------------------------------------------------------------------ métricas
METRIC_FIELDS = [
    "generation", "best", "mean", "best_ever", "rightmost", "cleared",
    "species", "population", "frames_mean", "genes", "elapsed",
]


def _append_metrics(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _generation_row(pool: Pool, results: List[EpisodeResult], genes: int,
                    elapsed: float) -> dict:
    fitness = [r.fitness for r in results]
    return {
        "generation": pool.generation,
        "best": round(max(fitness), 2) if fitness else 0,
        "mean": round(sum(fitness) / len(fitness), 2) if fitness else 0,
        "best_ever": round(pool.max_fitness, 2),
        "rightmost": max((r.rightmost for r in results), default=0),
        "cleared": sum(1 for r in results if r.cleared),
        "species": len(pool.species),
        "population": len(results),
        "frames_mean": round(sum(r.frames for r in results) / len(results), 1) if results else 0,
        "genes": genes,
        "elapsed": round(elapsed, 1),
    }


# ------------------------------------------------------------------ entrenamiento
class Trainer:
    def __init__(self, pool: Pool, workers: int = 1, plot: str = "live",
                 render: bool = False, realtime: bool = False,
                 checkpoint: Optional[Path] = None) -> None:
        self.pool = pool
        self.workers = max(1, workers)
        self.render = render
        self.realtime = realtime
        self.checkpoint = checkpoint or (C.CHECKPOINT_DIR / "latest.pkl")
        self.metrics_path = C.LOG_DIR / "metrics.csv"
        self.plot_mode = plot

        self.executor: Optional[ProcessPoolExecutor] = None
        self.worker: Optional[MarioWorker] = None
        if self.workers > 1:
            ctx = mp.get_context("spawn")
            self.executor = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=ctx, initializer=_worker_init
            )
        else:
            self.worker = MarioWorker(render=render, realtime=realtime)

        self.dashboard: Optional[Dashboard] = None
        if plot != "off":
            try:
                self.dashboard = Dashboard(
                    live=(plot == "live"), path=C.LOG_DIR / "fitness.png"
                )
            except Exception as exc:  # sin pantalla: seguimos guardando PNG
                print(f"[aviso] no pude abrir la ventana de la gráfica ({exc}); uso PNG",
                      flush=True)
                self.dashboard = Dashboard(live=False, path=C.LOG_DIR / "fitness.png")

        self.best_network_path = C.DATA_DIR / "best_network.png"
        self.best_genome_path = C.CHECKPOINT_DIR / "best.pkl"

    # ------------------------------------------------------------------
    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(cancel_futures=True)
        if self.worker is not None:
            self.worker.close()
        if self.dashboard is not None:
            self.dashboard.close()

    # ------------------------------------------------------------------
    def _evaluate(self, genomes: List[Genome]) -> List[EpisodeResult]:
        if self.executor is None:
            assert self.worker is not None
            return [self.worker.play(g) for g in genomes]
        return list(self.executor.map(_worker_eval, genomes, chunksize=1))

    def _save_best(self, genome: Genome, pool: Pool) -> None:
        save_pool(pool, self.best_genome_path)
        try:
            draw_network(genome, self.best_network_path,
                         title=f"Mejor genoma — gen {pool.generation} — aptitud {genome.fitness:.1f}")
        except Exception as exc:  # la gráfica nunca debe romper el entrenamiento
            print(f"[aviso] no pude dibujar la red: {exc}")

    def run(self, generations: Optional[int] = None) -> None:
        pool = self.pool
        start_gen = pool.generation
        try:
            while generations is None or pool.generation - start_gen < generations:
                t0 = time.perf_counter()
                genomes = [g for s in pool.species for g in s.genomes]
                if not genomes:
                    raise RuntimeError("población vacía: revisa el checkpoint")
                results = self._evaluate(genomes)
                elapsed = time.perf_counter() - t0

                for genome, result in zip(genomes, results):
                    genome.fitness = result.fitness
                    genome.rightmost = result.rightmost
                    genome.frames = result.frames
                    genome.cleared = result.cleared

                gen = pool.generation
                if results:
                    best_genome = max(genomes, key=lambda g: g.fitness)
                    if best_genome.fitness > pool.max_fitness:
                        pool.max_fitness = best_genome.fitness
                        pool.best_ever = neat.copy_genome(best_genome)
                        pool.best_ever.fitness = best_genome.fitness
                        self._save_best(best_genome, pool)

                genes = len([g for g in max(genomes, key=lambda k: k.fitness).genes if g.enabled])
                row = _generation_row(pool, results, genes, elapsed)
                pool.history.append(row)
                _append_metrics(self.metrics_path, row)

                cleared = row["cleared"]
                print(
                    f"Gen {gen:4d} | mejor {row['best']:8.1f} | media {row['mean']:8.1f} | "
                    f"máx {row['best_ever']:8.1f} | x={row['rightmost']:4d} | "
                    f"especies {row['species']:3d} | pop {row['population']:3d} | "
                    f"genes {row['genes']:3d} | {elapsed:6.1f}s"
                    + (f" | ¡NIVEL COMPLETADO x{cleared}!" if cleared else ""),
                    flush=True,
                )

                neat.new_generation(pool)
                save_pool(pool, self.checkpoint)

                status = (f"Gen {gen}  ·  mejor {row['best']:.0f}  ·  "
                          f"máx {row['best_ever']:.0f}  ·  {elapsed:.1f}s/gen  ·  "
                          f"{self.workers} núcleo(s)")
                if self.dashboard is not None:
                    self.dashboard.update(pool.history, status)
        except KeyboardInterrupt:
            print("\n[!] Interrumpido: guardando checkpoint…", flush=True)
            save_pool(pool, self.checkpoint)
        finally:
            save_pool(pool, self.checkpoint)
            self.close()


def new_pool(population: int = C.Population) -> Pool:
    pool = Pool(population=population)
    for _ in range(population):
        neat.add_to_species(pool, neat.basic_genome(pool))
    return pool
