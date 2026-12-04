"""Interfaz de línea de comandos de mario-neat."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

from . import config as C
from .env import MarioWorker
from .neat import copy_genome
from .plot import draw_network
from .trainer import Trainer, load_pool, new_pool, save_pool


def _print_header() -> None:
    print("=" * 72)
    print("  MarI/O — NEAT jugando Super Mario Bros. 1-1")
    print(f"  ROM: {C.rom_path()}")
    print("=" * 72, flush=True)


def cmd_train(args: argparse.Namespace) -> int:
    _print_header()
    random.seed(args.seed)

    checkpoint = Path(args.checkpoint) if args.checkpoint else C.CHECKPOINT_DIR / "latest.pkl"
    if args.resume and checkpoint.exists():
        pool = load_pool(checkpoint)
        print(f"[i] Reanudando desde {checkpoint} (generación {pool.generation})", flush=True)
    else:
        pool = new_pool(args.population)
        print(f"[i] Población nueva: {args.population} genomas", flush=True)
        # empezar de cero también reinicia las métricas
        metrics = C.LOG_DIR / "metrics.csv"
        if metrics.exists():
            metrics.unlink()

    workers = args.workers
    if args.render:
        workers = 1
        print("[i] Modo visual: 1 worker, se muestra el juego en la ventana", flush=True)

    trainer = Trainer(
        pool,
        workers=workers,
        plot=args.plot,
        render=args.render,
        realtime=args.realtime,
        checkpoint=checkpoint,
    )
    print(f"[i] Entrenando con {workers} proceso(s). Ctrl+C para parar y guardar.\n", flush=True)
    trainer.run(args.generations)
    return 0


def _find_best(pool):
    candidates = []
    if pool.best_ever is not None:
        candidates.append(pool.best_ever)
    for species in pool.species:
        candidates.extend(species.genomes)
    if not candidates:
        return None
    return max(candidates, key=lambda g: g.fitness)


def cmd_watch(args: argparse.Namespace) -> int:
    _print_header()
    path = Path(args.checkpoint) if args.checkpoint else C.CHECKPOINT_DIR / "latest.pkl"
    pool = load_pool(path)
    genome = _find_best(pool)
    if genome is None:
        print("[!] No hay genomas en el checkpoint.")
        return 1
    print(f"[i] Jugando el mejor genoma ({genome.fitness:.1f} puntos). Ctrl+C para salir.\n",
          flush=True)

    worker = MarioWorker(render=True, realtime=not args.fast)
    runs = 0
    try:
        while args.runs == 0 or runs < args.runs:
            result = worker.play(copy_genome(genome))
            runs += 1
            print(f"  partida {runs}: x máx {result.rightmost:4d} | frames {result.frames:5d} | "
                  f"aptitud {result.fitness:8.1f}" + ("  ¡NIVEL COMPLETADO!" if result.cleared else ""),
                  flush=True)
            time.sleep(0.6)
    except KeyboardInterrupt:
        pass
    finally:
        worker.close()
    return 0


def cmd_viz(args: argparse.Namespace) -> int:
    path = Path(args.checkpoint) if args.checkpoint else C.CHECKPOINT_DIR / "latest.pkl"
    pool = load_pool(path)
    genome = _find_best(pool)
    if genome is None:
        print("[!] No hay genomas en el checkpoint.")
        return 1
    out = Path(args.out) if args.out else C.DATA_DIR / "best_network.png"
    draw_network(genome, out, title=f"Mejor genoma — generación {pool.generation} — aptitud {genome.fitness:.1f}")
    print(f"[i] Mapa de red guardado en {out}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    """Vuelve a dibujar la gráfica a partir del historial del checkpoint."""
    from .plot import Dashboard

    path = Path(args.checkpoint) if args.checkpoint else C.CHECKPOINT_DIR / "latest.pkl"
    pool = load_pool(path)
    dash = Dashboard(live=not args.file, path=C.LOG_DIR / "fitness.png")
    dash.update(pool.history, f"Generación {pool.generation}")
    print(f"[i] Gráfica guardada en {C.LOG_DIR / 'fitness.png'}")
    if not args.file:
        try:
            import matplotlib.pyplot as plt
            plt.show()
        except Exception:
            pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mario-neat",
        description="Entrena un agente NEAT (MarI/O) para pasarse Super Mario Bros.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="entrenar la población")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="procesos en paralelo (por defecto: núcleos-1)")
    p.add_argument("--generations", type=int, default=None, help="número de generaciones")
    p.add_argument("--population", type=int, default=C.Population, help="tamaño de población")
    p.add_argument("--plot", choices=["live", "file", "off"], default="live",
                   help="gráfica en vivo, solo archivo PNG o ninguna")
    p.add_argument("--render", action="store_true", help="mostrar el juego en una ventana (1 worker)")
    p.add_argument("--realtime", action="store_true", help="con --render, ir a 60 fps reales")
    p.add_argument("--resume", action="store_true", help="continuar desde el checkpoint")
    p.add_argument("--checkpoint", type=str, default=None, help="ruta del checkpoint")
    p.add_argument("--seed", type=int, default=1234, help="semilla aleatoria")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("watch", help="ver jugar al mejor genoma guardado")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--runs", type=int, default=0, help="0 = infinito")
    p.add_argument("--fast", action="store_true", help="sin límite de 60 fps")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("viz", help="dibujar la red del mejor genoma")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    p.set_defaults(func=cmd_viz)

    p = sub.add_parser("plot", help="regenerar la gráfica del entrenamiento")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--file", action="store_true", help="solo guardar PNG, sin ventana")
    p.set_defaults(func=cmd_plot)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
