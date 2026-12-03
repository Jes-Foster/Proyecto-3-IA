"""CLI de mario-ppo."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mario-ppo",
        description="PPO desde cero para Super Mario Bros 1-1 (stable-retro).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # ---------------- train ----------------
    t = sub.add_parser("train", help="Entrenar PPO")
    t.add_argument("--updates", type=int, default=1000,
                   help="numero de iteraciones PPO (0 = infinito)")
    t.add_argument("--workers", type=int, default=5, choices=range(1, 7),
                   help="procesos de entorno en paralelo (max 6)")
    t.add_argument("--steps-per-env", type=int, default=256,
                   help="pasos de rollout por entorno e iteracion")
    t.add_argument("--epochs", type=int, default=4, help="epochs PPO por rollout")
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=2.5e-4)
    t.add_argument("--ent-coef", type=float, default=0.01,
                   help="coeficiente de entropia (~0.01)")
    t.add_argument("--reward-scale", type=float, default=0.01,
                   help="escala interna de recompensa para estabilizar el valor")
    t.add_argument("--init-from", default=None,
                   help="inicializar solo pesos desde un checkpoint (logs nuevos)")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--max-episode-steps", type=int, default=3000,
                   help="limite de pasos por episodio (pasos de agente, frame-skip 4)")
    t.add_argument("--torch-threads", type=int, default=4)
    t.add_argument("--core", choices=["quicknes", "fceumm"], default="quicknes",
                   help="core NES (quicknes ~2-3x mas rapido; fallback automatico)")
    t.add_argument("--plot", choices=["live", "file", "off"], default="live",
                   help="panel en vivo, solo PNG, o desactivado")
    t.add_argument("--resume", nargs="?", const="checkpoints/last.pt", default=None,
                   help="checkpoint a cargar (por defecto checkpoints/last.pt)")
    t.add_argument("--auto-resume", action="store_true",
                   help="reanudar automaticamente checkpoints/last.pt si existe")
    t.add_argument("--reset-critic", action="store_true",
                   help="reiniciar la cabeza de valor al usar --init-from")
    t.add_argument("--log-dir", default="logs")
    t.add_argument("--checkpoint-dir", default="checkpoints")
    t.set_defaults(func=_train)

    # ---------------- watch ----------------
    w = sub.add_parser("watch", help="Ver al mejor modelo jugar")
    w.add_argument("--checkpoint", default="checkpoints/best.pt")
    w.add_argument("--core", choices=["quicknes", "fceumm"], default="quicknes",
                   help="core NES para ver jugar")
    w.add_argument("--record", default=None, help="ruta de salida mp4 opcional")
    w.add_argument("--fps", type=int, default=60)
    w.add_argument("--episodes", type=int, default=0,
                   help="numero de episodios (0 = infinito)")
    w.add_argument("--deterministic", action="store_true",
                   help="usar argmax en vez de muestrear la politica")
    w.add_argument("--max-frames", type=int, default=0,
                   help="limite de frames (0 = infinito)")
    w.set_defaults(func=_watch)

    # ---------------- plot ----------------
    pl = sub.add_parser("plot", help="Regenerar logs/panel.png desde los logs")
    pl.add_argument("--log-dir", default="logs")
    pl.add_argument("--out", default=None)
    pl.set_defaults(func=_plot)

    return p


def _train(args):
    from .ppo import train
    train(args)


def _watch(args):
    from .watch import watch
    watch(args)


def _plot(args):
    from .plot import replot
    replot(args)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
