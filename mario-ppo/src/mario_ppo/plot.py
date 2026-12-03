"""Regenerar el panel PNG a partir de los logs."""

from __future__ import annotations

from pathlib import Path

from .plotting import Panel


def replot(args):
    log_dir = Path(args.log_dir)
    out = Path(args.out) if args.out else log_dir / "panel.png"
    panel = Panel("file", out, log_dir)
    n_ep = len(panel.episodes)
    n_it = len(panel.iterations)
    if n_ep == 0 and n_it == 0:
        raise SystemExit(f"No hay metricas en {log_dir} (episodes.jsonl / iterations.jsonl)")
    status = f"{n_ep} episodios | {n_it} iteraciones"
    panel.update(status)
    panel.close()
    print(f"[plot] panel regenerado en {out} ({status})")
