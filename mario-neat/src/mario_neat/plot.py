"""Gráficas: panel de entrenamiento en vivo y mapa de red del mejor genoma."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

if os.environ.get("DISPLAY") and os.environ.get("MPLBACKEND") is None:
    try:
        matplotlib.use("TkAgg")
    except Exception:
        matplotlib.use("Agg")
else:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from . import config as C  # noqa: E402
from .neat import Genome, sigmoid  # noqa: E402


class Dashboard:
    """Gráfica en vivo con la evolución del entrenamiento."""

    def __init__(self, live: bool = True, path: Optional[Path] = None) -> None:
        self.live = live
        self.path = path
        plt.rcParams.update({
            "figure.facecolor": "#101418",
            "axes.facecolor": "#161c22",
            "axes.edgecolor": "#3a4652",
            "axes.labelcolor": "#c9d4de",
            "text.color": "#c9d4de",
            "xtick.color": "#8b98a5",
            "ytick.color": "#8b98a5",
            "grid.color": "#2a333d",
            "font.size": 9,
        })
        self.fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        if live:
            try:
                self.fig.canvas.manager.set_window_title("MarI/O - entrenamiento")
            except Exception:
                pass
        self.ax_fit, self.ax_dist = axes[0]
        self.ax_species, self.ax_genes = axes[1]
        self.fig.suptitle("MarI/O — evolución del agente", fontsize=13, color="#e8eef4")
        if live:
            plt.ion()
            plt.show(block=False)

    def update(self, history: List[Dict[str, float]], status: str = "") -> None:
        if not history:
            return
        gens = [h["generation"] for h in history]
        best = [h["best"] for h in history]
        mean = [h["mean"] for h in history]
        best_ever = [h["best_ever"] for h in history]

        ax = self.ax_fit
        ax.clear()
        ax.set_title("Aptitud (fitness)")
        ax.grid(True, alpha=0.4)
        ax.plot(gens, best, color="#4cc9f0", lw=1.4, label="mejor de la generación")
        ax.plot(gens, mean, color="#8b98a5", lw=1.0, alpha=0.8, label="media")
        ax.plot(gens, best_ever, color="#f9c74f", lw=1.8, label="mejor histórico")
        ax.legend(loc="upper left", fontsize=8, facecolor="#161c22", edgecolor="#3a4652")
        ax.set_xlabel("generación")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax = self.ax_dist
        ax.clear()
        ax.set_title("Distancia máxima recorrida (px)")
        ax.grid(True, alpha=0.4)
        ax.plot(gens, [h["rightmost"] for h in history], color="#90be6d", lw=1.4)
        ax.axhline(C.LevelClearX, color="#f94144", ls="--", lw=1.0, label="meta 1-1")
        ax.legend(loc="lower right", fontsize=8, facecolor="#161c22", edgecolor="#3a4652")
        ax.set_xlabel("generación")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax = self.ax_species
        ax.clear()
        ax.set_title("Especies / población")
        ax.grid(True, alpha=0.4)
        ax.plot(gens, [h["species"] for h in history], color="#f3722c", lw=1.3, label="especies")
        ax.plot(gens, [h["population"] for h in history], color="#577590", lw=1.0, label="individuos")
        ax.legend(loc="upper left", fontsize=8, facecolor="#161c22", edgecolor="#3a4652")
        ax.set_xlabel("generación")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        ax = self.ax_genes
        ax.clear()
        ax.set_title("Complejidad del mejor genoma")
        ax.grid(True, alpha=0.4)
        ax.plot(gens, [h["genes"] for h in history], color="#9d4edd", lw=1.4)
        ax.set_xlabel("generación")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("genes activos")

        if status:
            self.fig.text(0.5, 0.005, status, ha="center", color="#8b98a5", fontsize=8)
        self.fig.tight_layout(rect=(0, 0.02, 1, 0.95))

        if self.path is not None:
            self.fig.savefig(self.path, dpi=110)
        if self.live:
            self.fig.canvas.draw_idle()
            try:
                self.fig.canvas.flush_events()
                plt.pause(0.001)
            except Exception:
                pass

    def close(self) -> None:
        plt.close(self.fig)


def draw_network(genome: Genome, path: Path, title: str = "") -> None:
    """Dibuja la red neuronal del genoma (versión "mapa" del script Lua)."""
    fig, ax = plt.subplots(figsize=(9, 8))
    fig.patch.set_facecolor("#101418")
    ax.set_facecolor("#101418")
    ax.set_xlim(-1, 20)
    ax.set_ylim(-2, 15)
    ax.axis("off")

    n = C.BoxRadius * 2 + 1
    pos: Dict[int, tuple] = {}
    # entradas: rejilla 13x13 (neurona i = fila*13+col)
    for dy in range(n):
        for dx in range(n):
            idx = dy * n + dx + 1
            pos[idx] = (dx, n - 1 - dy)
    pos[C.Inputs] = (n / 2 - 0.5, -1.2)  # sesgo

    for o in range(1, C.Outputs + 1):
        pos[C.MaxNodes + o] = (17.5, 1.2 + (o - 1) * 2.1)

    hidden = sorted({g.into for g in genome.genes if C.Inputs < g.into < C.MaxNodes}
                    | {g.out for g in genome.genes if C.Inputs < g.out < C.MaxNodes})
    for i, nid in enumerate(hidden):
        pos[nid] = (14.2, 1.0 + i * (11.0 / max(1, len(hidden))))

    for gene in genome.genes:
        if not gene.enabled or gene.into not in pos or gene.out not in pos:
            continue
        x1, y1 = pos[gene.into]
        x2, y2 = pos[gene.out]
        color = "#ff5c5c" if gene.weight > 0 else "#4d8cff"
        alpha = 0.15 + 0.55 * min(1.0, abs(sigmoid(gene.weight)))
        ax.plot([x1, x2], [y1, y2], color=color, alpha=alpha, lw=0.8, zorder=1)

    for dy in range(n):
        for dx in range(n):
            idx = dy * n + dx + 1
            ax.add_patch(Rectangle((dx - 0.42, n - 1 - dy - 0.42), 0.84, 0.84,
                                   facecolor="#1d2733", edgecolor="#2d3a47", lw=0.5, zorder=2))
    ax.add_patch(Rectangle((n / 2 - 0.5 - 0.4, -1.6), 0.8, 0.8,
                           facecolor="#3d3d1d", edgecolor="#6b6b2d", lw=0.5))
    ax.text(n / 2 - 0.5, -2.0, "sesgo", ha="center", fontsize=7, color="#8b98a5")

    for o in range(1, C.Outputs + 1):
        x, y = pos[C.MaxNodes + o]
        ax.add_patch(Rectangle((x - 0.5, y - 0.45), 1.0, 0.9,
                               facecolor="#1d2733", edgecolor="#2d3a47", lw=0.6, zorder=2))
        ax.text(x + 0.9, y, C.BUTTON_LABELS[o - 1], va="center", fontsize=9, color="#c9d4de")

    for nid in hidden:
        x, y = pos[nid]
        ax.add_patch(plt.Circle((x, y), 0.18, facecolor="#7b2ff7", edgecolor="#b388ff", lw=0.6, zorder=3))

    ax.text(0, 14.2, "Entradas: rejilla de tiles 13x13", fontsize=9, color="#8b98a5")
    ax.text(14.2, 14.2, "Neuronas\nocultas", fontsize=8, color="#8b98a5", ha="center")
    ax.text(17.5, 14.2, "Salidas\n(botones)", fontsize=8, color="#8b98a5", ha="center")
    ax.set_title(title or f"Genoma (aptitud {genome.fitness:.1f})", color="#e8eef4", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
