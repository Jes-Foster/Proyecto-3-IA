"""Panel de graficas en vivo / fichero y registro de metricas."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


class MetricsLogger:
    """Escribe metricas por episodio y por iteracion en JSONL."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ep_path = self.log_dir / "episodes.jsonl"
        self.it_path = self.log_dir / "iterations.jsonl"
        self.episodes: list[dict] = []
        self.iterations: list[dict] = []
        self._load_existing()

    def _load_existing(self):
        for path, store in ((self.ep_path, self.episodes), (self.it_path, self.iterations)):
            if path.exists():
                with path.open() as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            store.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass

    def _append(self, path: Path, obj: dict):
        with path.open("a") as f:
            f.write(json.dumps(obj) + "\n")

    def log_episode(self, ep: dict):
        ep = dict(ep)
        ep["index"] = len(self.episodes)
        self.episodes.append(ep)
        self._append(self.ep_path, ep)

    def log_iteration(self, it: dict):
        it = dict(it)
        self.iterations.append(it)
        self._append(self.it_path, it)


def _moving_average(values, window):
    if len(values) == 0:
        return np.array([])
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return np.full(len(values), values.mean())
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


class Panel:
    """Panel 2x2 que se guarda siempre en logs/panel.png."""

    def __init__(self, mode: str = "live", out_path: Path | str = "logs/panel.png",
                 log_dir: Path | str = "logs"):
        self.mode = mode
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = MetricsLogger(Path(log_dir))
        self.live = False
        self.fig = None

        if mode == "off":
            return

        import matplotlib

        if mode == "live" and os.environ.get("DISPLAY"):
            try:
                matplotlib.use("TkAgg")
                self.live = True
            except Exception:
                matplotlib.use("Agg")
        else:
            matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        self.plt = plt
        self.fig, self.axes = plt.subplots(2, 2, figsize=(13, 8))
        # Eje gemelo para la entropia: se crea UNA vez (crearlo en cada
        # actualizacion apilaria ejes y etiquetas).
        self.ax_ent = self.axes[1, 1].twinx()
        self.fig.suptitle("Mario PPO - esperando datos...", fontsize=13)
        if self.live:
            try:
                plt.show(block=False)
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
            except Exception:
                self.live = False

    # -- datos -----------------------------------------------------------
    def add_episode(self, ep: dict):
        self.logger.log_episode(ep)

    def add_iteration(self, it: dict):
        self.logger.log_iteration(it)

    @property
    def episodes(self):
        return self.logger.episodes

    @property
    def iterations(self):
        return self.logger.iterations

    # -- dibujo ----------------------------------------------------------
    def update(self, status: str = ""):
        if self.mode == "off":
            return
        if self.fig is None:
            # Modo plot: se construye bajo demanda
            self.__init__("file", self.out_path, self.logger.log_dir)

        eps = self.logger.episodes
        its = self.logger.iterations
        ax = self.axes
        for a in ax.flat:
            a.clear()
        self.ax_ent.clear()

        plt = self.plt

        # 1) Recompensa por episodio
        if eps:
            r = np.array([e["reward"] for e in eps], dtype=float)
            ax[0, 0].plot(r, color="#1f77b4", alpha=0.35, lw=1, label="episodio")
            if len(r) >= 5:
                ma = _moving_average(r, min(20, max(2, len(r) // 5)))
                ax[0, 0].plot(np.arange(len(r) - len(ma), len(r)), ma,
                              color="#d62728", lw=2, label="media movil")
            wins = [i for i, e in enumerate(eps) if e.get("win")]
            if wins:
                ax[0, 0].scatter(wins, r[wins], marker="*", s=110,
                                 color="gold", edgecolor="black", zorder=5, label="nivel")
            ax[0, 0].legend(loc="upper left", fontsize=8)
        ax[0, 0].set_title("Recompensa por episodio")
        ax[0, 0].set_xlabel("episodio")
        ax[0, 0].set_ylabel("recompensa")
        ax[0, 0].grid(alpha=0.25)

        # 2) x maxima por episodio
        if eps:
            xmax = np.array([e["max_x"] for e in eps], dtype=float)
            ax[0, 1].plot(xmax, color="#2ca02c", alpha=0.4, lw=1, label="x max")
            if len(xmax) >= 5:
                ma = _moving_average(xmax, min(20, max(2, len(xmax) // 5)))
                ax[0, 1].plot(np.arange(len(xmax) - len(ma), len(xmax)), ma,
                              color="#006400", lw=2, label="media movil")
            best = float(xmax.max())
            ax[0, 1].axhline(best, color="black", ls="--", lw=1,
                             label=f"record {best:.0f}")
            ax[0, 1].axhline(3186, color="gold", ls=":", lw=1.5, label="bandera 3186")
            ax[0, 1].legend(loc="lower right", fontsize=8)
        ax[0, 1].set_title("x maxima alcanzada")
        ax[0, 1].set_xlabel("episodio")
        ax[0, 1].set_ylabel("x (px)")
        ax[0, 1].grid(alpha=0.25)

        # 3) Duracion de episodio
        if eps:
            dur = np.array([e["length"] * 4.0 / 60.0 for e in eps], dtype=float)
            ax[1, 0].plot(dur, color="#ff7f0e", alpha=0.4, lw=1, label="episodio")
            if len(dur) >= 5:
                ma = _moving_average(dur, min(20, max(2, len(dur) // 5)))
                ax[1, 0].plot(np.arange(len(dur) - len(ma), len(dur)), ma,
                              color="#8c2d04", lw=2, label="media movil")
            ax[1, 0].legend(loc="upper left", fontsize=8)
        ax[1, 0].set_title("Duracion del episodio")
        ax[1, 0].set_xlabel("episodio")
        ax[1, 0].set_ylabel("segundos (60 fps)")
        ax[1, 0].grid(alpha=0.25)

        # 4) Perdidas y entropia
        if its:
            idx = [it["iteration"] for it in its]
            pl = [it.get("policy_loss", np.nan) for it in its]
            vl = [it.get("value_loss", np.nan) for it in its]
            en = [it.get("entropy", np.nan) for it in its]
            ax[1, 1].plot(idx, pl, color="#d62728", lw=1.2, label="policy loss")
            ax[1, 1].plot(idx, vl, color="#1f77b4", lw=1.2, label="value loss")
            ax[1, 1].set_xlabel("iteracion")
            ax[1, 1].set_ylabel("loss")
            ax2 = self.ax_ent
            ax2.plot(idx, en, color="#9467bd", lw=1.2, ls="--", label="entropia")
            ax2.set_ylabel("entropia", color="#9467bd")
            lines1, labels1 = ax[1, 1].get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax[1, 1].legend(lines1 + lines2, labels1 + labels2,
                            loc="upper right", fontsize=8)
        ax[1, 1].set_title("PPO: perdidas y entropia")
        ax[1, 1].grid(alpha=0.25)

        title = "Mario PPO"
        if status:
            parts = [p.strip() for p in status.split("|")]
            if len(parts) > 3:
                title += "\n" + " | ".join(parts[:3]) + "\n" + " | ".join(parts[3:])
            else:
                title += "\n" + status
        self.fig.suptitle(title, fontsize=10)
        self.fig.tight_layout(rect=(0, 0, 1, 0.91))
        self.fig.savefig(self.out_path, dpi=110, bbox_inches="tight")

        if self.live:
            try:
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
                plt.pause(0.01)
            except Exception:
                self.live = False

    def close(self):
        if self.fig is not None and self.live:
            try:
                self.plt.close(self.fig)
            except Exception:
                pass
