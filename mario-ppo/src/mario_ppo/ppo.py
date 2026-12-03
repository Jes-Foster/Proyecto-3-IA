"""PPO desde cero (PyTorch) para Super Mario Bros 1-1."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .env import Stacker, worker
from .model import ActorCritic, obs_to_tensor
from .plotting import Panel

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5


class EnvWorkers:
    def __init__(self, n_workers: int, frame_skip: int = 4, max_episode_steps: int = 3000,
                 start_timeout: float = 120.0, core: str = "quicknes"):
        self.n = n_workers
        self.ctx = mp.get_context("spawn")
        self.procs = []
        self.conns = []
        self.core = core
        for i in range(n_workers):
            parent, child = self.ctx.Pipe(duplex=True)
            p = self.ctx.Process(
                target=worker,
                args=(child, i, frame_skip, max_episode_steps, core),
                daemon=True,
                name=f"mario-env-{i}",
            )
            p.start()
            child.close()
            self.procs.append(p)
            self.conns.append(parent)

        self.stacker = Stacker(n_workers)
        for i, conn in enumerate(self.conns):
            if not conn.poll(start_timeout):
                raise RuntimeError(
                    f"El worker {i} no arranco en {start_timeout}s "
                    f"(exitcode={self.procs[i].exitcode})"
                )
            msg = conn.recv()
            if msg[0] != "ready":
                raise RuntimeError(f"Mensaje inesperado del worker {i}: {msg[0]}")
            self.stacker.reset_worker(i, msg[1])
            self.core = msg[2] if len(msg) > 2 else core

    def step(self, actions: np.ndarray):
        for conn, a in zip(self.conns, actions):
            conn.send(int(a))
        frames = [None] * self.n
        rewards = np.zeros(self.n, dtype=np.float32)
        dones = np.zeros(self.n, dtype=np.float32)
        max_xs = np.zeros(self.n, dtype=np.int64)
        ep_stats = []
        for i, conn in enumerate(self.conns):
            msg = conn.recv()
            if msg[0] != "step":
                raise RuntimeError(f"Mensaje inesperado del worker {i}: {msg[0]}")
            _, frame, reward, done, stats, _x, max_x = msg
            frames[i] = frame
            rewards[i] = reward
            dones[i] = float(done)
            max_xs[i] = max_x
            if stats is not None:
                ep_stats.append(stats)
        for i, frame in enumerate(frames):
            if dones[i]:
                self.stacker.reset_worker(i, frame)
            else:
                self.stacker.push(i, frame)
        return rewards, dones, ep_stats, max_xs

    def close(self):
        for conn in self.conns:
            try:
                conn.send(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(path: Path, model, optimizer, iteration, total_steps, best_x, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "total_steps": total_steps,
        "best_x": best_x,
        "config": config,
    }, path)


def load_checkpoint(path: Path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def reset_critic(model: ActorCritic):
    nn.init.orthogonal_(model.critic.weight, gain=1.0)
    nn.init.zeros_(model.critic.bias)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = pick_device()
    torch.set_num_threads(args.torch_threads)
    print(f"[info] dispositivo: {device.type}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (sin CUDA/ROCm activo)"))
    print(f"[info] workers de entorno: {args.workers} | frame_skip=4 | rollout={args.steps_per_env}")

    log_dir = Path(args.log_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    panel = Panel(args.plot, log_dir / "panel.png", log_dir)

    model = ActorCritic(n_actions=12).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    start_iter = 0
    total_steps = 0
    best_x = 0
    init_from = Path(args.init_from) if getattr(args, "init_from", None) else None
    resume_path = Path(args.resume) if args.resume else None
    if resume_path is None and (ckpt_dir / "last.pt").exists() and args.auto_resume:
        resume_path = ckpt_dir / "last.pt"
    if init_from is not None and init_from.exists():
        # Inicializa solo los pesos (actor + features), con optimizador nuevo.
        ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        best_x = int(ckpt.get("best_x", 0))
        if getattr(args, "reset_critic", False):
            reset_critic(model)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
        print(f"[info] inicializado desde {init_from} (best_x={best_x}); "
              f"optimizador nuevo{' y critico reiniciado' if args.reset_critic else ''}")
    elif resume_path is not None and resume_path.exists():
        ckpt = load_checkpoint(resume_path, model, optimizer)
        start_iter = int(ckpt.get("iteration", 0))
        total_steps = int(ckpt.get("total_steps", 0))
        best_x = int(ckpt.get("best_x", 0))
        print(f"[info] reanudando desde {resume_path} (iter {start_iter}, best_x={best_x})")
    elif resume_path is not None:
        print(f"[warn] no se encontro checkpoint {resume_path}; se empieza de cero")

    ent_coef = float(getattr(args, "ent_coef", 0.01))
    reward_scale = float(getattr(args, "reward_scale", 1.0))
    print(f"[info] ent_coef={ent_coef} | reward_scale={reward_scale} | lr={args.lr}")

    config = vars(args)
    best_path = ckpt_dir / "best.pt"
    best_saved = -1
    if best_path.exists():
        try:
            best_saved = int(torch.load(best_path, map_location="cpu",
                                        weights_only=False).get("best_x", -1))
        except Exception:
            best_saved = -1

    workers = EnvWorkers(args.workers, frame_skip=4,
                         max_episode_steps=args.max_episode_steps,
                         core=getattr(args, "core", "quicknes"))
    print(f"[info] core de emulacion: {workers.core}")
    T, W = args.steps_per_env, args.workers
    N = T * W

    obs_buf = np.zeros((T, W, 4, 84, 84), dtype=np.uint8)
    act_buf = np.zeros((T, W), dtype=np.int64)
    logp_buf = np.zeros((T, W), dtype=np.float32)
    val_buf = np.zeros((T, W), dtype=np.float32)
    rew_buf = np.zeros((T, W), dtype=np.float32)
    done_buf = np.zeros((T, W), dtype=np.float32)

    update = start_iter
    try:
        while args.updates == 0 or update < start_iter + args.updates:
            update += 1
            t0 = time.perf_counter()
            episodes_this_update = []

            for t in range(T):
                obs = obs_buf[t] = workers.stacker.get()
                obs_t = obs_to_tensor(obs, device)
                with torch.no_grad():
                    action, logp, value, _ent = model.act(obs_t)
                actions_np = action.cpu().numpy()
                act_buf[t] = actions_np
                logp_buf[t] = logp.cpu().numpy()
                val_buf[t] = value.cpu().numpy()

                rewards, dones, eps, max_xs = workers.step(actions_np)
                rew_buf[t] = rewards
                done_buf[t] = dones
                if len(max_xs):
                    best_x = max(best_x, int(max_xs.max()))
                for ep in eps:
                    ep["iteration"] = update
                    ep["total_steps"] = total_steps + (t + 1) * W
                    panel.add_episode(ep)
                    episodes_this_update.append(ep)
                    if ep["max_x"] > best_x:
                        best_x = int(ep["max_x"])

            total_steps += N
            rollout_time = time.perf_counter() - t0

            # --- GAE ---
            with torch.no_grad():
                next_obs = obs_to_tensor(workers.stacker.get(), device)
                _, next_value = model(next_obs)
                next_value = next_value.cpu().numpy()

            adv = np.zeros((T, W), dtype=np.float32)
            last_gae = np.zeros(W, dtype=np.float32)
            for t in reversed(range(T)):
                nonterminal = 1.0 - done_buf[t]
                nv = next_value if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] * reward_scale + GAMMA * nv * nonterminal - val_buf[t]
                last_gae = delta + GAMMA * GAE_LAMBDA * nonterminal * last_gae
                adv[t] = last_gae
            returns = adv + val_buf

            obs_flat = obs_buf.reshape(N, 4, 84, 84)
            act_flat = torch.as_tensor(act_buf.reshape(N), dtype=torch.long, device=device)
            oldlogp_flat = torch.as_tensor(logp_buf.reshape(N), dtype=torch.float32, device=device)
            adv_flat = torch.as_tensor(adv.reshape(N), dtype=torch.float32, device=device)
            ret_flat = torch.as_tensor(returns.reshape(N), dtype=torch.float32, device=device)
            adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

            # --- PPO epochs ---
            batch_size = min(args.batch_size, N)
            pg_losses, v_losses, entropies, clip_fracs = [], [], [], []
            model.train()
            for _epoch in range(args.epochs):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, batch_size):
                    idx = perm[start:start + batch_size]
                    mb_obs = obs_to_tensor(obs_flat[idx.cpu().numpy()], device)
                    newlogp, entropy, newvalue = model.evaluate(mb_obs, act_flat[idx])
                    ratio = torch.exp(newlogp - oldlogp_flat[idx])
                    surr1 = ratio * adv_flat[idx]
                    surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_flat[idx]
                    pg_loss = -torch.min(surr1, surr2).mean()
                    v_loss = 0.5 * ((newvalue - ret_flat[idx]) ** 2).mean()
                    ent = entropy.mean()
                    loss = pg_loss + VF_COEF * v_loss - ent_coef * ent
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    optimizer.step()
                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())
                    entropies.append(ent.item())
                    clip_fracs.append(((ratio - 1.0).abs() > CLIP_EPS).float().mean().item())
            model.eval()

            elapsed = time.perf_counter() - t0
            sps = N / elapsed
            fps = sps * 4.0
            recent = panel.episodes[-20:]
            reward_mean = float(np.mean([e["reward"] for e in recent])) if recent else float("nan")
            x_mean = float(np.mean([e["max_x"] for e in recent])) if recent else float("nan")

            it = {
                "iteration": update,
                "total_steps": total_steps,
                "sps": sps,
                "fps": fps,
                "rollout_time": rollout_time,
                "update_time": elapsed,
                "policy_loss": float(np.mean(pg_losses)),
                "value_loss": float(np.mean(v_losses)),
                "entropy": float(np.mean(entropies)),
                "clip_frac": float(np.mean(clip_fracs)),
                "reward_mean20": reward_mean,
                "x_mean20": x_mean,
                "best_x": best_x,
                "episodes": len(episodes_this_update),
            }
            panel.add_iteration(it)

            status = (f"iter {update} | {total_steps:,} pasos | {sps:,.0f} pasos/s "
                      f"| R20 {reward_mean:.1f} | x20 {x_mean:.0f} | record {best_x}")
            print(f"[it {update:04d}] pasos={total_steps:>9,} sps={sps:6.0f} "
                  f"fps={fps:7.0f} R20={reward_mean:8.2f} x20={x_mean:7.1f} "
                  f"best_x={best_x:4d} eps={len(episodes_this_update):2d} "
                  f"pi={it['policy_loss']:+.3f} v={it['value_loss']:.3f} "
                  f"H={it['entropy']:.3f} clip={it['clip_frac']:.2f}", flush=True)

            panel.update(status)
            save_checkpoint(ckpt_dir / "last.pt", model, optimizer, update,
                            total_steps, best_x, config)
            # "best" se guarda cuando se supera el record de x (en vivo).
            if best_x > best_saved:
                save_checkpoint(best_path, model, optimizer, update,
                                total_steps, best_x, config)
                best_saved = best_x

            with (log_dir / "train_state.json").open("w") as f:
                json.dump({
                    "iteration": update,
                    "total_steps": total_steps,
                    "best_x": best_x,
                    "last_sps": sps,
                    "last_reward_mean20": reward_mean,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, f, indent=2)
    except KeyboardInterrupt:
        print("\n[info] interrumpido por el usuario; guardando checkpoint...")
    finally:
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, update,
                        total_steps, best_x, config)
        workers.close()
        panel.close()
    return model
