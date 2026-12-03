"""Ver al agente jugar en una ventana a 60 fps (opcionalmente grabar mp4)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .env import (ACTION_NAMES, ACTION_VECTORS, make_retro_env, mario_x,
                  preprocess_frame, reset_env)
from .model import ActorCritic, obs_to_tensor
from .ppo import pick_device


def _load_model(path: Path, device: torch.device) -> ActorCritic:
    model = ActorCritic(n_actions=12).to(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def watch(args):
    device = pick_device()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No existe el checkpoint {ckpt_path}. Entrena antes.")
    model = _load_model(ckpt_path, device)
    print(f"[watch] modelo: {ckpt_path} | dispositivo: {device.type}")

    env, core = make_retro_env(render_mode="human",
                              core=getattr(args, "core", "quicknes"))
    print(f"[watch] core: {core}")
    obs = reset_env(env, core)
    frame = preprocess_frame(obs)
    stack = np.stack([frame] * 4)

    frames = []
    recorded_fps = int(args.fps)
    frame_count = 0
    episode = 0
    ep_reward = 0.0
    t_start = time.perf_counter()
    last_action = 0
    action_interval = 4

    try:
        while True:
            if frame_count % action_interval == 0:
                obs_t = obs_to_tensor(stack[None], device)
                with torch.no_grad():
                    logits, _value = model(obs_t)
                if getattr(args, "deterministic", False):
                    last_action = int(torch.argmax(logits, dim=1).item())
                else:
                    # Muestrear reproduce el comportamiento real de la politica
                    # aprendida (mejor que argmax, que se atasca pronto).
                    probs = torch.softmax(logits, dim=1)
                    last_action = int(torch.multinomial(probs, 1).item())

            obs, reward, terminated, truncated, info = env.step(ACTION_VECTORS[last_action])
            env.render()
            ep_reward += float(reward)
            frame_count += 1

            if args.record:
                frames.append(obs.copy())

            if frame_count % action_interval == 0:
                frame = preprocess_frame(obs)
                stack[:-1] = stack[1:]
                stack[-1] = frame

            if terminated or truncated:
                x = mario_x(env.get_ram())
                episode += 1
                print(f"[watch] episodio {episode}: R={ep_reward:.1f} x={x} "
                      f"accion_final={ACTION_NAMES[last_action]}", flush=True)
                obs = reset_env(env, core)
                frame = preprocess_frame(obs)
                stack = np.stack([frame] * 4)
                ep_reward = 0.0
                if args.episodes and episode >= args.episodes:
                    break

            if args.max_frames and frame_count >= args.max_frames:
                break

            # Limitar a los fps pedidos (60 por defecto)
            target = t_start + frame_count / float(args.fps)
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\n[watch] detenido")
    finally:
        env.close()
        if args.record and frames:
            import imageio.v2 as imageio

            out = Path(args.record)
            out.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(out, frames, fps=recorded_fps)
            print(f"[watch] grabado {out} ({len(frames)} frames, {recorded_fps} fps)")
        elif args.record:
            print("[watch] no se grabo ningun frame")
