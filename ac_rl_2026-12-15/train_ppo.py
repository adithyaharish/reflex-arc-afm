"""
train_ppo.py -- train the line-level tuner for one sub-task with PPO (CPU, Stable-Baselines3).

Same PPO settings as our earlier reflex-arc code (afm_reflex/train_ppo.py): lr 3e-4,
gamma 0.99, GAE 0.95, clip 0.2, 10 epochs, batch 256, 64x64 tanh nets. Differences
(CHOICE): several environments in parallel (SubprocVecEnv), observation normalisation
on (our 24 observations are in mixed units), n_steps 512 per environment.

Usage:
  python train_ppo.py --task 1 --steps 150000 --out runs/task1_s0 --seed 0 [--envs 4] [--lines 256]
  python train_ppo.py ... --centre fitted_config.json     # after the twin fit (twin_probe fit.py)
  python train_ppo.py ... --device cpu                    # PPO network on the CPU (auto = CUDA if available)
Outputs in --out: model.zip, vecnorm.pkl, actor.json (numpy-runnable policy incl. the
observation normalisation), monitor CSVs, train.json.
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # folder that holds the ac_* folders

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acrl import config as C  # noqa: E402
from acrl.env import ACRLEnv, INFO_KEYWORDS  # noqa: E402


def load_centre(path):
    if not path:
        return None
    sys.path.insert(0, _CODE_ROOT + "/twin_probe_2026-12-15")
    from fit import config_from_dict
    d = json.load(open(path))
    return config_from_dict(d.get("config", d))


def make_env(task, seed, lines, centre_path, out, rank, pixel_reflex, start, worlds=None, limit=None):
    def _f():
        torch.set_num_threads(1)
        env = ACRLEnv(task=task, seed=seed * 1000 + rank, lines=lines, centre=load_centre(centre_path),
                      pixel_reflex=pixel_reflex, start=start, worlds=worlds, limit_nN=limit)
        return Monitor(env, filename=os.path.join(out, f"monitor_{rank}"), info_keywords=INFO_KEYWORDS)
    return _f


def export_actor(model, venv: VecNormalize, path):
    """Deterministic actor (mean action) as plain weights + observation normalisation,
    so deployment needs only numpy (acrl/policies.py NumpyActor)."""
    pn = model.policy.mlp_extractor.policy_net
    lin = [m for m in pn if isinstance(m, torch.nn.Linear)] + [model.policy.action_net]
    rms = venv.obs_rms
    out = {"layers": [{"W": l.weight.detach().cpu().numpy().tolist(),
                       "b": l.bias.detach().cpu().numpy().tolist()} for l in lin],
           "activation": "tanh", "clip": [-1, 1],
           "obs_mean": rms.mean.tolist(), "obs_var": rms.var.tolist(), "obs_eps": venv.epsilon,
           "obs_clip": venv.clip_obs, "obs_names": C.OBS_NAMES, "action_names": C.ACTION_NAMES}
    with open(path, "w") as f:
        json.dump(out, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--lines", type=int, default=C.LINES_PER_IMAGE)
    ap.add_argument("--centre", default=None, help="fitted config JSON (twin_probe fit.py output)")
    ap.add_argument("--pixel-reflex", action="store_true", help="simulator-only in-scan detachment boost")
    ap.add_argument("--task-start", action="store_true", help="start from the best fixed settings (config.TASK_START)")
    ap.add_argument("--start-json", default=None,
                    help="grid result JSON (evaluate.py grid): start from its best fixed settings")
    ap.add_argument("--plain-best", action="store_true",
                    help="with --start-json: use the plain best instead of best_safe (Kiru chose safe-first 2026-12-15)")
    ap.add_argument("--log-std-init", type=float, default=0.0, help="initial log std of the Gaussian policy")
    ap.add_argument("--worlds", default=None, choices=[None, "v4"],
                    help="v4: probes AC240/AC160/AC55, all sample types, 200 nm - 2 um (official rubric)")
    ap.add_argument("--limit", type=float, default=None,
                    help="fixed force limit (nN) instead of the task's range; the rubric fixes 10 nN for problems 1 and 3")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "cuda:0", "mps"],
                    help="PPO compute device (default: CUDA if available)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    start = C.TASK_START[a.task] if a.task_start else None
    if a.start_json:
        g = json.load(open(a.start_json))
        start = g["best"] if a.plain_best else (g.get("best_safe") or g["best"])
    fns = [make_env(a.task, a.seed, a.lines, a.centre, a.out, r, a.pixel_reflex, start, a.worlds, a.limit)
           for r in range(a.envs)]
    base = SubprocVecEnv(fns) if a.envs > 1 else DummyVecEnv(fns)
    venv = VecNormalize(base, norm_obs=True, norm_reward=True, gamma=C.GAMMA, clip_obs=10.0)
    venv.seed(a.seed)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=C.GAMMA,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=a.seed, verbose=0, device=("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)),
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=a.log_std_init))
    t = time.time()
    model.learn(total_timesteps=a.steps)
    model.save(os.path.join(a.out, "model"))
    venv.save(os.path.join(a.out, "vecnorm.pkl"))
    export_actor(model, venv, os.path.join(a.out, "actor.json"))
    info = {"task": a.task, "steps": a.steps, "seed": a.seed, "envs": a.envs, "lines": a.lines,
            "centre": a.centre, "pixel_reflex": a.pixel_reflex, "task_start": a.task_start,
            "start": start, "start_json": a.start_json, "log_std_init": a.log_std_init,
            "worlds": a.worlds, "limit_nN": a.limit,
            "device": str(model.device),   # the device PPO really used (SB3 falls back to cpu without CUDA)
            "wall_s": time.time() - t}
    json.dump(info, open(os.path.join(a.out, "train.json"), "w"), indent=1)
    venv.close()
    print(f"task {a.task}: {a.steps} steps in {time.time() - t:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
