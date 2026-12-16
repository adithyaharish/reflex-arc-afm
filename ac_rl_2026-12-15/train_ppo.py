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

Best checkpoint (Kiru 2026-12-15): every --ckpt-every steps the current policy is scored on
--ckpt-worlds held-out worlds (seeds 400000+, apart from the pick's validation 200000+ and
test 100000+ worlds) and the best one so far is kept in --out/best_ckpt/ (actor.json,
model.zip, vecnorm.pkl, train.json). Rank = pick_best_seed's rule: problems 1 and 3 (fixed
--limit) safe-first (worlds over, share over, return); otherwise highest return. Stiff-lever
worlds (k >= 50 N/m, AC55 class) are skipped by default, since the problem scripts run AC55
on the fixed 1 nm rule (Kiru 2026-12-15), not on PPO. Log: --out/ckpt_evals.json.
  --ckpt-every 0 switches it off.
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # folder that holds the ac_* folders

import argparse
import json
import os
import sys
import time

import numpy as np
try:  # training needs torch + stable-baselines3; running on the twin does not
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
except ImportError:  # pragma: no cover
    torch = PPO = Monitor = SubprocVecEnv = DummyVecEnv = VecNormalize = None
    BaseCallback = object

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


def make_env(task, seed, lines, centre_path, out, rank, pixel_reflex, start, worlds=None, limit=None,
             reward=C.REWARD_VERSION, squash=C.ACTION_SQUASH):
    def _f():
        torch.set_num_threads(1)
        env = ACRLEnv(task=task, seed=seed * 1000 + rank, lines=lines, centre=load_centre(centre_path),
                      pixel_reflex=pixel_reflex, start=start, worlds=worlds, limit_nN=limit,
                      reward=reward, action_squash=squash)
        return Monitor(env, filename=os.path.join(out, f"monitor_{rank}"), info_keywords=INFO_KEYWORDS)
    return _f


def export_actor(model, venv: VecNormalize, path, squash: str = "clip"):
    """Deterministic actor (mean action) as plain weights + observation normalisation,
    so deployment needs only numpy (acrl/policies.py NumpyActor)."""
    pn = model.policy.mlp_extractor.policy_net
    lin = [m for m in pn if isinstance(m, torch.nn.Linear)] + [model.policy.action_net]
    rms = venv.obs_rms
    out = {"layers": [{"W": l.weight.detach().cpu().numpy().tolist(),
                       "b": l.bias.detach().cpu().numpy().tolist()} for l in lin],
           "activation": "tanh", "clip": [-1, 1],
           "obs_mean": rms.mean.tolist(), "obs_var": rms.var.tolist(), "obs_eps": venv.epsilon,
           "obs_clip": venv.clip_obs, "obs_names": C.OBS_NAMES, "action_names": C.ACTION_NAMES,
           "squash": squash}
    with open(path, "w") as f:
        json.dump(out, f)


CKPT_BASE = 400000          # checkpoint-selection worlds (pick_best_seed uses 200000+ and 100000+)
STIFF_K = 50.0              # N/m; same threshold as problems_2026-12-15/p123_scan/run_scan.py


def ckpt_world_seeds(n: int, skip_stiff: bool = True, kind: str | None = "v4") -> list[int]:
    """The first n world seeds from CKPT_BASE (without stiff levers if skip_stiff)."""
    from acrl.world import draw_config
    out, w = [], CKPT_BASE
    while len(out) < n:
        if not skip_stiff or draw_config(np.random.default_rng(w), None, kind or "v4").probe.k < STIFF_K:
            out.append(w)
        w += 1
    return out


def ckpt_rank_key(t: dict, capped: bool):
    if capped:
        return (t["worlds_over"], t["px_over_share"], -t["return"])
    return (-t["return"],)


class ClampLogStd(BaseCallback):
    """Exploration noise kept in [0.08, 1] (config.LOG_STD_RANGE; insect code), clamped before
    every rollout, i.e. after every PPO update."""

    def _on_rollout_start(self) -> None:
        with torch.no_grad():
            self.model.policy.log_std.clamp_(*C.LOG_STD_RANGE)

    def _on_step(self) -> bool:
        return True


def pin_start(model):
    """Start the policy AT the grid's best fixed setting: action 0 = hold the knobs (and the
    approved reflex strengths), so the action head gets bias 0 and near-zero weights."""
    with torch.no_grad():
        model.policy.action_net.bias.zero_()
        model.policy.action_net.weight.mul_(0.1)        # SB3 init gain 0.01 -> 0.001
        model.policy.log_std.clamp_(*C.LOG_STD_RANGE)


class BestSafeCheckpoint(BaseCallback):
    """Score the current deterministic policy on fixed held-out worlds every `every` steps;
    keep the best by the pick rule in out/best_ckpt/."""

    def __init__(self, a, start, venv: VecNormalize, worlds: list[int]):
        super().__init__()
        self.a, self.start, self.venv, self.worlds = a, start, venv, worlds
        self.capped = a.limit is not None and a.task in (1, 3)
        self.dir = os.path.join(a.out, "best_ckpt")
        self.best, self.log, self.next_at = None, [], a.ckpt_every

    def _score(self) -> dict:
        from multiprocessing import get_context
        from evaluate import _eval_job
        tmp = os.path.join(self.a.out, "_ckpt_tmp")
        os.makedirs(tmp, exist_ok=True)
        export_actor(self.model, self.venv, os.path.join(tmp, "actor.json"), self.a.action_squash)
        json.dump({"start": self.start}, open(os.path.join(tmp, "train.json"), "w"))
        jobs = [(self.a.task, self.a.limit, w, self.a.lines, "ppo", self.start, os.path.join(tmp, "actor.json"),
                 None, self.a.centre, self.a.worlds, self.a.reward) for w in self.worlds]
        with get_context("fork" if sys.platform.startswith("linux") else "spawn").Pool(
                self.a.ckpt_procs, maxtasksperchild=1) as p:
            eps = [ep for (_, ep) in p.map(_eval_job, jobs)]
        return {"steps": int(self.num_timesteps),
                "return": float(np.mean([e["return"] for e in eps])),
                "px_over_share": float(np.mean([e["px_over_share"] for e in eps])),
                "worlds_over": int(sum(e["px_over_share"] > 0 for e in eps)),
                "worst_force_over_limit": float(max(e["worst_force_over_limit"] for e in eps)),
                "image_time_s": float(np.mean([e["image_time_s"] for e in eps])),
                "image_error_nm": float(np.mean([e["image_error_nm"] for e in eps]))}

    def evaluate_now(self):
        t = self._score()
        better = self.best is None or ckpt_rank_key(t, self.capped) < ckpt_rank_key(self.best, self.capped)
        t["kept"] = bool(better)
        self.log.append(t)
        if better:
            self.best = t
            os.makedirs(self.dir, exist_ok=True)
            self.model.save(os.path.join(self.dir, "model"))
            self.venv.save(os.path.join(self.dir, "vecnorm.pkl"))
            export_actor(self.model, self.venv, os.path.join(self.dir, "actor.json"), self.a.action_squash)
        json.dump({"worlds": self.worlds, "rule": "safe-first" if self.capped else "return",
                   "best": self.best, "evals": self.log},
                  open(os.path.join(self.a.out, "ckpt_evals.json"), "w"), indent=1)
        print(f"  ckpt @ {t['steps']}: return {t['return']:.1f}, worlds over {t['worlds_over']}/{len(self.worlds)}, "
              f"share over {t['px_over_share']:.4f}{'  <- kept' if better else ''}", flush=True)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_at:
            self.next_at += self.a.ckpt_every
            self.evaluate_now()
        return True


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
    ap.add_argument("--worlds", default=None, choices=[None, "v4", "v5"],
                    help="v4: probes AC240/AC160/AC55, all sample types, 200 nm - 2 um (official rubric)")
    ap.add_argument("--limit", type=float, default=None,
                    help="fixed force limit (nN) instead of the task's range; the rubric fixes 10 nN for problems 1 and 3")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "cuda:0", "mps"],
                    help="PPO compute device (default: CUDA if available)")
    ap.add_argument("--reward", default=C.REWARD_VERSION, choices=["v1", "v2"],
                    help="v2 (default, Kiru 2026-12-15) = v1 + worst-pixel barrier + over-limit streak penalty")
    ap.add_argument("--action-squash", default=C.ACTION_SQUASH, choices=["logistic", "clip"],
                    help="logistic (default, 2026-12-15) = bounded logistic-normal actions; clip = old clipped Gaussian")
    ap.add_argument("--ckpt-every", type=int, default=25_000,
                    help="score the policy every N steps and keep the best in out/best_ckpt (0 = off)")
    ap.add_argument("--ckpt-worlds", type=int, default=6, help="held-out worlds per checkpoint score")
    ap.add_argument("--ckpt-procs", type=int, default=4, help="processes for the checkpoint score")
    ap.add_argument("--ckpt-include-stiff", action="store_true",
                    help="also score on stiff-lever (AC55) worlds (default: skipped, AC55 uses the fixed rule)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    start = C.TASK_START[a.task] if a.task_start else None
    if a.start_json:
        g = json.load(open(a.start_json))
        start = g["best"] if a.plain_best else (g.get("best_safe") or g["best"])
    fns = [make_env(a.task, a.seed, a.lines, a.centre, a.out, r, a.pixel_reflex, start, a.worlds, a.limit, a.reward, a.action_squash)
           for r in range(a.envs)]
    base = SubprocVecEnv(fns) if a.envs > 1 else DummyVecEnv(fns)
    venv = VecNormalize(base, norm_obs=True, norm_reward=True, gamma=C.GAMMA, clip_obs=10.0)
    venv.seed(a.seed)
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=256, n_epochs=10, learning_rate=3e-4, gamma=C.GAMMA,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=a.seed, verbose=0, device=("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device)),
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=a.log_std_init))
    t = time.time()
    pin_start(model)
    cb = None
    if a.ckpt_every > 0:
        cb = BestSafeCheckpoint(a, start, venv, ckpt_world_seeds(a.ckpt_worlds, not a.ckpt_include_stiff, a.worlds))
    model.learn(total_timesteps=a.steps, callback=[ClampLogStd()] + ([cb] if cb is not None else []))
    if cb is not None and (not cb.log or cb.log[-1]["steps"] != model.num_timesteps):
        cb.evaluate_now()                  # the final policy is a candidate too
    model.save(os.path.join(a.out, "model"))
    venv.save(os.path.join(a.out, "vecnorm.pkl"))
    export_actor(model, venv, os.path.join(a.out, "actor.json"), a.action_squash)
    info = {"task": a.task, "steps": a.steps, "seed": a.seed, "envs": a.envs, "lines": a.lines,
            "centre": a.centre, "pixel_reflex": a.pixel_reflex, "task_start": a.task_start,
            "start": start, "start_json": a.start_json, "log_std_init": a.log_std_init,
            "worlds": a.worlds, "limit_nN": a.limit, "reward": a.reward, "action_squash": a.action_squash,
            "log_std_range": list(C.LOG_STD_RANGE), "reward_scale": C.REWARD_SCALE if a.reward == "v2" else 1.0,
            "ckpt": None if cb is None else {"every": a.ckpt_every, "worlds": cb.worlds, "best": cb.best},
            "device": str(model.device),   # the device PPO really used (SB3 falls back to cpu without CUDA)
            "wall_s": time.time() - t}
    json.dump(info, open(os.path.join(a.out, "train.json"), "w"), indent=1)
    if cb is not None and os.path.isdir(cb.dir):     # evaluate/pick read the start settings from here
        json.dump({**info, "ckpt_steps": cb.best["steps"]}, open(os.path.join(cb.dir, "train.json"), "w"), indent=1)
    import shutil
    shutil.rmtree(os.path.join(a.out, "_ckpt_tmp"), ignore_errors=True)
    venv.close()
    print(f"task {a.task}: {a.steps} steps in {time.time() - t:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
