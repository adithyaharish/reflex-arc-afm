"""
policies.py -- the tuners compared in evaluation and on the twin.

  NumpyActor   the trained PPO tuner (actor.json from train_ppo.py; numpy only)
  HoldPolicy   keeps every knob where it starts (action 0 = no change, reflex
               strengths at their approved start values). With reflexes and the
               emergency stop on this is the "reflexes only" baseline; with both
               off and start = the best fixed settings it is the "fixed settings"
               baseline.
"""
from __future__ import annotations

import json

import numpy as np

from . import config as C


class NumpyActor:
    def __init__(self, path):
        d = path if isinstance(path, dict) else json.load(open(path))   # dict: from the weights file
        self.layers = [(np.array(l["W"]), np.array(l["b"])) for l in d["layers"]]
        self.mean = np.array(d["obs_mean"])
        self.std = np.sqrt(np.array(d["obs_var"]) + d["obs_eps"])
        self.clip = d["obs_clip"]
        assert d["obs_names"] == C.OBS_NAMES and d["action_names"] == C.ACTION_NAMES
        self.squash = d.get("squash", "clip")     # actors before 2026-12-15 evening: clipped Gaussian

    def __call__(self, obs) -> np.ndarray:
        x = np.clip((np.asarray(obs, float) - self.mean) / self.std, -self.clip, self.clip)
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        u = W @ x + b
        if self.squash == "logistic":             # mean of u, mapped like the env (acrl/env.py)
            return 2.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0))) - 1.0
        return np.clip(u, -1.0, 1.0)


class HoldPolicy:
    def __call__(self, obs) -> np.ndarray:
        return np.zeros(len(C.ACTION_NAMES))
