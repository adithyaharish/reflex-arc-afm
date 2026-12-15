"""
env.py -- gymnasium environment: one step = one scan line (trace + retrace).

Action (13, [-1, 1]): config.ACTION_NAMES. Observation (24): config.OBS_NAMES.
Reward per line (Kiru, final 2026-12-14), see loop.line_reward:
  r = -[45 Over + 5 Crash + 0.5 Reflex] - [w_E E + w_P P + w_T T + w_F Fmed + w_W W]
  Over  = share of pixels over the limit + mean relative excess   (TRUE force)
  Crash = crash pixels on the line, or the emergency stop fired after it
  Reflex= 1 if any reflex acted on this line (line level)
  E     = amp-error rms + trace-retrace rms (nm);  P = regime flips on the line
  T     = line time at the effective rate (s), so reflex slow-downs cost time
  Fmed  = median true peak force (nN);  W = share in the wrong regime (task 2/3)
The policy sees forces through a randomised read-out (gain bias per episode +
3 % noise per line; CHOICE, observation-noise randomisation as in Peng et al. 2018).

Evaluation: reset(options={"world_seed": w, "sample_seed": s}) gives the same world
and sample for every policy (worlds cached by seed).
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from . import config as C
from .controller import RuleSensors
from .loop import LineLoop, line_reward  # noqa: F401  (line_reward re-exported)
from .world import World, WorldPool, draw_config

EP_KEYS = ("ep_over", "ep_crash", "ep_reflex", "ep_E", "ep_P", "ep_T", "ep_Fmed", "ep_W", "ep_tracking",
           "ep_emergency", "ep_true_max_f")
INFO_KEYWORDS = EP_KEYS + ("ep_worst_true_f", "ep_limit", "ep_lines_over")
FORCE_GAIN_RANGE = (0.9, 1.1)    # CHOICE
FORCE_NOISE = 0.03               # CHOICE


class ACRLEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task: int = 1, seed: int = 0, lines: int = C.LINES_PER_IMAGE,
                 n_worlds: int = 6, refresh: int = 20, centre=None, pixel_reflex: bool = False,
                 sensors=None, limit_nN: float | None = None, start: dict | None = None,
                 reflexes: bool = True, emergency_stop: bool = True, worlds: str | None = None):
        super().__init__()
        assert task in C.TASKS
        self.task, self.lines = task, lines
        self.rng = np.random.default_rng(seed)
        self.centre, self.pixel_reflex, self.worlds = centre, pixel_reflex, worlds
        self.pool = WorldPool(self.rng, k=n_worlds, refresh=refresh, centre=centre,
                              pixel_reflex=pixel_reflex, kind=worlds)
        self.eval_worlds: dict[int, World] = {}
        self.sensors = sensors or RuleSensors()
        self.fixed_limit = limit_nN
        self.start = start                # overrides of config.START (baselines)
        self.use_reflexes, self.use_emergency = reflexes, emergency_stop
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(C.OBS_NAMES),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(C.ACTION_NAMES),), np.float32)

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        options = options or {}
        if "world_seed" in options:                       # evaluation: fixed world and sample
            ws = int(options["world_seed"])
            if ws not in self.eval_worlds:
                wr = np.random.default_rng(ws)
                self.eval_worlds[ws] = World(draw_config(wr, self.centre, self.worlds), int(wr.integers(1 << 31)),
                                             self.pixel_reflex, self.worlds)
            self.world = self.eval_worlds[ws]
            self.rng = np.random.default_rng(int(options.get("sample_seed", ws + 1)))
        else:
            if seed is not None:
                self.rng = np.random.default_rng(seed)
                self.pool.rng = self.rng
            self.world = self.pool.get()
        self.inst = self.world.inst
        self.sim = self.world.new_episode(self.rng)
        lo, hi = C.TASKS[self.task]["limit_nN"]
        if self.fixed_limit is not None:
            self.limit = float(self.fixed_limit)
        else:                                   # CHOICE: log-uniform over the task's range
            self.limit = float(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))
        self.force_gain = float(self.rng.uniform(*FORCE_GAIN_RANGE))
        self.loop = LineLoop(self.task, self.limit, self.inst, self.lines, self.start,
                             self.use_reflexes, self.use_emergency, self.sensors)
        self.ep = []
        return self.loop.begin(self.sim), {}

    def step(self, action):
        fg = self.force_gain * (1.0 + FORCE_NOISE * self.rng.standard_normal())
        obs, r, rec, out, last = self.loop.step(self.sim, action, force_gain=fg)
        self.ep.append(rec)
        truncated = self.loop.t >= self.lines
        info = {"rec": rec}
        if truncated:                     # episode summary (Monitor info_keywords)
            for key in EP_KEYS:
                src = {"ep_reflex": "reflex", "ep_tracking": "tracking"}.get(key, key[3:])
                info[key] = float(np.mean([e[src] for e in self.ep]))
            info["ep_worst_true_f"] = float(max(e["true_max_f"] for e in self.ep))
            info["ep_limit"] = self.limit
            info["ep_lines_over"] = float(np.mean([e["over"] > 0 for e in self.ep]))
        return obs, r, False, truncated, info
