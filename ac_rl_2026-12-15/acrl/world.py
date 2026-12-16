"""
world.py -- simulated instruments for training (a pool of randomised "worlds").

A world = one draw of the instrument (lever f0, Q, k, tip radius, materials, loop
delays). Building the simulator's lookup tables costs ~0.7 s per free amplitude,
so each world keeps its own ACModeSim and table cache, and only the cheap things
change per episode: sample topography, noise, force-reading calibration.

Per world we also measure, the same way as on the twin (twin_probe probe.py):
  Ki_crit (raise the gain until the ringing metric jumps) and the quiet ringing level.

Centre of the randomisation: our default SimConfig until the twin is fitted; then
pass the fitted config (twin_probe fit.py) as `centre` -> random_config_centred.

kind="v4" (2026-12-15, after the official rubric): worlds drawn with random_config_v4,
i.e. the three probes (AC240 / AC160 / AC55), all sample types, scan sizes 200 nm - 2 um
and the tip shape. The instrument (probe, materials) is fixed per world; the sample type,
scan size and features are redrawn every episode. Frames stay 256 x 256 (the controller's
gain-per-pixel conversion assumes 256 points).
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders

import math
import sys
from dataclasses import replace

import numpy as np

from .controller import SIM_DIR, Instrument  # noqa: F401  (sets sys.path)

PROBE_DIR = _CODE_ROOT + "/twin_probe_2026-12-15"
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)
from ac_mode_sim import ACModeSim, SimConfig, Settings, make_sample, random_config, random_config_v4  # noqa: E402
from ac_mode_sim import random_config_v5  # noqa: E402
from backends import SimBackend  # noqa: E402
from fit import random_config_centred  # noqa: E402
from probe import find_critical_gain  # noqa: E402

from . import config as C  # noqa: E402

KI_PROBE_SETTINGS = Settings(A0=15e-9, setpoint=0.8, Kp=0.1, line_rate=1.0)   # as run_probes


V4_SAMPLE_FIELDS = ("sample", "size", "size_slow", "n_lines", "feature_height", "feature_period",
                    "feature_density", "step_height", "n_steps", "rough_rms", "rough_corr",
                    "domain_frac", "domain_corr")
# v5 (twin-fitted, 2026-12-15): the sample also carries the twin's geometry and moduli
V5_SAMPLE_FIELDS = V4_SAMPLE_FIELDS + ("duty", "sidewall_deg", "blaze_deg", "orientation_deg")


class World:
    def __init__(self, cfg: SimConfig, seed: int, pixel_reflex: bool = False, kind: str | None = None):
        self.cfg = cfg
        self.seed = seed
        self.kind = kind
        # v4: probe the critical gain on terraces (steps excite ringing; a flat or TipCheck
        # sample can read far too high), as on the twin where we use a grating
        pcfg = replace(cfg, sample="terraces", size=1e-6, size_slow=None, n_lines=cfg.n_px,
                       tip_dilation=False, twin_geometry=False) if kind in ("v4", "v5") else cfg
        be = SimBackend(pcfg, seed=seed, repeat_row=0)
        res = find_critical_gain(be, KI_PROBE_SETTINGS)
        stable = [r for (_, r, bad) in res["tests"] if not bad]
        self.sim: ACModeSim = be.sim          # keep its table cache
        p = cfg.probe
        self.inst = Instrument(ki_crit=float(min(res["Ki_crit"], 1e6)),
                               rate_max=C.rate_max(p.f0, p.Q),
                               quiet_ringing_nm=float(min(stable)) if stable else 0.001,
                               pixel_reflex=pixel_reflex, scan_size_m=cfg.size)
        self.episodes = 0

    def new_episode(self, rng: np.random.Generator) -> ACModeSim:
        """Fresh sample (topography, domains, noise) on the same instrument."""
        if self.kind == "v5":                                  # twin-fitted: new sample, size, moduli
            p = self.cfg.probe
            name = min(("AC240", "AC160", "AC55"), key=lambda n: abs(math.log(p.k / _PRESET_K[n])))
            d = _square(random_config_v5(rng, probe=name, n_px_choices=(self.cfg.n_px,)))
            m0 = self.cfg.materials[0]                         # keep this world's force law
            mats = tuple(replace(m, H=m0.H, gamma_nc=m0.gamma_nc, lam_nc=m0.lam_nc) for m in d.materials)
            cfg = replace(self.cfg, materials=mats, **{k: getattr(d, k) for k in V5_SAMPLE_FIELDS},
                          amp_noise=self.cfg.amp_noise * rng.uniform(0.7, 1.3))
            return self._install(cfg, rng)
        if self.kind == "v4":                                  # new sample type, size and features
            d = _square(random_config_v4(rng, probe=None, n_px_choices=(self.cfg.n_px,)))
            cfg = replace(self.cfg, **{k: getattr(d, k) for k in V4_SAMPLE_FIELDS},
                          amp_noise=self.cfg.amp_noise * rng.uniform(0.7, 1.3))
            sim = self.sim
            sim.cfg = cfg
            sim.rng = np.random.default_rng(int(rng.integers(1 << 31)))
            sim.h, sim.mat = make_sample(cfg, sim.rng)
            sim.rewind()
            self.inst.scan_size_m = cfg.size                   # tip-speed rule follows the scan size
            self.episodes += 1
            return sim
        samp = random_config(rng, SimConfig())                 # sample ranges only are used
        cfg = replace(self.cfg, step_height=samp.step_height, n_steps=samp.n_steps,
                      rough_rms=samp.rough_rms, rough_corr=samp.rough_corr,
                      domain_frac=samp.domain_frac,
                      amp_noise=self.cfg.amp_noise * rng.uniform(0.7, 1.3))
        sim = self.sim
        sim.cfg = cfg
        sim.rng = np.random.default_rng(int(rng.integers(1 << 31)))
        sim.h, sim.mat = make_sample(cfg, sim.rng)
        sim.rewind()
        self.episodes += 1
        return sim

    def _install(self, cfg: SimConfig, rng: np.random.Generator) -> ACModeSim:
        sim = self.sim
        if cfg.materials != sim.cfg.materials:
            sim._tables = {}                                   # tables depend on the moduli
        sim.cfg = cfg
        sim.rng = np.random.default_rng(int(rng.integers(1 << 31)))
        sim.h, sim.mat = make_sample(cfg, sim.rng)
        sim.rewind()
        self.inst.scan_size_m = cfg.size                       # tip-speed rule follows the scan size
        self.episodes += 1
        return sim


_PRESET_K = {"AC240": 3.43, "AC160": 26.0, "AC55": 85.0}
V5_PROBES = ("AC240", "AC160")   # training / pick / eval probes on v5 worlds


def _square(cfg: SimConfig) -> SimConfig:
    """256 x 256 square frame (the controller assumes 256 points; one image = 256 lines)."""
    return replace(cfg, n_px=256, n_lines=256, size_slow=cfg.size)


def draw_config(rng: np.random.Generator, centre: SimConfig | None = None, kind: str | None = None) -> SimConfig:
    if kind == "v5":
        if centre is not None:
            raise ValueError("kind='v5' already centres on the twin fit; no --centre")
        # AC55 (k 85 N/m) left out: the problem scripts run it on a fixed rule, not PPO (Kiru 2026-12-15)
        probe = str(rng.choice(list(V5_PROBES)))
        return _square(random_config_v5(rng, probe=probe, n_px_choices=(256,)))
    if kind == "v4":
        if centre is not None:
            raise ValueError("kind='v4' and a fitted centre cannot be combined yet")
        return _square(random_config_v4(rng, n_px_choices=(256,)))
    if centre is None:
        return random_config(rng, SimConfig())
    return random_config_centred(rng, centre)


class WorldPool:
    """K worlds; every `refresh` episodes one world is replaced by a new draw, so the
    variety grows during training while table builds stay cheap."""

    def __init__(self, rng: np.random.Generator, k: int = 6, refresh: int = 10,
                 centre: SimConfig | None = None, pixel_reflex: bool = False, kind: str | None = None):
        self.rng, self.k, self.refresh, self.kind = rng, k, refresh, kind
        self.centre, self.pixel_reflex = centre, pixel_reflex
        self.worlds: list[World] = []
        self.n_episodes = 0

    def _new(self) -> World:
        return World(draw_config(self.rng, self.centre, self.kind), int(self.rng.integers(1 << 31)),
                     self.pixel_reflex, self.kind)

    def get(self) -> World:
        if len(self.worlds) < self.k:
            w = self._new()
            self.worlds.append(w)
        else:
            if self.refresh and self.n_episodes % self.refresh == 0 and self.n_episodes > 0:
                self.worlds[int(self.rng.integers(self.k))] = self._new()
            w = self.worlds[int(self.rng.integers(self.k))]
        self.n_episodes += 1
        return w
