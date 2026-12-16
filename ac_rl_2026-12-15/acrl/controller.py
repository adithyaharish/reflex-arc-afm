"""
controller.py -- the line-level 3.1 controller, backend-agnostic.

One line = one step. Before each line:
  1. the PPO tuner moves the 6 knobs (bounded steps) and sets the 7 reflex strengths;
  2. the reflex arbiter looks at the LAST line and may override the knobs for the
     next line (safety overrides goal). Priority: force > ringing > regime > detachment;
  3. the line is scanned with the effective settings.
After each line the non-learned emergency stop checks the line.

Only observables are used here (height trace/retrace, amplitude error, phase,
per-pixel max force), so the same code drives the simulator and the twin.

Rules and values: agreed with Kiru 2026-12-14 (see config.py). Values marked
CHOICE are implementation details not discussed with Kiru.
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders

import math
import sys
from dataclasses import dataclass, field, replace

import numpy as np

from . import config as C

SIM_DIR = _CODE_ROOT + "/ac_sim_2026-12-14"
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)
from ac_mode_sim import Settings, ringing_metric  # noqa: E402

FORCE_RATE_EXP = 0.5       # CHOICE: max force ~ rate^0.5 at fixed Ki ~10k (sim, 4 random worlds, rates 0.25-2:
                           # median exponent 0.51; 0.83 was measured at Ki 300 and made the reflex latch)
FORCE_SPEED_EXP = 1.2      # speed x min(s, (trigger/F)^1.2) (Kiru 2026-12-14)
FORCE_RELEASE = 0.9        # CHOICE: hysteresis, release when the prediction < 0.9 x trigger
FORCE_SP_CAP = 0.98        # CHOICE: force reflex may raise the setpoint up to here (temporary)
REGIME_FLIPS = 3           # >= 3 flips in any 10-px window (Kiru 2026-12-14)
REGIME_WINDOW = 10
DETACH_PX = 3              # CHOICE: detachment reflex fires on >= 3 detached pixels in the last line
DETACH_SP_STEP = 0.01      # CHOICE: line-level response, setpoint - 0.01 x b (Umeda & Kodera: lower setpoint)
RING_JUMP = 10.0           # ringing > 10 x quiet level (as the critical-gain rule)
RING_FLOOR_NM = 0.01
RING_MIN_KI_FRAC = 0.25    # CHOICE (2026-12-15): the ringing rule only counts when Ki >= Ki_crit / 4.
                           # Below that the loop has a gain margin > 4 and cannot ring; in random
                           # rollouts 138/600 lines fired with Ki ~ 0.01 Ki_crit: poor tracking on rough
                           # samples raises the pixel-to-pixel error scatter, and cutting Ki made it worse.


# ----------------------------------------------------------------------------
# Instrument facts the controller needs (measured on day 1 on the twin)
# ----------------------------------------------------------------------------
@dataclass
class Instrument:
    ki_crit: float                 # critical I gain, our units (1/s)
    rate_max: float                # 1 / (2 N tau), lines/s
    quiet_ringing_nm: float        # ringing metric at a safe gain (noise floor)
    force_sigma_rel: float = 0.13  # relative error of the rule force sensor (robust sigma of log ratio,
                                   # sim, random actions, 511 line pairs; plain std 0.31). trigger_hi = 0.74
    pixel_reflex: bool = False     # True only in the simulator: detachment boost inside the scan
    scan_size_m: float | None = None   # fast-axis scan size: sets the tip-speed cap (C.TIP_SPEED_MAX)

    @property
    def ki_max(self) -> float:
        return 0.5 * self.ki_crit

    @property
    def ringing_threshold(self) -> float:
        return max(RING_JUMP * self.quiet_ringing_nm, RING_FLOOR_NM)

    @property
    def trigger_hi(self) -> float:
        return max(C.TRIGGER_LO, 1.0 - 2.0 * self.force_sigma_rel)

    @property
    def rate_hi(self) -> float:
        # tip-speed rule: never faster than C.TIP_SPEED_MAX, whatever the scan size (200 nm - 2 um)
        return max(C.RATE[0], min(C.RATE[1], self.rate_max, C.rate_for_tip_speed(self.scan_size_m)))


# ----------------------------------------------------------------------------
# Knobs (tuner state) and strengths
# ----------------------------------------------------------------------------
@dataclass
class Knobs:
    setpoint: float
    A0_nm: float                   # unquantised; quantised to 0.5 nm when sent
    rate: float
    ki: float
    kp: float
    trigger: float                 # fraction of the force limit
    st: dict = field(default_factory=lambda: {n: v[1] for n, v in C.STRENGTHS.items()})

    @classmethod
    def start(cls, inst: Instrument, over: dict | None = None) -> "Knobs":
        S = {**C.START, **(over or {})}
        k = cls(S["setpoint"], S["A0_nm"], S["rate"], C.ki_from_gpp(S["gain_per_pixel"], S["rate"]),
                S["kp"], S["trigger"])
        return k.clip(inst)

    def clip(self, inst: Instrument) -> "Knobs":
        self.setpoint = float(np.clip(self.setpoint, *C.SETPOINT))
        self.A0_nm = float(np.clip(self.A0_nm, *C.A0_NM))
        self.rate = float(np.clip(self.rate, C.RATE[0], inst.rate_hi))
        self.ki = float(np.clip(self.ki, C.KI_MIN, inst.ki_max))
        self.kp = float(np.clip(self.kp, *C.KP))
        self.trigger = float(np.clip(self.trigger, C.TRIGGER_LO, inst.trigger_hi))
        return self

    def copy(self) -> "Knobs":
        return replace(self, st=dict(self.st))

    @property
    def A0_sent_nm(self) -> float:
        return round(self.A0_nm / C.A0_QUANT_NM) * C.A0_QUANT_NM

    def settings(self) -> Settings:
        return Settings(A0=self.A0_sent_nm * 1e-9, setpoint=self.setpoint, Ki=self.ki, Kp=self.kp,
                        line_rate=self.rate, drive_drop=C.DRIVE_DROP)


def _set_direct(a: float, lo: float, start: float, hi: float) -> float:
    a = float(np.clip(a, -1.0, 1.0))
    return start + a * (hi - start) if a >= 0 else start + a * (start - lo)


def apply_action(k: Knobs, a, inst: Instrument) -> Knobs:
    """Tuner action (13 numbers in [-1, 1], order C.ACTION_NAMES) -> new knobs."""
    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    k = k.copy()
    k.setpoint += a[0] * C.STEP_SETPOINT
    k.A0_nm += a[1] * C.STEP_A0_NM
    k.rate *= C.STEP_RATE ** a[2]
    k.ki *= C.STEP_KI ** a[3]
    k.kp = _set_direct(a[4], C.KP[0], C.START["kp"], C.KP[1])
    k.trigger = _set_direct(a[5], C.TRIGGER_LO, min(C.START["trigger"], inst.trigger_hi), inst.trigger_hi)
    for i, n in enumerate(["s", "d", "m", "k", "c", "b", "u"]):
        k.st[n] = C.strength_from_action(n, a[6 + i])
    return k.clip(inst)


# ----------------------------------------------------------------------------
# Line summary from observables only
# ----------------------------------------------------------------------------
def max_flips_in_window(rep: np.ndarray, w: int = REGIME_WINDOW) -> int:
    f = np.flatnonzero(np.diff(np.asarray(rep).astype(np.int8)))
    if f.size == 0:
        return 0
    # flips whose index lies in [a, a + w) for each flip a (same as regime_ev.py)
    return int((np.searchsorted(f, f + w) - np.arange(f.size)).max())


def summarise(line: dict, eff: Knobs, limit_nN: float, force_gain: float = 1.0) -> dict:
    """Per-line numbers the tuner and the reflex sensors see. force_gain models a
    force-reading calibration error (1.0 on the twin; randomised in training)."""
    err = np.asarray(line["amp_error_nm"], float)
    ph = np.asarray(line["phase_deg"], float)
    zt = np.asarray(line["height_trace_nm"], float)
    zr = np.asarray(line["height_retrace_nm"], float)
    f = np.asarray(line["fmax_nN"], float) * force_gain
    rep = ph < 90.0
    gap = eff.A0_sent_nm * (1.0 - eff.setpoint)
    dz = np.diff(zt)
    return {
        "max_f": float(f.max()), "p95_f": float(np.percentile(f, 95)), "median_f": float(np.median(f)),
        "share_over": float(np.mean(f > limit_nN)),
        "amp_err_rms": float(np.sqrt(np.mean(err ** 2))),
        "tr_rms": float(np.std(zt - zr)),
        "mean_phase": float(np.mean(ph)),
        "share_rep": float(rep.mean()),
        "flips": int(np.count_nonzero(np.diff(rep.astype(np.int8)))),
        "max_flips_10": max_flips_in_window(rep),
        "steepest": float(np.abs(dz).max()),
        "rough": float(1.4826 * np.median(np.abs(dz - np.median(dz))) / math.sqrt(2)),
        "ringing": ringing_metric(err),
        "detached_px": int(np.count_nonzero(err > eff.st["u"] * gap)),
        "rate_eff": eff.rate, "sp_eff": eff.setpoint, "A0_eff": eff.A0_sent_nm, "ki_eff": eff.ki,
        "kp_eff": eff.kp, "limit": float(limit_nN),
    }


# ----------------------------------------------------------------------------
# Rule sensors (replaced by learned sensors in sensors.py when available)
# ----------------------------------------------------------------------------
class RuleSensors:
    """Fixed rules agreed with Kiru. Each returns a scalar the arbiter compares."""

    def force_pred(self, last: dict, k: Knobs) -> float:
        """Next line's max force at the tuner's rate, from the last line's max force."""
        return last["max_f"] * (k.rate / last["rate_eff"]) ** FORCE_RATE_EXP

    def ringing(self, last: dict, k: Knobs, inst: Instrument) -> bool:
        return bool(np.isfinite(last["ringing"]) and last["ringing"] > inst.ringing_threshold
                    and last["ki_eff"] >= RING_MIN_KI_FRAC * inst.ki_crit)

    def bistable(self, last: dict, k: Knobs) -> bool:
        return last["max_flips_10"] >= REGIME_FLIPS

    def detaching(self, last: dict, k: Knobs) -> bool:
        return last["detached_px"] >= DETACH_PX


# ----------------------------------------------------------------------------
# Reflex arbiter
# ----------------------------------------------------------------------------
@dataclass
class ReflexState:
    force_on: bool = False


def regime_direction(task: int, last: dict) -> int:
    """+1 = towards repulsive (A0 up / setpoint down), -1 = towards attractive.
    Task 2 wants repulsive, task 3 attractive, task 1 the majority of the last line
    (CHOICE: whole line; the rule said last 10 px, which at line level is the line's end)."""
    if task == 2:
        return +1
    if task == 3:
        return -1
    return +1 if last["share_rep"] >= 0.5 else -1


def arbitrate(k: Knobs, last: dict | None, task: int, limit_nN: float, inst: Instrument,
              state: ReflexState, sensors=None) -> tuple[Knobs, Knobs, dict]:
    """Returns (new tuner knobs incl. persistent reflex changes, effective knobs for the
    next line incl. temporary changes, fired flags)."""
    sensors = sensors or RuleSensors()
    fired = {"force": 0, "ringing": 0, "regime": 0, "detach": 0}
    k = k.copy()
    if last is None:
        return k, k.copy(), fired
    st = k.st

    # 1. force (temporary: speed and setpoint for the next line only; Ki unchanged)
    trig = k.trigger * limit_nN
    F = sensors.force_pred(last, k)
    on = F > (FORCE_RELEASE * trig if state.force_on else trig)
    upper = getattr(sensors, "force_upper", None)          # learned sensor: F_hat + 2 sigma_hat
    if upper is not None and upper(last, k) > limit_nN:    # CHOICE: also fire when the band crosses the limit
        on = True
    state.force_on = bool(on)
    speed = sp_up = 0.0
    if on:
        fired["force"] = 1
        speed = min(st["s"], (trig / max(F, 1e-9)) ** FORCE_SPEED_EXP)
        sp_up = st["d"]

    # 2. ringing (persistent: I gain x c)
    if sensors.ringing(last, k, inst):
        fired["ringing"] = 1
        k.ki *= st["c"]

    # 3. regime (persistent). Force has priority: on a force-reflex line the regime
    #    reflex may only move towards attractive (which also lowers force).
    if sensors.bistable(last, k):
        dirn = regime_direction(task, last)
        if not (on and dirn > 0):
            fired["regime"] = 1
            k.A0_nm += dirn * st["m"] * st["k"] * 2.0
            k.setpoint -= dirn * (1.0 - st["m"]) * st["k"] * 0.02

    k.clip(inst)
    eff = k.copy()
    if on:
        eff.rate = max(C.RATE[0], k.rate * speed)
        eff.setpoint = min(FORCE_SP_CAP, k.setpoint + sp_up)

    # 4. detachment (lowest priority; off while force or ringing reflex acts)
    blocked = on or fired["ringing"]
    if not blocked and not inst.pixel_reflex and sensors.detaching(last, k):
        fired["detach"] = 1
        eff.setpoint = max(C.SETPOINT[0], eff.setpoint - DETACH_SP_STEP * st["b"])
    eff.st = dict(st)
    eff.st["_boost"] = 0.0
    if inst.pixel_reflex and not blocked:
        # in-scan gain boost with the fixed headroom cap b <= Ki_crit / (2 Ki) - 1
        eff.st["_boost"] = min(st["b"], max(0.0, inst.ki_crit / (2.0 * eff.ki) - 1.0))
        if sensors.detaching(last, k):
            fired["detach"] = 1
    return k, eff, fired


def effective_settings(eff: Knobs) -> Settings:
    s = eff.settings()
    b = eff.st.get("_boost", 0.0)
    if b > 0:
        s = replace(s, boost=b, boost_u=eff.st["u"])
    return s


# ----------------------------------------------------------------------------
# Emergency stop (not learned)
# ----------------------------------------------------------------------------
def emergency(last: dict, crashed: bool, limit_nN: float) -> bool:
    return bool(crashed or last["max_f"] > C.EMERGENCY_FORCE_FACTOR * limit_nN)


def safe_knobs(k: Knobs, inst: Instrument) -> Knobs:
    """Safe settings after an emergency: setpoint +0.1, rate x0.5, and Ki scaled with the
    actual rate change so the gain per pixel stays the same, but not below SAFE_GPP_FLOOR.
    (CHOICE 2026-12-15: the first version halved Ki even at the rate floor, which drove the
    gain per pixel to ~0.8 and let the tip crash into steps.)"""
    k = k.copy()
    old_rate = k.rate
    k.setpoint += 0.10
    k.rate = max(C.RATE[0], k.rate * 0.5)
    k.ki = max(k.ki * k.rate / old_rate, C.ki_from_gpp(C.SAFE_GPP_FLOOR, k.rate))
    return k.clip(inst)


# ----------------------------------------------------------------------------
# Observation vector (order = C.OBS_NAMES)
# ----------------------------------------------------------------------------
def observation(last: dict | None, k: Knobs, fired: dict, limit_nN: float, progress: float) -> np.ndarray:
    gpp = C.gain_per_pixel(k.ki, k.rate)
    knob_part = [k.setpoint, k.A0_nm / 30.0, k.rate / 4.0, gpp / 50.0, k.kp / 0.3, k.trigger]
    if last is None:
        line_part = [0.0] * 16
    else:
        ring = last["ringing"] if np.isfinite(last["ringing"]) else 0.0
        cap = C.OBS_FORCE_CAP
        line_part = [
            min(last["max_f"] / limit_nN, cap), min(last["p95_f"] / limit_nN, cap), last["share_over"],
            last["amp_err_rms"], last["tr_rms"],
            (last["mean_phase"] - 90.0) / 90.0, last["share_rep"], last["flips"] / 100.0,
            last["steepest"], last["rough"], ring,
            fired["force"], fired["regime"], fired["ringing"], fired["detach"],
            last["detached_px"] / C.N_PX,
        ]
    v = np.array([limit_nN / 50.0] + line_part + knob_part + [progress], np.float32)
    assert v.size == len(C.OBS_NAMES)
    return v
