"""
loop.py -- one image, line by line, on ANY backend (our simulator, a SimBackend fake
twin, or the TwinBackend). The training environment and the deployment / transfer-gate
runs share this code, so what is trained is exactly what runs on the twin.

Backend needs: engage(Settings) and scan_line(Settings) -> dict with the arrays
height_trace_nm, height_retrace_nm, amp_error_nm, phase_deg, fmax_nN.
Optional: "metrics": {"crash_pixels", "tracking_rms_nm"} (simulator only).
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .controller import (Instrument, Knobs, ReflexState, RuleSensors, apply_action, arbitrate,
                         effective_settings, emergency, observation, safe_knobs, summarise)

NO_FIRE = {"force": 0, "ringing": 0, "regime": 0, "detach": 0}


def line_reward(task: int, out: dict, last: dict, eff: Knobs, fired: dict, crashed: bool,
                limit_nN: float) -> tuple[float, dict]:
    """Kiru's final reward (2026-12-14). Uses the backend's per-pixel peak force
    (true force in the simulator; the twin's reported max force on the twin)."""
    w = C.TASKS[task]
    f = np.asarray(out["fmax_nN"], float)
    # SAFEGUARD (2026-12-15, approved by Kiru): the relative excess per pixel is capped at
    # OVER_EXCESS_CAP. Only matters above 11 x the limit, i.e. after a crash, where the
    # simulator's Hertz force is unphysical (up to 1e12 nN seen) and one such line wrecked
    # the reward scaling of a whole training run. Such a line still costs >= 45 x 11 = 495.
    over = float(np.mean(f > limit_nN) + np.mean(np.clip(f / limit_nN - 1.0, 0.0, C.OVER_EXCESS_CAP)))
    reflex = float(any(fired.values()))
    E = last["amp_err_rms"] + last["tr_rms"]
    P = float(last["flips"])
    T = 1.0 / eff.rate
    Fmed = float(np.median(f))
    rep = float(np.mean(np.asarray(out["phase_deg"]) < 90.0))
    W = {None: 0.0, "attractive": 1.0 - rep, "repulsive": rep}[w["wrong"]]
    safety = C.SAFETY["over"] * over + C.SAFETY["crash"] * float(crashed) + C.SAFETY["reflex"] * reflex
    goal = w["w_E"] * E + w["w_P"] * P + w["w_T"] * T + w["w_F"] * Fmed + w["w_W"] * W
    parts = {"over": over, "crash": float(crashed), "reflex": reflex, "E": E, "P": P, "T": T,
             "Fmed": Fmed, "W": W, "safety": safety, "goal": goal, "true_max_f": float(f.max()),
             "px_over": float(np.mean(f > limit_nN))}
    return -(safety + goal), parts


class LineLoop:
    def __init__(self, task: int, limit_nN: float, inst: Instrument, n_lines: int = C.LINES_PER_IMAGE,
                 start: dict | None = None, reflexes: bool = True, emergency_stop: bool = True,
                 sensors=None):
        self.task, self.limit, self.inst, self.n_lines = task, float(limit_nN), inst, n_lines
        self.start, self.use_reflexes, self.use_emergency = start, reflexes, emergency_stop
        self.sensors = sensors or RuleSensors()

    def begin(self, be, settle_lines: int = 1) -> np.ndarray:
        """Engage at the start settings; CHOICE: one settling line, not scored and not
        observed (in the simulator the first line after engage peaks at 50-250 nN)."""
        self.knobs = Knobs.start(self.inst, self.start)
        self.state = ReflexState()
        self.last, self.fired, self.t = None, dict(NO_FIRE), 0
        be.engage(self.knobs.settings())
        for _ in range(settle_lines):
            be.scan_line(self.knobs.settings())
        return observation(None, self.knobs, self.fired, self.limit, 0.0)

    def step(self, be, action, force_gain: float = 1.0):
        k = apply_action(self.knobs, action, self.inst)
        if self.use_reflexes:
            k, eff, fired = arbitrate(k, self.last, self.task, self.limit, self.inst, self.state, self.sensors)
        else:
            eff, fired = k.copy(), dict(NO_FIRE)
            eff.st["_boost"] = 0.0
        s = effective_settings(eff)
        out = be.scan_line(s)
        last = summarise(out, eff, self.limit, force_gain=force_gain)
        m = out.get("metrics") or out.get("sim_truth", {}).get("metrics", {})
        crashed_px = m.get("crash_pixels", 0) > 0
        emer = emergency(last, crashed_px, self.limit) if self.use_emergency else False
        r, parts = line_reward(self.task, out, last, eff, fired, crashed_px or emer, self.limit)
        if emer:
            k = safe_knobs(k, self.inst)
            self.state.force_on = False
        self.knobs, self.last, self.fired = k, last, fired
        self.t += 1
        obs = observation(last, k, fired, self.limit, self.t / self.n_lines)
        if not np.all(np.isfinite(obs)):
            obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        rec = {"t": self.t, "r": float(r), **parts, "emergency": float(emer),
               **{f"fired_{n}": v for n, v in fired.items()},
               "tracking": float(m.get("tracking_rms_nm", float("nan"))),
               "setpoint": k.setpoint, "A0": k.A0_sent_nm, "rate": k.rate, "ki": k.ki, "kp": k.kp,
               "trigger": k.trigger, "eff_rate": eff.rate, "eff_setpoint": eff.setpoint,
               "boost": eff.st.get("_boost", 0.0), "meas_max_f": last["max_f"], "share_rep": last["share_rep"],
               **{f"st_{n}": v for n, v in k.st.items() if not n.startswith("_")}}
        return obs, float(r), rec, out, last
