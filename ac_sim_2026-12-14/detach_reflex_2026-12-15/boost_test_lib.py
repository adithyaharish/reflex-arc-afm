"""Detachment reflex (dynamic gain boost, Kodera et al. 2006) in simulator v3.
Part A: one step across a flat sample (trace goes DOWN at px 128, retrace goes UP).
  Trace-only metrics: detached pixels (raw amp error > half the gap), settle pixels
  (height error < 0.5 nm after offset removal), max height error, landing force
  (trace max force after the down-step). Retrace max force (up-step) for reference.
Part B: critical I gain on a flat sample with the boost on (does it destabilise?).
Part C: random samples (domain-randomised), whole-line effect: tracking error vs true
  height, max force, flips; boost off vs on."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, json, math, time
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from dataclasses import replace
import numpy as np
from ac_mode_sim import ACModeSim, SimConfig, Settings, flat_config, critical_gain, TAU_DOWN

OUT = _CODE_ROOT + "/ac_sim_2026-12-14/detach_reflex_2026-12-15/"

def trace_retrace(sim, s):
    """Like scan_line, but returns the trace and retrace passes separately (SI units)."""
    if not sim.engaged:
        sim.engage(s)
    cfg, p = sim.cfg, sim.cfg.probe
    T = sim.tables(s)
    j = sim.line % cfg.n_px
    hrow, mrow = sim.h[j], sim.mat[j]
    dt_px = 1.0 / (s.line_rate * 2 * cfg.n_px)
    dt_max = min(0.5 * p.tau * TAU_DOWN, cfg.loop.ctrl_period) if cfg.loop.enabled else 0.5 * p.tau * TAU_DOWN
    nsub = max(4, int(math.ceil(dt_px / dt_max)))
    dt = dt_px / nsub
    if sim._prev is not None:
        sim._pass(s, T, np.array([sim._prev[0], hrow[0]]), np.array([sim._prev[1], mrow[0]], np.int64), nsub, dt)
    tr = sim._pass(s, T, hrow, mrow, nsub, dt)
    rt = sim._pass(s, T, hrow[::-1].copy(), mrow[::-1].copy(), nsub, dt)
    sim._prev = (hrow[0], mrow[0])
    sim.line += 1
    return tr, rt, hrow

def step_case(A0, sp, step, rate, b, u, seed=1):
    cfg = SimConfig(n_steps=0, rough_rms=0.0, domain_frac=0.0)
    sim = ACModeSim(cfg, seed=seed)
    sim.h[:, :] = 0.0
    sim.h[:, :128] = step
    Ki = min(10000.0 * rate, 30000.0)
    s = Settings(A0=A0, setpoint=sp, Ki=Ki, Kp=0.1, line_rate=rate, boost=b, boost_u=u)
    for _ in range(3):
        trace_retrace(sim, s)
    tr, rt, h = trace_retrace(sim, s)
    gap = A0 * (1 - sp)
    err = tr["err"][128:]
    det = int(np.count_nonzero(err > 0.5 * gap))
    dd = (tr["z"] - h) * 1e9
    dd -= np.median(dd[20:100])
    d = np.abs(dd[128:])
    settle = int(np.argmax(d < 0.5)) if np.any(d < 0.5) else 128
    return dict(detached_px=det, settle_px=settle, max_h_err_nm=float(d.max()),
                landing_F_nN=float(tr["fmax"][128:140].max() * 1e9),
                trace_F_nN=float(tr["fmax"].max() * 1e9),
                upstep_F_nN=float(rt["fmax"].max() * 1e9))


def crit(A0, sp, b, u):
    sim = ACModeSim(flat_config(SimConfig()), seed=0)
    s = Settings(A0=A0, setpoint=sp, Kp=0.1, line_rate=1.0, boost=b, boost_u=u)
    return critical_gain(sim, s)[0]

def random_case(A0, sp, rate, b, u, n_seeds=8, n_lines=24):
    trk, fmx, det = [], [], []
    for seed in range(n_seeds):
        sim = ACModeSim(SimConfig(), seed=seed)
        sim.reset(seed, randomize=True)
        s = Settings(A0=A0, setpoint=sp, Ki=20 * 2 * 256 * rate, Kp=0.1, line_rate=rate, boost=b, boost_u=u)
        for i in range(n_lines):
            o = sim.scan_line(s)
            if i < 2:
                continue
            dd = o["height_trace_nm"] - o["true_height_nm"]
            trk.append(float(np.mean(np.abs(dd - np.median(dd)))))
            fmx.append(o["metrics"]["max_force_nN"])
            det.append(int(np.count_nonzero(o["amp_error_nm"] > 0.5 * A0 * 1e9 * (1 - sp))))
    return dict(track_mean_abs_nm=float(np.mean(trk)), max_force_median_nN=float(np.median(fmx)),
                max_force_p95_nN=float(np.percentile(fmx, 95)), detached_px_per_line=float(np.mean(det)))
