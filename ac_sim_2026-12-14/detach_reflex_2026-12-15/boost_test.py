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

res = {"A": [], "B": [], "C": []}
t0 = time.time()
print("PART A: one step, trace goes down")
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for step in (5e-9, 10e-9):
        for rate in (1.0, 4.0):
            for b, u in ((0, 0.3), (1, 0.3), (3, 0.3), (10, 0.3), (30, 0.3), (10, 0.1), (10, 0.5)):
                r = step_case(A0, sp, step, rate, b, u)
                r.update(mode=name, step_nm=step * 1e9, rate=rate, b=b, u=u)
                res["A"].append(r)
                print(f"{name:10s} step {step*1e9:3.0f} rate {rate:3.1f} b {b:4.1f} u {u:3.1f} | detached {r['detached_px']:2d} px  settle {r['settle_px']:3d}  "
                      f"max h err {r['max_h_err_nm']:5.2f} nm  landing F {r['landing_F_nN']:6.1f}  up-step F {r['upstep_F_nN']:6.1f} nN")

print("\nPART B: critical I gain on a flat sample (x1.25 steps)")
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for b in (0, 3, 10, 30):
        sim = ACModeSim(flat_config(SimConfig()), seed=0)
        s = Settings(A0=A0, setpoint=sp, Kp=0.1, line_rate=1.0, boost=b, boost_u=0.3)
        kc, base, at = critical_gain(sim, s)
        res["B"].append(dict(mode=name, b=b, Ki_crit=kc))
        print(f"{name:10s} b {b:4.1f}: Ki_crit = {kc:9.0f} /s")

print("\nPART C: random samples, 24 lines each, Ki = gain per pixel 20, Kp 0.1")
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for rate in (1.0, 3.0):
        rows = {}
        for b in (0, 3, 10):
            trk, fmx, flp, det = [], [], [], []
            for seed in range(8):
                sim = ACModeSim(SimConfig(), seed=seed)
                sim.reset(seed, randomize=True)
                Ki = 20 * 2 * 256 * rate
                s = Settings(A0=A0, setpoint=sp, Ki=Ki, Kp=0.1, line_rate=rate, boost=b, boost_u=0.3)
                for i in range(24):
                    o = sim.scan_line(s)
                    if i < 2:
                        continue
                    m = o["metrics"]
                    dd = o["height_trace_nm"] - o["true_height_nm"]
                    trk.append(float(np.mean(np.abs(dd - np.median(dd)))))
                    fmx.append(m["max_force_nN"]); flp.append(m["regime_flips"])
                    det.append(int(np.count_nonzero(o["amp_error_nm"] > 0.5 * A0 * 1e9 * (1 - sp))))
            rows[b] = dict(track_mean_abs_nm=float(np.mean(trk)), track_p95_nm=float(np.percentile(trk, 95)),
                           max_force_median_nN=float(np.median(fmx)), max_force_p95_nN=float(np.percentile(fmx, 95)),
                           flips_mean=float(np.mean(flp)), detached_px_per_line=float(np.mean(det)))
            r = rows[b]
            print(f"{name:10s} rate {rate:3.1f} b {b:4.1f} | tracking |err| mean {r['track_mean_abs_nm']:5.3f} nm (p95 line {r['track_p95_nm']:5.3f})  "
                  f"maxF median {r['max_force_median_nN']:6.1f} p95 {r['max_force_p95_nN']:6.1f} nN  flips {r['flips_mean']:5.1f}  detached px/line {r['detached_px_per_line']:5.2f}")
        res["C"].append(dict(mode=name, rate=rate, rows=rows))
json.dump(res, open(OUT + "boost_test_out.json", "w"), indent=1)
print(f"\n{time.time()-t0:.0f} s")
