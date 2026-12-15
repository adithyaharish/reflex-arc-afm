"""Reward sanity check: which FIXED settings score best under the proposed reward,
for several force limits and time weights. Simulator only (stepped sample, 2 seeds)."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, itertools, json, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace

def line_terms(o, flim):
    F = o["fmax_nN"]; m = o["metrics"]
    over = float(np.mean(F > flim) + np.mean(np.maximum(0.0, F / flim - 1.0)))
    img = m["amp_error_rms_nm"] + m["trace_retrace_rms_nm"]
    return over, img, m["line_time_s"], float(m["crash_pixels"] > 0), float(m["regime_flips"])

W = dict(F=20.0, I=1.0, T=0.2, R=0.5, C=5.0)
rates = [0.25, 0.5, 1.0, 2.0, 4.0]; kis = [300.0, 1000.0, 3000.0, 10000.0, 30000.0]
sps = [0.6, 0.8, 0.9]; a0s = [10e-9, 15e-9, 20e-9, 30e-9]; flims = [10.0, 20.0, 40.0]
rows = []
for seed in (2, 3):
    sim = ACModeSim(SimConfig(), seed=seed)
    for lr, ki, sp, a0 in itertools.product(rates, kis, sps, a0s):
        sim.rewind(); s = replace(Settings(), line_rate=lr, Ki=ki, setpoint=sp, A0=a0, Kp=0.2); sim.engage(s)
        outs = [sim.scan_line(s) for _ in range(6)][1:]
        for fl in flims:
            t = np.mean([line_terms(o, fl) for o in outs], axis=0)
            rows.append(dict(seed=seed, rate=lr, Ki=ki, sp=sp, A0=a0 * 1e9, flim=fl, over=t[0], img=t[1], time=t[2], crash=t[3], flips=t[4]))
import collections
agg = collections.defaultdict(list)
for r in rows:
    agg[(r["rate"], r["Ki"], r["sp"], r["A0"], r["flim"])].append(r)
avg = []
for k, v in agg.items():
    avg.append(dict(rate=k[0], Ki=k[1], sp=k[2], A0=k[3], flim=k[4], **{q: float(np.mean([x[q] for x in v])) for q in ("over", "img", "time", "crash", "flips")}))
json.dump(avg, open(_CODE_ROOT + "/ac_sim_2026-12-14/reward_check_2026-12-14/grid_terms.json", "w"))
def R(a, wT=W["T"], wF=W["F"]):
    return -wF * a["over"] - W["I"] * a["img"] - wT * a["time"] - W["C"] * a["crash"]
for wT in (0.05, 0.2, 0.5, 1.0):
    print(f"== time weight {wT}")
    for fl in flims:
        c = [a for a in avg if a["flim"] == fl]
        b = max(c, key=lambda a: R(a, wT))
        print(f"  limit {fl:4.0f} nN: best rate {b['rate']:.2f}/s Ki {b['Ki']:6.0f} sp {b['sp']:.1f} A0 {b['A0']:.0f} nm | over {b['over']:.3f} img {b['img']:.3f} nm time {b['time']:.2f} s crash {b['crash']:.1f} | reward {R(b, wT):.3f}")
print("== no force term (wF=0), time weight 0.2")
for fl in (20.0,):
    c = [a for a in avg if a["flim"] == fl]
    b = max(c, key=lambda a: R(a, 0.2, 0.0))
    print(f"  best rate {b['rate']:.2f}/s Ki {b['Ki']:.0f} sp {b['sp']:.1f} A0 {b['A0']:.0f} | over(20 nN) {b['over']:.3f} img {b['img']:.3f}")
