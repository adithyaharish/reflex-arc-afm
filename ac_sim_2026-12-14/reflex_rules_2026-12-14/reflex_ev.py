import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
def win_flips(rep, w=10):
    f = np.flatnonzero(np.diff(rep.astype(np.int8)))
    if f.size == 0: return 0
    return max(int(np.sum((f >= a) & (f < a + w))) for a in f)
print("== 1. flips within any 10-pixel window (max per line), 30 lines")
for lab, kw in [("nominal A0 20 sp 0.8", dict()), ("A0 10 sp 0.8", dict(A0=10e-9)), ("A0 20 sp 0.95", dict(setpoint=0.95)),
                ("A0 12", dict(A0=12e-9)), ("A0 14", dict(A0=14e-9)), ("A0 16", dict(A0=16e-9))]:
    sim = ACModeSim(SimConfig(), seed=2); s = replace(Settings(), **kw); sim.engage(s)
    w, tot, fr = [], [], []
    for _ in range(30):
        o = sim.scan_line(s); w.append(win_flips(o["repulsive"])); tot.append(o["metrics"]["regime_flips"]); fr.append(o["metrics"]["frac_repulsive"])
    w = np.array(w)
    print(f"{lab:22s} flips/line median {np.median(tot):5.0f} | max flips in 10 px: median {np.median(w):.0f}, lines with >=3: {np.mean(w>=3)*100:4.0f} %, >=5: {np.mean(w>=5)*100:4.0f} % | repulsive {np.median(fr)*100:.0f} %")
print("== 2. ringing reflex: start oscillating (Ki 90k), cut per line when ringing > 10x quiet level")
for cut in (0.85, 0.7, 0.5, 0.45):
    sim = ACModeSim(SimConfig(), seed=2); s = replace(Settings(), Ki=90000.0); sim.engage(s)
    quiet = 0.003; bad = 0; fmax = []; kis = []
    for i in range(20):
        o = sim.scan_line(s); m = o["metrics"]
        osc = m["ringing_nm"] > 10 * quiet or m["sub_pixel_ripple_nm"] > 0.1
        bad += osc; fmax.append(m["max_force_nN"]); kis.append(s.Ki)
        if m["ringing_nm"] > 10 * quiet:
            s = replace(s, Ki=s.Ki * cut)
    print(f"cut x{cut}: oscillating lines {bad:2d}/20, worst force over those 20 lines {max(fmax):7.0f} nN, final Ki {s.Ki:7.0f}")
print("== 3. worst force vs scan rate (stepped sample, Ki 300): fit exponent")
r = np.array([0.25, 0.5, 1, 2, 4, 8]); F = []
for lr in r:
    sim = ACModeSim(SimConfig(), seed=2); s = replace(Settings(), line_rate=float(lr)); sim.engage(s)
    F.append(max(sim.scan_line(s)["metrics"]["max_force_nN"] for _ in range(20)))
F = np.array(F); print("rates", r, "worst F", F.round(1), "exponent", np.polyfit(np.log(r[2:]), np.log(F[2:]), 1)[0].round(2))
print("== 4. typical (median) peak force vs setpoint, flat sample")
for sp in (0.75, 0.8, 0.85, 0.9, 0.95):
    sim = ACModeSim(flat_config(), seed=2); s = replace(Settings(), setpoint=sp); sim.engage(s)
    o = [sim.scan_line(s)["fmax_nN"] for _ in range(8)][2:]
    print(sp, round(float(np.median(np.concatenate(o))), 2))
