import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
def win_flips(rep, w=10):
    f = np.flatnonzero(np.diff(rep.astype(np.int8)))
    return 0 if f.size == 0 else max(int(np.sum((f >= a) & (f < a + w))) for a in f)
for start in (dict(A0=10e-9), dict(setpoint=0.95)):
    for step in (1e-9, 2e-9):
        sim = ACModeSim(SimConfig(), seed=2); s = replace(Settings(), **start); sim.engage(s)
        bad = 0; F = []
        for i in range(25):
            o = sim.scan_line(s); trig = win_flips(o["repulsive"]) >= 3
            bad += trig; F.append(np.median(o["fmax_nN"]))
            if trig and s.A0 + step <= 30e-9:
                s = replace(s, A0=s.A0 + step)
        print(f"start {start}, +{step*1e9:.0f} nm per trigger: triggered lines {bad:2d}/25, final A0 {s.A0*1e9:.0f} nm, typical force first {F[0]:.1f} -> last {F[-1]:.1f} nN")
# alternative for the near-free-amplitude case: lower the setpoint
sim = ACModeSim(SimConfig(), seed=2); s = replace(Settings(), setpoint=0.95); sim.engage(s); bad = 0
for i in range(25):
    o = sim.scan_line(s); trig = win_flips(o["repulsive"]) >= 3; bad += trig
    if trig: s = replace(s, setpoint=max(0.4, s.setpoint - 0.02))
print(f"start sp 0.95, lower setpoint 0.02 per trigger: triggered lines {bad}/25, final setpoint {s.setpoint:.2f}")
