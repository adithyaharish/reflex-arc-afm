"""Grid of fixed settings with extra metrics (median force, share repulsive), for
checking reward share-profiles per 3.1 sub-task. Simulator only, 2 samples."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, itertools, json, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
rates = [0.25, 0.5, 1.0, 2.0, 4.0]; kis = [300.0, 1000.0, 3000.0, 10000.0, 30000.0]
sps = [0.6, 0.8, 0.9, 0.95]; a0s = [5e-9, 10e-9, 15e-9, 20e-9, 30e-9]; flims = [10.0, 20.0, 40.0]
out = {}
for seed in (2, 3):
    sim = ACModeSim(SimConfig(), seed=seed)
    for lr, ki, sp, a0 in itertools.product(rates, kis, sps, a0s):
        sim.rewind(); s = replace(Settings(), line_rate=lr, Ki=ki, setpoint=sp, A0=a0, Kp=0.2); sim.engage(s)
        lines = [sim.scan_line(s) for _ in range(6)][1:]
        F = np.concatenate([o["fmax_nN"] for o in lines])
        rec = dict(img=np.mean([o["metrics"]["amp_error_rms_nm"] + o["metrics"]["trace_retrace_rms_nm"] for o in lines]),
                   time=1.0 / lr, flips=np.mean([o["metrics"]["regime_flips"] for o in lines]),
                   rep=np.mean([o["metrics"]["frac_repulsive"] for o in lines]),
                   crash=np.mean([o["metrics"]["crash_pixels"] > 0 for o in lines]),
                   fmed=float(np.median(F)), fmax=float(F.max()))
        for fl in flims:
            rec[f"over{int(fl)}"] = float(np.mean(F > fl) + np.mean(np.maximum(0, F / fl - 1)))
        out.setdefault((lr, ki, sp, a0 * 1e9), []).append(rec)
avg = []
for k, v in out.items():
    avg.append(dict(rate=k[0], Ki=k[1], sp=k[2], A0=k[3], **{q: float(np.mean([x[q] for x in v])) for q in v[0]}))
json.dump(avg, open("profile_grid_terms.json", "w"))
print("combos", len(avg))
