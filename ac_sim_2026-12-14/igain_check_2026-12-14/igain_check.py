"""(a) How much each knob moves the task-1 reward (main effects over the grid).
(b) Does the oscillation limit Ki_crit change with setpoint / free amplitude?"""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, json, itertools, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
avg = json.load(open("../reward_check_2026-12-14/profile_grid_terms.json"))
REF = dict(img=0.5, flips=50.0, time=1.0)
def r1(a, fl=20):
    return -(0.45 * a[f"over{fl}"] / 0.01 + 5 * a["crash"]) - (0.55 * a["img"] / 0.5 + 0.25 * a["flips"] / 50 + 0.20 * a["time"])
print("(a) main effect on task-1 reward (limit 20 nN): spread of the mean reward across each knob's levels")
for k in ("rate", "Ki", "sp", "A0"):
    lv = sorted(set(a[k] for a in avg))
    means = [np.mean([r1(a) for a in avg if a[k] == v]) for v in lv]
    print(f"  {k:4s}: levels {lv} -> mean reward {np.round(means, 2)}  spread {max(means) - min(means):.2f}")
# image error alone vs Ki at each rate
print("  image error (nm) vs Ki, per scan rate (median over other knobs):")
for lr in sorted(set(a["rate"] for a in avg)):
    row = [np.median([a["img"] for a in avg if a["rate"] == lr and a["Ki"] == ki]) for ki in sorted(set(a["Ki"] for a in avg))]
    print(f"    rate {lr:4.2f}: {np.round(row, 3)}")
print("(b) critical I gain (oscillation onset), flat sample, 1 line/s")
for sp, a0 in itertools.product((0.6, 0.8, 0.95), (5e-9, 20e-9, 30e-9)):
    sim = ACModeSim(flat_config(), seed=0)
    kc = critical_gain(sim, replace(Settings(), setpoint=sp, A0=a0))[0]
    print(f"  setpoint {sp:.2f}, A0 {a0*1e9:2.0f} nm: Ki_crit {kc:8.0f} /s")
