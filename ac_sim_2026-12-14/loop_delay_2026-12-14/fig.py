import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
kis = np.geomspace(100, 128000, 22)
res = {}
for lab, cfg in [("with delays (new)", SimConfig()), ("without delays (old)", SimConfig(loop=Loop(enabled=False)))]:
    sim = ACModeSim(cfg, seed=2); tr, fm = [], []
    for ki in kis:
        sim.rewind(); s = replace(Settings(), Ki=float(ki)); sim.engage(s)
        ms = [sim.scan_line(s)["metrics"] for _ in range(6)][1:]
        tr.append(np.median([m["trace_retrace_rms_nm"] for m in ms])); fm.append(max(m["max_force_nN"] for m in ms))
    res[lab] = (np.array(tr), np.array(fm))
kc = critical_gain(ACModeSim(flat_config(), seed=0), Settings())[0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for lab, (tr, fm) in res.items():
    st = "-o" if "new" in lab else "--s"
    ax[0].loglog(kis, tr, st, ms=4, label=lab); ax[1].loglog(kis, fm, st, ms=4, label=lab)
for a in ax:
    a.axvline(kc, color="red", lw=1); a.set_xlabel("I gain Ki (1/s, our units)")
    a.text(kc * 0.93, a.get_ylim()[1] * 0.6, f"oscillation starts\n~{kc/1000:.0f}k /s (assumed delays)", color="red", ha="right", fontsize=8)
ax[0].set_ylabel("trace-retrace mismatch (nm)  lower = better"); ax[0].set_title("Image error vs gain")
ax[1].set_ylabel("worst peak force (nN)"); ax[1].set_title("Worst force vs gain")
ax[0].legend(fontsize=8)
fig.suptitle("SIMULATED (our quick AC simulator, stepped sample, A0 20 nm, setpoint 0.8, 1 line/s). Delay values are ASSUMED until the twin test.", fontsize=9)
fig.tight_layout(); fig.savefig(_CODE_ROOT + "/ac_sim_2026-12-14/loop_delay_2026-12-14/gain_vs_delay.png", dpi=110)
print("kc", kc)
