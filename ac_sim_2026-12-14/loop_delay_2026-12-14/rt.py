import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
s = Settings()
for fz_true in (3.0e3, 12e3):
    twin = SimConfig(loop=Loop(fz=fz_true))
    kc = critical_gain(ACModeSim(flat_config(twin), seed=5), s)[0]
    cal = calibrate_loop_delay(kc, SimConfig(), s)
    print(f"pretend twin fz {fz_true:.0f} Hz: critical gain {kc:.0f} -> calibrated fz {cal.loop.fz:.0f} Hz")
print("stepped sample critical gain (delays on):", round(critical_gain(ACModeSim(SimConfig(), seed=0), s)[0]))
