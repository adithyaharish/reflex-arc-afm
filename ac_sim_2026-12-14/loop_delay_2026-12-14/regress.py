import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, importlib.util, numpy as np
from dataclasses import replace
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
old = load(_CODE_ROOT + "/ac_sim_2026-12-14/old/ac_mode_sim_v1_2026-12-14.py", "old_sim")
new = load(_CODE_ROOT + "/ac_sim_2026-12-14/ac_mode_sim.py", "new_sim")
keys = ("height_trace_nm","height_retrace_nm","amp_error_nm","phase_deg","fmax_nN","fmin_nN")
worst = 0.0
for seed, randomize in [(2, False), (3, False), (5, True), (7, True)]:
    so = old.ACModeSim(old.SimConfig(n_px=128), seed=seed); so.reset(seed=seed, randomize=randomize)
    cn = new.SimConfig(n_px=128, loop=new.Loop(enabled=False))
    sn = new.ACModeSim(cn, seed=seed); sn.reset(seed=seed, randomize=randomize)
    for kw in [dict(), dict(Ki=2000, Kp=0.5, line_rate=3.0, setpoint=0.6)]:
        a, b = old.Settings(**kw), new.Settings(**kw)
        so.engage(a); sn.engage(b)
        for _ in range(4):
            oa, ob = so.scan_line(a), sn.scan_line(b)
            for k in keys:
                worst = max(worst, float(np.max(np.abs(oa[k] - ob[k]))))
            for k, v in oa["metrics"].items():
                worst = max(worst, abs(v - ob["metrics"][k]))
print("max abs difference, loop off vs old file:", worst)
