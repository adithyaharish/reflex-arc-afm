"""boost = 0 must reproduce simulator v2 bit-exactly (loop on and off, random configs)."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, importlib.util
from dataclasses import replace
import numpy as np
D = _CODE_ROOT + "/ac_sim_2026-12-14"
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
new = load("new", f"{D}/ac_mode_sim.py")
v2 = load("v2", f"{D}/old/ac_mode_sim_v2_2026-12-14.py")
worst = 0.0
for seed, rand, loop in ((2, False, True), (3, False, False), (5, True, True), (7, True, True), (11, True, False)):
    for kw in (dict(A0=20e-9, setpoint=0.8, Ki=3000, Kp=0.1, line_rate=1.0),
               dict(A0=5e-9, setpoint=0.95, Ki=20000, Kp=0.2, line_rate=3.0)):
        outs = []
        for m in (new, v2):
            cfg = m.SimConfig()
            cfg = replace(cfg, loop=replace(cfg.loop, enabled=loop))
            sim = m.ACModeSim(cfg, seed=seed)
            sim.reset(seed, randomize=rand)
            s = m.Settings(**kw)
            r = [sim.scan_line(s) for _ in range(4)]
            outs.append(np.concatenate([np.concatenate([o[k] for k in ("height_trace_nm", "amp_error_nm", "phase_deg", "fmax_nN", "fmin_nN")]) for o in r]))
        d = float(np.max(np.abs(outs[0] - outs[1])))
        worst = max(worst, d)
        print(f"seed {seed} rand {rand} loop {loop} A0 {kw['A0']*1e9:.0f}: max |diff| = {d}")
print("WORST", worst, "PASS" if worst == 0.0 else "FAIL")
