"""v4 with default settings must reproduce v3.1 exactly."""
import importlib.util, sys, numpy as np
from dataclasses import replace
import os; D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
old = load(D + "/old/ac_mode_sim_v3.1_2026-12-15.py", "sim_old")
new = load(D + "/ac_mode_sim.py", "sim_new")
worst = 0.0
cases = []
for seed in range(4):
    for mode in ("default", "random", "loop_off", "boost"):
        cases.append((seed, mode))
for seed, mode in cases:
    outs = []
    for m in (old, new):
        cfg = m.SimConfig(n_px=128, n_lines=128)
        if mode == "random":
            cfg = m.random_config(np.random.default_rng(seed), cfg)
        if mode == "loop_off":
            cfg = replace(cfg, loop=m.Loop(enabled=False))
        s = m.Settings(A0=15e-9, setpoint=0.8, Ki=2000, Kp=0.1, line_rate=2.0,
                       boost=(3.0 if mode == "boost" else 0.0))
        sim = m.ACModeSim(cfg, seed=seed)
        img = sim.scan_image(s, n_lines=12)
        outs.append(img)
    a, b = outs
    for k in ("height_trace_nm", "height_retrace_nm", "true_height_nm", "amp_error_nm", "phase_deg", "fmax_nN", "fmin_nN"):
        d = float(np.max(np.abs(np.asarray(a[k]) - np.asarray(b[k]))))
        worst = max(worst, d)
        if d != 0.0:
            print("DIFF", seed, mode, k, d)
    for ma, mb in zip(a["metrics"], b["metrics"]):
        assert ma == mb, (seed, mode)
print(f"{len(cases)} cases, worst abs difference {worst}")
