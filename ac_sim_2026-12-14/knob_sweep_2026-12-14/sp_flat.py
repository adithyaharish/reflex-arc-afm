import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import ACModeSim, Settings, SimConfig
from dataclasses import replace
for label, cfg in [("flat", SimConfig(n_px=256, n_lines=12, step_height=0.0, rough_rms=0.1e-9)),
                   ("steps", SimConfig(n_px=256, n_lines=12))]:
    print("==", label, "A0 20 nm, 1 line/s, Ki 300")
    for sp in [0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95]:
        sim = ACModeSim(cfg, seed=2); sim.reset(seed=2)
        s = replace(Settings(), setpoint=sp)
        sim.engage(s); o = sim.scan_image(s, n_lines=12)
        f = o["fmax_nN"][3:]; rep = o["repulsive"][3:]
        print(sp, "median", round(float(np.median(f)),1), "p95", round(float(np.percentile(f,95)),1),
              "max", round(float(f.max()),1), "frac_rep", round(float(np.mean(rep)),2))
