import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, time, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
def sweep(cfg, label, kis, **kw):
    sim = ACModeSim(cfg, seed=2)
    print("==", label)
    for ki in kis:
        sim.rewind(); s = replace(Settings(), Ki=ki, **kw); sim.engage(s)
        ms = [sim.scan_line(s)["metrics"] for _ in range(6)][1:]
        g = lambda k: float(np.median([m[k] for m in ms]))
        print(f"Ki {ki:8.0f}  amp_err {g('amp_error_rms_nm'):.3f}  track {g('tracking_rms_nm'):.3f}  tr-rt {g('trace_retrace_rms_nm'):.3f}"
              f"  ringing {g('ringing_nm'):.4f}  ripple {g('sub_pixel_ripple_nm'):.4f}  fmax {max(m['max_force_nN'] for m in ms):6.1f}  flips {g('regime_flips'):.0f}")
kis = [100, 300, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000]
t = time.time()
sweep(SimConfig(), "stepped sample, delays ON", kis)
sweep(SimConfig(loop=Loop(enabled=False)), "stepped sample, delays OFF", kis)
sweep(flat_config(), "flat sample, delays ON", kis)
print("elapsed", round(time.time() - t, 1))
