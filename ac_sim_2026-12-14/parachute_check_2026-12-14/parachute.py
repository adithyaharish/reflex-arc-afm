"""Does the tip lose the surface after a down-step ("parachuting", Ando 2008)?
And would any of the 3 reflexes notice? Flat sample, one step across every line
at pixel 128: on the trace pass the tip goes DOWN the step.
Detached pixel = amplitude error > half the gap (A0 - A_sp), i.e. the lever has
swung back more than halfway to free oscillation. Settle = pixels after the step
until the height error (z offset removed) is under 0.5 nm."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, json
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
import numpy as np
from ac_mode_sim import ACModeSim, SimConfig, Settings

res = []
for task, A0, sp in (("task2_repulsive", 15e-9, 0.8), ("task1_attractive", 5e-9, 0.95)):
    for step in (2e-9, 5e-9, 10e-9):
        for rate in (0.5, 1.0, 2.0, 4.0):
            cfg = SimConfig(n_steps=0, rough_rms=0.0, domain_frac=0.0, amp_noise=0.02e-9)
            sim = ACModeSim(cfg, seed=1)
            sim.h[:, :] = 0.0
            sim.h[:, :128] = step           # high on the left: trace goes down at px 128
            Ki = min(10000.0 * rate, 30000.0)
            s = Settings(A0=A0, setpoint=sp, Ki=Ki, Kp=0.1, line_rate=rate)
            for _ in range(3):              # settle
                sim.scan_line(s)
            o = sim.scan_line(s)
            gap = A0 * (1 - sp) * 1e9
            err = o["amp_error_nm"][128:]
            det = err > 0.5 * gap
            dd = o["height_trace_nm"] - o["true_height_nm"]
            dd = dd - np.median(dd[20:100])          # remove the fixed z offset
            d = np.abs(dd[128:])
            settle = int(np.argmax(d < 0.5)) if np.any(d < 0.5) else 128
            ph = o["repulsive"].astype(int)
            flips10 = max(int(np.count_nonzero(np.diff(ph[i:i + 10]))) for i in range(118, 160))
            res.append(dict(task=task, step_nm=step * 1e9, rate=rate, Ki=Ki,
                            detached_px=int(det.sum()), settle_px=settle,
                            settle_nm=round(settle * 1000 / 256, 1),
                            max_height_err_nm=round(float(d.max()), 2),
                            max_err_over_gap=round(float(err.max() / gap), 2),
                            max_force_nN=round(o["metrics"]["max_force_nN"], 1),
                            flips_in_10px_near_step=flips10))
            r = res[-1]
            print(f'{task:17s} step {r["step_nm"]:4.0f} nm rate {rate:3.1f}  detached {r["detached_px"]:3d} px  '
                  f'settle {r["settle_px"]:3d} px ({r["settle_nm"]:5.1f} nm)  max h err {r["max_height_err_nm"]:5.2f} nm  '
                  f'err/gap {r["max_err_over_gap"]:4.2f}  Fmax {r["max_force_nN"]:6.1f} nN  flips/10px {flips10}')
json.dump(res, open(_CODE_ROOT + "/ac_sim_2026-12-14/parachute_check_2026-12-14/parachute_out.json", "w"), indent=1)
