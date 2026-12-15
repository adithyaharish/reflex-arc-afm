import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, time, math, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import *
from dataclasses import replace
t0 = time.time()
s = Settings()
# 1. critical gain, delays on/off, flat sample
for lab, cfg in [("ON", flat_config()), ("OFF", flat_config(SimConfig(loop=Loop(enabled=False))))]:
    sim = ACModeSim(cfg, seed=0)
    print("critical gain, delays", lab, critical_gain(sim, s, ki_max=1e6))
# same on the stepped sample (as the twin test might be)
sim = ACModeSim(SimConfig(), seed=0)
print("critical gain, delays ON, stepped sample", critical_gain(sim, s))
# 2. relaxation rate at low gain over a step edge
sim = ACModeSim(SimConfig(), seed=2)
H = sim.h * 1e9
best = None
for j in range(H.shape[0]):
    d = np.abs(np.diff(H[j]))
    i = int(np.argmax(d))
    if d[i] > 2.0 and 20 < i < H.shape[1] - 60:
        best = (j, i, d[i]); break
print("line with a step edge:", best)
if best:
    j, i, dh = best
    for ki in [10, 20, 40, 80, 160]:
        sim.rewind(); sim.line = j; s2 = replace(s, Ki=ki, line_rate=1.0)
        sim.engage(s2)
        for _ in range(2):
            sim.line = j; o = sim.scan_line(s2)
        dt_px = 1.0 / (2 * sim.cfg.n_px * s2.line_rate)
        r = fit_relaxation_rate(o["height_trace_nm"], dt_px, i + 1)
        print(f"  Ki {ki:5.0f}: fitted loop rate {r:8.1f} /s  -> rate/Ki = {r/ki:.3f}")
# 3. round trip: pretend twin with a slower actuator
twin = SimConfig(loop=Loop(fz=3.0e3, Qz=10.0))
kc_twin = critical_gain(ACModeSim(flat_config(twin), seed=5), s)[0]
print("pretend twin (fz 3.0 kHz) critical gain:", round(kc_twin))
cal = calibrate_loop_delay(kc_twin, SimConfig(), s)
print("calibrated fz:", round(cal.loop.fz), "Hz; its critical gain:",
      round(critical_gain(ACModeSim(flat_config(cal), seed=0), s)[0]))
twin2 = SimConfig(loop=Loop(fz=6.35e3, Qz=25.0, det_cycles=15.0))
kc2 = critical_gain(ACModeSim(flat_config(twin2), seed=5), s)[0]
cal2 = calibrate_loop_delay(kc2, SimConfig(), s)
print("pretend twin 2 (Qz 25, det 15 cycles) critical gain:", round(kc2), "-> lumped fz", round(cal2.loop.fz),
      "Hz; its critical gain:", round(critical_gain(ACModeSim(flat_config(cal2), seed=0), s)[0]))
print("elapsed", round(time.time() - t0, 1))
