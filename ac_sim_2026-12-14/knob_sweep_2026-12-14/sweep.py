import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys, time, numpy as np
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
from ac_mode_sim import ACModeSim, Settings, SimConfig
from dataclasses import replace
cfg = SimConfig(n_px=256, n_lines=24)
def run(**kw):
    sim = ACModeSim(cfg, seed=2); sim.reset(seed=2)
    s = replace(Settings(), **kw)
    sim.engage(s)
    out = sim.scan_image(s, n_lines=24)
    m = out["metrics"][4:]
    g = lambda k: float(np.median([x[k] for x in m]))
    gm = lambda k: float(np.max([x[k] for x in m]))
    return dict(track=g("tracking_rms_nm"), tr_rt=g("trace_retrace_rms_nm"), amp=g("amp_error_rms_nm"),
                fmax=gm("max_force_nN"), flips=g("regime_flips"), t=g("line_time_s"))
print("tau_ms", ACModeSim(cfg).probe.tau*1e3 if hasattr(ACModeSim(cfg),'probe') else 'n/a')
t0=time.time()
print("== Ki sweep (Kp 0.2, 1 line/s, sp 0.8, A0 20 nm)")
for ki in [30,100,200,300,470,700,1000,1500,2500,4000,8000]:
    print(ki, {k: round(v,3) for k,v in run(Ki=ki).items()})
print("== Kp sweep (Ki 300)")
for kp in [0,0.1,0.2,0.5,1,2,4]:
    print(kp, {k: round(v,3) for k,v in run(Kp=kp).items()})
print("== rate sweep (Ki 300, Kp 0.2)")
for lr in [0.25,0.5,1,2,4,8,16]:
    print(lr, {k: round(v,3) for k,v in run(line_rate=lr).items()})
print("== rate sweep with Ki scaled (Ki 470*rate^0? keep 1000)")
for lr in [1,2,4,8]:
    print(lr, {k: round(v,3) for k,v in run(line_rate=lr, Ki=1000).items()})
print("== setpoint sweep")
for sp in [0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95]:
    print(sp, {k: round(v,3) for k,v in run(setpoint=sp).items()})
print("== A0 sweep (sp 0.8)")
for a0 in [5e-9,10e-9,20e-9,30e-9,45e-9,60e-9]:
    print(a0*1e9, {k: round(v,3) for k,v in run(A0=a0).items()})
print("elapsed", time.time()-t0)
