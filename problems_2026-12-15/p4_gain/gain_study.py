"""Problem 4 groundwork: how feedback error and trace-retrace vary with the integral
gain as a fraction of the critical gain, over random v4 worlds (three probes, all
sample kinds, 200 nm - 2 um). 2026-12-15.  python gain_study.py [n_worlds]"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ac_sim_2026-12-14"))
from ac_mode_sim import ACModeSim, Settings, random_config_v4, critical_gain

FRACS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
N_LINES = 24


def world(i):
    rng = np.random.default_rng(5000 + i)
    cfg = random_config_v4(rng, n_px_choices=(128, 256))
    s = Settings(A0=20e-9, setpoint=0.8, Ki=100.0, Kp=0.1, line_rate=1.0)
    sim = ACModeSim(cfg, seed=i)
    kc, _, _ = critical_gain(sim, s, ki_start=30.0, factor=1.25, ki_max=3e6)
    res = {"i": i, "probe": cfg.probe.f0, "sample": cfg.sample, "size_nm": cfg.size * 1e9,
           "n_px": cfg.n_px, "Ki_crit": kc, "rows": []}
    if not math.isfinite(kc):
        return res
    for f in FRACS:
        sim.rewind()
        s2 = replace(s, Ki=f * kc)
        sim.engage(s2)
        ms = [sim.scan_line(s2)["metrics"] for _ in range(N_LINES)][2:]
        res["rows"].append({"frac": f,
                            "err": float(np.mean([m["amp_error_rms_nm"] for m in ms])),
                            "trr": float(np.mean([m["trace_retrace_rms_nm"] for m in ms])),
                            "track": float(np.mean([m["tracking_rms_nm"] for m in ms])),
                            "ring": float(np.median([m["ringing_nm"] for m in ms])),
                            "fmax": float(np.max([m["max_force_nN"] for m in ms]))})
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    t = time.time()
    with Pool(4, maxtasksperchild=1) as p:
        out = p.map(world, range(n))
    json.dump(out, open(os.path.join(HERE, "gain_study.json"), "w"), indent=1)
    ok = [w for w in out if w["rows"]]
    print(f"{n} worlds ({len(ok)} with finite Ki_crit) in {time.time()-t:.0f} s")
    print("frac  | err/best  trr/best  (err+trr)/best   median over worlds")
    for j, f in enumerate(FRACS):
        e = [w["rows"][j]["err"] / min(r["err"] for r in w["rows"]) for w in ok]
        tr = [w["rows"][j]["trr"] / min(r["trr"] for r in w["rows"]) for w in ok]
        s = [(w["rows"][j]["err"] + w["rows"][j]["trr"]) / min(r["err"] + r["trr"] for r in w["rows"]) for w in ok]
        print(f"{f:4.2f}  | {np.median(e):7.2f}  {np.median(tr):7.2f}  {np.median(s):9.2f}   (worst {np.max(s):.2f})")
    best = [FRACS[int(np.argmin([r["err"] + r["trr"] for r in w["rows"]]))] for w in ok]
    print("best fraction per world:", best)
    for w in out:
        print(f"  world {w['i']:2d} f0 {w['probe']/1e3:7.1f} kHz {w['sample']:10s} {w['size_nm']:6.0f} nm Ki_crit {w['Ki_crit']:.3g}")
