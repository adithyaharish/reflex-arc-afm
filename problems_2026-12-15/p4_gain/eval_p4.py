"""Problem 4 evaluation in the simulator: GainTuner vs fixed gains, random v4 worlds.
Score per image: mean feedback error and mean trace-retrace over ALL lines (settling
included, as the rubric scores the image) and lines to settle. 2026-12-15."""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ac_sim_2026-12-14"))
sys.path.insert(0, HERE)
from ac_mode_sim import ACModeSim, Settings, random_config_v4, critical_gain
from gain_tuner import GainTuner, ringing

N_LINES = 32
VARIANTS = {"search": dict()}


def run_image(sim, s, gains=None, tuner=None):
    sim.rewind()
    sim.engage(s)
    e, t, g_used = [], [], []
    for i in range(N_LINES):
        g = tuner.g if tuner else gains
        s2 = replace(s, Ki=g)
        o = sim.scan_line(s2)
        m = o["metrics"]
        e.append(m["amp_error_rms_nm"]); t.append(m["trace_retrace_rms_nm"]); g_used.append(g)
        if tuner:
            tuner.update(m["amp_error_rms_nm"], m["trace_retrace_rms_nm"], ringing(o["amp_error_nm"]),
                         slope=float(np.mean(np.abs(np.diff(o["height_trace_nm"])))))
    return {"err": float(np.mean(e)), "trr": float(np.mean(t)), "err_tail": float(np.mean(e[-16:])),
            "trr_tail": float(np.mean(t[-16:])), "settled": (tuner.settled_at if tuner else 0),
            "g_final": g_used[-1]}


START = float(os.environ.get('P4_START', '0.02'))


def world(i, start_frac=None):
    start_frac = START if start_frac is None else start_frac
    rng = np.random.default_rng(9000 + i)
    cfg = random_config_v4(rng, n_px_choices=(128, 256))
    s = Settings(A0=20e-9, setpoint=0.8, Ki=100.0, Kp=0.1, line_rate=1.0)
    sim = ACModeSim(cfg, seed=i)
    kc, _, _ = critical_gain(sim, s, ki_start=30.0, factor=1.25, ki_max=3e6)
    out = {"i": i, "sample": cfg.sample, "f0": cfg.probe.f0, "Ki_crit": kc}
    if not math.isfinite(kc):
        return out
    for f in (0.1, 0.3, 0.5):
        out[f"fixed {f}"] = run_image(sim, s, gains=f * kc)
    out["fixed start"] = run_image(sim, s, gains=start_frac * kc)
    for name, kw in VARIANTS.items():
        tu = GainTuner(start_frac * kc, **kw)
        r = run_image(sim, s, tuner=tu)
        r["g_final_frac"] = r["g_final"] / kc
        out[name] = r
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    t0 = time.time()
    with Pool(4, maxtasksperchild=1) as p:
        res = p.map(world, range(n))
    json.dump(res, open(os.path.join(HERE, "eval_p4.json"), "w"), indent=1)
    ok = [r for r in res if "fixed 0.3" in r]
    rows = ["fixed start", "fixed 0.1", "fixed 0.3", "fixed 0.5"] + list(VARIANTS)
    print(f"{len(ok)}/{n} worlds, {time.time()-t0:.0f} s. Ratios to 'fixed 0.3' (oracle-tuned), median [worst]:")
    print(f"{'row':18s} {'err':>12s} {'trr':>12s} {'err+trr':>12s} {'settle lines':>14s} {'final/Kcrit':>12s}")
    for name in rows:
        e = [r[name]["err"] / r["fixed 0.3"]["err"] for r in ok]
        t = [r[name]["trr"] / r["fixed 0.3"]["trr"] for r in ok]
        s = [(r[name]["err"] + r[name]["trr"]) / (r["fixed 0.3"]["err"] + r["fixed 0.3"]["trr"]) for r in ok]
        st = [r[name]["settled"] or 0 for r in ok]
        gf = [r[name].get("g_final_frac", float("nan")) for r in ok]
        print(f"{name:18s} {np.median(e):6.2f} [{np.max(e):4.1f}] {np.median(t):6.2f} [{np.max(t):4.1f}] "
              f"{np.median(s):6.2f} [{np.max(s):4.1f}] {np.median(st):7.1f} [{np.max(st):3d}] "
              f"{np.nanmedian(gf):6.2f} [{np.nanmin(gf) if np.isfinite(np.nanmin(gf)) else float('nan'):.2f}-{np.nanmax(gf):.2f}]")

    worst = sorted(ok, key=lambda r: -(r["search"]["err"] + r["search"]["trr"]) / (r["fixed 0.3"]["err"] + r["fixed 0.3"]["trr"]))[:4]
    for r in worst:
        print("worst world", r["i"], r["sample"], round(r["f0"]), "final/Kc", round(r["search"]["g_final_frac"], 3),
              "settled", r["search"]["settled"], "ratio", round((r["search"]["err"] + r["search"]["trr"]) / (r["fixed 0.3"]["err"] + r["fixed 0.3"]["trr"]), 2))
