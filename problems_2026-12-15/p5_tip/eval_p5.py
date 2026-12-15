"""Problem 5 evaluation: blind tip estimate vs the true tip in simulator v4. 2026-12-15.
mode 'ideal': image = sample dilated by the tip + noise (tests the estimator alone);
mode 'scan' : image scanned by the simulator's feedback loop (gentle settings)."""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ac_sim_2026-12-14")); sys.path.insert(0, HERE)
from ac_mode_sim import ACModeSim, Settings, random_config_v4, dilate_surface
from tip_estimate import estimate_tip

MODE = os.environ.get("P5_MODE", "ideal")
SAMPLE = os.environ.get("P5_SAMPLE", "tipcheck")


def case(i):
    rng = np.random.default_rng(700 + i)
    cfg = random_config_v4(rng, sample=SAMPLE, n_px_choices=(256,))
    size = float(rng.uniform(250e-9, 500e-9))            # small frame: ~1-2 nm pixels
    cfg = replace(cfg, size=size, size_slow=size, n_px=256, n_lines=256)
    sim = ACModeSim(cfg, seed=i)
    dx = size / 256
    if MODE == "ideal":
        I = sim.scan_surface() + rng.normal(0, 0.05e-9, sim.h.shape)
    else:
        s = Settings(A0=15e-9, setpoint=0.85, Ki=float(os.environ.get("P5_KI", "3000")), Kp=0.1, line_rate=0.5)
        I = np.array(sim.scan_image(s, n_lines=256)["height_trace_nm"]) * 1e-9
    t = time.time()
    r = estimate_tip(I, dx, dx)
    p = cfg.probe
    out = {"i": i, "true_R_nm": p.R * 1e9, "true_theta_deg": math.degrees(p.half_angle), "true_sides": p.tip_sides,
           "px_nm": dx * 1e9, "s": time.time() - t}
    if r["ok"]:
        f = r["fit"]
        out.update({"R_nm": f["R_m"] * 1e9, "theta_deg": f["half_angle_deg"], "shape": f.get("shape", "sphere"),
                    "rms_nm": f["rms_tight_m"] * 1e9, "n_peaks": r["n_peaks"],
                    "theta_measured": f["theta_measured"], "n_flank": f["n_flank_tight"]})
        # shape error vs the true tip on the same grid, up to 20 nm height
        K = r["K_px"]; DI, DJ = np.mgrid[-K:K + 1, -K:K + 1]
        from ac_mode_sim import tip_shape
        di, dj, zt = tip_shape(p, dx, dx, 1e-6, max_px=K)
        Zt = np.full(DI.shape, np.nan); Zt[di + K, dj + K] = zt
        m = np.isfinite(Zt) & (Zt < 20e-9) & np.isfinite(r["shape_m"])
        out["shape_rms_nm"] = float(np.sqrt(np.nanmean((r["shape_m"][m] - Zt[m]) ** 2)) * 1e9)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    with Pool(4, maxtasksperchild=1) as pool:
        res = pool.map(case, range(n))
    json.dump(res, open(os.path.join(HERE, f"eval_p5_{MODE}_{SAMPLE}.json"), "w"), indent=1)
    print(f"mode {MODE}, sample {SAMPLE}: {n} cases in {time.time()-t0:.0f} s")
    print(" true R  est R | true th est th meas | shape | shape rms | peaks | px nm | fit s")
    for r in res:
        if "R_nm" in r:
            print(f" {r['true_R_nm']:6.1f} {r['R_nm']:6.1f} | {r['true_theta_deg']:6.1f} {r['theta_deg']:6.1f}  {'y' if r['theta_measured'] else 'n'}  | "
                  f"{r['shape'][:6]:6s} | {r['shape_rms_nm']:7.2f} | {r['n_peaks']:5d} | {r['px_nm']:4.2f} | {r['s']:.1f}")
        else:
            print(" failed", r)
    ok = [r for r in res if "R_nm" in r]
    eR = [abs(r["R_nm"] - r["true_R_nm"]) / r["true_R_nm"] for r in ok]
    eT = [abs(r["theta_deg"] - r["true_theta_deg"]) for r in ok]
    eTm = [abs(r["theta_deg"] - r["true_theta_deg"]) for r in ok if r["theta_measured"]]
    print(f"half-angle marked measured in {len(eTm)}/{len(ok)}; median error there {np.median(eTm) if eTm else float('nan'):.1f} deg")
    print(f"median |R error| {100*np.median(eR):.0f} %, median |half-angle error| {np.median(eT):.1f} deg, "
          f"sphere chosen {np.mean([r['shape'] == 'sphere' for r in ok]):.0%}, median shape rms {np.median([r['shape_rms_nm'] for r in ok]):.2f} nm")
