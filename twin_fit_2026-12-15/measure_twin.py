"""
measure_twin.py -- collect the twin reference data the simulator is fitted to (3.1, 2026-12-15).

    AFM_TWIN_KEY=... python measure_twin.py --out twin_data/ [--only curves|images] [--dry]

AC force curves (amplitude, phase and mean force against z) on the flat sample for all three
probes, at several free amplitudes, with the tip radius and the drive offset varied one at a
time; then short images (64 points x 10 lines, 400 nm, 2 Hz) for MaxForce / MinForce. Every
result goes to <out>/<case name>/ (curve.csv or images.h5, settings.json, case.json).
The twin's settings are saved first and put back at the end (also after an error).
About 30 force curves (~3-8 s each) + 10 images (~30-60 s each): ~10-15 min.
Key from the environment variable AFM_TWIN_KEY only (never in a file).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "twin_api_2026-12-15", "official"))
from afm_client import Twin  # noqa: E402

NM_PER_V = {"AC240": 54.5, "AC160": 39.24, "AC55": 13.08}   # free amplitude per volt (twin)

# (name, probe, extra params, free amplitude nm, t_percent)
CURVES = [
    ("c_ac240_A10", "AC240", {}, 10, -5), ("c_ac240_A25", "AC240", {}, 25, -5),
    ("c_ac240_A80", "AC240", {}, 80, -5), ("c_ac240_A25_res", "AC240", {}, 25, 0),
    ("c_ac160_A5", "AC160", {}, 5, -5), ("c_ac160_A10", "AC160", {}, 10, -5),
    ("c_ac160_A20", "AC160", {}, 20, -5), ("c_ac160_A40", "AC160", {}, 40, -5),
    ("c_ac55_A2", "AC55", {}, 2, -5), ("c_ac55_A5", "AC55", {}, 5, -5), ("c_ac55_A10", "AC55", {}, 10, -5),
    ("c_ac160_R25_A10", "AC160", {"tip_radius": 25e-9}, 10, -5),
    ("c_ac160_R25_A40", "AC160", {"tip_radius": 25e-9}, 40, -5),
    ("c_ac240_R7_A10", "AC240", {"tip_radius": 7e-9}, 10, -5),
    ("c_ac240_R7_A40", "AC240", {"tip_radius": 7e-9}, 40, -5),
    ("c_ac240_k26_A20", "AC240", {"k": 26.0}, 20, -5),
    ("c_ac240_soft_A40", "AC240", {"E_sample": 2e9}, 40, -5),
]
# (name, probe, extra params, free amplitude nm, setpoint ratio, t_percent, profile)
IMAGES = [
    ("i_ac240_A25_sp06_ss", "AC240", {}, 25, 0.6, -5, "stiff/soft"),
    ("i_ac240_A25_sp06_ss_res", "AC240", {}, 25, 0.6, 0, "stiff/soft"),
    ("i_ac240_A54_sp04_ss", "AC240", {}, 54.5, 0.4, -5, "stiff/soft"),
    ("i_ac240_A54_sp05_flat", "AC240", {}, 54.5, 0.5, -5, "flat"),
    ("i_ac160_A10_sp05_flat", "AC160", {}, 10, 0.5, -5, "flat"),
    ("i_ac160_R25_A10_sp05_flat", "AC160", {"tip_radius": 25e-9}, 10, 0.5, -5, "flat"),
    ("i_ac240_R7_A40_sp05_flat", "AC240", {"tip_radius": 7e-9}, 40, 0.5, -5, "flat"),
    ("i_ac55_A3_sp08_flat", "AC55", {}, 3, 0.8, -5, "flat"),
    ("i_ac160_A20_sp06_ss", "AC160", {}, 20, 0.6, -5, "stiff/soft"),
    ("i_ac55_A5_sp08_ss", "AC55", {}, 5, 0.8, -5, "stiff/soft"),
]


def prepare(twin, probe, extra, A0_nm, tp, profile="flat"):
    twin.reset_parameters()
    twin.set(params={"probe": probe})
    twin.set(params={"profile": profile, **extra})
    twin.set(tune={"t_target": A0_nm / NM_PER_V[probe], "t_percent": tp})
    return twin.tune(auto=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=["curves", "images"], default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    key = os.environ.get("AFM_TWIN_KEY")
    if not key:
        sys.exit("set AFM_TWIN_KEY")
    twin = Twin(os.environ.get("AFM_TWIN_URL", "https://smartafm.com"), key=key, timeout=120)
    saved = twin.settings()
    os.makedirs(a.out, exist_ok=True)
    json.dump(saved, open(os.path.join(a.out, "twin_settings_before.json"), "w"), indent=1)
    try:
        if a.only in (None, "curves"):
            for name, probe, extra, A0, tp in CURVES:
                d = os.path.join(a.out, name)
                if os.path.exists(os.path.join(d, "curve.csv")) or a.dry:
                    continue
                t0 = time.time()
                tune = prepare(twin, probe, extra, A0, tp)
                fd = min(1e-6, max(2e-8, 1.6 * A0 * 1e-9 + 15e-9))
                run = twin.force_curve(force_dist=fd, trig_ratio=0.12, velocity=fd * 4, x=0.0, y=0.0)
                run.wait()
                os.makedirs(d, exist_ok=True)
                run.download("curve.csv", os.path.join(d, "curve.csv"))
                run.download("settings.json", os.path.join(d, "settings.json"))
                json.dump({"name": name, "probe": probe, "extra": extra, "A0_nm": A0, "t_percent": tp,
                           "tune": {k: v for k, v in tune.items() if k != "settings"}},
                          open(os.path.join(d, "case.json"), "w"), indent=1, default=str)
                print(f"{name}: {time.time() - t0:.0f} s", flush=True)
        if a.only in (None, "images"):
            for name, probe, extra, A0, sp, tp, prof in IMAGES:
                d = os.path.join(a.out, name)
                if os.path.exists(os.path.join(d, "images.h5")) or a.dry:
                    continue
                t0 = time.time()
                tune = prepare(twin, probe, extra, A0, tp, prof)
                v_free = A0 / NM_PER_V[probe]
                run = twin.image(scan_size=4e-7, points=64, lines=10, aspect="1:1", scan_rate=2.0, gain=30.0,
                                 setpoint_ac=sp * v_free)
                run.wait()
                os.makedirs(d, exist_ok=True)
                run.download("images.h5", os.path.join(d, "images.h5"))
                run.download("settings.json", os.path.join(d, "settings.json"))
                st = run.state()
                json.dump(st, open(os.path.join(d, "run.json"), "w"), default=str)
                json.dump({"name": name, "probe": probe, "extra": extra, "A0_nm": A0, "setpoint": sp,
                           "t_percent": tp, "profile": prof}, open(os.path.join(d, "case.json"), "w"), indent=1)
                print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    finally:
        twin.reset_parameters()
        twin.set(params=saved["params"])
        twin.set(tune=saved["tune"], force=saved["force"])
        twin.set(scan=saved["scan"])
        print("twin settings restored", flush=True)


if __name__ == "__main__":
    main()
