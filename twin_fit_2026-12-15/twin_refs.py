"""
twin_refs.py -- turn finished AFM-twin runs (images.h5 + settings.json) into reference
numbers the simulator is fitted against (Challenge 3.1, 2026-12-15).

    python twin_refs.py <runs_folder> [-o refs.json]

<runs_folder> holds one sub-folder per run with images.h5 and settings.json (as the
official client's Run.download_all writes them). Frames whose settings changed during
the frame (sweeps) are skipped. Stopped runs use only the lines they scanned.

Per run: probe, sample, free amplitude A0 (m, from the run summary or the probe's
amplitude sensitivity), setpoint ratio, drive offset (t_percent), scan size, rate,
gain, and the scored numbers: attractive share by phase (> 90 deg, the twin's own
rule), attractive share by force (MaxForce < 0.2 nN), median / p95 MaxForce, median
MinForce on pixels that did not press, error rms, trace-retrace rms.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

AMP_NM_PER_V = {"AC240": 54.5, "AC160": 39.24, "AC55": 13.08}   # twin, read 2026-12-15
SKIP_LINES = 2          # CHOICE: first lines after engage are transients


def _p(f, tab, key):
    try:
        v = f[f"Parameters/{tab}/{key}"][()]
        return v.decode() if isinstance(v, bytes) else v
    except KeyError:
        return None


def summarize(folder: str) -> dict | None:
    import h5py
    sj = json.load(open(os.path.join(folder, "settings.json")))
    run = json.load(open(os.path.join(folder, "run.json"))) if os.path.exists(os.path.join(folder, "run.json")) else {}
    h5 = os.path.join(folder, "images.h5")
    if not os.path.exists(h5):
        return None
    f = h5py.File(h5, "r")
    changed = f["Parameters"].attrs.get("changed_during_frame", "")
    if isinstance(changed, bytes):
        changed = changed.decode()
    if changed:
        return {"id": os.path.basename(folder), "skipped": f"changed during frame: {changed}"}
    sc, pa, tu = sj["scan"], sj["params"], sj["tune"]
    probe = pa.get("probe")
    summ = run.get("summary") or {}
    A0 = summ.get("free_amplitude")
    if A0 is None:   # drive_amp scales the free amplitude; 1 V free = AMP_NM_PER_V nm
        A0 = None
    sp_ratio = (summ.get("setpoint_amplitude") / A0) if (A0 and summ.get("setpoint_amplitude")) else None
    lines = np.array(f["Images"].attrs.get("lines_scanned", []), int)
    g = lambda d, ch: np.array(f[f"Images/{d}/{ch}"])
    out = {}
    rows = None
    for d in ("Trace", "Retrace"):
        ph = g(d, "Phase")
        ok = np.isfinite(ph).all(axis=1)
        if rows is None:
            rows = np.flatnonzero(ok)
            # frame 'down': scan order runs from the last row; drop the first SKIP_LINES scanned
            order = rows[::-1] if sc.get("frame", "down") == "down" else rows
            rows = np.sort(order[SKIP_LINES:])
        out[d] = {ch: g(d, ch)[rows] for ch in ("Phase", "MaxForce", "MinForce", "Height", "Truth", "Amplitude")}
    if rows is None or rows.size == 0:
        return {"id": os.path.basename(folder), "skipped": "no complete lines"}
    T, R = out["Trace"], out["Retrace"]
    fmax = np.maximum(T["MaxForce"], R["MaxForce"]) * 1e9
    fmin = np.minimum(T["MinForce"], R["MinForce"]) * 1e9
    ph = T["Phase"]
    sp_m = (sp_ratio * A0) if (sp_ratio and A0) else None
    err = (T["Amplitude"] - sp_m) if sp_m else None
    free = fmax < 0.2                     # never pressed (attractive or detached)
    res = {
        "id": os.path.basename(folder),
        "probe": probe, "sample": pa.get("profile"), "k": pa["k"], "f0": pa["f0"], "Q": pa["Q"],
        "R": pa["tip_radius"], "tip_shape": pa["tip_shape"], "half_angle": pa["half_angle"],
        "E_sample": pa["E_sample"], "E_high": pa["E_high"], "E_low": pa["E_low"],
        "pitch": pa["pitch"], "depth": pa["depth"], "duty": pa["duty"], "sidewall": pa["sidewall"],
        "blaze": pa["blaze"], "roughness_rms": pa["roughness_rms"], "roughness_corr": pa["roughness_corr"],
        "A0": A0, "setpoint_ratio": sp_ratio, "t_percent": tu["t_percent"],
        "drive_freq": sc["drive_freq"], "phase_offset": sc.get("phase_offset", 0.0),
        "scan_size": sc["scan_size"], "points": sc["points"], "lines_used": int(rows.size),
        "scan_rate": sc["scan_rate"], "gain": sc["gain"], "aspect": sc.get("aspect"),
        "attr_phase": float(np.mean(ph > 90.0)),
        "attr_force": float(np.mean(free)),
        "phase_median": float(np.median(ph)),
        "fmax_median_nN": float(np.median(fmax)), "fmax_p95_nN": float(np.percentile(fmax, 95)),
        "fmax_max_nN": float(fmax.max()),
        "fmin_median_nN": float(np.median(fmin)),
        "fmin_free_median_nN": float(np.median(fmin[free])) if free.any() else None,
        "fmin_p05_nN": float(np.percentile(fmin, 5)),
        "err_rms_nm": float(np.sqrt(np.mean(err ** 2)) * 1e9) if err is not None else None,
        "trace_retrace_rms_nm": float(np.std((T["Height"] - R["Height"])) * 1e9),
        "track_rms_nm": float(np.std(T["Height"] - T["Truth"] - np.mean(T["Height"] - T["Truth"])) * 1e9),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    refs = []
    for name in sorted(os.listdir(a.folder)):
        d = os.path.join(a.folder, name)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "settings.json")):
            r = summarize(d)
            if r:
                refs.append(r)
    for r in refs:
        if "skipped" in r:
            print(r["id"], "SKIP", r["skipped"]); continue
        print(f"{r['id']} {r['probe']:5s} {r['sample']:10s} A0 {r['A0']*1e9:5.1f} sp {r['setpoint_ratio']:.2f} "
              f"tp {r['t_percent']:+.0f} {r['scan_size']*1e9:5.0f}nm {r['scan_rate']}Hz g{r['gain']:.0f} | "
              f"attr ph {r['attr_phase']:.2f} F {r['attr_force']:.2f} ph~{r['phase_median']:.0f} | "
              f"Fmax med {r['fmax_median_nN']:.2f} p95 {r['fmax_p95_nN']:.1f} | Fmin med {r['fmin_median_nN']:.2f} "
              f"free {r['fmin_free_median_nN'] if r['fmin_free_median_nN'] is None else round(r['fmin_free_median_nN'],2)} | "
              f"err {r['err_rms_nm'] and round(r['err_rms_nm'],2)} tr-rt {r['trace_retrace_rms_nm']:.2f}")
    if a.out:
        json.dump(refs, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
