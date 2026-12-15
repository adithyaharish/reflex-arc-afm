"""
run_p5.py -- Problem 5 entry (blind tip estimate) on the twin. 2026-12-15.

1. Choose the TipCheck sample (sharp spikes: the image of a spike sharper than the tip is
   the tip itself), tune, and scan one small frame with fine pixels (default 400 nm,
   256 x 256, 1 line/s), choosing the integral gain line by line with the problem 4 rule.
2. Average trace and retrace (feedback lag on rising edges and parachuting on falling
   edges swap sides between the two directions), drop the lines before the gain settled.
3. Blind estimate of the tip shape from the image maxima and a one-sided fit of radius,
   half-angle and shape (cone or 3- / 4-sided pyramid): tip_estimate.py.

Needs only numpy and the organisers' afm_client.py (requests). Does not read Truth.

    python run_p5.py --fake [--probe AC240 --seed 0 --randomize]   # offline, on fake_afm_client
    python run_p5.py                                  # real twin: AFM_TWIN_KEY in the environment
    options: --profile TipCheck --size 400e-9 --points 256 --scan-rate 1 --setpoint 0.8 --free-amp-nm 15
             --out p5_result.json
Written for the twin's client as downloaded on 2026-12-15 (see ../twin_common.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "p4_gain"))
sys.path.insert(0, os.path.join(HERE, ".."))
from tip_estimate import estimate_tip  # noqa: E402
from gain_tuner import GainTuner, ringing  # noqa: E402
from twin_common import GAIN_RANGE, amplitude_sensitivity, choose_profile, connect, group, set_free_amplitude  # noqa: E402


def line_numbers(line, sp_m):
    D, m = line.data, (getattr(line, "metrics", None) or {})
    a_tr = np.asarray(D["Amplitude"]["Trace"], float)
    a_rt = np.asarray(D["Amplitude"]["Retrace"], float)
    h_tr, h_rt = np.asarray(D["Height"]["Trace"], float), np.asarray(D["Height"]["Retrace"], float)
    own = float(np.sqrt(np.nanmean(np.r_[a_tr - sp_m, a_rt - sp_m] ** 2)))
    err = float(m.get("error_rms", own))
    trr = float(m.get("trace_retrace_rms", np.nanstd(h_tr - h_rt)))
    return err, trr, ringing(a_tr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--probe", default=None, help="fake twin only: AC240 | AC160 | AC55")
    ap.add_argument("--seed", type=int, default=0, help="fake twin only")
    ap.add_argument("--randomize", action="store_true", help="fake twin only: hidden random tip and lever")
    ap.add_argument("--profile", default="keep",
                    help="sample to image: 'keep' = the sample the judges selected (default; the rubric says 'from "
                         "scans of whatever sample is selected'), or a twin name such as TipCheck")
    ap.add_argument("--size", type=float, default=400e-9, help="scan size (m); 250-500 nm gives ~1-2 nm pixels")
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--scan-rate", type=float, default=2.0, help="lines per second (twin TipCheck, AC240: 2 Hz tracked well)")
    ap.add_argument("--setpoint", type=float, default=0.8, help="setpoint as a fraction of the free amplitude")
    ap.add_argument("--free-amp-nm", type=float, default=15.0,
                    help="target free amplitude (nm), set from an AC force curve; 0 keeps the present tune target")
    ap.add_argument("--g0", type=float, default=None)
    ap.add_argument("--out", default="p5_result.json")
    a = ap.parse_args(argv)
    t0 = time.time()

    twin = connect(a.fake, a.seed, randomize=a.randomize) if a.fake else connect(False)
    if a.fake and a.probe:
        twin.set(params={"probe": a.probe})
    sample, note = choose_profile(twin, a.profile)
    print(f"sample: {sample or '(present)'} -- {note}")
    m_per_V = amplitude_sensitivity(twin) if a.free_amp_nm > 0 else None
    free_V = set_free_amplitude(twin, a.free_amp_nm * 1e-9, m_per_V) if a.free_amp_nm > 0 \
        else float(group(twin, "tune").get("t_target", 1.0))
    if m_per_V:
        print(f"amplitude sensitivity {m_per_V*1e9:.2f} nm/V; free amplitude {free_V:.3f} V = {free_V*m_per_V*1e9:.1f} nm")
    g0 = a.g0 if a.g0 is not None else float(group(twin, "scan").get("gain", 30.0))
    tuner = GainTuner(g0, g_min=max(GAIN_RANGE[0], 0.05), g_max=GAIN_RANGE[1])

    n = a.points
    run = twin.image(hold=True, mode="AC Mode", points=n, lines=n, aspect="1:1", scan_size=a.size,
                     scan_rate=a.scan_rate, setpoint_ac=a.setpoint * free_V, gain=tuner.g)
    rows = []
    img_tr = np.full((n, n), np.nan)
    img_rt = np.full((n, n), np.nan)
    for line in run.lines(channels=["Height", "Amplitude", "Phase", "MaxForce"]):
        tr = np.asarray(line.data["Height"]["Trace"], float)
        rt = np.asarray(line.data["Height"]["Retrace"], float)
        img_tr[int(line.line)] = tr
        img_rt[int(line.line)] = rt
        sp_m = float(line.setpoint) if getattr(line, "setpoint", None) else float(np.nanmean(line.data["Amplitude"]["Trace"]))
        err, trr, ring = line_numbers(line, sp_m)
        g_used = tuner.g
        g_next = tuner.update(err, trr, ring)
        mf = np.asarray(line.data["MaxForce"]["Trace"], float)
        rows.append({"number": len(rows), "row": int(line.line), "gain": g_used, "error_rms": err,
                     "trace_retrace_rms": trr, "max_force_N": float(np.nanmax(mf))})
        if len(rows) < n:
            run.next(scan={"gain": g_next})
    settled = tuner.settled_at if tuner.settled_at is not None else 8
    first = min(max(settled + 1, 2), n // 4)
    bad_rows = [r["row"] for r in rows[:first]]
    keep = np.ones(n, bool)
    keep[bad_rows] = False                       # drop the lines scanned before the gain settled
    keep &= np.all(np.isfinite(img_tr), axis=1) & np.all(np.isfinite(img_rt), axis=1)
    # the estimate needs a contiguous block of rows: take the longest run of kept rows
    best, cur, start, bstart = 0, 0, 0, 0
    for i, k in enumerate(keep):
        if k:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, bstart = cur, start
        else:
            cur = 0
    dx = a.size / n
    # trace and retrace are merged inside: averaged, except at scan glitches (one direction only)
    est = estimate_tip(img_tr[bstart:bstart + best], dx, dx, retrace=img_rt[bstart:bstart + best])

    res = {"sample": sample, "sample_note": note,
           "amplitude_sensitivity_m_per_V": m_per_V,
           "scan": {"size_m": a.size, "points": n, "lines": n, "scan_rate_Hz": a.scan_rate,
                    "setpoint_V": a.setpoint * free_V, "free_amplitude_V": free_V,
                    "rows_used": [int(bstart), int(bstart + best - 1)], "final_gain": tuner.g},
           "max_force_N": max(r["max_force_N"] for r in rows), "wall_time_s": time.time() - t0, "lines": rows}
    if est["ok"]:
        f = est["fit"]
        z = est["shape_m"]
        res.update({
            "tip_radius_m": f["R_m"], "half_angle_deg": f["half_angle_deg"],
            "shape": f["shape"],                     # the twin's names: 'sphere' or 'punch'
            "half_angle_measured": f["theta_measured"],
            "note": ("radius of the EFFECTIVE tip seen in this image; in attractive (gentle) AC mode the twin "
                     "images a tip ~6 nm wider than the true one (2026-12-15, AC240, R 25 nm -> ~31 nm). "
                     "The half-angle is only a lower bound on the tip's bluntness when the sample's own "
                     "slopes are not steeper than the tip (twin TipCheck facets: ~30 deg half-angle)."),
            "glitch_pixels_replaced": int(est.get("n_spikes_fixed", 0)),
            "n_maxima_used": est["n_peaks"], "noise_m": est["noise_m"],
            "shape_estimate": {"pixel_m": dx, "offsets_px": est["K_px"],
                               "z_m": [[None if not np.isfinite(v) else float(v) for v in row] for row in z]},
            "all_fits": est["all_fits"]})
        print(f"tip radius {f['R_m']*1e9:.1f} nm, half-angle {f['half_angle_deg']:.1f} deg, shape {res['shape']}, "
              f"{est['n_peaks']} maxima used, rows {bstart}-{bstart + best - 1}")
    else:
        res["error"] = est.get("reason")
        print("no estimate:", est.get("reason"))
    if a.fake:   # the hidden truth, for our own checks only
        t = twin.truth()
        res["fake_truth"] = t
        print(f"(fake twin truth: radius {t['tip_radius']*1e9:.1f} nm, half-angle {t['half_angle']:.1f} deg)")
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    main()
