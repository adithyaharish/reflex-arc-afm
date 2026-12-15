"""
run_p4.py -- Problem 4 entry (self-tuning feedback) on the twin. 2026-12-15.

Scans one AC-mode image with hold=True and chooses the integral gain line by line with
GainTuner (gain_tuner.py). Needs only numpy and the organisers' afm_client.py (requests).
Written for the client as downloaded from the twin on 2026-12-15 (twin_common.py).

    python run_p4.py --fake                      # offline, on fake_afm_client (our simulator)
    python run_p4.py                             # real twin: AFM_TWIN_KEY in the environment
    options: --points 256 --lines 64 --scan-rate 1 --setpoint 0.8 --g0 <start gain> --out p4_result.json

The probe, sample and scan size are left as the twin has them (the judges choose them).
Start gain: --g0, else the twin's present gain. The twin's gain range is 0-100.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from gain_tuner import GainTuner, ringing  # noqa: E402
from twin_common import GAIN_RANGE, connect, group  # noqa: E402


def line_numbers(line, sp_m):
    """Feedback error (from the Amplitude channel, in m, against our own setpoint), trace-retrace
    and ringing. The twin's own line.metrics are used when present (same definitions)."""
    D, m = line.data, (getattr(line, "metrics", None) or {})
    a_tr = np.asarray(D["Amplitude"]["Trace"], float)
    a_rt = np.asarray(D["Amplitude"]["Retrace"], float)
    h_tr, h_rt = np.asarray(D["Height"]["Trace"], float), np.asarray(D["Height"]["Retrace"], float)
    own_err = float(np.sqrt(np.nanmean(np.r_[a_tr - sp_m, a_rt - sp_m] ** 2)))
    err = float(m.get("error_rms", own_err))
    trr = float(m.get("trace_retrace_rms", np.nanstd(h_tr - h_rt)))
    return err, trr, ringing(a_tr)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--probe", default=None, help="fake twin only: AC240 | AC160 | AC55")
    ap.add_argument("--profile", default="sinusoidal", help="fake twin only: the sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--lines", type=int, default=64)
    ap.add_argument("--scan-rate", type=float, default=1.0)
    ap.add_argument("--setpoint", type=float, default=0.8, help="setpoint as a fraction of the free amplitude")
    ap.add_argument("--g0", type=float, default=None)
    ap.add_argument("--out", default="p4_result.json")
    a = ap.parse_args(argv)

    twin = connect(a.fake, a.seed)
    if a.fake:
        twin.set(params={k: v for k, v in (("probe", a.probe), ("profile", a.profile)) if v})
    tune = twin.tune(auto=True) or {}
    free_V = float(group(twin, "tune").get("t_target", 1.0))
    g0 = a.g0 if a.g0 is not None else float(group(twin, "scan").get("gain", 30.0))
    tuner = GainTuner(g0, g_min=max(GAIN_RANGE[0], 0.05), g_max=GAIN_RANGE[1])

    run = twin.image(hold=True, mode="AC Mode", points=a.points, lines=a.lines, scan_rate=a.scan_rate,
                     setpoint_ac=a.setpoint * free_V, gain=tuner.g)
    rows = []
    for line in run.lines(channels=["Height", "Amplitude", "Phase", "MaxForce"]):
        sp_m = float(line.setpoint) if getattr(line, "setpoint", None) else np.nanmean(line.data["Amplitude"]["Trace"])
        err, trr, ring = line_numbers(line, sp_m)
        g_used = tuner.g
        g_next = float(np.clip(tuner.update(err, trr, ring), *GAIN_RANGE))
        tuner.g = g_next
        rows.append({"line": len(rows), "row": int(line.line), "gain": g_used, "error_rms": err,
                     "trace_retrace_rms": trr, "ringing": ring, "state": tuner.state})
        if len(rows) < a.lines:
            run.next(scan={"gain": g_next})
    res = {"settled_at_line": tuner.settled_at, "final_gain": tuner.g, "f0": tune.get("f0"), "q": tune.get("q"),
           "lines": rows, "run_metrics": run.metrics()}
    if a.fake:
        res["fake_truth"] = twin.truth()
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"settled at line {tuner.settled_at}, final gain {tuner.g:.4g}; "
          f"mean error_rms {np.mean([r['error_rms'] for r in rows]):.3g} m, "
          f"mean trace_retrace_rms {np.mean([r['trace_retrace_rms'] for r in rows]):.3g} m")
    return res


if __name__ == "__main__":
    main()
