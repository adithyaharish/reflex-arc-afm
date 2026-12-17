"""Run P5 on the assigned AC scan. Optional matched phase/curve cross-check."""

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
from requests import RequestException

from afm_client import Twin, _f32
from p5_acquire import Acquisition, assigned_image, read_scan, same
from p5_io import read_json, write_json
from p5_signal import analyze, approach_signature, predict, require
from p5_solver import AGREEMENT, combine, empty

# The judge can replace this in a local copy. Never commit a real key.
API_KEY = ""
CURVE_CHANNELS = ("ZSensor", "Amplitude", "Phase")
CURVE_SETUP = {
    "force_dist": 30e-9,
    "velocity": 2e-7,
    "trig_ratio": 0.3,
    "sample_rate": 2000,
    "lpf": 1000,
    "dwell": 0.0,
}
SCAN_SETUP = {
    "scan_rate": 1.0,
    "gain": 10.0,
    "phase_offset": 0.0,
    "setpoint_ac": 0.22,
    "scan_angle": 0.0,
}


def measured_curve(run):
    # The official Run.force_curve decodes every column. Use its same HTTP
    # endpoint and float decoder, selecting only the allowed columns first.
    data = run.twin._call("GET", f"/api/runs/{run.id}/curve")["data"]
    return {k: _f32(data[k]).astype(float) for k in CURVE_CHANNELS}


def paired_estimate(guard, out, scan, image):
    """Require agreement in the limited calibration domain. No read of tip/sample settings."""
    require(
        all(same(scan.get(k), v) for k, v in SCAN_SETUP.items())
        and abs(float(scan.get("drive_freq", 0)) - 60500) <= 2,
        "outside calibrated scan controls",
    )
    cal = read_json(Path(__file__).with_name("calibration.json"))
    require("pitch_nm" in cal["image"], "missing measured pitch calibration")
    # These are protocol assumptions. The independent curve must also verify
    # the free baseline before the image estimate can be released.
    frame = analyze(
        out / "image" / "height.npz",
        cal["image"],
        probe="AC240",
        free_nm=15.0,
        sp=0.8,
        free_phase_deg=90.0,
        phase_offset_deg=0.0,
    )
    require(frame["status"] == "experimental", ", ".join(frame["warnings"]))
    require(
        not image.get("shape") or image["shape"] == frame["shape"],
        "height and phase disagree on shape",
    )
    require(same(scan, read_scan(guard.twin)), "scan changed before curve")
    folder = out / "curve"
    folder.mkdir()
    run = guard.acquire(guard.twin.force_curve, folder, **CURVE_SETUP)
    require(same(scan, read_scan(guard.twin)), "scan changed during curve")
    data = measured_curve(run)
    np.savez_compressed(folder / "measured.npz", **data)
    sig = approach_signature(data)
    require(
        abs(sig["free_nm"] - 15) < 0.15 and abs(sig["free_phase_deg"] - 90) < 0.3,
        "curve does not confirm the reference baseline",
    )
    curve = predict(sig["response"], cal["curve"])
    require(
        not curve["beyond_training"] and 10 <= curve["radius_nm"] <= 45,
        "curve outside calibration support",
    )
    require(
        curve["shape"] == frame["shape"]
        and abs(curve["radius_nm"] / frame["radius_nm"] - 1) <= AGREEMENT,
        "curve and phase estimates disagree",
    )
    return {
        "status": "estimated",
        "decision": "paired_phase",
        "confidence": "experimental",
        "reason": "matched image phase and approach curve",
        "shape": frame["shape"],
        "radius_nm": frame["radius_nm"],
        "tip_radius_m": frame["radius_nm"] * 1e-9,
        "half_angle_deg": None,
        "action": "report_estimate",
        "methods": {"image": image, "phase": frame, "curve": curve},
    }


def judge(twin, out, phase_curve=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    guard = Acquisition(twin)
    guard.idle()
    image, scan = assigned_image(guard, out, include_ac=phase_curve)
    result = combine(image)
    if phase_curve and scan is not None and result["status"] != "estimated":
        try:
            result = paired_estimate(guard, out, scan, image)
        except (KeyError, ValueError) as exc:
            result = combine(image, empty(f"phase/curve check: {exc}"))
    result.setdefault("half_angle_deg", None)
    write_json(out / "p5_result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=Path("p5_run_" + uuid4().hex[:12]))
    parser.add_argument(
        "--phase-curve",
        action="store_true",
        help="allow up to one extra AC curve for the experimental matched protocol",
    )
    args = parser.parse_args(argv)
    key = API_KEY.strip() or os.environ.get("AFM_TWIN_KEY", "").strip()
    if not key:
        print("Set AFM_TWIN_KEY or fill API_KEY in a local copy.", file=sys.stderr)
        return 1
    try:
        result = judge(Twin("https://smartafm.com", key=key), args.out, args.phase_curve)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, RequestException) as exc:
        print("P5 stopped:", str(exc).replace(key, "[redacted]"), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("status", "shape", "radius_nm", "half_angle_deg", "confidence", "reason")
            },
            allow_nan=False,
        )
    )
    print("Saved", args.out / "p5_result.json")
    return 0 if result["status"] == "estimated" else 2


if __name__ == "__main__":
    raise SystemExit(main())
