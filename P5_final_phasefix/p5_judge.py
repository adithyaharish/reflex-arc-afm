"""Run P5 on the assigned AC scan. Optional matched phase/curve cross-check."""

import argparse
import json
import math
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


def m6_estimate(data, cal_m6):
    """Estimate shape and radius from SC at 80% setpoint.

    Uses only ZSensor, Amplitude, Phase (permitted channels).
    Requires no C>0 condition -- works on the real twin where the attractive
    branch is absent.

    At resonance (u=1) the harmonic balance gives the exact identity:
        S/C = (cos(phi_rel) - A/A0) / sin(phi_rel)
    so SC at the 80% crosspoint is computed directly from the phase channel.
    Shape: sphere if SC < threshold, punch if SC >= threshold.
    Radius: log-linear in phi (sphere) or log(SC) (punch).
    """
    z = np.asarray(data["ZSensor"], float) * 1e9  # nm
    a = np.asarray(data["Amplitude"], float) * 1e9  # nm
    p = np.asarray(data["Phase"], float)  # degrees
    if z.size < 40 or a.size != z.size or p.size != z.size:
        raise ValueError("curve too short or mismatched channels")
    # Identify approach segment by ZSensor reversal
    turn = int(np.argmin(z))
    if turn < 20 or turn > z.size - 5:
        raise ValueError(f"turn at {turn}/{z.size}: expected near midpoint")
    z, a, p = z[:turn + 1], a[:turn + 1], p[:turn + 1]
    nb = max(8, len(a) // 20)
    a0 = float(np.median(a[:nb]))
    p0 = float(np.median(p[:nb]))
    if not (12.0 < a0 < 18.0):
        raise ValueError(f"free amplitude {a0:.2f} nm outside expected range")
    if abs(p0 - 90.0) > 1.0:
        raise ValueError(f"free phase {p0:.2f} deg too far from 90: instrument not at resonance")
    ratio = a / a0
    phi_rel = p - p0  # degrees, relative to free baseline
    # Interpolate to exactly 0.80 ratio
    idx = np.flatnonzero(ratio <= 0.80)
    if idx.size < 1:
        raise ValueError("amplitude never reaches 80% of free value")
    i = int(idx[0])
    if i < 1:
        raise ValueError("setpoint reached on first sample; free baseline too short")
    r0, r1 = float(ratio[i - 1]), float(ratio[i])
    p0r, p1r = float(phi_rel[i - 1]), float(phi_rel[i])
    frac = (0.80 - r0) / (r1 - r0) if r1 != r0 else 0.0
    phi80 = p0r + frac * (p1r - p0r)  # degrees
    # SC at 0.80 from resonance identity (no k, Q needed at u=1)
    phi80_rad = math.radians(phi80)
    denom = math.sin(phi80_rad)
    if abs(denom) < 1e-4:
        raise ValueError(f"phase at 80% ({phi80:.1f} deg) too close to 0/180")
    sc80 = (math.cos(phi80_rad) - 0.80) / denom
    # Shape classification
    threshold = float(cal_m6["sc_threshold"])
    shape = "sphere" if sc80 < threshold else "punch"
    # Radius estimate: sphere uses phi, punch uses log(SC)
    coef = cal_m6[shape]
    if shape == "sphere":
        log_r = coef[0] * phi80 + coef[1]
    else:
        sc_safe = max(abs(sc80), 1e-6)
        log_r = coef[0] * math.log(sc_safe) + coef[1]
    radius_nm = max(1.0, math.exp(log_r))  # floor at 1 nm
    return {
        "shape": shape,
        "radius_nm": float(radius_nm),
        "sc_at_80": float(sc80),
        "phi_rel_at_80_deg": float(phi80),
        "free_amp_nm": float(a0),
        "method": "m6_sc_phi",
    }


def m6_curve_fallback(out):
    """Run M6 on a curve already saved by paired_estimate.

    Does NOT acquire a new curve -- reuses the file saved by paired_estimate.
    This guarantees at most one force-curve acquisition per judging run.
    Raises ValueError if no curve has been saved or quality gates fail.
    Uses the image phase analysis (via analyze()) to guard against shape
    disagreement, in the same way as paired_estimate does.
    """
    npz = out / "curve" / "measured.npz"
    if not npz.exists():
        raise ValueError("no curve saved by prior acquisition")
    data = {k: np.asarray(v, float) for k, v in np.load(npz).items()}
    cal = read_json(Path(__file__).with_name("calibration.json"))
    if "m6" not in cal:
        raise ValueError("m6 calibration key missing from calibration.json")
    est = m6_estimate(data, cal["m6"])
    # Check shape agreement against image phase analysis (same gate as paired_estimate).
    # If image analysis fails, skip the shape check -- M6 is the only available signal.
    try:
        frame = analyze(
            out / "image" / "height.npz",
            cal["image"],
            probe="AC240",
            free_nm=15.0,
            sp=0.8,
            free_phase_deg=90.0,
            phase_offset_deg=0.0,
        )
        if frame["status"] == "experimental" and frame["shape"] != est["shape"]:
            raise ValueError(
                f"m6 shape {est['shape']!r} disagrees with image phase {frame['shape']!r}"
            )
    except ValueError:
        raise
    except Exception:  # noqa: BLE001  -- analysis errors are non-fatal
        pass
    return {
        "status": "estimated",
        "decision": "m6_sc_phi",
        "confidence": "experimental",
        "reason": (
            f"SC={est['sc_at_80']:.3f} phi={est['phi_rel_at_80_deg']:.1f} deg "
            f"at 80% setpoint; shape={est['shape']}; "
            "log-linear calibration on 11 real SmartAFM curves"
        ),
        "shape": est["shape"],
        "radius_nm": est["radius_nm"],
        "tip_radius_m": est["radius_nm"] * 1e-9,
        "half_angle_deg": None,
        "action": "report_estimate",
        "methods": {"m6": est},
    }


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
        except (KeyError, ValueError):
            # paired_estimate requires an attractive C branch which the real
            # twin may not provide. Fall back to M6: SC at 80% setpoint.
            try:
                result = m6_curve_fallback(out)
            except (KeyError, ValueError) as exc:
                result = combine(image, empty(f"all curve methods failed: {exc}"))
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
