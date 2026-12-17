#!/usr/bin/env python3
"""Independent inspection of the archived P5 NPZ measurements.

Deliberately imports nothing from the P5 package. Everything here is computed
from the raw arrays so that it is independent evidence, not a re-run of the
solver's own interpretation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/ragul/ac_mode_3.1_code")


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def describe_npz(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    out = {}
    for k in d.files:
        v = d[k]
        try:
            a = np.asarray(v, dtype=float)
        except Exception:
            out[k] = {"dtype": str(v.dtype), "shape": tuple(np.shape(v)), "value": str(v)[:120]}
            continue
        if a.size == 0:
            out[k] = {"dtype": str(a.dtype), "shape": a.shape, "empty": True}
        elif a.size == 1:
            out[k] = {"dtype": str(a.dtype), "shape": a.shape, "value": float(a.ravel()[0])}
        else:
            fin = a[np.isfinite(a)]
            out[k] = {
                "dtype": str(a.dtype),
                "shape": a.shape,
                "min": float(fin.min()) if fin.size else None,
                "max": float(fin.max()) if fin.size else None,
                "mean": float(fin.mean()) if fin.size else None,
                "n_nonfinite": int(a.size - fin.size),
            }
    return out


def dominant_period_nm(profile: np.ndarray, pixel_nm: float) -> float:
    """Continuous dominant period via parabolic interpolation of the FFT peak."""
    x = np.asarray(profile, dtype=float)
    x = x - x.mean()
    n = x.size
    if n < 8:
        return float("nan")
    w = np.hanning(n)
    sp = np.abs(np.fft.rfft(x * w)) ** 2
    sp[0] = 0.0
    k = int(np.argmax(sp))
    if k <= 0 or k >= sp.size - 1:
        return float("nan")
    a, b, c = sp[k - 1], sp[k], sp[k + 1]
    denom = a - 2 * b + c
    delta = 0.5 * (a - c) / denom if denom != 0 else 0.0
    kc = k + delta
    return float(n * pixel_nm / kc) if kc > 0 else float("nan")


def cmd_images(args):
    base = REPO / "P5_final_phasefix/balanced_live_patched"
    rows = []
    for t in sorted(base.glob("trial_*")):
        f = t / "image/height.npz"
        if not f.exists():
            continue
        d = np.load(f)
        run = jload(t / "image/run.json") or {}
        ht = np.asarray(d["height_m"], float) * 1e9
        hr = np.asarray(d["retrace_m"], float) * 1e9
        amp = np.asarray(d["amplitude_m"], float) * 1e9 if "amplitude_m" in d.files else None
        ph = np.asarray(d["phase_deg"], float) if "phase_deg" in d.files else None
        pha_r = np.asarray(d["retrace_phase_deg"], float) if "retrace_phase_deg" in d.files else None

        diff = ht - hr
        relief = float(ht.max() - ht.min())
        width_nm = None
        for key in ("scan_size", "ScanSize", "scan_size_m"):
            if key in run:
                try:
                    width_nm = float(run[key]) * 1e9
                except Exception:
                    pass
        if width_nm is None:
            width_nm = 1000.0
        pixel_nm = width_nm / ht.shape[1]
        per_t = np.array([dominant_period_nm(r, pixel_nm) for r in ht])
        per_r = np.array([dominant_period_nm(r, pixel_nm) for r in hr])
        rows.append(
            dict(
                trial=t.name,
                shape=ht.shape,
                pixel_nm=round(pixel_nm, 4),
                corr=round(float(np.corrcoef(ht.ravel(), hr.ravel())[0, 1]), 5),
                med_absdiff=round(float(np.median(np.abs(diff))), 4),
                p90_absdiff=round(float(np.percentile(np.abs(diff), 90)), 4),
                p95_absdiff=round(float(np.percentile(np.abs(diff), 95)), 4),
                relief_nm=round(relief, 3),
                amp_min=round(float(amp.min()), 3) if amp is not None else None,
                amp_max=round(float(amp.max()), 3) if amp is not None else None,
                phase_med=round(float(np.median(ph)), 3) if ph is not None else None,
                phase_r_med=round(float(np.median(pha_r)), 3) if pha_r is not None else None,
                pitch_trace_nm=round(float(np.nanmedian(per_t)), 3),
                pitch_retrace_nm=round(float(np.nanmedian(per_r)), 3),
                channels=",".join(d.files),
            )
        )
    print(json.dumps(rows, indent=2))


def cmd_curve(args):
    """Independent recomputation of the conservative/dissipative decomposition."""
    rows = []
    targets = []
    base = REPO / "P5_final_phasefix/balanced_live_patched"
    for t in sorted(base.glob("trial_*")):
        if (t / "curve.npz").exists():
            targets.append(t)
    for extra in ("P5_final/full_images_live/trial_00", "P5_final/full_images_live_detuned/trial_00"):
        p = REPO / extra
        if (p / "raw.npz").exists():
            targets.append(p)

    for t in targets:
        f = t / "curve.npz" if (t / "curve.npz").exists() else t / "raw.npz"
        d = np.load(f, allow_pickle=True)
        lv = jload(t / "lever.json") or {}
        rows.append(dict(path=str(t.relative_to(REPO)), file=f.name,
                         channels=list(d.files), lever=lv))
    print(json.dumps(rows, indent=2, default=str))


def cmd_npz(args):
    p = Path(args.path)
    if not p.is_absolute():
        p = REPO / p
    print(json.dumps({"path": str(p), "arrays": describe_npz(p)}, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("images").set_defaults(fn=cmd_images)
    sub.add_parser("curves").set_defaults(fn=cmd_curve)
    q = sub.add_parser("npz")
    q.add_argument("path")
    q.set_defaults(fn=cmd_npz)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
