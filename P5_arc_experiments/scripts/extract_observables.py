#!/usr/bin/env python3
"""TRACK A step 3-5: recover every requested observable from all 11 archived
SmartAFM curves, approach AND retract, using per-curve measured lever
parameters and drive frequency (so detuning is handled exactly, not assumed).

Permitted channels only: ZSensor, Amplitude, Phase, Deflection.
Segment is used solely to split approach from retract (it is an acquisition
index, not a physical measurement, and is never a feature).

Outputs
  results/effective_damping.csv    one row per (curve, direction, ratio)
  results/quadrature_features.csv  one row per (curve, direction), wide form
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/ragul/P5_arc_experiments")
RES = ROOT / "results"
ARCHIVE = Path("/home/ragul/ac_mode_3.1_code/P5_final_phasefix/balanced_live_patched")

RATIOS = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65,
          0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30]

TRUTH = {
    "trial_00": ("sphere", 25), "trial_01": ("sphere", 10), "trial_02": ("punch", 10),
    "trial_03": ("sphere", 25), "trial_04": ("punch", 25), "trial_05": ("sphere", 45),
    "trial_06": ("punch", 45), "trial_07": ("sphere", 10), "trial_08": ("punch", 10),
    "trial_09": ("sphere", 25), "trial_10": ("punch", 25),
}


def monotone_interp(x, y, xq):
    """Interpolate y at xq where x is DECREASING (amplitude ratio on approach).

    Returns nan if xq lies outside the measured span: never extrapolates.
    Uses the LAST bracketing crossing so a noisy first dip does not win.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = []
    for q in xq:
        # find all i with x[i] >= q >= x[i+1]
        br = np.flatnonzero((x[:-1] >= q) & (x[1:] <= q))
        if br.size == 0:
            out.append(float("nan"))
            continue
        i = int(br[-1])
        x0, x1, y0, y1 = x[i], x[i + 1], y[i], y[i + 1]
        out.append(float(y0 if x0 == x1 else y0 + (y1 - y0) * (q - x0) / (x1 - x0)))
    return np.array(out)


def analyse_segment(z, a, ph, dfl, k, Q, f0, fd, direction):
    """Full observable set for one direction of one curve.

    z, a, dfl in metres; ph in degrees. Returns dict of arrays + scalars.
    """
    u = fd / f0
    omega = 2 * math.pi * fd
    nb = max(8, a.size // 20)

    # --- free baseline, taken at the far-from-surface end of THIS direction
    a0 = float(np.median(a[:nb]))
    phi = np.unwrap(np.deg2rad(ph))
    phi0 = float(np.median(phi[:nb]))

    # --- corrected absolute phase: the free phase must equal the driven-oscillator
    #     value atan2(u/Q, 1-u^2). Any difference is the instrument's phase offset.
    phi_free_theory = math.atan2(u / Q, 1 - u * u)
    offset = phi0 - phi_free_theory              # instrumental, removed below
    phi_abs = phi - offset                       # corrected ABSOLUTE phase
    phi_rel = phi - phi0                         # RELATIVE phase (offset-free)

    # --- harmonic quadratures, exact for arbitrary detuning
    F0 = k * a0 * math.hypot(1 - u * u, u / Q)   # drive force amplitude (N)
    C = k * (1 - u * u) * a - F0 * np.cos(phi_abs)
    S = F0 * np.sin(phi_abs) - k * (u / Q) * a

    ratio = a / a0
    b_eff = np.where(a > 0, S / (a * omega), np.nan)      # N s / m
    E_dis = math.pi * S * a                                # J per cycle
    return dict(a0=a0, u=u, F0=F0, offset_deg=math.degrees(offset),
                ratio=ratio, z=z, a=a, dfl=dfl,
                phi_abs=phi_abs, phi_rel=phi_rel, C=C, S=S,
                b_eff=b_eff, E_dis=E_dis, direction=direction)


def main():
    long_rows, wide_rows = [], []
    for t in sorted(TRUTH):
        f = ARCHIVE / t / "curve.npz"
        if not f.exists():
            continue
        d = np.load(f)
        shape, R = TRUTH[t]
        k, Q = float(d["k"]), float(d["Q"])
        f0, fd = float(d["f0"]), float(d["fd"])
        sign = float(d["phase_sign"])
        seg = np.asarray(d["Segment"], float)
        z_all = np.asarray(d["ZSensor"], float)
        a_all = np.asarray(d["Amplitude"], float)
        p_all = sign * np.asarray(d["Phase"], float)
        f_all = np.asarray(d["Deflection"], float)

        for direction, mask in (("approach", seg == 0), ("retract", seg == 1)):
            if mask.sum() < 40:
                continue
            z, a, p, fl = z_all[mask], a_all[mask], p_all[mask], f_all[mask]
            # orient so the sequence starts far away (large amplitude) and
            # moves towards the surface: retract is time-reversed for analysis
            if direction == "retract":
                z, a, p, fl = z[::-1], a[::-1], p[::-1], fl[::-1]
            r = analyse_segment(z, a, p, fl, k, Q, f0, fd, direction)

            rat = r["ratio"]
            # interpolate every observable at the exact requested ratios
            interp = {name: monotone_interp(rat, r[name], RATIOS)
                      for name in ("phi_rel", "phi_abs", "C", "S", "b_eff",
                                   "E_dis", "z", "a", "dfl")}
            with np.errstate(invalid="ignore", divide="ignore"):
                sc = interp["S"] / interp["C"]

            z_at80 = interp["z"][RATIOS.index(0.80)]
            dfl_at95 = interp["dfl"][RATIOS.index(0.95)]
            wide = dict(trial=t, shape=shape, R_nm=R, direction=direction,
                        a0_nm=r["a0"] * 1e9, u=r["u"], k=k, Q=Q, f0=f0, fd=fd,
                        F0_nN=r["F0"] * 1e9, phase_offset_deg=r["offset_deg"],
                        n_points=int(mask.sum()))
            for i, q in enumerate(RATIOS):
                tag = f"{int(q*100):02d}"
                long_rows.append(dict(
                    trial=t, shape=shape, R_nm=R, direction=direction, ratio=q,
                    phi_rel_deg=math.degrees(interp["phi_rel"][i]),
                    phi_abs_deg=math.degrees(interp["phi_abs"][i]),
                    C_nN=interp["C"][i] * 1e9, S_nN=interp["S"][i] * 1e9,
                    S_over_C=sc[i],
                    b_eff_uNs_per_m=interp["b_eff"][i] * 1e6,
                    E_dis_zJ=interp["E_dis"][i] * 1e21,
                    z_nm=interp["z"][i] * 1e9,
                    dz_from_95_nm=(interp["z"][i] - interp["z"][0]) * 1e9,
                    amp_nm=interp["a"][i] * 1e9,
                    deflection_pm=interp["dfl"][i] * 1e12,
                    ddfl_from_95_pm=(interp["dfl"][i] - dfl_at95) * 1e12,
                ))
                wide[f"phi_{tag}"] = math.degrees(interp["phi_rel"][i])
                wide[f"SC_{tag}"] = sc[i]
                wide[f"beff_{tag}"] = interp["b_eff"][i] * 1e6
                wide[f"C_{tag}"] = interp["C"][i] * 1e9
                wide[f"S_{tag}"] = interp["S"][i] * 1e9
                wide[f"E_{tag}"] = interp["E_dis"][i] * 1e21
                wide[f"dz_{tag}"] = (interp["z"][i] - z_at80) * 1e9
                wide[f"ddfl_{tag}"] = (interp["dfl"][i] - dfl_at95) * 1e12
            wide_rows.append(wide)

    RES.mkdir(parents=True, exist_ok=True)
    with (RES / "effective_damping.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(long_rows[0]))
        w.writeheader()
        w.writerows(long_rows)
    with (RES / "quadrature_features.csv").open("w", newline="") as fh:
        keys = sorted({k for r in wide_rows for k in r})
        lead = ["trial", "shape", "R_nm", "direction", "a0_nm", "u", "k", "Q",
                "f0", "fd", "F0_nN", "phase_offset_deg", "n_points"]
        order = lead + [k for k in keys if k not in lead]
        w = csv.DictWriter(fh, fieldnames=order)
        w.writeheader()
        w.writerows(wide_rows)

    # ---- console summary
    print(f"curves: {len({r['trial'] for r in wide_rows})}, "
          f"segments: {len(wide_rows)}, long rows: {len(long_rows)}")
    print("\nPER-CURVE SETUP (measured, per curve -- detuning handled exactly)")
    print(f"  {'trial':<9}{'shape':<8}{'R':>4}{'dir':>9}{'A0 nm':>8}{'u':>12}"
          f"{'Q':>9}{'F0 nN':>8}{'offset deg':>11}{'n':>5}")
    for r in wide_rows:
        print(f"  {r['trial']:<9}{r['shape']:<8}{r['R_nm']:>4}{r['direction']:>9}"
              f"{r['a0_nm']:>8.3f}{r['u']:>12.8f}{r['Q']:>9.3f}{r['F0_nN']:>8.4f}"
              f"{r['phase_offset_deg']:>11.4f}{r['n_points']:>5}")

    print("\nCOVERAGE: fraction of the 14 ratios actually reached (no extrapolation)")
    for r in wide_rows:
        got = sum(1 for q in RATIOS if not math.isnan(r[f"phi_{int(q*100):02d}"]))
        print(f"  {r['trial']:<9}{r['direction']:<9} {got:>2}/14")

    print(f"\nwrote {RES/'effective_damping.csv'}")
    print(f"wrote {RES/'quadrature_features.csv'}")


if __name__ == "__main__":
    main()
