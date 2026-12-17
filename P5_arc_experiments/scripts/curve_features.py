#!/usr/bin/env python3
"""Extract permitted-channel features from archived AC force curves and join ground truth.

Permitted channels only: Amplitude, Phase, Deflection, Height, ZSensor.
Segment / Force / MaxForce / MinForce / Truth / NormMean are NOT read.
Ground truth is joined only for scoring, never used as a feature.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

REPO = Path("/home/ragul/ac_mode_3.1_code")
BASE = REPO / "P5_final_phasefix/balanced_live_patched"


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def approach_slice(z: np.ndarray):
    i_min, i_max = int(np.argmin(z)), int(np.argmax(z))
    turn = i_min if abs(z[i_min] - z[0]) > abs(z[i_max] - z[0]) else i_max
    return slice(0, turn + 1), slice(turn + 1, z.size)


def features(trial: Path) -> dict | None:
    f = trial / "curve.npz"
    if not f.exists():
        f = trial / "raw.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    need = {"ZSensor", "Amplitude", "Phase"}
    if not need <= set(d.files):
        return None
    lever = jload(trial / "lever.json")
    scal = {k: float(np.asarray(d[k])) for k in d.files if np.asarray(d[k]).ndim == 0}
    for k in ("k", "Q", "f0", "fd", "phase_sign"):
        if k in scal:
            lever.setdefault(k, scal[k])

    z_all = np.asarray(d["ZSensor"], float)
    ap, re = approach_slice(z_all)
    z = z_all[ap] * 1e9
    a = np.asarray(d["Amplitude"], float)[ap] * 1e9
    ph = np.asarray(d["Phase"], float)[ap]
    zr = z_all[re] * 1e9
    ar = np.asarray(d["Amplitude"], float)[re] * 1e9
    phr = np.asarray(d["Phase"], float)[re]

    k = float(lever["k"]); Q = float(lever["Q"])
    f0 = float(lever["f0"]); fd = float(lever["fd"])
    sign = float(lever.get("phase_sign", 1))
    u = fd / f0
    nb = max(8, a.size // 20)
    a0 = float(np.median(a[:nb]))
    phi = np.unwrap(np.deg2rad(sign * ph))
    phi0 = float(np.median(phi[:nb]))
    phi_rel_deg = np.rad2deg(phi - phi0)  # phase shift relative to free, in deg

    drive = k * a0 * math.hypot(1 - u * u, u / Q)
    delta = phi0 - math.atan2(u / Q, 1 - u * u)
    C = k * (1 - u * u) * a - drive * np.cos(phi - delta)
    S = drive * np.sin(phi - delta) - k * (u / Q) * a

    rel = (z - z[0]) * np.sign(z[0] - z[-1])  # increases toward contact

    out = dict(trial=trial.name, n_approach=int(a.size), a0_nm=a0, u=u,
               k=k, Q=Q, f0=f0, fd=fd, phase_sign=sign)

    # --- amplitude-referenced phase features (free of absolute phase offset) ---
    for r in (0.90, 0.80, 0.70, 0.60, 0.50, 0.40):
        tgt = r * a0
        below = np.flatnonzero(a <= tgt)
        if below.size:
            i = int(below[0])
            out[f"phi_at_a{int(r*100)}"] = float(phi_rel_deg[i])
            out[f"SC_at_a{int(r*100)}"] = float(S[i] / C[i]) if C[i] != 0 else float("nan")
            out[f"C_at_a{int(r*100)}"] = float(C[i])
        else:
            out[f"phi_at_a{int(r*100)}"] = float("nan")
            out[f"SC_at_a{int(r*100)}"] = float("nan")
            out[f"C_at_a{int(r*100)}"] = float("nan")

    out["phi_max_rel_deg"] = float(np.max(phi_rel_deg))
    out["phi_max_abs_deg"] = float(np.max(ph))
    out["a_at_phi_max_ratio"] = float(a[int(np.argmax(phi_rel_deg))] / a0)
    out["amin_ratio"] = float(a.min() / a0)

    # --- onset / interaction range ---
    hit = np.flatnonzero(a[nb:] < 0.98 * a0)
    if hit.size:
        start = nb + int(hit[0])
        out["onset_index"] = start
        out["onset_rel_nm"] = float(rel[start])
        # z travel from onset to minimum amplitude
        out["range_nm"] = float(rel[int(np.argmin(a))] - rel[start])
        # positive-C consecutive run
        noise = 1.4826 * np.median(np.abs(C[:nb] - np.median(C[:nb])))
        floor = max(0.003, 5 * noise)
        end = start
        while end < a.size and C[end] > floor and a[end] < 0.99 * a0:
            end += 1
        out["posC_run"] = int(end - start)
        out["posC_run_frac"] = float((end - start) / a.size)
        if end - start > 2:
            sl = slice(start, end)
            out["quad_p90"] = float(np.percentile(np.abs(S[sl]) / C[sl], 90))
            out["quad_med"] = float(np.median(np.abs(S[sl]) / C[sl]))
            out["C_max_nN"] = float(C[sl].max())
            # log-log slope of C against separation proxy
            dd = rel[sl].max() - rel[sl] + 0.5
            m = (dd > 0) & (C[sl] > 0)
            if m.sum() > 5:
                out["dlogC_dlogd"] = float(np.polyfit(np.log(dd[m]), np.log(C[sl][m]), 1)[0])

    # --- dissipated energy per cycle (Cleveland): permitted channels only ---
    # E_dis = pi k A A0 / Q * ( sin(phi) - A/A0 * (fd/f0) ) ... use measured phase
    ratio = a / a0
    sphi = np.sin(phi - delta)
    out["Edis_norm_at_a80"] = float("nan")
    tgt = np.flatnonzero(a <= 0.80 * a0)
    if tgt.size:
        i = int(tgt[0])
        out["Edis_norm_at_a80"] = float(ratio[i] * sphi[i] - (u) * ratio[i] ** 2)

    # --- approach/retract hysteresis (permitted channels) ---
    if ar.size > 10:
        relr = (zr - z[0]) * np.sign(z[0] - z[-1])
        gi = np.linspace(max(rel.min(), relr.min()), min(rel.max(), relr.max()), 64)
        oa = np.argsort(rel); orr = np.argsort(relr)
        ai = np.interp(gi, rel[oa], a[oa])
        ari = np.interp(gi, relr[orr], ar[orr])
        phii = np.interp(gi, rel[oa], phi_rel_deg[oa])
        phr_u = np.rad2deg(np.unwrap(np.deg2rad(sign * phr)) - phi0)
        phri = np.interp(gi, relr[orr], phr_u[orr])
        out["hyst_amp_area_nm"] = float(np.trapezoid(ari - ai, gi) / a0)
        out["hyst_amp_max_nm"] = float(np.max(np.abs(ari - ai)))
        out["hyst_phase_max_deg"] = float(np.max(np.abs(phri - phii)))
        out["hyst_phase_area_deg"] = float(np.trapezoid(phri - phii, gi))
    return out


def main():
    plan = {r["trial"]: r for r in json.loads((BASE / "plan.json").read_text())}
    rows = []
    for t in sorted(BASE.glob("trial_*")):
        fx = features(t)
        if fx is None:
            continue
        idx = int(t.name.split("_")[1])
        g = plan.get(idx, {})
        fx.update(true_shape=g.get("shape"), true_radius_nm=g.get("radius_nm"),
                  profile=g.get("profile"), width_nm=g.get("width_nm"),
                  orientation=g.get("orientation"), role=g.get("role"),
                  probe=g.get("probe"))
        rows.append(fx)
    outp = Path("/home/ragul/P5_arc_experiments/results/curve_features.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows, indent=2))

    hdr = ["trial", "true_shape", "true_radius_nm", "profile", "orientation",
           "posC_run", "quad_p90", "quad_med", "phi_max_rel_deg",
           "phi_at_a80", "phi_at_a60", "SC_at_a80", "range_nm", "dlogC_dlogd",
           "hyst_phase_max_deg", "Edis_norm_at_a80"]
    print(" ".join(f"{h:>16}" for h in hdr))
    for r in rows:
        print(" ".join(
            f"{r.get(h):>16.4f}" if isinstance(r.get(h), float) else f"{str(r.get(h)):>16}"
            for h in hdr))
    print("wrote", outp)


if __name__ == "__main__":
    main()
