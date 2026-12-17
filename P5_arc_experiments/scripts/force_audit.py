#!/usr/bin/env python3
"""Independent harmonic-balance audit of the archived AC force curves.

Imports nothing from the P5 package. The harmonic balance is re-derived here so
that agreement with the solver is independent corroboration rather than a
tautology.

Derivation (point-mass cantilever, z(t) = A cos(wt - phi)):

    m z'' + gamma z' + k z = F0 cos(wt) + Fts

    cos(wt-phi) projection :  Fc = k A (1 - u^2) - F0 cos(phi)
    sin(wt-phi) projection :  Fs = F0 sin(phi)   - k (u/Q) A

with u = fd/f0, gamma*w = k*u/Q and F0 = k A0 hypot(1-u^2, u/Q) fixed by the
free-oscillation baseline. Fc > 0 means the first harmonic of the tip-sample
force is attractive-dominated; Fs is the dissipative quadrature component.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

REPO = Path("/home/ragul/ac_mode_3.1_code")


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def load_curve(trial: Path):
    """Return SI channels for one archived curve plus its lever constants."""
    f = trial / "curve.npz"
    if not f.exists():
        f = trial / "raw.npz"
    d = np.load(f, allow_pickle=True)
    ch = {k: np.asarray(d[k], float) for k in d.files if np.asarray(d[k]).ndim == 1}
    scal = {k: float(np.asarray(d[k])) for k in d.files if np.asarray(d[k]).ndim == 0}
    lever = jload(trial / "lever.json")
    for k in ("k", "Q", "f0", "fd", "phase_sign"):
        if k in scal:
            lever.setdefault(k, scal[k])
    return ch, lever, f


def approach_mask_from_zsensor(z: np.ndarray) -> np.ndarray:
    """Identify the approach half without reading Segment.

    ZSensor decreases (or increases) monotonically to a turnaround, then
    reverses. Take everything up to the extremum that is furthest from the
    start.
    """
    i_min, i_max = int(np.argmin(z)), int(np.argmax(z))
    turn = i_min if abs(z[i_min] - z[0]) > abs(z[i_max] - z[0]) else i_max
    m = np.zeros(z.size, bool)
    m[: turn + 1] = True
    return m


def harmonic_balance(z, amp, phase_deg, lever, phase_sign=None, nb=None):
    k = float(lever["k"])
    Q = float(lever["Q"])
    f0 = float(lever["f0"])
    fd = float(lever["fd"])
    sign = float(lever.get("phase_sign", 1)) if phase_sign is None else float(phase_sign)
    u = fd / f0

    z_nm = z * 1e9
    a_nm = amp * 1e9
    ph = np.unwrap(np.deg2rad(sign * phase_deg))

    n = a_nm.size
    if nb is None:
        nb = max(8, n // 20)
    a0 = float(np.median(a_nm[:nb]))
    # free-oscillation phase predicted by the driven-oscillator solution
    phi_free_theory = math.atan2(u / Q, 1.0 - u * u)
    delta = float(np.median(ph[:nb])) - phi_free_theory  # instrument phase offset
    drive = k * a0 * math.hypot(1 - u * u, u / Q)

    phi = ph - delta
    C = k * (1 - u * u) * a_nm - drive * np.cos(phi)
    S = drive * np.sin(phi) - k * (u / Q) * a_nm

    # separation: distance of closest approach = z - (nearest free z) ... use
    # relative piezo travel with sign so that it decreases toward contact
    rel = (z_nm - z_nm[0]) * np.sign(z_nm[0] - z_nm[-1])
    return dict(
        u=u, a0_nm=a0, drive_nN=drive, delta_deg=math.degrees(delta),
        phi_free_theory_deg=math.degrees(phi_free_theory),
        rel_nm=rel, a_nm=a_nm, C=C, S=S, phi_deg=np.rad2deg(phi), nb=nb,
        k=k, Q=Q, f0=f0, fd=fd, sign=sign,
    )


def branch_stats(hb):
    """Consecutive positive-C run after amplitude onset, plus quadrature ratio."""
    a_nm, C, S, nb, a0 = hb["a_nm"], hb["C"], hb["S"], hb["nb"], hb["a0_nm"]
    noise = 1.4826 * np.median(np.abs(C[:nb] - np.median(C[:nb])))
    floor = max(0.003, 5 * noise)
    hit = np.flatnonzero(a_nm[nb:] < 0.98 * a0)
    if not hit.size:
        return dict(reason="no interaction after free baseline")
    start = nb + int(hit[0])
    end = start
    while end < a_nm.size and C[end] > floor and a_nm[end] < 0.99 * a0:
        if end > start and (abs(a_nm[end] - a_nm[end - 1]) > 0.12 * a0
                            or abs(hb["phi_deg"][end] - hb["phi_deg"][end - 1]) > 15):
            break
        end += 1
    sl = slice(start, end)
    out = dict(start=start, stop=end, npts=end - start,
               noise_nN=float(noise), floor_nN=float(floor),
               c_free_median_nN=float(np.median(C[:nb])))
    if end - start > 0:
        ratio = np.abs(S[sl]) / C[sl]
        out.update(
            quadrature_p90=float(np.percentile(ratio, 90)),
            quadrature_median=float(np.median(ratio)),
            c_min_nN=float(C[sl].min()), c_max_nN=float(C[sl].max()),
            amp_ratio_at_start=float(a_nm[start] / a0),
            amp_ratio_at_stop=float(a_nm[end - 1] / a0),
        )
    return out


# ---------------------------------------------------------------- force models

def h1_sphere(d, A, Kappa):
    """First cosine harmonic of -H R / (6 d^2) sampled over z = d + A + A cos t.

    Exact: (2/T)*int F cos = -Kappa * 2A / (d(d+2A))^{3/2}  with Kappa>0 giving C>0.
    """
    return Kappa * 2 * A / np.power(d * (d + 2 * A), 1.5)


def h1_punch(d, A, Kappa):
    """Same for a 1/d^3 law (flat punch van der Waals)."""
    return Kappa * 3 * A * (d + A) / np.power(d * (d + 2 * A), 2.5)


def fit_power_law(rel, a, C, power, free_power=False):
    """Fit C(rel) = h1(rel + d0, a, Kappa) in log space. Returns dict."""
    from scipy.optimize import least_squares

    lc = np.log(C)

    def model(x):
        d0 = math.exp(x[0])
        d = rel[-1] - rel + d0 if rel[-1] > rel[0] else rel + d0
        d = np.maximum(rel.max() - rel + d0, 1e-3)
        n = x[2] if free_power else power
        logv = np.log(d) + np.log(d + 2 * a)
        if abs(n - 2) < 1e-9:
            lm = np.log(2 * a) - 1.5 * logv
        elif abs(n - 3) < 1e-9:
            lm = np.log(3 * a) + np.log(d + a) - 2.5 * logv
        else:
            # generic: numeric first harmonic
            t = np.linspace(0, math.pi, 97)
            ct = np.cos(t)
            zz = d[:, None] + a[:, None] * (1 + ct[None, :])
            integ = np.power(np.maximum(zz, 1e-6), -n) * ct[None, :]
            lm = np.log(np.maximum(np.trapezoid(integ, t, axis=1) * (2 / math.pi), 1e-300))
        return lm + x[1] - lc

    x0 = [math.log(1.0), float(np.median(lc))] + ([float(power)] if free_power else [])
    lo = [math.log(0.05), -50.0] + ([1.5] if free_power else [])
    hi = [math.log(50.0), 50.0] + ([5.0] if free_power else [])
    r = least_squares(model, x0, bounds=(lo, hi), method="trf", max_nfev=4000)
    res = r.fun
    return dict(d0_nm=math.exp(r.x[0]), logK=float(r.x[1]),
                power=float(r.x[2]) if free_power else float(power),
                rms_log=float(np.sqrt(np.mean(res ** 2))),
                max_abs_log=float(np.max(np.abs(res))),
                success=bool(r.success))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ragul/P5_arc_experiments/results/force_audit.json")
    a = ap.parse_args()

    targets = []
    base = REPO / "P5_final_phasefix/balanced_live_patched"
    for t in sorted(base.glob("trial_*")):
        if (t / "curve.npz").exists() or (t / "raw.npz").exists():
            targets.append(t)
    for extra in ("P5_final/full_images_live/trial_00",
                  "P5_final/full_images_live_detuned/trial_00"):
        p = REPO / extra
        if (p / "raw.npz").exists():
            targets.append(p)

    rows = []
    for t in targets:
        ch, lever, src = load_curve(t)
        if not {"ZSensor", "Amplitude", "Phase"} <= set(ch):
            rows.append(dict(trial=str(t.relative_to(REPO)), error="missing channels",
                             have=sorted(ch)))
            continue
        m = approach_mask_from_zsensor(ch["ZSensor"])
        z, amp, ph = ch["ZSensor"][m], ch["Amplitude"][m], ch["Phase"][m]
        rec = dict(trial=str(t.relative_to(REPO)), source=src.name,
                   n_total=int(ch["ZSensor"].size), n_approach=int(m.sum()))
        if "Segment" in ch:
            seg0 = ch["Segment"] == 0
            rec["segment0_matches_zsensor_approach"] = bool(np.array_equal(m, seg0))
            rec["n_segment0"] = int(seg0.sum())
        try:
            hb = harmonic_balance(z, amp, ph, lever)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rows.append(rec)
            continue
        rec.update({k: hb[k] for k in ("u", "a0_nm", "drive_nN", "delta_deg",
                                       "phi_free_theory_deg", "k", "Q", "f0", "fd", "sign")})
        rec["free_phase_measured_deg"] = float(np.median(np.rad2deg(
            np.unwrap(np.deg2rad(hb["sign"] * ph)))[: hb["nb"]]))
        rec["phase_max_deg"] = float(ph.max())
        rec["phase_min_deg"] = float(ph.min())
        st = branch_stats(hb)
        rec["branch"] = st
        if st.get("npts", 0) >= 15:
            sl = slice(st["start"], st["stop"])
            rel, aa, CC = hb["rel_nm"][sl], hb["a_nm"][sl], hb["C"][sl]
            for nm, pw, fr in (("sphere_n2", 2, False), ("punch_n3", 3, False),
                               ("free_n", 2, True)):
                try:
                    rec.setdefault("fits", {})[nm] = fit_power_law(rel, aa, CC, pw, fr)
                except Exception as e:  # noqa: BLE001
                    rec.setdefault("fits", {})[nm] = {"error": str(e)}
        rows.append(rec)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    # compact console summary
    for r in rows:
        if "error" in r:
            print(f"{r['trial']:<58} ERROR {r['error']}")
            continue
        b = r.get("branch", {})
        f = r.get("fits", {})
        print(f"{r['trial']:<58} u={r['u']:.6f} A0={r['a0_nm']:.2f}nm "
              f"freePhase={r['free_phase_measured_deg']:.2f} phMax={r['phase_max_deg']:.1f} "
              f"npts={b.get('npts')} q_p90={b.get('quadrature_p90', float('nan')):.3f} "
              f"n2rms={f.get('sphere_n2', {}).get('rms_log', float('nan')):.4f} "
              f"n3rms={f.get('punch_n3', {}).get('rms_log', float('nan')):.4f} "
              f"nfree={f.get('free_n', {}).get('power', float('nan')):.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
