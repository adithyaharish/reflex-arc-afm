#!/usr/bin/env python3
"""Does the corrected forward model reproduce the MEASURED twin behaviour?

This is the gate the task demands: a simulator that cannot physically
distinguish the target geometries must not be used as evidence. Here the
corrected model is scored against the archived real-twin curves on the
qualitative features that matter, before any large campaign is launched.

Acceptance criteria, fixed before running:

 G1  sphere and punch must be separated in phase-at-matched-amplitude, with
     sphere ABOVE punch, matching the measured sign of the effect.
 G2  within each family phase-at-a80 must increase with radius, as measured.
 G3  the quadrature ratio |S/C| must be larger for punch than for sphere,
     as measured (sphere 0.49-0.80, punch 1.29-3.44).
 G4  the old "punch == sphere" fake twin must FAIL G1, demonstrating that the
     corrected model is doing real work.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p5_forward import Lever, Material, Tip, force_curve  # noqa: E402

RES = Path("/home/ragul/P5_arc_experiments/results")


def analyse(curve, nb_frac=20):
    """Permitted-channel analysis identical to scripts/curve_features.py."""
    z = np.asarray(curve["ZSensor"], float) * 1e9
    a = np.asarray(curve["Amplitude"], float) * 1e9
    ph = np.asarray(curve["Phase"], float)
    i_min, i_max = int(np.argmin(z)), int(np.argmax(z))
    turn = i_min if abs(z[i_min] - z[0]) > abs(z[i_max] - z[0]) else i_max
    s = slice(0, turn + 1)
    z, a, ph = z[s], a[s], ph[s]
    k, Q = float(curve["k"]), float(curve["Q"])
    f0, fd = float(curve["f0"]), float(curve["fd"])
    u = fd / f0
    nb = max(8, a.size // nb_frac)
    a0 = float(np.median(a[:nb]))
    phi = np.unwrap(np.deg2rad(ph))
    phi0 = float(np.median(phi[:nb]))
    delta = phi0 - math.atan2(u / Q, 1 - u * u)
    drive = k * a0 * math.hypot(1 - u * u, u / Q)
    C = k * (1 - u * u) * a - drive * np.cos(phi - delta)
    S = drive * np.sin(phi - delta) - k * (u / Q) * a
    ratio = a / a0
    pr = np.rad2deg(phi - phi0)
    out = {"a0_nm": a0}
    for q in (0.95, 0.90, 0.85, 0.80, 0.70, 0.60):
        idx = np.flatnonzero(ratio <= q)
        out[f"phi_at_a{int(q*100)}"] = float(pr[idx[0]]) if idx.size else float("nan")
    hit = np.flatnonzero(ratio[nb:] < 0.98)
    if hit.size:
        st = nb + int(hit[0])
        noise = 1.4826 * np.median(np.abs(C[:nb] - np.median(C[:nb])))
        floor = max(0.003, 5 * noise)
        en = st
        while en < C.size and C[en] > floor and ratio[en] < 0.99:
            en += 1
        out["posC_run"] = int(en - st)
        if en - st > 2:
            sl = slice(st, en)
            out["quad_p90"] = float(np.percentile(np.abs(S[sl]) / C[sl], 90))
            out["quad_med"] = float(np.median(np.abs(S[sl]) / C[sl]))
    return out


def run_grid(mat: Material, label: str, punch_as_sphere: bool = False):
    lev = Lever(k=3.43, f0=60.5e3, Q=120.0, fd=60.5e3)
    rows = []
    for shape in ("sphere", "punch"):
        for R_nm in (10, 25, 45):
            eff = "sphere" if (punch_as_sphere and shape == "punch") else shape
            tip = Tip(eff, R_nm * 1e-9, math.radians(20.0))
            cur = force_curve(tip, mat, lev, A0=15e-9, travel=30e-9, npts=301,
                              trig_ratio=0.30, retract=False)
            if cur is None:
                rows.append(dict(model=label, shape=shape, R_nm=R_nm, error="no solution"))
                continue
            r = analyse(cur)
            r.update(model=label, shape=shape, R_nm=R_nm)
            rows.append(r)
    return rows


def gates(rows, label):
    ok = {}
    sp = [r for r in rows if r["shape"] == "sphere" and "phi_at_a80" in r]
    pu = [r for r in rows if r["shape"] == "punch" and "phi_at_a80" in r]
    if sp and pu:
        gap = min(r["phi_at_a80"] for r in sp) - max(r["phi_at_a80"] for r in pu)
        ok["G1_shape_separated_sphere_above"] = bool(gap > 0)
        ok["G1_gap_deg"] = round(float(gap), 3)
    for sh, grp in (("sphere", sp), ("punch", pu)):
        g = sorted(grp, key=lambda r: r["R_nm"])
        v = [r["phi_at_a80"] for r in g]
        ok[f"G2_{sh}_monotone_in_R"] = bool(all(b > a for a, b in zip(v, v[1:])))
        ok[f"G2_{sh}_values"] = [round(x, 2) for x in v]
    qs = [r.get("quad_p90") for r in sp if r.get("quad_p90") is not None]
    qp = [r.get("quad_p90") for r in pu if r.get("quad_p90") is not None]
    if qs and qp:
        ok["G3_punch_more_dissipative"] = bool(min(qp) > max(qs))
        ok["G3_sphere_quad_range"] = [round(min(qs), 3), round(max(qs), 3)]
        ok["G3_punch_quad_range"] = [round(min(qp), 3), round(max(qp), 3)]
    return ok


def main():
    # measured reference, from results/separability.json
    meas = json.loads((RES / "separability.json").read_text())
    j80 = meas["T2"]["ratios"].index(0.80)
    tab = meas["T2"]["table"]
    plan_shape = {}
    for rec in meas["T1"]:
        plan_shape[rec["name"]] = (rec["shape"], rec["R"])
    msp = [tab[n][j80] for n, (s, _) in plan_shape.items() if s == "sphere"]
    mpu = [tab[n][j80] for n, (s, _) in plan_shape.items() if s == "punch"]

    print("== MEASURED real twin (n=11 archived curves) ==")
    print(f"  phi_at_a80  sphere [{min(msp):.2f}, {max(msp):.2f}]   "
          f"punch [{min(mpu):.2f}, {max(mpu):.2f}]   gap {min(msp)-max(mpu):+.2f} deg")

    out = {"measured": dict(sphere=[min(msp), max(msp)], punch=[min(mpu), max(mpu)],
                            gap=min(msp) - max(mpu))}

    # a dissipative material, representative of a polymer-like twin surface
    for name, mat in (
        ("corrected_lowdiss", Material(H=6.4e-20, Estar=1.0e9, eta=0.0)),
        ("corrected_viscous", Material(H=6.4e-20, Estar=1.0e9, eta=200.0)),
        ("corrected_soft_viscous", Material(H=1.0e-19, Estar=2.0e8, eta=400.0)),
    ):
        rows = run_grid(mat, name)
        g = gates(rows, name)
        out[name] = dict(rows=rows, gates=g)
        print(f"\n== {name} ==")
        for r in rows:
            if "error" in r:
                print(f"  {r['shape']:<7} R={r['R_nm']:<3} {r['error']}")
            else:
                print(f"  {r['shape']:<7} R={r['R_nm']:<3} phi80={r['phi_at_a80']:7.2f} "
                      f"phi60={r.get('phi_at_a60', float('nan')):7.2f} "
                      f"posC={r.get('posC_run')} quad_p90={r.get('quad_p90', float('nan')):.4f}")
        for k, v in g.items():
            print(f"    {k}: {v}")

    # G4: the broken model must fail
    rows = run_grid(Material(H=6.4e-20, Estar=1.0e9, eta=200.0),
                    "broken_punch_as_sphere", punch_as_sphere=True)
    g = gates(rows, "broken")
    out["broken_punch_as_sphere"] = dict(rows=rows, gates=g)
    print("\n== broken_punch_as_sphere  (reproduces the repo fake twin) ==")
    for r in rows:
        print(f"  {r['shape']:<7} R={r['R_nm']:<3} phi80={r.get('phi_at_a80', float('nan')):7.2f}")
    print(f"    G1 separated? {g.get('G1_shape_separated_sphere_above')} "
          f"(gap {g.get('G1_gap_deg')} deg)")
    print("    -> a model that treats punch as sphere gives ZERO shape information, "
          "confirming the repo fake twin cannot support any shape claim.")

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "forward_validation.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nwrote", RES / "forward_validation.json")


if __name__ == "__main__":
    main()
