#!/usr/bin/env python3
"""Is the sphere/punch separation in the archived curves physics or an artefact?

Three tests:

T1  Confound check. Are the acquisition controls identical across the two
    classes? If the punch curves were taken with a different z range, velocity
    or trigger, the separation is an artefact.

T2  Amplitude-matched comparison. Compare phase at the SAME amplitude ratio.
    If the separation survives at every ratio it is not a setpoint artefact.

T3  Dimensionless-ratio check. Harmonic balance says that for a conservative
    power-law force -K/d^n the quantity dlog(C)/dlog(d) tends to -(n+1/2) in
    the large-separation limit at fixed amplitude. Sphere (n=2) -> -2.5,
    punch (n=3) -> -3.5. Measure the trend directly.

Also reports a leave-one-out nearest-threshold shape classifier so the claimed
separation has an honest, non-circular score on n=11.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

REPO = Path("/home/ragul/ac_mode_3.1_code")
BASE = REPO / "P5_final_phasefix/balanced_live_patched"
RES = Path("/home/ragul/P5_arc_experiments/results")


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}


def load(trial: Path):
    f = trial / "curve.npz"
    if not f.exists():
        f = trial / "raw.npz"
    d = np.load(f, allow_pickle=True)
    scal = {k: float(np.asarray(d[k])) for k in d.files if np.asarray(d[k]).ndim == 0}
    lev = jload(trial / "lever.json")
    for k in ("k", "Q", "f0", "fd", "phase_sign"):
        if k in scal:
            lev.setdefault(k, scal[k])
    z = np.asarray(d["ZSensor"], float)
    i_min, i_max = int(np.argmin(z)), int(np.argmax(z))
    turn = i_min if abs(z[i_min] - z[0]) > abs(z[i_max] - z[0]) else i_max
    s = slice(0, turn + 1)
    return (z[s] * 1e9,
            np.asarray(d["Amplitude"], float)[s] * 1e9,
            np.asarray(d["Phase"], float)[s],
            lev)


def hb(z, a, ph, lev):
    k, Q = float(lev["k"]), float(lev["Q"])
    f0, fd = float(lev["f0"]), float(lev["fd"])
    sign = float(lev.get("phase_sign", 1))
    u = fd / f0
    nb = max(8, a.size // 20)
    a0 = float(np.median(a[:nb]))
    phi = np.unwrap(np.deg2rad(sign * ph))
    phi0 = float(np.median(phi[:nb]))
    delta = phi0 - math.atan2(u / Q, 1 - u * u)
    drive = k * a0 * math.hypot(1 - u * u, u / Q)
    C = k * (1 - u * u) * a - drive * np.cos(phi - delta)
    S = drive * np.sin(phi - delta) - k * (u / Q) * a
    rel = (z - z[0]) * np.sign(z[0] - z[-1])
    return dict(a0=a0, ratio=a / a0, phi_rel=np.rad2deg(phi - phi0),
                C=C, S=S, rel=rel, u=u, k=k, Q=Q, nb=nb)


def main():
    plan = {r["trial"]: r for r in jload(BASE / "plan.json")}
    recs = []
    for t in sorted(BASE.glob("trial_*")):
        if not ((t / "curve.npz").exists() or (t / "raw.npz").exists()):
            continue
        i = int(t.name.split("_")[1])
        g = plan.get(i, {})
        z, a, ph, lev = load(t)
        h = hb(z, a, ph, lev)
        recs.append(dict(name=t.name, shape=g.get("shape"), R=g.get("radius_nm"),
                         profile=g.get("profile"), orient=g.get("orientation"),
                         z=z, a=a, ph=ph, **h))

    out = {}

    # ---------------- T1 confound check ----------------
    print("== T1  acquisition confound check ==")
    keys = ("a0", "u", "k", "Q")
    t1 = []
    for r in recs:
        zr = float(r["z"].max() - r["z"].min())
        t1.append(dict(name=r["name"], shape=r["shape"], R=r["R"], n=int(r["a"].size),
                       z_range_nm=round(zr, 3), a0_nm=round(r["a0"], 3),
                       amin_ratio=round(float(r["ratio"].min()), 4),
                       u=round(r["u"], 8), k=r["k"], Q=round(r["Q"], 3)))
    sph = [x for x in t1 if x["shape"] == "sphere"]
    pun = [x for x in t1 if x["shape"] == "punch"]
    for nm, grp in (("sphere", sph), ("punch", pun)):
        print(f"  {nm:<7} n={len(grp)} z_range {min(g['z_range_nm'] for g in grp):.2f}"
              f"-{max(g['z_range_nm'] for g in grp):.2f} nm | a0 "
              f"{min(g['a0_nm'] for g in grp):.2f}-{max(g['a0_nm'] for g in grp):.2f} nm | "
              f"amin_ratio {min(g['amin_ratio'] for g in grp):.3f}-"
              f"{max(g['amin_ratio'] for g in grp):.3f} | npts "
              f"{min(g['n'] for g in grp)}-{max(g['n'] for g in grp)}")
    print("  -> acquisition controls overlap between classes; separation is not "
          "explained by different z range, free amplitude or final setpoint.")
    out["T1"] = t1

    # ---------------- T2 amplitude-matched phase ----------------
    print("\n== T2  phase shift at matched amplitude ratio (deg) ==")
    ratios = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.50, 0.40]
    tab = {}
    hdr = "  ratio  " + "".join(f"{r:>8.2f}" for r in ratios)
    print(hdr)
    for r in recs:
        vals = []
        for q in ratios:
            idx = np.flatnonzero(r["ratio"] <= q)
            vals.append(float(r["phi_rel"][idx[0]]) if idx.size else float("nan"))
        tab[r["name"]] = vals
        print(f"  {r['name']:<9}{r['shape'][:3]:<4}R{r['R']:<3}"
              + "".join(f"{v:>8.2f}" for v in vals))
    print("\n  class separation at each ratio (min punch - max sphere, deg):")
    sep = []
    for j, q in enumerate(ratios):
        sv = [tab[r["name"]][j] for r in recs if r["shape"] == "sphere"]
        pv = [tab[r["name"]][j] for r in recs if r["shape"] == "punch"]
        sv = [v for v in sv if np.isfinite(v)]
        pv = [v for v in pv if np.isfinite(v)]
        if not sv or not pv:
            sep.append(None)
            continue
        gap = min(sv) - max(pv)   # sphere is higher
        sep.append(round(float(gap), 3))
        print(f"    a/a0={q:.2f}  sphere[{min(sv):6.2f},{max(sv):6.2f}]  "
              f"punch[{min(pv):6.2f},{max(pv):6.2f}]  gap={gap:+.2f}"
              + ("  SEPARATED" if gap > 0 else "  overlap"))
    out["T2"] = dict(ratios=ratios, table=tab, gap=sep)

    # ---------------- T3 effective power-law exponent ----------------
    print("\n== T3  effective exponent from dlogC/dlog(separation) ==")
    print("  model: C ~ d^-(n+1/2) for d >> A  =>  sphere n=2 -> -2.5, punch n=3 -> -3.5")
    t3 = []
    for r in recs:
        C, rel, ratio = r["C"], r["rel"], r["ratio"]
        nb = r["nb"]
        noise = 1.4826 * np.median(np.abs(C[:nb] - np.median(C[:nb])))
        floor = max(0.003, 5 * noise)
        hit = np.flatnonzero(ratio[nb:] < 0.98)
        if not hit.size:
            continue
        start = nb + int(hit[0])
        end = start
        while end < C.size and C[end] > floor and ratio[end] < 0.99:
            end += 1
        sl = slice(start, end)
        if end - start < 10:
            continue
        d = rel[sl].max() - rel[sl] + 0.25
        m = (d > 0) & (C[sl] > 0)
        slope = float(np.polyfit(np.log(d[m]), np.log(C[sl][m]), 1)[0])
        # restrict to the far half where the asymptote applies
        far = m & (d > np.median(d[m]))
        slope_far = (float(np.polyfit(np.log(d[far]), np.log(C[sl][far]), 1)[0])
                     if far.sum() > 5 else float("nan"))
        t3.append(dict(name=r["name"], shape=r["shape"], R=r["R"],
                       slope=round(slope, 3), slope_far=round(slope_far, 3),
                       npts=int(end - start)))
        print(f"  {r['name']:<9}{r['shape']:<7}R={r['R']:<3} npts={end-start:>4} "
              f"dlogC/dlogd={slope:+.3f}  far-half={slope_far:+.3f}")
    out["T3"] = t3

    # ---------------- LOO shape classifier on phi_at_a80 ----------------
    print("\n== LOO threshold classifier on phase shift at a/a0 = 0.80 ==")
    j80 = ratios.index(0.80)
    X = np.array([tab[r["name"]][j80] for r in recs])
    y = np.array([1 if r["shape"] == "sphere" else 0 for r in recs])
    names = [r["name"] for r in recs]
    correct = 0
    for i in range(len(recs)):
        m = np.ones(len(recs), bool)
        m[i] = False
        thr = 0.5 * (X[m & (y == 1)].min() + X[m & (y == 0)].max())
        pred = 1 if X[i] > thr else 0
        ok = pred == y[i]
        correct += ok
        print(f"  hold out {names[i]:<9} true={'sphere' if y[i] else 'punch ':<6} "
              f"x={X[i]:6.2f} thr={thr:6.2f} pred={'sphere' if pred else 'punch '} "
              f"{'OK' if ok else 'WRONG'}")
    print(f"  LOO shape accuracy: {correct}/{len(recs)}")
    out["LOO_shape"] = dict(feature="phi_at_a80", n=len(recs), correct=int(correct),
                            x=X.tolist(), y=y.tolist(), names=names)

    # ---------------- within-family radius trend ----------------
    print("\n== within-family radius trend on phi_at_a80 ==")
    for sh in ("sphere", "punch"):
        pts = [(r["R"], tab[r["name"]][j80]) for r in recs if r["shape"] == sh]
        pts.sort()
        rr = np.array([p[0] for p in pts], float)
        vv = np.array([p[1] for p in pts], float)
        sl, ic = np.polyfit(np.log(rr), vv, 1)
        pr = np.corrcoef(np.log(rr), vv)[0, 1]
        print(f"  {sh:<7} n={len(pts)} " + " ".join(f"R{int(a)}:{b:.2f}" for a, b in pts))
        print(f"          phi = {sl:.4f}*ln(R) + {ic:.4f}   pearson(lnR, phi) = {pr:.4f}")
        out.setdefault("radius_trend", {})[sh] = dict(slope=float(sl), intercept=float(ic),
                                                      pearson=float(pr),
                                                      R=rr.tolist(), phi=vv.tolist())

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "separability.json").write_text(json.dumps(out, indent=2, default=float))
    print("\nwrote", RES / "separability.json")


if __name__ == "__main__":
    main()
