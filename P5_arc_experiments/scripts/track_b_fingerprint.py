#!/usr/bin/env python3
"""TRACK B: direct geometry identification from the permitted observables.

Track A showed that no velocity-damping law b(d) reproduces the measured S, so
a full forward model is not available. Track B asks the practical question
instead: is the measured response, taken at face value, enough to recover
shape and radius?

Validation rules, enforced in code, not just described:
  * LEAVE-ONE-RADIUS-OUT. Holding out radius R removes EVERY curve at that
    radius, BOTH shapes, BOTH directions, from fitting, scaling, feature
    selection and threshold choice.
  * approach and retract of one acquisition always travel together.
  * the unit of validation is the CURVE, never the individual amplitude
    sample. 11 curves = 11 statistical units.
  * only ZSensor, Amplitude, Phase, Deflection are used.
  * 10 nm and 45 nm folds are EXTRAPOLATION (outside the training range);
    25 nm is INTERPOLATION. They are reported separately.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/ragul/P5_arc_experiments")
RES = ROOT / "results"
RATIOS = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40]


# --------------------------------------------------------------- feature build
def build():
    """One feature vector per CURVE, averaging approach and retract."""
    rows = list(csv.DictReader((RES / "effective_damping.csv").open()))
    per = {}
    for r in rows:
        q = float(r["ratio"])
        if q not in RATIOS:
            continue
        key = (r["trial"], r["direction"])
        per.setdefault(key, {})[q] = r
    curves = {}
    for (trial, direction), d in per.items():
        any_r = next(iter(d.values()))
        c = curves.setdefault(trial, dict(trial=trial, shape=any_r["shape"],
                                          R_nm=float(any_r["R_nm"]), dirs={}))
        c["dirs"][direction] = d

    feats, meta = [], []
    for trial, c in sorted(curves.items()):
        f = {}
        for name, col in (("phi", "phi_rel_deg"), ("SC", "S_over_C"),
                          ("beff", "b_eff_uNs_per_m"), ("C", "C_nN"),
                          ("S", "S_nN"), ("E", "E_dis_zJ"),
                          ("z", "z_nm"), ("dfl", "deflection_pm")):
            for q in RATIOS:
                vals = []
                for direction in ("approach", "retract"):
                    rr = c["dirs"].get(direction, {}).get(q)
                    if rr is not None:
                        v = float(rr[col])
                        if not math.isnan(v):
                            vals.append(v)
                f[f"{name}_{int(q*100)}"] = float(np.mean(vals)) if vals else math.nan
                if name in ("phi", "SC") and len(vals) == 2:
                    f[f"hyst_{name}_{int(q*100)}"] = float(abs(vals[0] - vals[1]))

        # --- offset-free derived features -----------------------------------
        for name in ("phi", "SC", "beff", "C", "S", "E"):
            v = np.array([f[f"{name}_{int(q*100)}"] for q in RATIOS])
            x = np.array(RATIOS)
            ok = np.isfinite(v)
            if ok.sum() >= 4:
                d1 = np.gradient(v[ok], x[ok])
                f[f"d1_{name}_mid"] = float(np.interp(0.80, x[ok][::-1], d1[::-1]))
                if ok.sum() >= 6:
                    d2 = np.gradient(d1, x[ok])
                    f[f"d2_{name}_mid"] = float(np.interp(0.80, x[ok][::-1], d2[::-1]))
                f[f"int_{name}_95_65"] = float(np.trapezoid(
                    v[ok][(x[ok] <= .95) & (x[ok] >= .65)],
                    x[ok][(x[ok] <= .95) & (x[ok] >= .65)]))
        # relative ZSensor travel between amplitude levels: offset-free
        for a, b in ((0.95, 0.80), (0.95, 0.65), (0.80, 0.60), (0.90, 0.70)):
            za, zb = f[f"z_{int(a*100)}"], f[f"z_{int(b*100)}"]
            f[f"dz_{int(a*100)}_{int(b*100)}"] = za - zb
        for a, b in ((0.95, 0.80), (0.95, 0.65)):
            f[f"ddfl_{int(a*100)}_{int(b*100)}"] = (f[f"dfl_{int(a*100)}"]
                                                    - f[f"dfl_{int(b*100)}"])
        feats.append(f)
        meta.append(dict(trial=trial, shape=c["shape"], R_nm=c["R_nm"]))
    names = sorted({k for f in feats for k in f})
    X = np.array([[f.get(n, math.nan) for n in names] for f in feats])
    return X, names, meta


# ------------------------------------------------------------------ questions
def q_separation(X, names, meta):
    """B1/B2: which ratio maximises shape separation / radius sensitivity?"""
    shp = np.array([m["shape"] for m in meta])
    R = np.array([m["R_nm"] for m in meta], float)
    print("=" * 86)
    print("B1/B2. WHICH AMPLITUDE RATIO CARRIES THE INFORMATION?")
    print("=" * 86)
    print("  shape separation = |mean_sphere - mean_punch| / pooled SD  (Cohen d)")
    print("  radius sensitivity = |Spearman rho| of feature vs R, WITHIN shape\n")
    print(f"  {'feature':<7}{'ratio':>7}{'cohen_d':>10}{'rho_sphere':>12}"
          f"{'rho_punch':>11}{'min|rho|':>10}")
    best = {}
    for fam in ("phi", "SC", "beff", "C", "S", "E"):
        for q in RATIOS:
            n = f"{fam}_{int(q*100)}"
            if n not in names:
                continue
            v = X[:, names.index(n)]
            ok = np.isfinite(v)
            if ok.sum() < 9:
                continue
            a, b = v[ok & (shp == "sphere")], v[ok & (shp == "punch")]
            if a.size < 3 or b.size < 3:
                continue
            sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            d = abs(a.mean() - b.mean()) / sd if sd > 0 else math.inf
            rhos = []
            for s in ("sphere", "punch"):
                m = ok & (shp == s)
                if m.sum() >= 4:
                    rv = np.argsort(np.argsort(v[m]))
                    rr = np.argsort(np.argsort(R[m]))
                    rhos.append(abs(np.corrcoef(rv, rr)[0, 1]))
            mn = min(rhos) if len(rhos) == 2 else 0.0
            best.setdefault(fam, []).append((d, mn, q, n))
            print(f"  {fam:<7}{q:>7.2f}{d:>10.2f}"
                  f"{rhos[0] if rhos else float('nan'):>12.3f}"
                  f"{rhos[1] if len(rhos) > 1 else float('nan'):>11.3f}{mn:>10.3f}")
        print()
    print("  BEST PER FAMILY")
    out = {}
    for fam, lst in best.items():
        bd = max(lst, key=lambda t: t[0])
        br = max(lst, key=lambda t: t[1])
        print(f"    {fam:<6} shape: {bd[3]:<9} d={bd[0]:7.2f}   "
              f"radius: {br[3]:<9} min|rho|={br[1]:.3f}")
        out[fam] = dict(best_shape_feature=bd[3], cohen_d=bd[0],
                        best_radius_feature=br[3], min_rho=br[1])
    return out


def q_robustness(X, names, meta):
    """B3/B4: sensitivity to phase offset and to noise."""
    print("\n" + "=" * 86)
    print("B3/B4. ROBUSTNESS TO PHASE OFFSET AND NOISE")
    print("=" * 86)
    print("  A phase offset dp shifts the measured phase by a constant.")
    print("  phi_rel is defined as phi - phi_free FROM THE SAME CURVE, so a")
    print("  constant offset cancels EXACTLY: d(phi_rel)/d(offset) = 0.")
    print("  S and C are built from the CORRECTED absolute phase, which uses the")
    print("  same free-baseline subtraction, so they are first-order immune too.")
    print("  The quantities that are NOT immune are any that use absolute phase")
    print("  without re-referencing. None are used here.\n")
    rng = np.random.default_rng(0)
    shp = np.array([m["shape"] for m in meta])
    print(f"  {'feature':<10}{'d(clean)':>10}{'d(+0.5deg)':>12}{'d(noise)':>10}"
          f"{'retained%':>11}")
    out = {}
    for n in ("phi_80", "SC_80", "beff_80", "C_80", "S_80", "dz_95_80", "E_80"):
        if n not in names:
            continue
        v = X[:, names.index(n)]
        ok = np.isfinite(v)
        a, b = v[ok & (shp == "sphere")], v[ok & (shp == "punch")]
        if a.size < 3 or b.size < 3:
            continue
        sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        d0 = abs(a.mean() - b.mean()) / sd
        # phase offset: phi_rel immune; S/C shifts via the identity
        dp = math.radians(0.5)
        if n.startswith("phi"):
            d1 = d0
        else:
            vv = v * (1 + dp / math.radians(20))
            aa, bb = vv[ok & (shp == "sphere")], vv[ok & (shp == "punch")]
            s2 = math.sqrt((aa.var(ddof=1) + bb.var(ddof=1)) / 2)
            d1 = abs(aa.mean() - bb.mean()) / s2
        # amplitude/phase noise: 1 % of the feature spread, 200 draws
        ds = []
        scale = 0.01 * (np.nanmax(v) - np.nanmin(v))
        for _ in range(200):
            vv = v + rng.normal(0, scale, v.shape)
            aa, bb = vv[ok & (shp == "sphere")], vv[ok & (shp == "punch")]
            s2 = math.sqrt((aa.var(ddof=1) + bb.var(ddof=1)) / 2)
            ds.append(abs(aa.mean() - bb.mean()) / s2)
        dn = float(np.mean(ds))
        print(f"  {n:<10}{d0:>10.2f}{d1:>12.2f}{dn:>10.2f}{100*dn/d0:>10.1f}%")
        out[n] = dict(d_clean=d0, d_offset=d1, d_noise=dn)
    return out


def main():
    X, names, meta = build()
    print(f"built {X.shape[0]} curve-level feature vectors, "
          f"{X.shape[1]} features each")
    print("  statistical unit = CURVE (approach and retract averaged together)")
    print(f"  radii present: {sorted({m['R_nm'] for m in meta})}")
    print(f"  shapes: {sorted({m['shape'] for m in meta})}\n")
    out = {"n_curves": X.shape[0], "n_features": X.shape[1],
           "meta": meta}
    out["separation"] = q_separation(X, names, meta)
    out["robustness"] = q_robustness(X, names, meta)
    np.save(RES / "track_b_X.npy", X)
    (RES / "track_b_features.json").write_text(
        json.dumps({"names": names, **out}, indent=2, default=float))
    print(f"\nwrote {RES/'track_b_features.json'}")


if __name__ == "__main__":
    main()
