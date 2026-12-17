#!/usr/bin/env python3
"""TRACK A steps 7-10: candidate interaction models for the measured loss.

Step 8 first, because it governs everything else.

THE FORWARD INTEGRAL
--------------------
With z(t) = z_c + A cos(wt) the instantaneous gap is d = z_c + A cos(tau) and
the tip velocity is v = -A w sin(tau). A velocity-proportional loss force
F_dis = -b(d) v projects onto the sine quadrature as

    S(z_c, A) = (1/pi) Int_0^{2pi} [-b(d) v] * (-sin tau) dtau
              = (A w / pi) Int_0^{2pi} b(z_c + A cos tau) sin^2 tau dtau
              = 2 A w / pi * Int_0^pi b(z_c + A cos tau) sin^2 tau dtau

Substituting d = z_c + A cos tau, sin^2 tau = 1 - ((d-z_c)/A)^2:

    ---------------------------------------------------------------
      S(z_c,A) = (2 w / (pi A)) Int_{z_c-A}^{z_c+A}
                      b(d) sqrt(A^2 - (d-z_c)^2)  dd        (*)
    ---------------------------------------------------------------

This is a WEIGHTED ABEL-TYPE INTEGRAL. Two consequences, both central:

 1. b_eff = S/(A w) is NOT b(d). It is a semicircle-weighted AVERAGE of b over
    the whole swing [z_c-A, z_c+A]. Reporting b_eff as "the damping at d_min"
    would be wrong by the width of the orbit, which is ~2A = 24-30 nm.

 2. Recovering b(d) from measured S is an INVERSE problem with a smoothing
    kernel, so it is ill-posed and needs regularisation.

WHAT IS AND IS NOT OBSERVABLE
-----------------------------
z_c is NOT observable: the twin reports ZSensor, which is z_c + const with an
unknown const. So (*) can only be evaluated up to a per-curve offset. Models are
therefore fitted with ONE nuisance offset per curve (the contact point), and
GLOBAL physical parameters shared across all curves. The number of free physical
parameters is kept far below the number of curves so that a per-curve fit cannot
disguise a failure to generalise (step 9).

CANDIDATE MODELS (step 7)
  A contact-only          b = eta sqrt(R delta),   delta = max(a0-d,0)
  B exponential           b = b0 exp(-(d-a0)/lam)
  C power law             b = b0 ((d0)/(d))^p
  D adhesion hysteresis   S from a hysteresis loop of width w, b-equivalent
  E combined              A + B
  F nonparametric         b on a log-spaced grid, 2nd-difference regularised
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path("/home/ragul/P5_arc_experiments")
RES = ROOT / "results"

NG = 160
_GX, _GW = np.polynomial.legendre.leggauss(NG)
_TAU = 0.5 * math.pi * (_GX + 1.0)
_WT = 0.5 * math.pi * _GW
_COS, _SIN2 = np.cos(_TAU), np.sin(_TAU) ** 2

A0C = 0.165          # nm, contact cut-off
OMEGA = 2 * math.pi * 60500.0


def S_forward(b_of_d, z_c, A):
    """Evaluate (*) by Gauss-Legendre in tau. z_c, A in nm; returns S in nN
    given b in uN s/m (so that S = b_eff * A * omega with A in nm)."""
    d = z_c[:, None] + A[:, None] * _COS[None, :]
    b = b_of_d(d)
    integ = (2.0 / math.pi) * (b * _SIN2[None, :]) @ _WT
    return integ * A * OMEGA * 1e-9 * 1e-6 * 1e9   # -> nN


def b_eff_model(b_of_d, z_c, A):
    """Semicircle-weighted mean of b over the orbit = S/(A omega), in uN s/m."""
    d = z_c[:, None] + A[:, None] * _COS[None, :]
    return (2.0 / math.pi) * (b_of_d(d) * _SIN2[None, :]) @ _WT


# ----------------------------------------------------------------- the models
def make_b(model, theta, R_nm, shape):
    """Return b(d) in uN s/m for a given model and parameter vector."""
    if model == "A_contact":
        eta, = theta
        scale = math.sqrt(R_nm) if shape == "sphere" else math.sqrt(R_nm)
        return lambda d: eta * scale * np.sqrt(np.clip(A0C - d, 0.0, None))
    if model == "B_exp":
        b0, lam = theta
        return lambda d: b0 * np.exp(-np.clip(d - A0C, 0.0, None) / max(lam, 1e-3))
    if model == "C_power":
        b0, p = theta
        return lambda d: b0 / np.power(np.clip(d, A0C, None) / A0C, max(p, 0.05))
    if model == "D_adhesion":
        # hysteresis of width w: energy per cycle ~ F_ad * w, spread over the
        # part of the orbit within w of the surface -> b equivalent
        b0, w = theta
        return lambda d: b0 * (np.clip(d - A0C, 0.0, None) < max(w, 1e-3))
    if model == "E_combined":
        eta, b0, lam = theta
        s = math.sqrt(R_nm)
        return lambda d: (eta * s * np.sqrt(np.clip(A0C - d, 0.0, None))
                          + b0 * np.exp(-np.clip(d - A0C, 0.0, None) / max(lam, 1e-3)))
    raise ValueError(model)


MODELS = {
    "A_contact": (["eta"], [50.0], [(1e-3, 1e6)]),
    "B_exp": (["b0", "lam"], [5.0, 1.0], [(1e-4, 1e5), (0.05, 20.0)]),
    "C_power": (["b0", "p"], [5.0, 2.0], [(1e-4, 1e5), (0.05, 8.0)]),
    "D_adhesion": (["b0", "w"], [5.0, 1.0], [(1e-4, 1e5), (0.05, 20.0)]),
    "E_combined": (["eta", "b0", "lam"], [50.0, 5.0, 1.0],
                   [(1e-6, 1e6), (1e-4, 1e5), (0.05, 20.0)]),
}


def load():
    """Per-curve measured (A, z_rel, S) on the approach, feature ratios only."""
    rows = list(csv.DictReader((RES / "effective_damping.csv").open()))
    curves = {}
    for r in rows:
        if r["direction"] != "approach":
            continue
        q = float(r["ratio"])
        if q < 0.40:
            continue
        v = [float(r[k]) for k in ("amp_nm", "z_nm", "S_nN", "C_nN")]
        if any(math.isnan(x) for x in v):
            continue
        key = r["trial"]
        c = curves.setdefault(key, dict(trial=key, shape=r["shape"],
                                        R_nm=float(r["R_nm"]),
                                        A=[], z=[], S=[], C=[], q=[]))
        c["A"].append(v[0]); c["z"].append(v[1]); c["S"].append(v[2])
        c["C"].append(v[3]); c["q"].append(q)
    for c in curves.values():
        for k in ("A", "z", "S", "C", "q"):
            c[k] = np.asarray(c[k], float)
    return list(curves.values())


def fit_global(model, train, max_nfev=400):
    """Fit GLOBAL physical parameters + ONE nuisance z-offset per TRAIN curve."""
    names, x0, bnds = MODELS[model]
    npar = len(names)

    def unpack(x):
        return x[:npar], x[npar:]

    def resid(x):
        th, offs = unpack(x)
        out = []
        for c, off in zip(train, offs):
            b = make_b(model, th, c["R_nm"], c["shape"])
            Sm = S_forward(b, c["z"] - off, c["A"])
            out.append((Sm - c["S"]) / 0.005)        # 5 pN measurement scale
        return np.concatenate(out)

    # offset initial guess: put the surface just below the deepest z reached
    off0 = [c["z"].min() - 1.0 for c in train]
    lo = [b[0] for b in bnds] + [c["z"].min() - 25.0 for c in train]
    hi = [b[1] for b in bnds] + [c["z"].min() + 5.0 for c in train]
    x0f = list(x0) + off0
    x0f = [min(max(v, l + 1e-9), h - 1e-9) for v, l, h in zip(x0f, lo, hi)]
    r = least_squares(resid, x0f, bounds=(lo, hi), max_nfev=max_nfev, xtol=1e-12)
    th, offs = unpack(r.x)
    return dict(theta=th.tolist(), names=names, offsets=offs.tolist(),
                cost=float(r.cost), success=bool(r.success))


def predict_offset_only(model, theta, c, max_nfev=200):
    """On a HELD-OUT curve only the nuisance offset is re-fitted; the physics
    parameters stay frozen at their training values."""
    def resid(x):
        b = make_b(model, theta, c["R_nm"], c["shape"])
        return (S_forward(b, c["z"] - x[0], c["A"]) - c["S"]) / 0.005
    lo, hi = c["z"].min() - 25.0, c["z"].min() + 5.0
    r = least_squares(resid, [c["z"].min() - 1.0], bounds=([lo], [hi]),
                      max_nfev=max_nfev, xtol=1e-12)
    b = make_b(model, theta, c["R_nm"], c["shape"])
    Sm = S_forward(b, c["z"] - r.x[0], c["A"])
    return Sm, float(r.x[0])


def main():
    curves = load()
    print(f"loaded {len(curves)} approach curves, "
          f"{sum(c['A'].size for c in curves)} (curve, ratio) observations\n")

    print("=" * 78)
    print("STEP 8: b_eff IS NOT b(d)  --  magnitude of the smoothing")
    print("=" * 78)
    c = curves[0]
    print(f"  example {c['trial']} ({c['shape']} R={c['R_nm']:.0f} nm):")
    print(f"    amplitude at the feature ratios: {c['A'].min():.2f}-{c['A'].max():.2f} nm")
    print(f"    so each S sample averages b over an orbit of width 2A = "
          f"{2*c['A'].min():.1f}-{2*c['A'].max():.1f} nm")
    print("    whereas the force decays over ~1 nm. The kernel is 25x wider than")
    print("    the feature it is trying to resolve: the inverse is strongly")
    print("    ill-posed and b(d) is NOT identifiable pointwise from one curve.\n")

    # ---------------- leave-one-RADIUS-out over the parametric models --------
    radii = sorted({c["R_nm"] for c in curves})
    print("=" * 78)
    print("STEPS 7+9+10: LEAVE-ONE-RADIUS-OUT, GLOBAL PARAMETERS")
    print("=" * 78)
    print("  Holding out a radius removes BOTH shapes at that radius from")
    print("  training and from model selection. Only the per-curve nuisance")
    print("  offset is re-fitted on the held-out curve; physics stays frozen.\n")
    table = []
    for model in MODELS:
        per_fold = []
        for held in radii:
            train = [c for c in curves if c["R_nm"] != held]
            test = [c for c in curves if c["R_nm"] == held]
            fit = fit_global(model, train)
            for c in test:
                Sm, off = predict_offset_only(model, np.array(fit["theta"]), c)
                res = Sm - c["S"]
                per_fold.append(dict(
                    model=model, held_R=held, trial=c["trial"], shape=c["shape"],
                    rmse_nN=float(np.sqrt(np.mean(res ** 2))),
                    max_abs_nN=float(np.max(np.abs(res))),
                    rel_pct=float(100 * np.sqrt(np.mean(res ** 2))
                                  / np.sqrt(np.mean(c["S"] ** 2))),
                    theta=fit["theta"]))
        rm = np.array([p["rmse_nN"] for p in per_fold])
        rp = np.array([p["rel_pct"] for p in per_fold])
        # parameter stability across folds = identifiability proxy
        th = np.array([p["theta"] for p in per_fold])
        spread = (np.nanmax(th, 0) - np.nanmin(th, 0)) / np.abs(np.nanmedian(th, 0))
        table.append(dict(model=model, n=len(per_fold),
                          loro_rmse_nN=float(rm.mean()),
                          loro_rel_pct=float(rp.mean()),
                          worst_rel_pct=float(rp.max()),
                          param_spread=[float(s) for s in spread],
                          names=MODELS[model][0]))
        print(f"  {model:<12} LORO rmse {rm.mean():7.5f} nN   "
              f"rel {rp.mean():6.2f} %   worst {rp.max():6.2f} %   "
              f"param spread across folds {np.round(spread, 3).tolist()}")
        for p in per_fold:
            table.append(dict(detail=True, **{k: v for k, v in p.items()
                                              if k != "theta"}))

    with (RES / "candidate_model_comparison.csv").open("w", newline="") as fh:
        keys = ["model", "n", "loro_rmse_nN", "loro_rel_pct", "worst_rel_pct",
                "param_spread", "names", "detail", "held_R", "trial", "shape",
                "rmse_nN", "max_abs_nN", "rel_pct"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    print(f"\nwrote {RES/'candidate_model_comparison.csv'}")

    (RES / "damping_models.json").write_text(
        json.dumps([t for t in table if not t.get("detail")], indent=2, default=float))


if __name__ == "__main__":
    main()
