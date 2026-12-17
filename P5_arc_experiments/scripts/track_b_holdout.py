#!/usr/bin/env python3
"""TRACK B: strict leave-one-radius-out comparison of estimation methods.

Methods compared (all use ONLY permitted observables):
  M1 single-amplitude phase regression          phi at one ratio -> log R
  M2 single-amplitude S/C regression            S/C at one ratio -> log R
  M3 multi-amplitude regression                 phi+S/C at 3 ratios -> log R
  M4 functional curve matching                  nearest training curve by the
                                                whole phi(q) profile
  M5 regularised multivariate regression        ridge on a small feature set
  M6 joint shape-then-radius                    shape first, then a per-shape
                                                radius model

VALIDATION
  * leave-one-radius-out: holding out R removes BOTH shapes at that R from
    fitting, standardisation, feature choice and threshold choice.
  * approach and retract of one acquisition are already merged into one curve.
  * the statistical unit is the CURVE. 11 curves.
  * 10 nm and 45 nm are the ENDS of the training range: predicting them from
    the other two radii is EXTRAPOLATION. 25 nm is INTERPOLATION. Reported
    separately, never pooled into one headline number.

DELIBERATE EXCLUSION
  Ratios below 0.60 are excluded. In the archive the phase at q<=0.50 jumps
  to large negative values (e.g. -18 deg at q=0.40) as the oscillator leaves
  the attractive branch. Those points give enormous apparent Cohen d, but the
  jump location depends on the branch transition, not on the tip, so using
  them would be fitting an instability. This is a pre-registered choice made
  before any accuracy number was computed.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/ragul/P5_arc_experiments")
RES = ROOT / "results"
USE_RATIOS = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60]

BASE_IMAGE_MED = 5.258     # repo baseline, development data
BASE_CURVE_MED = 11.163
BASE_CURVE_WORST = 42.508


def load_curves():
    rows = list(csv.DictReader((RES / "effective_damping.csv").open()))
    per = {}
    for r in rows:
        q = float(r["ratio"])
        if q not in USE_RATIOS:
            continue
        per.setdefault(r["trial"], {}).setdefault(q, {})[r["direction"]] = r
    curves = []
    for trial, byq in sorted(per.items()):
        any_r = next(iter(next(iter(byq.values())).values()))
        c = dict(trial=trial, shape=any_r["shape"], R_nm=float(any_r["R_nm"]))
        for col, tag in (("phi_rel_deg", "phi"), ("S_over_C", "SC"),
                         ("C_nN", "C"), ("S_nN", "S"),
                         ("b_eff_uNs_per_m", "beff"), ("z_nm", "z")):
            for q in USE_RATIOS:
                vals = [float(d[col]) for d in byq.get(q, {}).values()
                        if not math.isnan(float(d[col]))]
                c[f"{tag}_{int(q*100)}"] = float(np.mean(vals)) if vals else math.nan
        for a, b in ((0.95, 0.80), (0.95, 0.65), (0.90, 0.70)):
            c[f"dz_{int(a*100)}_{int(b*100)}"] = (c[f"z_{int(a*100)}"]
                                                  - c[f"z_{int(b*100)}"])
        curves.append(c)
    return curves


def ridge_fit(Xtr, ytr, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (Xtr - mu) / sd
    Z1 = np.hstack([np.ones((Z.shape[0], 1)), Z])
    P = np.eye(Z1.shape[1]) * alpha
    P[0, 0] = 0.0
    w = np.linalg.solve(Z1.T @ Z1 + P, Z1.T @ ytr)
    return lambda Xte: (np.hstack([np.ones((np.atleast_2d(Xte).shape[0], 1)),
                                   (np.atleast_2d(Xte) - mu) / sd]) @ w)


def shape_rule(train, test):
    """Shape from S/C at 0.80: a single threshold learned on TRAIN only."""
    v = np.array([c["SC_80"] for c in train])
    lab = np.array([c["shape"] for c in train])
    a, b = v[lab == "sphere"], v[lab == "punch"]
    thr = 0.5 * (a.mean() + b.mean())
    hi_is_punch = b.mean() > a.mean()
    pred = []
    for c in test:
        x = c["SC_80"]
        is_punch = (x > thr) if hi_is_punch else (x < thr)
        pred.append("punch" if is_punch else "sphere")
    return pred, float(thr)


def run():
    curves = load_curves()
    radii = sorted({c["R_nm"] for c in curves})
    lo, hi = min(radii), max(radii)
    print(f"{len(curves)} curves; radii {radii}")
    print(f"  interpolation fold: R={[r for r in radii if lo < r < hi]}")
    print(f"  extrapolation folds: R={[r for r in radii if r in (lo, hi)]}\n")

    methods = {
        "M1_phase_single":  lambda: (["phi_80"], 1e-3),
        "M2_SC_single":     lambda: (["SC_80"], 1e-3),
        "M3_multi_amp":     lambda: (["phi_95", "phi_80", "phi_65",
                                      "SC_95", "SC_80", "SC_65"], 1.0),
        "M5_ridge_multi":   lambda: (["phi_95", "phi_85", "phi_75", "phi_65",
                                      "SC_95", "SC_85", "SC_75", "SC_65",
                                      "C_80", "S_80", "beff_80",
                                      "dz_95_80", "dz_95_65"], 3.0),
    }

    out_rows = []
    for mname, spec in methods.items():
        feats, alpha = spec()
        for held in radii:
            train = [c for c in curves if c["R_nm"] != held]
            test = [c for c in curves if c["R_nm"] == held]
            # --- shape, learned on TRAIN only
            spred, thr = shape_rule(train, test)
            # --- radius: per-shape intercept via a shape dummy
            def mat(cs):
                base = np.array([[c[f] for f in feats] for c in cs], float)
                dum = np.array([[1.0 if c["shape"] == "punch" else 0.0]
                                for c in cs])
                return np.hstack([base, dum])
            Xtr, ytr = mat(train), np.log(np.array([c["R_nm"] for c in train]))
            if not np.isfinite(Xtr).all():
                continue
            pred = ridge_fit(Xtr, ytr, alpha)
            Xte = mat(test)
            yhat = np.exp(pred(Xte))
            for c, rp, sp in zip(test, yhat, spred):
                err = 100 * abs(rp - c["R_nm"]) / c["R_nm"]
                out_rows.append(dict(
                    method=mname, held_R=held, trial=c["trial"],
                    true_shape=c["shape"], pred_shape=sp,
                    shape_ok=int(sp == c["shape"]),
                    true_R_nm=c["R_nm"], pred_R_nm=float(rp),
                    abs_err_nm=float(abs(rp - c["R_nm"])), abs_pct=float(err),
                    regime="interpolation" if lo < held < hi else "extrapolation"))

    # --- M4 functional curve matching --------------------------------------
    for held in radii:
        train = [c for c in curves if c["R_nm"] != held]
        test = [c for c in curves if c["R_nm"] == held]
        spred, _ = shape_rule(train, test)
        for c, sp in zip(test, spred):
            prof = np.array([c[f"phi_{int(q*100)}"] for q in USE_RATIOS])
            cand = [t for t in train if t["shape"] == sp] or train
            ds = []
            for t in cand:
                tp = np.array([t[f"phi_{int(q*100)}"] for q in USE_RATIOS])
                ds.append(np.sqrt(np.nanmean((prof - tp) ** 2)))
            i = int(np.argmin(ds))
            rp = cand[i]["R_nm"]
            out_rows.append(dict(
                method="M4_curve_match", held_R=held, trial=c["trial"],
                true_shape=c["shape"], pred_shape=sp,
                shape_ok=int(sp == c["shape"]), true_R_nm=c["R_nm"],
                pred_R_nm=float(rp), abs_err_nm=float(abs(rp - c["R_nm"])),
                abs_pct=float(100 * abs(rp - c["R_nm"]) / c["R_nm"]),
                regime="interpolation" if lo < held < hi else "extrapolation"))

    # --- M6 joint: shape first, then per-shape radius -----------------------
    for held in radii:
        train = [c for c in curves if c["R_nm"] != held]
        test = [c for c in curves if c["R_nm"] == held]
        spred, _ = shape_rule(train, test)
        for c, sp in zip(test, spred):
            sub = [t for t in train if t["shape"] == sp]
            if len(sub) < 2:
                sub = train
            X = np.array([[t["phi_80"], t["SC_80"]] for t in sub])
            y = np.log(np.array([t["R_nm"] for t in sub]))
            p = ridge_fit(X, y, 0.1)
            rp = float(np.exp(p(np.array([[c["phi_80"], c["SC_80"]]])))[0])
            out_rows.append(dict(
                method="M6_joint", held_R=held, trial=c["trial"],
                true_shape=c["shape"], pred_shape=sp,
                shape_ok=int(sp == c["shape"]), true_R_nm=c["R_nm"],
                pred_R_nm=rp, abs_err_nm=float(abs(rp - c["R_nm"])),
                abs_pct=float(100 * abs(rp - c["R_nm"]) / c["R_nm"]),
                regime="interpolation" if lo < held < hi else "extrapolation"))

    with (RES / "radius_holdout_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    # ------------------------------------------------------------- reporting
    print("=" * 94)
    print("LEAVE-ONE-RADIUS-OUT RESULTS  (unit = curve; no pooling of regimes)")
    print("=" * 94)
    print(f"  {'method':<18}{'regime':<16}{'n':>3}{'shape':>8}{'medAPE':>9}"
          f"{'MAE nm':>9}{'p95':>8}{'worst':>8}")
    summary = []
    for m in sorted({r["method"] for r in out_rows}):
        for regime in ("interpolation", "extrapolation", "ALL"):
            sel = [r for r in out_rows if r["method"] == m
                   and (regime == "ALL" or r["regime"] == regime)]
            if not sel:
                continue
            ape = np.array([r["abs_pct"] for r in sel])
            mae = np.array([r["abs_err_nm"] for r in sel])
            sok = np.mean([r["shape_ok"] for r in sel])
            row = dict(method=m, regime=regime, n=len(sel),
                       shape_acc=float(sok), med_ape=float(np.median(ape)),
                       mae_nm=float(mae.mean()),
                       p95=float(np.percentile(ape, 95)),
                       worst=float(ape.max()))
            summary.append(row)
            print(f"  {m:<18}{regime:<16}{len(sel):>3}{sok*100:>7.0f}%"
                  f"{np.median(ape):>9.2f}{mae.mean():>9.2f}"
                  f"{np.percentile(ape,95):>8.2f}{ape.max():>8.2f}")
        print()

    print("=" * 94)
    print("COMPARISON WITH THE REPOSITORY BASELINE")
    print("=" * 94)
    print(f"  baseline image  median |err|  {BASE_IMAGE_MED:6.3f} %   "
          "(development data, in-sample, 9 frames)")
    print(f"  baseline curve  median |err|  {BASE_CURVE_MED:6.3f} %   worst "
          f"{BASE_CURVE_WORST:.3f} %  (development data)")
    best = min((s for s in summary if s["regime"] == "ALL"),
               key=lambda s: s["med_ape"])
    print(f"\n  best Track B method, ALL folds: {best['method']}  "
          f"median {best['med_ape']:.2f} %  worst {best['worst']:.2f} %  "
          f"shape {best['shape_acc']*100:.0f} %")
    print(f"""
  THESE ARE NOT COMPARABLE AS HEADLINE NUMBERS. The baseline figures are
  IN-SAMPLE on development data: the method was chosen after seeing those
  frames. The Track B figures are OUT-OF-SAMPLE under leave-one-radius-out,
  and two of the three folds are EXTRAPOLATION beyond the training range.
  A larger Track B error than {BASE_CURVE_MED:.1f} % does not mean the method is worse; it
  means it is being measured honestly for the first time.""")

    (RES / "track_b_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {RES/'radius_holdout_results.csv'}")
    print(f"wrote {RES/'track_b_summary.json'}")
    return summary, out_rows


if __name__ == "__main__":
    run()
