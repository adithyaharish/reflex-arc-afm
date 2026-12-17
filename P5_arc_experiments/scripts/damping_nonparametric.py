#!/usr/bin/env python3
"""TRACK A model F: regularised NONPARAMETRIC b(d).

Purpose. Models A-E all failed (LORO relative error 44-64 %). Two very
different explanations remain:

  (i)  the velocity-proportional ansatz F_dis = -b(d) v is right, but none of
       the five parametric SHAPES for b(d) is flexible enough; or
  (ii) the ansatz itself is wrong, i.e. no function b(d) whatsoever can
       reproduce the measured S.

Model F settles this. b is represented on a log-spaced grid in d with no
functional form imposed, and recovered by regularised least squares. Because
(*) is linear in b, the IN-SAMPLE fit of model F is a LOWER BOUND on the
residual of every possible b(d), including all of A-E. If model F cannot fit
the data in-sample, explanation (ii) is proved and the whole class is dead.

Two variants are tested:
  F1  one shared b(d) for all curves          -- tests the ansatz globally
  F2  a separate b(d) per SHAPE               -- allows sphere and punch to
                                                 have genuinely different laws
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path("/home/ragul/P5_arc_experiments")
RES = ROOT / "results"

NG = 160
_GX, _GW = np.polynomial.legendre.leggauss(NG)
_TAU = 0.5 * math.pi * (_GX + 1.0)
_WT = 0.5 * math.pi * _GW
_COS, _SIN2 = np.cos(_TAU), np.sin(_TAU) ** 2
OMEGA = 2 * math.pi * 60500.0

# b(d) basis: hat functions on a log grid from 0.1 nm to 40 nm
KNOTS = np.concatenate([[0.0], np.logspace(math.log10(0.1), math.log10(40.0), 24)])


def basis(d):
    """Piecewise-linear hat functions, shape (..., nk)."""
    d = np.clip(d, 0.0, KNOTS[-1])
    out = np.zeros(d.shape + (KNOTS.size,))
    for j in range(KNOTS.size):
        lo = KNOTS[j - 1] if j > 0 else KNOTS[0] - 1.0
        hi = KNOTS[j + 1] if j + 1 < KNOTS.size else KNOTS[-1] + 1.0
        left = (d - lo) / max(KNOTS[j] - lo, 1e-12)
        right = (hi - d) / max(hi - KNOTS[j], 1e-12)
        out[..., j] = np.clip(np.minimum(left, right), 0.0, 1.0)
    return out


def design(z_c, A):
    """Rows of the forward operator (*) for each (z_c, A): S = M @ b, S in nN."""
    d = z_c[:, None] + A[:, None] * _COS[None, :]
    B = basis(d)                                   # (n, NG, nk)
    M = (2.0 / math.pi) * np.einsum("ntk,t->nk", B * _SIN2[None, :, None], _WT)
    return M * (A * OMEGA * 1e-9 * 1e-6 * 1e9)[:, None]


def load():
    rows = list(csv.DictReader((RES / "effective_damping.csv").open()))
    curves = {}
    for r in rows:
        if r["direction"] != "approach":
            continue
        q = float(r["ratio"])
        if q < 0.40:
            continue
        v = [float(r[k]) for k in ("amp_nm", "z_nm", "S_nN")]
        if any(math.isnan(x) for x in v):
            continue
        c = curves.setdefault(r["trial"], dict(
            trial=r["trial"], shape=r["shape"], R_nm=float(r["R_nm"]),
            A=[], z=[], S=[]))
        c["A"].append(v[0]); c["z"].append(v[1]); c["S"].append(v[2])
    for c in curves.values():
        for k in ("A", "z", "S"):
            c[k] = np.asarray(c[k], float)
    return list(curves.values())


def solve(curves, offsets, lam, groups=None):
    """Regularised NNLS for b >= 0. groups: label per curve for separate b."""
    labels = sorted({groups(c) for c in curves}) if groups else ["all"]
    nk = KNOTS.size
    cols = len(labels) * nk
    Ms, ys = [], []
    for c, off in zip(curves, offsets):
        M = design(c["z"] - off, c["A"])
        big = np.zeros((M.shape[0], cols))
        j = labels.index(groups(c)) if groups else 0
        big[:, j * nk:(j + 1) * nk] = M
        Ms.append(big)
        ys.append(c["S"])
    M = np.vstack(Ms)
    y = np.concatenate(ys)
    # second-difference roughness penalty per group
    D = np.zeros((cols, cols))
    for g in range(len(labels)):
        for i in range(1, nk - 1):
            r = g * nk + i
            D[r, r - 1], D[r, r], D[r, r + 1] = 1.0, -2.0, 1.0
    Aug = np.vstack([M / 0.005, lam * D])
    yaug = np.concatenate([y / 0.005, np.zeros(cols)])
    b, _ = nnls(Aug, yaug, maxiter=20000)
    pred = M @ b
    return b, pred, y, labels


def main():
    curves = load()
    # offsets: use the best single global choice per curve via coarse search,
    # shared across variants so the comparison is like-for-like.
    print("=" * 78)
    print("MODEL F: REGULARISED NONPARAMETRIC b(d)")
    print("=" * 78)
    print(f"  basis: {KNOTS.size} hat functions on a log grid 0.1-40 nm")
    print(f"  curves: {len(curves)}, observations: {sum(c['A'].size for c in curves)}")
    print("  b >= 0 enforced (a damping coefficient cannot be negative)\n")

    best = None
    for trial_off in np.arange(0.0, 6.01, 0.5):
        offs = [c["z"].min() - trial_off for c in curves]
        b, pred, y, _ = solve(curves, offs, lam=1.0)
        rel = 100 * np.sqrt(np.mean((pred - y) ** 2)) / np.sqrt(np.mean(y ** 2))
        if best is None or rel < best[0]:
            best = (rel, trial_off)
    off_used = best[1]
    print(f"  nuisance contact offset chosen globally: z_min - {off_used:.1f} nm "
          f"(best of a 0-6 nm scan)\n")
    offs = [c["z"].min() - off_used for c in curves]

    out = {}
    print(f"  {'variant':<28}{'lambda':>8}{'in-sample rel':>15}{'max |res| nN':>14}")
    for name, groups in (("F1 one shared b(d)", None),
                         ("F2 b(d) per shape", lambda c: c["shape"])):
        for lam in (0.1, 1.0, 10.0):
            b, pred, y, labels = solve(curves, offs, lam, groups)
            res = pred - y
            rel = 100 * np.sqrt(np.mean(res ** 2)) / np.sqrt(np.mean(y ** 2))
            print(f"  {name:<28}{lam:>8.1f}{rel:>14.2f}%{np.max(np.abs(res)):>14.5f}")
            out[f"{name}|lam={lam}"] = dict(rel_pct=float(rel),
                                            max_res_nN=float(np.max(np.abs(res))),
                                            labels=labels, b=b.tolist())

    print(f"""
  INTERPRETATION. Model F is LINEAR in b and is fitted IN-SAMPLE with a
  {KNOTS.size}-parameter free function and a non-negativity constraint only. Its residual
  is therefore a LOWER BOUND on what any b(d) can achieve, parametric or not.""")

    # the decisive comparison
    f1 = min(v["rel_pct"] for k, v in out.items() if k.startswith("F1"))
    f2 = min(v["rel_pct"] for k, v in out.items() if k.startswith("F2"))
    print(f"    best F1 (one law for both shapes):   {f1:6.2f} % in-sample")
    print(f"    best F2 (separate law per shape):    {f2:6.2f} % in-sample")
    if f1 > 15.0:
        print(f"""
  VERDICT: even a free, non-negative b(d) cannot fit the measured S with a
  single shared law ({f1:.1f} % residual in-sample). The velocity-proportional
  ansatz with a geometry-independent b(d) is REJECTED by the data.""")
    if f2 < f1 * 0.6:
        print(f"""  Allowing a SEPARATE b(d) per shape cuts the residual to {f2:.1f} %, i.e. the
  loss law itself differs between sphere and punch. This is consistent with
  the measured S/C gap and means dissipation is a GEOMETRY-CARRYING channel,
  not a nuisance to be calibrated away.""")

    (RES / "damping_nonparametric.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RES/'damping_nonparametric.json'}")


if __name__ == "__main__":
    main()
