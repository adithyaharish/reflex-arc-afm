#!/usr/bin/env python3
"""Trace d_min along the ACTUAL force_curve() approach, to locate the origin of
the 0.162 nm figure and establish whether contact ever activates anywhere.

The bisection sweep in dmin_reconcile.py only visits amplitude ratios that the
branch attains. force_curve() instead walks a dense z_c grid and stops at the
trigger, so it can reach states the ratio sweep skips. This script reports the
true per-curve minimum of d_min and the amplitude ratio at which it occurs.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p5_forward import (  # noqa: E402
    A0_CUTOFF, Lever, Material, Tip, _COS_T, _WT,
    f_dissipative_coeff, steady_amplitude,
)

RES = Path("/home/ragul/P5_arc_experiments/results")
LEV = Lever(k=3.43, f0=60.5e3, Q=120.0, fd=60.5e3)
A0F = 15e-9
OMEGA = 2 * math.pi * LEV.fd


def trace(tip, mat, trig=0.30, n=3000):
    z_start = A0F + 30e-9
    grid = np.linspace(z_start, max(A0_CUTOFF * 1.01, A0F * trig * 0.2), n)
    rec = []
    for z_c in grid:
        s = steady_amplitude(z_c, LEV, A0F, tip, mat)
        if s is None:
            break
        A, phi, C, S = s
        d = z_c + A * _COS_T
        delta = np.clip(A0_CUTOFF - d, 0.0, None)
        b = f_dissipative_coeff(d, tip, mat)
        v = A * OMEGA * np.sqrt(np.clip(1 - _COS_T ** 2, 0, 1))
        E = 2.0 * float(np.dot(_WT, b * v * v)) / OMEGA
        rec.append((A / A0F, float(d.min()), float(delta.max()),
                    float(np.dot(_WT, (delta > 0).astype(float)) / math.pi), S, E))
        if A <= trig * A0F:
            break
    return np.array(rec) if rec else None


def main():
    mat = Material(H=6.4e-20, Estar=1.0e9, eta=200.0)
    out = {"a0_nm": A0_CUTOFF * 1e9, "curves": []}
    print("=" * 84)
    print("TRUE d_min ALONG THE FULL force_curve() APPROACH  (simulator-internal)")
    print("=" * 84)
    print(f"  a0 = {A0_CUTOFF*1e9:.4f} nm.  Contact requires d_min < a0.\n")
    print(f"  {'shape':<8}{'R':>4}{'n_steps':>9}{'min d_min':>11}{'at A/A0':>9}"
          f"{'A/A0 end':>10}{'contact?':>10}{'max E_dis':>12}{'max S':>12}")
    for shape in ("sphere", "punch"):
        for R_nm in (10, 25, 45):
            tip = Tip(shape, R_nm * 1e-9, math.radians(20.0))
            t = trace(tip, mat)
            if t is None:
                print(f"  {shape:<8}{R_nm:>4}  no solution")
                continue
            ratio, dmin, dmax, cfrac, S, E = t.T
            i = int(np.argmin(dmin))
            touched = bool((dmin < A0_CUTOFF).any())
            print(f"  {shape:<8}{R_nm:>4}{len(t):>9}{dmin[i]*1e9:>11.4f}"
                  f"{ratio[i]:>9.4f}{ratio[-1]:>10.4f}{str(touched):>10}"
                  f"{E.max():>12.3e}{S.max():>12.3e}")
            out["curves"].append(dict(
                shape=shape, R_nm=R_nm, n_steps=len(t),
                min_d_min_nm=float(dmin[i] * 1e9), at_ratio=float(ratio[i]),
                end_ratio=float(ratio[-1]), contact_anywhere=touched,
                max_E_dis_J=float(E.max()), max_S_N=float(S.max()),
                frac_steps_in_contact=float(np.mean(dmin < A0_CUTOFF))))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "dmin_trace.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RES/'dmin_trace.json'}")


if __name__ == "__main__":
    main()
