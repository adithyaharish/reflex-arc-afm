#!/usr/bin/env python3
"""Reconcile the dmin = 0.162 nm figure against a0 = 0.165 nm and the claim
that contact never activates.

Both statements were made about DIFFERENT operating points. This script sweeps
the whole approach so the contact-onset setpoint is located explicitly, instead
of being asserted. It also separates clearly:

  d_min_sim   -- minimum separation INSIDE the simulator. Known exactly, hidden
                 in reality, DIAGNOSIS ONLY, never an inference input.
  d_min_meas  -- the corresponding quantity on SmartAFM. NOT observable: the
                 twin reports ZSensor (base position) not tip-sample gap, and
                 the gap offset is unknown. Only CHANGES in ZSensor are usable.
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
    f_conservative, f_dissipative_coeff, steady_amplitude,
)

RES = Path("/home/ragul/P5_arc_experiments/results")
LEV = Lever(k=3.43, f0=60.5e3, Q=120.0, fd=60.5e3)
A0F = 15e-9
MAT = Material(H=6.4e-20, Estar=1.0e9, eta=200.0)


def at_ratio(tip, mat, target):
    """Bisect z_c so that A/A0 == target. Returns full cycle diagnostics."""
    lo, hi = A0_CUTOFF, A0F + 30e-9
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        s = steady_amplitude(mid, LEV, A0F, tip, mat)
        if s is None:
            lo = mid
            continue
        lo, hi = (mid, hi) if s[0] < target * A0F else (lo, mid)
    z_c = 0.5 * (lo + hi)
    s = steady_amplitude(z_c, LEV, A0F, tip, mat)
    if s is None:
        return None
    A, phi, C, S = s
    omega = 2 * math.pi * LEV.fd
    d = z_c + A * _COS_T
    delta = np.clip(A0_CUTOFF - d, 0.0, None)
    b = f_dissipative_coeff(d, tip, mat)
    v = A * omega * np.sin(np.arccos(np.clip(_COS_T, -1, 1)))
    E = 2.0 * float(np.dot(_WT, b * v * v)) / omega
    u = LEV.fd / LEV.f0
    return dict(
        A_over_A0=A / A0F, z_c_nm=z_c * 1e9, d_min_sim_nm=float(d.min()) * 1e9,
        delta_max_pm=float(delta.max()) * 1e12,
        contact_fraction=float(np.dot(_WT, (delta > 0).astype(float)) / math.pi),
        C_N=C, S_N=S, S_over_C=(S / C if C else float("nan")),
        phi_rel_deg=math.degrees(phi - math.atan2(u / LEV.Q, 1 - u * u)),
        E_dis_J=E,
    )


def main():
    print("=" * 78)
    print("A1. WHERE DOES d_min CROSS a0?  (simulator-internal, diagnosis only)")
    print("=" * 78)
    print(f"  a0 = A0_CUTOFF = {A0_CUTOFF*1e9:.4f} nm   [p5_forward.py L80]")
    print("  Contact requires d_min < a0, i.e. delta_max > 0.\n")
    ratios = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60,
              0.55, 0.50, 0.45, 0.40, 0.35, 0.30]
    out = {"a0_nm": A0_CUTOFF * 1e9, "sweep": []}
    for shape in ("sphere", "punch"):
        for R_nm in (10, 25, 45):
            tip = Tip(shape, R_nm * 1e-9, math.radians(20.0))
            print(f"  --- {shape} R={R_nm} nm ---")
            print(f"  {'A/A0':>6}{'d_min_sim':>11}{'vs a0':>8}{'delta_max':>11}"
                  f"{'cfrac':>8}{'S/C':>9}{'phi_rel':>9}{'E_dis':>11}")
            onset = None
            for q in ratios:
                r = at_ratio(tip, MAT, q)
                if r is None:
                    print(f"  {q:>6.2f}   no steady solution")
                    continue
                # the bisection can only land on an amplitude the branch actually
                # attains; if it did not, the ratio is UNREACHABLE and must not be
                # reported as if it were measured.
                if abs(r["A_over_A0"] - q) > 5e-3:
                    print(f"  {q:>6.2f}   UNREACHABLE on this branch "
                          f"(nearest A/A0 = {r['A_over_A0']:.4f})")
                    out["sweep"].append(dict(shape=shape, R_nm=R_nm, ratio=q,
                                             unreachable=True, **r))
                    continue
                flag = "BELOW" if r["d_min_sim_nm"] < A0_CUTOFF * 1e9 else "above"
                if flag == "BELOW" and onset is None:
                    onset = q
                print(f"  {q:>6.2f}{r['d_min_sim_nm']:>11.4f}{flag:>8}"
                      f"{r['delta_max_pm']:>11.3f}{r['contact_fraction']:>8.4f}"
                      f"{r['S_over_C']:>9.4f}{r['phi_rel_deg']:>9.3f}"
                      f"{r['E_dis_J']:>11.3e}")
                out["sweep"].append(dict(shape=shape, R_nm=R_nm, ratio=q,
                                         unreachable=False, **r))
            out.setdefault("contact_onset_ratio", {})[f"{shape}_{R_nm}"] = onset
            print(f"  contact onset at A/A0 = {onset}\n")

    print("=" * 78)
    print("A1 CONCLUSION  (narrative written AFTER the sweep, not before)")
    print("=" * 78)
    on = out["contact_onset_ratio"]
    reach = [r for r in out["sweep"] if not r.get("unreachable")]
    reach.sort(key=lambda r: r["d_min_sim_nm"])
    print(f"  contact onset at any swept ratio: {on}")
    print(f"  smallest d_min over ALL reachable swept states: "
          f"{reach[0]['d_min_sim_nm']:.4f} nm "
          f"({reach[0]['shape']} R={reach[0]['R_nm']} at A/A0={reach[0]['ratio']:.2f})")
    print(f"""
  THE 0.162 nm FIGURE IS NOT REPRODUCED. Searching every state visited by this
  sweep, the smallest simulated minimum separation on a QUASI-STATIC branch is
  {reach[0]['d_min_sim_nm']:.4f} nm, which is ABOVE a0 = {A0_CUTOFF*1e9:.4f} nm. No swept state at any of
  the 14 amplitude ratios has d_min < a0. The value 0.162 nm does not appear in
  any output file produced here, and the earlier guess that it came from the
  trigger point is WRONG: at the trigger (A/A0 ~ 0.30) d_min is {[r for r in reach if r['ratio']==0.30][0]['d_min_sim_nm']:.4f} nm, larger
  than at mid-approach, because the branch retreats as the amplitude collapses.

  WHAT IS TRUE (scripts/dmin_trace.py, results/dmin_trace.json). Walking the
  dense z_c grid that force_curve() actually uses, sphere R=10 and R=25 DO
  reach contact, but not smoothly: the branch JUMPS from d_min ~ 0.17 nm to
  d_min ~ -1.4 to -1.7 nm (i.e. 1.4-1.7 nm of indentation) between adjacent
  grid points near A/A0 ~ 0.52-0.61. Sphere R=45 and all three punches never
  contact at all. So:

    * "contact never activates" is CORRECT for punch at every ratio, for
      sphere R=45 at every ratio, and for ALL cases over the whole
      feature-bearing range 0.95 >= A/A0 >= 0.65 used for shape/radius.
    * "contact activates" is correct ONLY for sphere R=10/25 below A/A0 ~ 0.6,
      and when it does it is a discontinuous jump into deep indentation, not a
      graze. That jump is the classic attractive->repulsive bistable transition.

  Either way the conclusion for the archive comparison is unchanged: where the
  model dissipates nothing it cannot match the measured S, and where it does
  dissipate it does so via a sudden jump that the archived curves (smooth,
  monotone, S/C rising gently from 0.3 to 1.7) plainly do not show.""")

    print("\n" + "=" * 78)
    print("A2. SIMULATED vs ACTUAL MINIMUM SEPARATION")
    print("=" * 78)
    print("""  d_min_sim  (this script)   exactly known; equals z_c - A inside the model.
                             HIDDEN-EQUIVALENT: used for diagnosis only, never
                             as an inference input.

  d_min_meas (SmartAFM)      NOT OBSERVABLE. The permitted channels are
                             Amplitude, Phase, Deflection, Height, ZSensor.
                             ZSensor reports the BASE/scanner position, not the
                             tip-sample gap. The gap is z_gap = ZSensor + const,
                             and the constant depends on the unknown contact
                             point, thermal drift and cantilever mounting.
                             Nothing in the permitted set pins it down.

  USABLE SURROGATE           DIFFERENCES of ZSensor between two amplitude
                             ratios are offset-free:
                                 Dz(q1,q2) = ZSensor(q1) - ZSensor(q2)
                             This is a genuine observable and is carried into
                             Track B as the 'dz_*' features. Absolute d_min is
                             never used.""")

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "dmin_reconciliation.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RES/'dmin_reconciliation.json'}")


if __name__ == "__main__":
    main()
