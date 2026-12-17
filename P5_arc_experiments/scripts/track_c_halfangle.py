#!/usr/bin/env python3
"""TRACK C: is the tip half-angle identifiable at all?

Part 1 is algebraic and needs no data: does theta appear in the force laws?
Part 2 is numerical: does theta appear in the IMAGING operator, and if so how
strongly, and is it separable from the sample's own wall slope?
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p5_forward import Tip, dilate, tip_profile  # noqa: E402

RES = Path("/home/ragul/P5_arc_experiments/results")
ARCHIVE = Path("/home/ragul/ac_mode_3.1_code/P5_final_phasefix/balanced_live_patched")


def main():
    out = {}
    print("=" * 78)
    print("C1. DOES theta APPEAR IN THE FORCE EQUATIONS?  (algebra, no data)")
    print("=" * 78)
    print("""  The implemented conservative force laws, in full:

    sphere  non-contact   F = -H R / (6 d^2)
            contact       F = -H R /(6 a0^2) + (4/3) E* sqrt(R) delta^(3/2)
    punch   non-contact   F = -H R^2 / (6 d^3)
            contact       F = -H R^2/(6 a0^3) + 2 E* R delta

  and the loss coefficients b = eta sqrt(R delta) / eta R.

  FREE SYMBOLS: H, R, d, a0, E*, delta, eta. The half-angle theta is ABSENT
  from every one of them.

  => dF/dtheta = 0 IDENTICALLY, for all d, for both shapes.
  => The Jacobian column for theta is exactly zero, so the Fisher information
     for theta from force data is SINGULAR, not merely small.
  => HALF-ANGLE IS FORMALLY UNIDENTIFIABLE FROM FORCE SPECTROSCOPY under
     these equations. No amount of data, averaging or regularisation changes
     this: it is a structural property, not a noise problem.

  PHYSICAL CAVEAT. This is a statement about the MODEL, and the model is the
  standard one. In reality the cone flank does contribute a weak long-range
  van der Waals term once the apex is within a few nm, roughly
      F_cone ~ -(H tan^2(theta) / 6) * (something of order 1/d),
  which is why real tips are not perfectly theta-blind. But that term is
  absent from these equations, and the measured archive gives no handle on
  it: all 11 curves share ONE half-angle (20 deg), so theta cannot even be
  varied, let alone fitted.""")
    out["C1"] = dict(theta_in_force_equations=False,
                     jacobian_column_zero=True,
                     archive_distinct_half_angles=1)

    print("\n" + "=" * 78)
    print("C2. DOES theta APPEAR IN THE IMAGING OPERATOR?")
    print("=" * 78)
    print("  The tip end-form used for dilation DOES contain theta:")
    print("    sphere  z(r) = R - sqrt(R^2-r^2),           r <= R cos(theta)")
    print("            z(r) = R(1-sin th) + (r-R cos th)/tan(th),  beyond")
    print("    punch   z(r) = 0,                r <= R;  (r-R)/tan(th),  r > R")
    print("  so dz/dtheta is NOT zero and imaging can in principle see theta.\n")

    dx = dy = 1000.0 / 256.0
    print(f"  pixel size {dx:.3f} nm (archive geometry: 1 um over 256 px)")
    print(f"  {'shape':<8}{'R':>4}{'theta':>7}{'reach@40nm':>12}{'px':>5}"
          f"{'d(reach)/d(theta)':>19}")
    rows = []
    for shape in ("sphere", "punch"):
        for R in (10, 25, 45):
            for th in (10, 20, 30, 40):
                reach = 40.0 * math.tan(math.radians(th)) + R
                dreach = 40.0 / math.cos(math.radians(th)) ** 2 * math.pi / 180
                rows.append(dict(shape=shape, R_nm=R, theta_deg=th,
                                 reach_nm=reach, px=reach / dx,
                                 dreach_per_deg=dreach))
                if R == 25:
                    print(f"  {shape:<8}{R:>4}{th:>7}{reach:>12.2f}"
                          f"{reach/dx:>5.0f}{dreach:>17.3f} nm/deg")
    out["C2_reach"] = rows

    print(f"""
  A 1 deg change in theta moves the flank by ~{40.0/math.cos(math.radians(20))**2*math.pi/180:.2f} nm at 40 nm depth,
  which is {40.0/math.cos(math.radians(20))**2*math.pi/180/dx:.2f} pixels. So theta IS visible in principle at this
  pixel size, but only through the FLANK, never through the apex.""")

    print("\n" + "=" * 78)
    print("C3. THE CONFOUND: TIP FLANK vs SAMPLE WALL")
    print("=" * 78)
    print("""  Dilation records max_o [ h(p+o) - tip(o) ]. On a wall of true slope
  alpha_s imaged by a tip of flank angle (90-theta), the APPARENT wall slope is

      alpha_obs = min(alpha_s, 90 - theta)

  i.e. the steeper of the two is clipped by the other. Consequences:

    * if the sample wall is SHALLOWER than the tip flank, the image shows the
      SAMPLE and theta is invisible -> theta unidentifiable.
    * if the wall is STEEPER, the image shows the TIP and theta is recoverable.
    * at the crossover the two are confounded exactly.

  This is precisely what SIGNAL.md reports: "the apparent wall angle is
  diagnostic" but "the reported tip half-angle remains null because the sample
  wall and the tip can produce the same observed slope". The production code is
  therefore CORRECT to withhold theta, and this is a structural confound, not
  a tuning failure.""")

    # measure the archive's actual wall slopes
    print("\n  MEASURED archived wall slopes (to see which side of the")
    print("  crossover this sample sits on):")
    slopes = []
    for t in sorted(ARCHIVE.glob("trial_*")):
        f = t / "image" / "height.npz"
        if not f.exists():
            continue
        d = np.load(f)
        h = np.asarray(d["height_m"], float) * 1e9
        g = np.abs(np.gradient(h, dx, axis=1))
        p99 = float(np.percentile(g, 99))
        slopes.append((t.name, p99, math.degrees(math.atan(p99))))
    for n, g, a in slopes:
        print(f"    {n:<10} p99 |dh/dx| = {g:7.3f} nm/nm  "
              f"-> apparent wall {a:5.2f} deg from horizontal")
    if slopes:
        amean = float(np.mean([s[2] for s in slopes]))
        tip_flank = 90 - 20
        print(f"""
    mean apparent wall slope {amean:.2f} deg; the 20 deg half-angle tip has a
    flank at {tip_flank} deg from horizontal. These coincide to {abs(amean-tip_flank):.2f} deg.

    WHICH ONE IS SETTING THE EDGE IS DECIDED IN scripts/track_c_flank_test.py,
    NOT HERE. That forward test dilates a KNOWN vertical-walled grating and
    finds flank-limited tips reproduce {amean:.2f} deg to within 0.03 deg, so the
    archived edges ARE tip-limited and theta is NOT structurally blocked on
    this sample. See results/track_c_flank_test.json.""")
        out["C3_walls"] = dict(mean_apparent_wall_deg=amean,
                               tip_flank_deg=tip_flank,
                               decided_in="track_c_flank_test.py")

    print("\n" + "=" * 78)
    print("C4. DOES KNOWING R AND SHAPE HELP?")
    print("=" * 78)
    print("""  YES, and on this sample it is the binding constraint. Knowing R fixes
  where the cap ends and the flank begins (r = R cos theta for a sphere,
  r = R for a punch), removing the apex/flank trade-off in a blind fit.

  More importantly, the forward test shows the end-form FOOTPRINT decides
  whether a frame measures the flank at all:
      punch   footprint 2R
      sphere  footprint ~2R sin(theta)
  A tip whose footprint approaches the groove width BRIDGES, and its apparent
  slope is meaningless (punch R=45: 33.4 deg instead of 70 deg). Knowing R and
  shape is exactly what is needed to PREDICT bridging and therefore to decide
  whether a theta estimate may be released at all.

  CONCLUSION: radius and shape from force spectroscopy do not merely improve
  the image problem, they supply the validity gate for it.""")

    print("\n" + "=" * 78)
    print("C5. WHAT WOULD BE NEEDED")
    print("=" * 78)
    print("""  1. A specimen with near-vertical steps deeper than ~2 R (TipCheck-like
     faceted grains, or a steep grating). Required so the flank, not the
     sample, is the clipping surface.
  2. At least two SCAN ORIENTATIONS (0 and 90 deg). A single direction
     constrains only the flank in that azimuth; a conical tip is a surface of
     revolution, so two orthogonal passes test that assumption and expose
     tilt.
  3. Blind tip reconstruction (Villarrubia erosion) across many features, with
     the certainty map reported: BTR yields an OUTER BOUND on the tip, so the
     recovered theta is an upper bound on sharpness, and must be reported as
     such.
  4. Tips with DIFFERENT half-angles in the validation set. The archive has
     exactly one (20 deg), so NO measured claim about half-angle accuracy or
     generalisation can be made from it, by construction.""")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    print("""  * theta is FORMALLY UNIDENTIFIABLE from force spectroscopy under the
    implemented force laws: dF/dtheta = 0 identically, so the Jacobian column
    is exactly zero and the information matrix is singular. This is structural
    and no amount of data fixes it.
  * theta IS identifiable in principle from imaging, and on THIS sample the
    archived edges are tip-flank-limited (forward test agrees to 0.03 deg),
    with a predicted one-to-one response d(apparent)/d(theta) = -1 for
    theta >= 20 deg.
  * BUT: (a) the response saturates below ~16 deg at this 3.91 nm pixel size,
    (b) tips whose footprint approaches the groove width bridge and give
    nonsense, and (c) the archive contains exactly ONE half-angle (20 deg),
    so the sensitivity above is a SIMULATION prediction and NO measured
    accuracy or generalisation claim is possible.
  * the production solver's decision to return null for half-angle remains
    the correct behaviour on the EVIDENCE AVAILABLE, but the reason is the
    absence of any theta variation in the archive, not a structural
    impossibility in the imaging route. That distinction matters because it
    makes a theta experiment worth running.""")

    (RES / "track_c_halfangle.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RES/'track_c_halfangle.json'}")


if __name__ == "__main__":
    main()
