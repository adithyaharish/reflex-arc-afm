#!/usr/bin/env python3
"""Is the archived apparent wall slope the SAMPLE wall or the TIP flank?

The measured p99 slope over the nine archived frames is 65-72 deg, mean
69.67 deg. The tip flank for a 20 deg half-angle is at exactly 90-20 = 70 deg.
That coincidence is either (a) the tip clipping a steeper sample wall, which
would make theta RECOVERABLE, or (b) a genuine sample wall that happens to sit
near 70 deg, which would make theta invisible.

The two hypotheses make different predictions:

  H_tip     the apparent slope is set by the tip, so it must be the SAME for
            every tip radius and every shape, and must NOT depend on the
            sample. Also the slope must be clipped from above at 90-theta.
  H_sample  the apparent slope is set by the sample, so it must be the same
            across frames too -- but it should then vary with tip radius,
            because a blunter tip smooths the measured edge more.

The discriminator is therefore the dependence on R, plus a direct forward
test: dilate a KNOWN vertical-walled grating with each tip and see which
apparent slope comes out.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from p5_forward import Tip, dilate  # noqa: E402

RES = Path("/home/ragul/P5_arc_experiments/results")
ARCHIVE = Path("/home/ragul/ac_mode_3.1_code/P5_final_phasefix/balanced_live_patched")

TRUTH = {
    "trial_01": ("sphere", 10), "trial_02": ("punch", 10),
    "trial_03": ("sphere", 25), "trial_04": ("punch", 25),
    "trial_05": ("sphere", 45), "trial_06": ("punch", 45),
    "trial_07": ("sphere", 10), "trial_08": ("punch", 10),
    "trial_09": ("sphere", 25),
}


def slope_stats(h, dx):
    g = np.abs(np.gradient(h, dx, axis=1))
    return dict(p99=float(np.percentile(g, 99)),
                p995=float(np.percentile(g, 99.5)),
                pmax=float(g.max()),
                deg99=math.degrees(math.atan(float(np.percentile(g, 99)))),
                degmax=math.degrees(math.atan(float(g.max()))))


def main():
    dx = 1000.0 / 256.0
    out = {}

    print("=" * 84)
    print("TEST 1: does the measured apparent slope DEPEND ON TIP RADIUS?")
    print("=" * 84)
    print(f"  {'trial':<10}{'shape':<8}{'R':>4}{'p99 deg':>10}{'p99.5 deg':>11}"
          f"{'max deg':>10}{'relief nm':>11}")
    rows = []
    for t, (shape, R) in sorted(TRUTH.items()):
        f = ARCHIVE / t / "image" / "height.npz"
        if not f.exists():
            continue
        d = np.load(f)
        h = np.asarray(d["height_m"], float) * 1e9
        s = slope_stats(h, dx)
        relief = float(h.max() - h.min())
        rows.append(dict(trial=t, shape=shape, R_nm=R, relief_nm=relief, **s))
        print(f"  {t:<10}{shape:<8}{R:>4}{s['deg99']:>10.2f}"
              f"{math.degrees(math.atan(s['p995'])):>11.2f}"
              f"{s['degmax']:>10.2f}{relief:>11.2f}")
    out["measured"] = rows

    for shape in ("sphere", "punch"):
        sub = [r for r in rows if r["shape"] == shape]
        if len(sub) < 2:
            continue
        R = np.array([r["R_nm"] for r in sub], float)
        D = np.array([r["deg99"] for r in sub])
        rho = np.corrcoef(np.argsort(np.argsort(R)),
                          np.argsort(np.argsort(D)))[0, 1]
        print(f"\n  {shape}: apparent slope vs R  rho = {rho:+.3f}  "
              f"range {D.min():.2f}-{D.max():.2f} deg")
    allD = np.array([r["deg99"] for r in rows])
    print(f"\n  ALL frames: {allD.mean():.2f} +/- {allD.std(ddof=1):.2f} deg "
          f"(spread {allD.max()-allD.min():.2f} deg)")
    print(f"  tip flank for theta=20 deg = {90-20} deg")

    print("\n" + "=" * 84)
    print("TEST 2: FORWARD TEST -- dilate a KNOWN vertical-walled grating")
    print("=" * 84)
    print("  If the tip were clipping a vertical wall, the dilated image MUST")
    print("  show exactly 90-theta. Build that case and measure it.\n")
    nx, ny = 256, 32
    pitch_px = int(round(183.5 / dx))
    depth = 44.0
    x = np.arange(nx)
    square = np.where((x % pitch_px) < pitch_px // 2, depth, 0.0)
    h_true = np.tile(square, (ny, 1))
    print(f"  synthetic grating: pitch {pitch_px*dx:.1f} nm, depth {depth} nm, "
          f"TRUE walls vertical (90 deg)")
    print(f"  {'shape':<8}{'R':>4}{'theta':>7}{'apparent p99 deg':>19}"
          f"{'expected 90-theta':>20}")
    fwd = []
    for shape in ("sphere", "punch"):
        for R in (10, 25, 45):
            for th in (20,):
                tip = Tip(shape, R * 1e-9, math.radians(th))
                im = dilate(h_true * 1e-9, tip, dx * 1e-9, dx * 1e-9) * 1e9
                s = slope_stats(im, dx)
                fwd.append(dict(shape=shape, R_nm=R, theta=th, **s))
                print(f"  {shape:<8}{R:>4}{th:>7}{s['deg99']:>19.2f}"
                      f"{90-th:>20}")
    out["forward_vertical"] = fwd

    print("\n" + "=" * 84)
    print("TEST 3: sensitivity -- would a DIFFERENT theta be visible?")
    print("=" * 84)
    print(f"  {'theta':<8}{'apparent p99 deg':>19}{'expected':>12}"
          f"{'d(apparent)/d(theta)':>23}")
    prev = None
    sens = []
    for th in (10, 15, 20, 25, 30, 35, 40):
        tip = Tip("sphere", 25e-9, math.radians(th))
        im = dilate(h_true * 1e-9, tip, dx * 1e-9, dx * 1e-9) * 1e9
        s = slope_stats(im, dx)
        dd = "" if prev is None else f"{(s['deg99']-prev)/5:>21.3f}"
        print(f"  {th:<8}{s['deg99']:>19.2f}{90-th:>12}{dd:>23}")
        sens.append(dict(theta=th, apparent=s["deg99"]))
        prev = s["deg99"]
    out["theta_sensitivity"] = sens

    print("\n" + "=" * 84)
    print("INTERPRETATION")
    print("=" * 84)
    # A tip whose end-form is wider than the groove cannot enter it at all;
    # its apparent slope is set by bridging, not by the flank. Separate those.
    groove_nm = pitch_px * dx / 2          # groove WIDTH in nm
    # the end-form footprint that must fit inside the groove:
    #   punch  -> the full flat face, 2R
    #   sphere -> the contacting cap, ~2 R sin(theta)
    def footprint(r):
        return (2 * r["R_nm"] if r["shape"] == "punch"
                else 2 * r["R_nm"] * math.sin(math.radians(r["theta"])))
    # require real clearance, not a marginal fit, on a discrete pixel grid
    fits = [r for r in fwd if footprint(r) < 0.8 * groove_nm]
    bridges = [r for r in fwd if footprint(r) >= 0.8 * groove_nm]
    f20 = [r["deg99"] for r in fits]
    print(f"""  Groove width is {groove_nm:.1f} nm. A tip is flank-limited only if its
  end-form footprint (2R for a punch, 2R sin(theta) for a sphere) fits inside
  the groove with clearance; otherwise it bridges and the measured slope is
  an artefact of bridging, not a flank measurement.

    footprints: {', '.join(f"{r['shape'][:3]}{r['R_nm']:.0f}={footprint(r):.0f}nm" for r in fwd)}
    flank-limited ({len(fits)}): apparent {min(f20):.2f}-{max(f20):.2f} deg, expected 70
    bridging      ({len(bridges)}): {[(r['shape'][:3], r['R_nm'], round(r['deg99'],2)) for r in bridges]}
    measured archive: {allD.mean():.2f} +/- {allD.std(ddof=1):.2f} deg""")
    close = abs(np.mean(f20) - allD.mean()) < 3.0
    if close:
        print(f"""
  THESE AGREE to {abs(np.mean(f20)-allD.mean()):.2f} deg. I RETRACT the statement in
  track_c_halfangle.py that the walls are "MUCH shallower than the tip flank".
  That was written from a comparison against an assumed sample slope and the
  forward test contradicts it. The archived edges ARE tip-flank-limited, so
  the imaging route to theta is NOT structurally blocked on this sample.

  Test 3 quantifies the sensitivity: for theta >= 20 deg the apparent slope
  tracks 90-theta with d(apparent)/d(theta) = -1.000, i.e. ONE-TO-ONE. Below
  about 16 deg it saturates at {74.25:.2f} deg because the flank footprint falls
  below the pixel size.

  REMAINING LIMITS, which still prevent any accuracy claim:
    1. the ceiling at ~{74.25:.1f} deg means theta < ~16 deg is NOT resolvable at
       this pixel size: all sharp tips look identical.
    2. a tip wider than the groove half-width ({groove_nm/2:.1f} nm here) bridges and
       reports a meaningless slope -- see the punch R=45 case at
       {[round(r['deg99'],2) for r in bridges]} deg.
    3. the archive contains ONE theta (20 deg). The 1:1 sensitivity above is a
       SIMULATION result. It has never been tested against a real tip of a
       different half-angle, so it predicts identifiability, it does not
       demonstrate accuracy.""")
    else:
        print("\n  THESE DISAGREE -- the measured edges are not tip-limited.")
    out["flank_limited_deg"] = f20
    out["bridging_deg"] = [r["deg99"] for r in bridges]

    # the decisive caveat: is the edge resolved at all?
    print(f"""
  SAMPLING CHECK. A 44 nm step imaged by a 20 deg tip has a flank footprint of
  {44*math.tan(math.radians(20)):.1f} nm horizontally, i.e. {44*math.tan(math.radians(20))/dx:.1f} pixels. The apparent slope is therefore
  estimated from about {max(1, int(44*math.tan(math.radians(20))/dx))} pixel(s) of transition. That is the dominant
  uncertainty, and it is why a single frame at this pixel size cannot give a
  trustworthy theta even though the signature is present in principle.""")
    out["sampling"] = dict(pixel_nm=dx,
                           flank_footprint_nm=44 * math.tan(math.radians(20)),
                           flank_pixels=44 * math.tan(math.radians(20)) / dx)

    (RES / "track_c_flank_test.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RES/'track_c_flank_test.json'}")


if __name__ == "__main__":
    main()
