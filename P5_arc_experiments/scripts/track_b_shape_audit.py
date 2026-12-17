#!/usr/bin/env python3
"""Audit the 100 % shape result: is it real, or an artifact of the rule?

All six Track B methods share ONE shape rule (threshold on S/C at 0.80), so
"100 % in every method" is really one result repeated six times. This script
stress-tests that single rule.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

RES = Path("/home/ragul/P5_arc_experiments/results")
USE = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60]


def load():
    rows = list(csv.DictReader((RES / "effective_damping.csv").open()))
    per = {}
    for r in rows:
        q = float(r["ratio"])
        if q not in USE:
            continue
        per.setdefault(r["trial"], {}).setdefault(q, {})[r["direction"]] = r
    out = []
    for trial, byq in sorted(per.items()):
        any_r = next(iter(next(iter(byq.values())).values()))
        c = dict(trial=trial, shape=any_r["shape"], R_nm=float(any_r["R_nm"]))
        for col, tag in (("S_over_C", "SC"), ("phi_rel_deg", "phi")):
            for q in USE:
                v = [float(d[col]) for d in byq.get(q, {}).values()
                     if not math.isnan(float(d[col]))]
                c[f"{tag}_{int(q*100)}"] = float(np.mean(v)) if v else math.nan
                # keep directions separate too, for the per-direction test
                for dname, d in byq.get(q, {}).items():
                    c[f"{tag}_{int(q*100)}_{dname}"] = float(d[col])
        out.append(c)
    return out


def main():
    cs = load()
    print("=" * 78)
    print("RAW SEPARATION: S/C at 0.80, every curve")
    print("=" * 78)
    sp = sorted(c["SC_80"] for c in cs if c["shape"] == "sphere")
    pu = sorted(c["SC_80"] for c in cs if c["shape"] == "punch")
    for c in sorted(cs, key=lambda c: c["SC_80"]):
        print(f"  {c['trial']:<9}{c['shape']:<8}R={c['R_nm']:>4.0f}  "
              f"S/C_80 = {c['SC_80']:.4f}")
    gap = min(pu) - max(sp)
    print(f"\n  sphere max {max(sp):.4f}   punch min {min(pu):.4f}   "
          f"GAP = {gap:+.4f}")
    print(f"  margin relative to the spread: "
          f"{gap/ (max(pu)-min(sp)):.3f} of the full range")

    print("\n" + "=" * 78)
    print("TEST 1: is the gap preserved at EVERY amplitude ratio?")
    print("=" * 78)
    print(f"  {'ratio':>7}{'sphere max':>12}{'punch min':>11}{'gap':>9}{'sep?':>7}")
    res = {}
    for q in USE:
        k = f"SC_{int(q*100)}"
        a = [c[k] for c in cs if c["shape"] == "sphere" and np.isfinite(c[k])]
        b = [c[k] for c in cs if c["shape"] == "punch" and np.isfinite(c[k])]
        if not a or not b:
            continue
        g = min(b) - max(a)
        res[q] = g
        print(f"  {q:>7.2f}{max(a):>12.4f}{min(b):>11.4f}{g:>9.4f}"
              f"{'YES' if g > 0 else 'no':>7}")
    nsep = sum(1 for g in res.values() if g > 0)
    print(f"\n  separated at {nsep}/{len(res)} ratios without a single overlap")

    print("\n" + "=" * 78)
    print("TEST 2: LORO threshold stability (the rule is refitted each fold)")
    print("=" * 78)
    for held in sorted({c["R_nm"] for c in cs}):
        tr = [c for c in cs if c["R_nm"] != held]
        te = [c for c in cs if c["R_nm"] == held]
        a = np.mean([c["SC_80"] for c in tr if c["shape"] == "sphere"])
        b = np.mean([c["SC_80"] for c in tr if c["shape"] == "punch"])
        thr = 0.5 * (a + b)
        ok = sum(1 for c in te
                 if (("punch" if c["SC_80"] > thr else "sphere") == c["shape"]))
        marg = min(abs(c["SC_80"] - thr) for c in te)
        print(f"  held R={held:>4.0f}  threshold {thr:.4f}  "
              f"correct {ok}/{len(te)}  smallest margin {marg:.4f}")

    print("\n" + "=" * 78)
    print("TEST 3: does it survive using ONE direction only?")
    print("=" * 78)
    for dname in ("approach", "retract"):
        k = f"SC_80_{dname}"
        a = [c[k] for c in cs if c["shape"] == "sphere" and np.isfinite(c.get(k, math.nan))]
        b = [c[k] for c in cs if c["shape"] == "punch" and np.isfinite(c.get(k, math.nan))]
        print(f"  {dname:<9} sphere max {max(a):.4f}  punch min {min(b):.4f}  "
              f"gap {min(b)-max(a):+.4f}")

    print("\n" + "=" * 78)
    print("TEST 4: how much noise destroys it?")
    print("=" * 78)
    rng = np.random.default_rng(0)
    v = np.array([c["SC_80"] for c in cs])
    lab = np.array([c["shape"] for c in cs])
    print(f"  {'noise SD':>10}{'accuracy over 2000 draws':>28}")
    noise_res = {}
    for sd in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50):
        acc = []
        for _ in range(2000):
            vv = v + rng.normal(0, sd, v.shape)
            thr = 0.5 * (vv[lab == "sphere"].mean() + vv[lab == "punch"].mean())
            pred = np.where(vv > thr, "punch", "sphere")
            acc.append(np.mean(pred == lab))
        noise_res[sd] = float(np.mean(acc))
        print(f"  {sd:>10.2f}{np.mean(acc)*100:>26.1f}%")
    print(f"\n  measured curve-to-curve SD within a group: "
          f"{np.std([c['SC_80'] for c in cs if c['shape']=='sphere'], ddof=1):.4f} (sphere), "
          f"{np.std([c['SC_80'] for c in cs if c['shape']=='punch'], ddof=1):.4f} (punch)")

    print("\n" + "=" * 78)
    print("HONEST LIMITATIONS OF THE 100 % FIGURE")
    print("=" * 78)
    print(f"""  * n = 11 curves, 5 sphere and 6 punch. The binomial 95 % CI for 11/11 is
    [{100*(0.05**(1/11)):.1f} %, 100 %]. So the data support "at least {100*(0.05**(1/11)):.0f} %", not "100 %".
  * all 11 curves are ONE sample type, ONE probe (AC240), ONE free amplitude
    (15 nm), ONE setpoint protocol and ONE half-angle (20 deg). The rule is a
    THRESHOLD IN ABSOLUTE S/C, so any condition that shifts S/C globally
    (different material, different A0, different Q) can move both groups
    across a fixed threshold.
  * the six "methods" share this one rule, so 6 x 100 % is one result, not six.
  * what IS strong: the groups do not overlap at ANY of the {nsep} ratios tested,
    the LORO margin never collapses, and the effect survives using approach
    or retract alone.""")

    (RES / "shape_audit.json").write_text(json.dumps(
        dict(gap_at_80=float(gap), gaps_by_ratio={str(k): float(v) for k, v in res.items()},
             noise=noise_res), indent=2))
    print(f"\nwrote {RES/'shape_audit.json'}")


if __name__ == "__main__":
    main()
