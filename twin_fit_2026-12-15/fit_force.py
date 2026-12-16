"""
fit_force.py -- fit the simulator's tip-sample force law to the twin, one probe at a time
(3.1, 2026-12-15).

    python fit_force.py <twin_runs_folder> --probe AC160 [-o fit_AC160.json] [--workers 4]

Grid over the effective Hamaker constant H, the saturation distance a0 and the damping
gamma_nc (lam_nc fixed at 3 nm) against every twin image (and AC force curve) of that
probe in the folder. Image loss: attractive share by phase (the twin's scored reading),
median phase, median MaxForce and median MinForce (log). Curve loss: phase and mean force
at A/A0 = 0.9, 0.8, 0.6, 0.4. If the simulated loop goes unstable at the twin's gain
(crash on > half the pixels) the case is re-run at a third of the gain and flagged:
the loop's gain units are a separate fit (KI_PER_TWIN_GAIN), not the force law's.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ac_sim_2026-12-14"))
import compare as CMP  # noqa: E402
import ac_mode_sim as S  # noqa: E402
from twin_refs import summarize  # noqa: E402

GRID = dict(H=[6.4e-20, 6.4e-19, 2e-18, 6.4e-18], a0=[0.165e-9, 0.5e-9, 1.0e-9, 1.65e-9],
            gamma_nc=[0.0, 1e-7, 3e-7, 1e-6], eta=[0.0], lam_nc=[3e-9])
# stiff levers (AC160, AC55) touch on the twin with large, speed-dependent adhesion: search
# lower damping and a contact viscosity eta (Pa s, force eta sqrt(R delta) v) instead
# (a first grid with gamma <= 1e-7 and eta <= 200 Pa s never touched the sample: loss ~3.6)
GRID_STIFF = dict(H=[6.4e-20, 2e-19, 6.4e-19], a0=[0.165e-9], gamma_nc=[0.0, 1e-6, 3e-6, 1e-5],
                  eta=[0.0], lam_nc=[0.3e-9, 3e-9])


def load_cases(folder, probe):
    cases = []
    for name in sorted(os.listdir(folder)):
        d = os.path.join(folder, name)
        if not os.path.exists(os.path.join(d, "settings.json")):
            continue
        sj = json.load(open(os.path.join(d, "settings.json")))
        if sj["params"].get("probe") != probe:
            continue
        run = json.load(open(os.path.join(d, "run.json"))) if os.path.exists(os.path.join(d, "run.json")) else {}
        if " in " in str(run.get("title", "")):
            continue
        if os.path.exists(os.path.join(d, "curve.csv")):
            A0, tw = CMP.curve_targets(d)
            cases.append(("curve", name, sj, A0, tw))
        elif os.path.exists(os.path.join(d, "images.h5")):
            tw = summarize(d)
            if tw and "skipped" not in tw:
                cases.append(("image", name, sj, tw["A0"], tw))
    return cases


def sim_image(sj, A0, force, sp_ratio):
    cfg, s = CMP.build("v5", sj["params"], sj["scan"], sj["tune"], A0, force)
    cfg = replace(cfg, n_px=min(cfg.n_px, 64), n_lines=8)
    s = replace(s, setpoint=sp_ratio)
    out = CMP.sim_summary(cfg, s)
    flag = ""
    if out["fmax_median_nN"] > 500:                     # loop went unstable: gain units, not force law
        out = CMP.sim_summary(cfg, replace(s, Ki=s.Ki / 3)); flag = "gain/3"
    out["flag"] = flag
    return out


def loss_image(sim, tw):
    lp = lambda x: math.log1p(max(x, 0.0))
    return (2.0 * abs(sim["attr_phase"] - tw["attr_phase"]) + abs(sim["phase_median"] - tw["phase_median"]) / 20
            + abs(lp(sim["fmax_median_nN"]) - lp(tw["fmax_median_nN"]))
            + abs(lp(-sim["fmin_median_nN"]) - lp(-tw["fmin_median_nN"])))


def loss_curve(sim, tw):
    L = 0.0
    for (ps, fs, _), (pt, ft) in zip(sim, tw):
        if math.isnan(pt):
            continue
        L += (abs(ps - pt) / 20 + abs(fs - ft) / 0.5) if not math.isnan(ps) else 3.0
    return L / 4


def evaluate(args):
    combo, cases = args
    force = dict(H=combo[0], a0=combo[1], gamma_nc=combo[2], eta=combo[3], lam_nc=combo[4])
    total, parts = 0.0, []
    for kind, name, sj, A0, tw in cases:
        if kind == "curve":
            cfg, s = CMP.build("v5", sj["params"], sj["scan"], sj["tune"], A0, force)
            sim = CMP.sim_approach(cfg, s)
            L = loss_curve(sim, tw)
        else:
            sim = sim_image(sj, A0, force, tw["setpoint_ratio"])
            L = loss_image(sim, tw)
        total += L
        parts.append((name, round(L, 3), sim))
    return combo, total / max(len(cases), 1), parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    cases = load_cases(a.folder, a.probe)
    print(f"{a.probe}: {len(cases)} twin cases", flush=True)
    g = GRID if a.probe == "AC240" else GRID_STIFF
    combos = list(itertools.product(g["H"], g["a0"], g["gamma_nc"], g["eta"], g["lam_nc"]))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(evaluate, [(c, cases) for c in combos]))
    res.sort(key=lambda r: r[1])
    for combo, L, _ in res[:8]:
        print(f"  H {combo[0]:.2e} a0 {combo[1]*1e9:.3f} nm gamma {combo[2]:.0e} eta {combo[3]:.0f} "
              f"lam {combo[4]*1e9:.1f} nm  loss {L:.3f}",
              flush=True)
    best = res[0]
    print("best per case:")
    for name, L, sim in best[2]:
        print("  ", name, L, sim if isinstance(sim, list) else {k: (round(v, 2) if isinstance(v, float) else v)
                                                                for k, v in sim.items()})
    if a.out:
        json.dump({"probe": a.probe, "best": dict(H=best[0][0], a0=best[0][1], gamma_nc=best[0][2],
                                                  eta=best[0][3], lam_nc=best[0][4]),
                   "loss": best[1], "top": [(c, L) for c, L, _ in res[:10]],
                   "cases": [(n, L, s) for n, L, s in best[2]]}, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
