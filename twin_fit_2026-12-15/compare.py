"""
compare.py -- same settings on the simulator and the real twin, side by side (3.1, 2026-12-15).

    python compare.py <twin_runs_folder> [--model v4|v5|both] [-o table.json] [--force H=..,a0=..]

For every twin image (images.h5 + settings.json; sweeps skipped) the simulator scans the
same probe, sample, scan size, points, free amplitude, setpoint, drive offset, gain and
rate, and both are summarised the same way (twin_refs.summarize / sim_summary). For every
force curve (curve.csv) the simulator's approach curve at the same free amplitude gives
phase and mean force at A/A0 = 0.9, 0.8, 0.6, 0.4.

v4 = the simulator as used for training so far (v4 force law, phase set to 90 deg at the
tune, v4 sample shapes, twin probe presets). v5 = twin-fitted (TWIN_FORCE, raw phase,
twin sample geometry and moduli).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ac_sim_2026-12-14"))
sys.path.insert(0, HERE)
import ac_mode_sim as S  # noqa: E402
from twin_refs import summarize, SKIP_LINES  # noqa: E402

KI_PER_TWIN_GAIN = 1000.0
MAX_LINES = 12          # CHOICE: lines simulated per case (after SKIP_LINES)


def build(model: str, params: dict, scan: dict, tune: dict, A0: float, force: dict | None = None):
    cfg = S.twin_config(params, scan, force, n_lines=MAX_LINES + SKIP_LINES)
    if model == "v4":
        p4 = S.Probe(**{**S.PROBE_PRESETS[params.get("probe", "AC240")]}) if params.get("probe") in S.PROBE_PRESETS \
            else cfg.probe
        p4 = replace(p4, k=cfg.probe.k, f0=cfg.probe.f0, Q=cfg.probe.Q, R=cfg.probe.R)   # Probe() defaults a0, E_tip
        mats = tuple(S.Material(m.name, m.E, 0.3, 6.4e-20, 0.0) for m in cfg.materials)
        kind = cfg.sample
        cfg = replace(cfg, probe=p4, materials=mats, raw_phase=False, twin_geometry=False,
                      domain_frac=(0.5 if kind == "stiff_soft" else cfg.domain_frac),
                      feature_period=cfg.feature_period)
    s = S.twin_settings(scan, tune, A0, KI_PER_TWIN_GAIN)
    return cfg, s


def sim_summary(cfg, s, seed=0) -> dict:
    sim = S.ACModeSim(cfg, seed=seed)
    outs = [sim.scan_line(s) for _ in range(cfg.n_lines)][SKIP_LINES:]
    fmax = np.array([o["fmax_nN"] for o in outs]); fmin = np.array([o["fmin_nN"] for o in outs])
    ph = np.array([o["phase_deg"] for o in outs])
    ht = np.array([o["height_trace_nm"] for o in outs]); hr = np.array([o["height_retrace_nm"] for o in outs])
    tr = np.array([o["true_height_nm"] for o in outs]); er = np.array([o["amp_error_nm"] for o in outs])
    free = fmax < 0.2
    d = ht - tr
    return {"attr_phase": float(np.mean(ph > 90.0)), "attr_force": float(np.mean(free)),
            "phase_median": float(np.median(ph)),
            "fmax_median_nN": float(np.median(fmax)), "fmax_p95_nN": float(np.percentile(fmax, 95)),
            "fmin_median_nN": float(np.median(fmin)),
            "err_rms_nm": float(np.sqrt(np.mean(er ** 2))),
            "trace_retrace_rms_nm": float(np.std(ht - hr)),
            "track_rms_nm": float(np.std(d - d.mean()))}


def sim_approach(cfg, s, fracs=(0.9, 0.8, 0.6, 0.4)):
    """Phase (twin convention for v5) and mean force (nN) on the approach branch at A/A0."""
    sim = S.ACModeSim(cfg, seed=0)
    T = sim.tables(s)
    p, m = cfg.probe, cfg.materials[0]
    A = T.A0
    rows = []
    th = (np.arange(400) + 0.5) / 400 * math.pi
    for iz in range(len(T.zc) - 1, -1, -1):
        r0, r1 = T.roots[0, iz]
        A = r0 if not np.isfinite(r1) or abs(A - r0) <= abs(A - r1) else r1
        zc = T.zc[iz]
        dd = zc + A * np.cos(th)
        Fm = float(np.mean(S.dmt_force(dd, m.estar(p), m.H, p.R, p.a0)))
        fmx = float(S.dmt_force(dd, m.estar(p), m.H, p.R, p.a0).max())
        rows.append((A / T.A0, T.phase(0, zc, A), Fm * 1e9, fmx * 1e9))
    rows = np.array(rows)
    out = []
    for f in fracs:
        i = np.flatnonzero(rows[:, 0] <= f)
        out.append(rows[i[0], 1:].tolist() if i.size else [float("nan")] * 3)
    return out


def curve_targets(folder, fracs=(0.9, 0.8, 0.6, 0.4)):
    a = np.loadtxt(os.path.join(folder, "curve.csv"), delimiter=",", skiprows=4)
    _, seg, z, _, F, A, P = a.T
    m = seg == 0
    z, F, A, P = z[m], F[m], A[m], P[m]
    far = z > z.max() - 0.3 * (z.max() - z.min())
    A0 = float(np.median(A[far])); F0 = float(np.median(F[far]))
    out = []
    for f in fracs:
        i = np.flatnonzero(A / A0 <= f)
        if i.size == 0:
            out.append([float("nan")] * 2); continue
        w = slice(max(i[0] - 20, 0), i[0] + 20)
        out.append([float(np.median(P[w])), float(np.median(F[w] - F0) * 1e9)])
    return A0, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--model", default="both")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--force", default="", help="override TWIN_FORCE, e.g. H=6.4e-18,a0=1.65e-9")
    a = ap.parse_args()
    force = {k: float(v) for k, v in (kv.split("=") for kv in a.force.split(",") if kv)} or None
    models = ["v4", "v5"] if a.model == "both" else [a.model]
    rows = []
    for name in sorted(os.listdir(a.folder)):
        d = os.path.join(a.folder, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "settings.json")):
            continue
        sj = json.load(open(os.path.join(d, "settings.json")))
        run = json.load(open(os.path.join(d, "run.json"))) if os.path.exists(os.path.join(d, "run.json")) else {}
        if "sweep" in str(run.get("title", "")).lower() or " in " in str(run.get("title", "")):
            continue                                   # sweeps ("Setpoint in 8 s") are skipped
        if os.path.exists(os.path.join(d, "curve.csv")):
            A0, tw = curve_targets(d)
            r = {"id": name, "kind": "curve", "probe": sj["params"]["probe"], "sample": sj["params"]["profile"],
                 "R": sj["params"]["tip_radius"], "k": sj["params"]["k"], "A0_nm": A0 * 1e9,
                 "t_percent": sj["tune"]["t_percent"], "twin": tw}
            for mdl in models:
                cfg, s = build(mdl, sj["params"], sj["scan"], sj["tune"], A0, force)
                r[mdl] = sim_approach(cfg, s)
            rows.append(r)
            continue
        if not os.path.exists(os.path.join(d, "images.h5")):
            continue
        tw = summarize(d)
        if not tw or "skipped" in tw:
            continue
        r = {"id": name, "kind": "image", "probe": tw["probe"], "sample": tw["sample"], "R": tw["R"],
             "A0_nm": tw["A0"] * 1e9, "setpoint": tw["setpoint_ratio"], "t_percent": tw["t_percent"],
             "size_nm": tw["scan_size"] * 1e9, "rate": tw["scan_rate"], "twin": tw}
        for mdl in models:
            cfg, s = build(mdl, sj["params"], sj["scan"], sj["tune"], tw["A0"], force)
            cfg = replace(cfg, n_px=min(cfg.n_px, 128))
            out = sim_summary(cfg, s)
            out["gain_note"] = ""
            if out["fmax_median_nN"] > 500:   # sim loop unstable at the twin's gain: also show 1/3 gain
                out3 = sim_summary(cfg, replace(s, Ki=s.Ki / 3))
                out3["gain_note"] = f"unstable at twin gain (Fmax {out['fmax_median_nN']:.0f} nN); shown at gain/3"
                out = out3
            r[mdl] = out
        rows.append(r)
    for r in rows:
        if r["kind"] == "curve":
            print(f"CURVE {r['id']} {r['probe']} {r['sample']} R {r['R']*1e9:.0f} A0 {r['A0_nm']:.1f} tp {r['t_percent']:+.0f}")
            for i, f in enumerate((0.9, 0.8, 0.6, 0.4)):
                line = f"   A/A0 {f}: twin ph {r['twin'][i][0]:6.1f} F {r['twin'][i][1]:6.2f}"
                for mdl in models:
                    line += f" | {mdl} ph {r[mdl][i][0]:6.1f} F {r[mdl][i][1]:6.2f} Fmax {r[mdl][i][2]:6.2f}"
                print(line)
        else:
            t = r["twin"]
            print(f"IMAGE {r['id']} {r['probe']} {r['sample']} R {r['R']*1e9:.0f} A0 {r['A0_nm']:.1f} sp {r['setpoint']:.2f} "
                  f"tp {r['t_percent']:+.0f} {r['size_nm']:.0f}nm {r['rate']}Hz")
            for src in ["twin"] + models:
                v = r[src]
                print(f"   {src:4s} attr(ph) {v['attr_phase']:.2f} attr(F) {v['attr_force']:.2f} ph~{v['phase_median']:5.1f} "
                      f"Fmax med {v['fmax_median_nN']:7.2f} p95 {v['fmax_p95_nN']:7.1f} Fmin med {v['fmin_median_nN']:7.2f} "
                      f"err {v['err_rms_nm'] if v['err_rms_nm'] is None else round(v['err_rms_nm'], 2)} "
                      f"tr-rt {v['trace_retrace_rms_nm']:.2f} {v.get('gain_note', '')}")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
