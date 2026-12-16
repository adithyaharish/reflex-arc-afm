"""
run_scan.py -- Problems 1, 2 and 3 on the twin (one script, --problem 1|2|3). 2026-12-15.

  P1  best height fidelity with MaxForce <= 10 nN
  P2  lowest MaxForce while staying repulsive
  P3  fastest attractive scan, MaxForce <= 10 nN

One AC-mode image, line by line (hold=True), with the SAME line loop the tuner was trained
with (ac_rl_2026-12-15/acrl/loop.py: reflexes + emergency stop + tuner) on the twin through
the organisers' afm_client.py (twin_probe_2026-12-15/backends.py TwinBackend).

Tuner per problem:
  * the trained PPO actor ac_rl_2026-12-15/runs/best_t<task>/actor.json, if the seed pick
    (eval_v4/pick_t<task>.json) says "use": "ppo";
  * otherwise the best fixed settings of the simulator grid (eval_v4/grid_*.json; safe-first
    "best_safe" for P1/P3, plain "best" for P2, as Kiru decided) + reflexes.
AC55 rule (Kiru, 2026-12-15): when the lever is stiff (k >= 50 N/m, the AC55 class) problems 1
and 2 run with a fixed free amplitude of 1 nm, setpoint 0.8 + reflexes, never the PPO tuner (it
was trained with a 5 nm floor). Twin check: AC55 at 5 nm gave 14-27 nN on TipCheck, at 1 nm
2.5-6 nN (overview_3.1/ac55_smallest_tap_check_2026-12-15.md). P3 on AC55: see STIFF_START.

The probe, sample, scan size and points are left as the twin has them (the judges choose them).

    python run_scan.py --problem 1 --fake            # offline, fake_afm_client (our simulator)
    python run_scan.py --problem 3                   # real twin: AFM_TWIN_KEY in the environment
    options: --lines 256 --points <keep> --force-fixed --out p<n>_result.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_SCAN_HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(_SCAN_HERE, "..", ".."))
RL = os.path.join(CODE, "ac_rl_2026-12-15")
for p in (os.path.join(_SCAN_HERE, ".."), RL, os.path.join(CODE, "twin_probe_2026-12-15")):
    sys.path.insert(0, p)
from twin_common import KI_PER_TWIN_GAIN, TWIN_CRITICAL_GAIN, connect, group  # noqa: E402
from acrl import config as C  # noqa: E402
from acrl.controller import Instrument  # noqa: E402
from acrl.loop import LineLoop  # noqa: E402
from acrl.policies import HoldPolicy, NumpyActor  # noqa: E402
from backends import OursUnits, TwinBackend  # noqa: E402
from weights import load_weights  # noqa: E402

SCAN_PROBLEMS = {   # task id in training, force limit (nN), grid file, which grid row is the fixed start
    1: {"task": 1, "limit": 10.0, "grid": "grid_t1_L10_v4_grains.json", "row": "best_safe"},
    2: {"task": 2, "limit": None, "grid": "grid_t2_v4_grains.json", "row": "best"},
    3: {"task": 3, "limit": 10.0, "grid": "grid_t3_L10_v4_grains.json", "row": "best_safe"},
}
STIFF_K = 50.0                     # N/m; AC55 = 85, AC160 = 26, AC240 = 3.4 (same as train_ppo)
STIFF_START = {                    # AC55 rule (Kiru 2026-12-15)
    1: {"setpoint": 0.8, "A0_nm": 1.0, "rate": 0.5},
    2: {"setpoint": 0.8, "A0_nm": 1.0, "rate": 0.5},
    3: {"setpoint": 0.9, "A0_nm": 5.0, "rate": 0.5},   # + drive ON resonance (STIFF_P3_TUNE_PERCENT)
}
# Twin 2026-12-15: AC55 never shows phase > 90 deg (the twin's attractive flag) with the drive 5 % below
# resonance; on resonance it is 65-100 % attractive at 5-20 nm, setpoint 0.9 (MaxForce median 3-9 nN,
# but peaks 26-69 nN: the 10 nN cap is probably out of reach for AC55 in problem 3).
STIFF_P3_TUNE_PERCENT = 0.0
SOFT_K = 10.0                      # N/m: AC240 class (3.4)
SOFT_START = {                     # Kiru 2026-12-15: problem 2 on soft levers. Twin: the grid start (25 nm,
    2: {"setpoint": 0.4, "A0_nm": 55.0, "rate": 0.5},   # setpoint 0.6) was 0 % repulsive on AC240; 54.5 nm,
}                                  # setpoint 0.4 was 69 % (stiff/soft) and 99 % (TipCheck) repulsive
DEFAULT_CRIT_GAIN = 45.0           # twin gain where ringing starts, for probes not measured yet
QUIET_RINGING_NM = 0.02            # noise floor of the ringing metric (twin noise is ~pm per pixel)


def probe_facts(twin) -> dict:
    pa = group(twin, "params")
    return {"probe": pa.get("probe"), "k": float(pa.get("k", np.nan)), "f0": float(pa.get("f0", np.nan)),
            "Q": float(pa.get("Q", np.nan)), "profile": pa.get("profile")}


def choose_tuner(prob: dict, stiff: bool, force_fixed: bool, log, weights: str | None = None,
                 soft: bool = False) -> tuple:
    """(policy, start settings, note). The single weights file (afm31_weights.json, see
    weights.py) wins when present; else the per-run files of the folder version."""
    task = prob["task"]
    W = load_weights(weights)
    if W is not None:
        e = W["problems"][str(task)]
        if stiff and STIFF_START.get(task) is not None:
            C.A0_NM = (min(C.A0_NM[0], STIFF_START[task]["A0_nm"]), C.A0_NM[1])   # this run only
            return HoldPolicy(), dict(STIFF_START[task]), f"stiff lever (AC55 class): fixed rule {STIFF_START[task]} + reflexes"
        if soft and SOFT_START.get(task) is not None:
            C.A0_NM = (C.A0_NM[0], max(C.A0_NM[1], SOFT_START[task]["A0_nm"]))      # this run only
            return HoldPolicy(), dict(SOFT_START[task]), f"soft lever (AC240 class): fixed rule {SOFT_START[task]} + reflexes"
        if not force_fixed and e.get("use") == "ppo" and e.get("actor"):
            return NumpyActor(e["actor"]), e.get("start"), f"PPO tuner from weights file (seed {e.get('seed')})"
        why = "forced" if force_fixed else f"weights file says {e.get('use')!r}"
        return HoldPolicy(), dict(e["fixed"]), f"fixed grid settings {e.get('fixed_row')} + reflexes ({why})"
    grid = json.load(open(os.path.join(RL, "eval_v4", prob["grid"])))
    fixed = dict(grid[prob["row"]])
    if stiff and STIFF_START.get(task) is not None:
        C.A0_NM = (min(C.A0_NM[0], STIFF_START[task]["A0_nm"]), C.A0_NM[1])   # this run only
        return HoldPolicy(), dict(STIFF_START[task]), f"stiff lever (AC55 class): fixed rule {STIFF_START[task]} + reflexes"
    if soft and SOFT_START.get(task) is not None:
        C.A0_NM = (C.A0_NM[0], max(C.A0_NM[1], SOFT_START[task]["A0_nm"]))      # this run only
        return HoldPolicy(), dict(SOFT_START[task]), f"soft lever (AC240 class): fixed rule {SOFT_START[task]} + reflexes"
    actor = os.path.join(RL, "runs", f"best_t{task}", "actor.json")
    pick = os.path.join(RL, "eval_v4", f"pick_t{task}.json")
    use = None
    if os.path.exists(pick):
        use = json.load(open(pick)).get("use")
    if not force_fixed and not stiff and use == "ppo" and os.path.exists(actor):
        tr = os.path.join(os.path.dirname(actor), "train.json")
        start = json.load(open(tr)).get("start") if os.path.exists(tr) else None
        return NumpyActor(actor), start, f"PPO tuner {actor}"
    why = ("forced" if force_fixed else "stiff lever" if stiff else
           f"seed pick says {use!r}" if use else "no trained tuner found")
    return HoldPolicy(), fixed, f"fixed grid settings {prob['row']} + reflexes ({why})"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--probe", default=None, help="fake twin only: AC240 | AC160 | AC55")
    ap.add_argument("--profile", default=None, help="fake twin only: the sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lines", type=int, default=None, help="lines of the image (default: the twin's)")
    ap.add_argument("--points", type=int, default=None, help="points per line (default: the twin's)")
    ap.add_argument("--force-fixed", action="store_true", help="never use the PPO tuner")
    ap.add_argument("--weights", default=None, help="weights file (default: AFM31_WEIGHTS, ./afm31_weights.json, "
                                                     "or next to the code)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    prob = SCAN_PROBLEMS[a.problem]
    task = prob["task"]
    limit = prob["limit"] or C.TASKS[task]["limit_nN"][1]
    log = lambda *x: print(*x, flush=True)  # noqa: E731

    twin = connect(a.fake, a.seed)
    if a.fake:
        twin.set(params={k: v for k, v in (("probe", a.probe), ("profile", a.profile)) if v})
    pf = probe_facts(twin)
    sc = group(twin, "scan")
    points = int(a.points or sc.get("points", 256))
    lines = int(a.lines or sc.get("lines", 256))
    stiff = bool(np.isfinite(pf["k"]) and pf["k"] >= STIFF_K)
    soft = bool(np.isfinite(pf["k"]) and pf["k"] < SOFT_K)
    pol, start, note = choose_tuner(prob, stiff, a.force_fixed, log, a.weights, soft)
    log(f"problem {a.problem}: probe {pf['probe']} (k {pf['k']:.3g} N/m), sample {pf['profile']}, "
        f"{points} x {lines}; tuner: {note}; start {start}")

    be = TwinBackend(twin=twin, points=points, frame_lines=lines)
    tune = be.tune()                                   # auto tune + amplitude calibration (force curve)
    f0 = tune.get("f0_Hz") if np.isfinite(tune.get("f0_Hz", np.nan)) else pf["f0"]
    Q = tune.get("Q") if np.isfinite(tune.get("Q", np.nan)) else pf["Q"]
    crit = TWIN_CRITICAL_GAIN.get(pf["probe"], DEFAULT_CRIT_GAIN)
    inst = Instrument(ki_crit=crit * KI_PER_TWIN_GAIN, rate_max=C.rate_max(f0, Q, points),
                      quiet_ringing_nm=QUIET_RINGING_NM,
                      scan_size_m=float(sc.get("scan_size", 1e-6)))   # tip-speed cap (C.TIP_SPEED_MAX)
    beu = OursUnits(be, KI_PER_TWIN_GAIN)
    loop = LineLoop(task, limit, inst, lines, start)
    t0 = time.time()
    obs = loop.begin(beu)                              # engage + one settling line (line 0)
    recs, outs = [], []
    for _ in range(lines - 1):
        obs, r, rec, out, last = loop.step(beu, pol(obs))
        recs.append(rec)
        outs.append({"max_f": float(np.max(out["fmax_nN"])), "share_rep": float(np.mean(np.asarray(out["phase_deg"]) < 90)),
                     "twin_metrics": out.get("twin_metrics")})
    run_id = getattr(be.run, "id", None) or getattr(be.run, "run_id", None)
    run_metrics = None
    try:
        run_metrics = be.run.metrics() if be.run is not None else None
    except Exception:  # noqa: BLE001 -- metrics may not be ready on every client
        pass
    be.withdraw()
    f = np.array([o["max_f"] for o in outs])
    summary = {"problem": a.problem, "tuner": note, "start": start, "probe": pf, "points": points, "lines": lines,
               "invols_m_per_V": be.invols, "f0": f0, "Q": Q, "twin_critical_gain_used": crit,
               "max_force_nN": float(f.max()), "lines_over_10nN": int(np.sum(f > 10.0)),
               "median_line_max_force_nN": float(np.median(f)),
               "repulsive_share": float(np.mean([o["share_rep"] for o in outs])),
               "simulated_scan_time_s": float(sum(1.0 / r["eff_rate"] for r in recs)),
               "wall_s": time.time() - t0, "run_id": run_id, "run_metrics": run_metrics,
               "final_knobs": {k: recs[-1][k] for k in ("setpoint", "A0", "rate", "ki")} if recs else None}
    res = {**summary, "line_records": recs, "line_outputs": outs}
    if a.fake and hasattr(twin, "truth"):
        res["fake_truth"] = twin.truth()
    out = a.out or f"p{a.problem}_result.json"
    json.dump(res, open(out, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"done: max force {summary['max_force_nN']:.2f} nN, lines over 10 nN {summary['lines_over_10nN']}, "
        f"repulsive share {summary['repulsive_share']:.2f}, scan time {summary['simulated_scan_time_s']:.0f} s -> {out}")
    return res


if __name__ == "__main__":
    main()
