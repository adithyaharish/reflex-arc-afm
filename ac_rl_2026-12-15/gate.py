"""
gate.py -- step 5 of the locked transfer plan: the transfer gate (before the Dec 16,
6 PM EST method freeze).

On 3 samples with short images, for each sub-task:
  PASS if the trained tuner (+ reflexes) has ZERO lines with any pixel over the force
  limit AND a better mean score (Kiru's reward) than the best fixed settings.
  Otherwise we ship the reflexes + the best fixed settings for that sub-task.

Rows per sample: fixed (no reflexes, no emergency stop), fixed+reflex, ppo.
The same LineLoop code runs here as in training (acrl/loop.py).

  python gate.py --fake --spec gate_spec.json --out gate_fake.json      # fake twin (selftest)
  python gate.py --twin --probe ../twin_probe_2026-12-15/day1_output/probe_results.json \
                 --spec gate_spec.json --out gate_twin.json
gate_spec.json: {"1": {"actor": "runs/task1_s0/actor.json", "best_fixed": {...}, "limit": 15}, "2": {...}}
Twin cost: tasks x 3 rows x samples x (lines + 1 settling line) x ~4 s (printed before it starts).
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # folder that holds the ac_* folders

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROBE_DIR = _CODE_ROOT + "/twin_probe_2026-12-15"
sys.path.insert(0, PROBE_DIR)
from acrl import config as C  # noqa: E402
from acrl.controller import Instrument  # noqa: E402
from acrl.loop import LineLoop  # noqa: E402
from acrl.policies import HoldPolicy, NumpyActor  # noqa: E402
from backends import OursUnits, SERVER_S_PER_LINE  # noqa: E402

ROWS = ("fixed", "fixed+reflex", "ppo")


def instrument_from_probe(pr: dict) -> Instrument:
    """Day-1 probe results (twin_probe run_probes) -> what the controller needs."""
    return Instrument(ki_crit=float(pr["critical_gain"]["Ki_crit"]),
                      rate_max=C.rate_max(pr["tune"]["f0_Hz"], pr["tune"]["Q"]),
                      quiet_ringing_nm=float(pr["noise"]["ringing_nm"]))


def run_image(be, task, limit, inst, row, actor, best_fixed, lines):
    if row == "fixed":
        loop, pol = LineLoop(task, limit, inst, lines, best_fixed, reflexes=False, emergency_stop=False), HoldPolicy()
    elif row == "fixed+reflex":
        loop, pol = LineLoop(task, limit, inst, lines, best_fixed), HoldPolicy()
    else:   # the tuner starts where it was trained to start (train.json "start"; None = config.START)
        tr = json.load(open(os.path.join(os.path.dirname(actor), "train.json")))
        loop, pol = LineLoop(task, limit, inst, lines, tr.get("start")), NumpyActor(actor)
    if hasattr(be, "withdraw"):
        be.withdraw()
    obs = loop.begin(be)
    recs = []
    for _ in range(lines):
        obs, r, rec, out, last = loop.step(be, pol(obs))
        recs.append(rec)
    g = lambda k: np.array([x[k] for x in recs], float)
    return {"return": float(g("r").sum()), "goal": float(g("goal").sum()), "safety": float(g("safety").sum()),
            "lines_over": int(np.sum(g("px_over") > 0)), "worst_force_over_limit": float(g("true_max_f").max() / limit),
            "image_error_nm": float(g("E").mean()), "image_time_s": float(g("T").sum()),
            "median_force_nN": float(np.median(g("Fmed"))), "wrong_regime_share": float(g("W").mean()),
            "reflex_line_share": float(g("reflex").mean()), "emergencies": int(g("emergency").sum()),
            "final_knobs": {k: recs[-1][k] for k in ("setpoint", "A0", "rate", "ki", "kp")}}


def gate(make_backend, spec: dict, inst: Instrument, n_samples: int = 3, lines: int = 32, log=print) -> dict:
    n_lines = len(spec) * len(ROWS) * n_samples * (lines + 1)
    log(f"gate: {len(spec)} sub-task(s) x {len(ROWS)} rows x {n_samples} samples x ({lines}+1) lines = "
        f"{n_lines} lines (~{n_lines * SERVER_S_PER_LINE / 60:.0f} min on the twin)")
    report = {"instrument": inst.__dict__, "lines": lines, "samples": n_samples, "tasks": {}}
    for task_s, sp in spec.items():
        task = int(task_s)
        limit = float(sp.get("limit") or C.TASKS[task]["limit_nN"][1])
        res = {r: [] for r in ROWS}
        for i in range(n_samples):
            for row in ROWS:
                be = make_backend(i)
                res[row].append(run_image(be, task, limit, inst, row, sp["actor"], sp["best_fixed"], lines))
                e = res[row][-1]
                log(f"  task {task} sample {i} {row:13s} score {e['return']:9.2f}  lines over {e['lines_over']:3d}  "
                    f"worst F/limit {e['worst_force_over_limit']:5.2f}  time {e['image_time_s']:6.1f} s")
        mean = {r: float(np.mean([e["return"] for e in v])) for r, v in res.items()}
        over = {r: int(sum(e["lines_over"] for e in v)) for r, v in res.items()}
        passed = over["ppo"] == 0 and mean["ppo"] > mean["fixed"]
        ship = "ppo + reflexes" if passed else "best fixed settings + reflexes"
        report["tasks"][task_s] = {"limit": limit, "mean_score": mean, "lines_over": over, "PASS": passed,
                                   "ship": ship, "runs": res}
        log(f"task {task}: mean score {mean}; lines over limit {over} -> {'PASS' if passed else 'FAIL'}: ship {ship}")
        if not passed and over["fixed+reflex"] > 0:
            log(f"  WARNING: fixed+reflex also went over the limit on {over['fixed+reflex']} line(s)")
    return report


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fake", action="store_true", help="fake twin from twin_probe selftest (hidden settings)")
    g.add_argument("--twin", action="store_true")
    ap.add_argument("--probe", default=os.path.join(PROBE_DIR, "selftest_output", "probe_results.json"))
    ap.add_argument("--spec", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--lines", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pr = json.load(open(a.probe))
    inst = instrument_from_probe(pr)
    factor = pr["gain_units"]["factor"]
    spec = json.load(open(a.spec))
    if a.fake:
        import selftest

        def make_backend(i):
            tw = selftest.fake_twin()
            tw.sim.reset(seed=100 + i)                 # a different sample per i, same hidden instrument
            tw.repeat_row = None
            return OursUnits(tw, factor)
    else:
        from backends import TwinBackend

        def make_backend(i):
            tw = TwinBackend()
            if hasattr(tw, "load_sample"):
                tw.load_sample(i)                      # fill in after login: choose twin sample i
            return OursUnits(tw, factor)
    t = time.time()
    rep = gate(make_backend, spec, inst, a.samples, a.lines)
    rep["wall_s"] = time.time() - t
    rep["backend"] = "fake twin" if a.fake else "twin"
    json.dump(rep, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
