"""
run_bo_twin.py -- the organisers' BO method (liu_bo.py) on the TWIN, line by line, through the
same LineLoop and TwinBackend as our controller (reflexes and emergency stop OFF, as in the
paper), so its numbers compare with gate.py's rows. 2026-12-15.

  python run_bo_twin.py --fake --problem 3 --lines 96 --out bo_fake_p3.json       # offline fake twin
  AFM_TWIN_KEY=afm_... python run_bo_twin.py --twin --problem 3 --lines 96 \
      --probe ../twin_probe_2026-12-15/day1_output/probe_results.json --out bo_twin_p3.json

Cost on the twin: (lines + 1) lines, ~2-6 s each (96 lines: ~5-10 min). The key is read from
the environment (AFM_TWIN_KEY), never from code.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.join(HERE, "..", "ac_rl_2026-12-15")
PROBE_DIR = os.path.join(HERE, "..", "twin_probe_2026-12-15")
sys.path.insert(0, RL)
sys.path.insert(0, PROBE_DIR)
sys.path.insert(0, HERE)
from acrl import config as C  # noqa: E402
from acrl.loop import LineLoop  # noqa: E402
from gate import instrument_from_probe  # noqa: E402
from backends import OursUnits  # noqa: E402
from evaluate import summarise_episode  # noqa: E402
from liu_bo import run_bo_image  # noqa: E402

GRIDS = {1: ("eval_v4/grid_t1_L10_v4_grains.json", "best_safe", 10.0),
         2: ("eval_v4/grid_t2_v4_grains.json", "best", None),
         3: ("eval_v4/grid_t3_L10_v4_grains.json", "best_safe", 10.0)}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fake", action="store_true", help="offline fake twin (twin_probe selftest)")
    g.add_argument("--twin", action="store_true", help="the real twin (AFM_TWIN_KEY)")
    ap.add_argument("--problem", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--probe", default=os.path.join(PROBE_DIR, "selftest_output", "probe_results.json"))
    ap.add_argument("--lines", type=int, default=96)
    ap.add_argument("--lines-per-try", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    task = a.problem
    gp, key, limit = GRIDS[task]
    gr = json.load(open(os.path.join(RL, gp)))
    start = gr.get(key) or gr["best"]
    limit = limit or C.TASKS[task]["limit_nN"][1]
    pr = json.load(open(a.probe))
    inst = instrument_from_probe(pr)
    factor = pr["gain_units"]["factor"]
    if a.fake:
        import selftest
        tw = selftest.fake_twin()
        tw.sim.reset(seed=100 + a.seed)
        tw.repeat_row = None
        be = OursUnits(tw, factor)
    else:
        from backends import TwinBackend
        tb = TwinBackend()
        tb.tune()
        be = OursUnits(tb, factor)
    loop = LineLoop(task, limit, inst, a.lines, start, reflexes=False, emergency_stop=False)
    t0 = time.time()
    if hasattr(be, "withdraw"):
        be.withdraw()
    loop.begin(be)
    recs, log = run_bo_image(loop, be, a.lines, task, seed=a.seed, lines_per_try=a.lines_per_try)
    s = summarise_episode(recs, limit)
    after = summarise_episode(recs[log["tuning_lines"]:], limit) if log["tuning_lines"] < len(recs) else None
    out = {"backend": "fake twin" if a.fake else "twin", "problem": a.problem, "limit_nN": limit, "start": start,
           "lines": a.lines, "summary_whole_image": s, "summary_after_tuning": after, "bo": log,
           "wall_s": time.time() - t0}
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"problem {a.problem} on the {out['backend']}: {log['tries']} tries ({log['tuning_lines']} lines), "
          f"best A0 {log['best_A0_nm']:.1f} nm, setpoint {log['best_setpoint']:.2f}; whole image: score "
          f"{s['return']:.1f}, pixels over {s['px_over_share']:.4f}, worst F/limit {s['worst_force_over_limit']:.2f}")
    if after:
        print(f"  after tuning: score {after['return']:.1f}, pixels over {after['px_over_share']:.4f}, "
              f"worst F/limit {after['worst_force_over_limit']:.2f}")


if __name__ == "__main__":
    main()
