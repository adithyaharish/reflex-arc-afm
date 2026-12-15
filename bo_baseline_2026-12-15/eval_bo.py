"""
eval_bo.py -- add the organisers' BO method (Liu et al. 2025, see liu_bo.py) as a row in the
problem 1-3 comparison, on the SAME held-out test worlds (100000-100007, 256 lines) as
evaluate.py and pick_best_seed.py. No training needed. 2026-12-15.

  python eval_bo.py --problem 3                    # BO + fixed + fixed+reflex rows
  python eval_bo.py --problem 3 --ppo ../ac_rl_2026-12-15/runs/best_t3/actor.json   # + your trained tuner
  python eval_bo.py --problem 3 --runs ../ac_rl_2026-12-15/runs      # uses runs/best_t3 if present

Writes ../ac_rl_2026-12-15/eval_v4/bo_t<task>.json and compare_t<task>.md (one table, all rows).
Scores use the same per-line reward and summary as every other row (whole image, including
the lines BO spends trying settings); "bo_liu (after tuning)" scores only the lines after.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.join(HERE, "..", "ac_rl_2026-12-15")
sys.path.insert(0, RL)
sys.path.insert(0, HERE)
from acrl import config as C  # noqa: E402
from acrl.env import ACRLEnv  # noqa: E402
from evaluate import _eval_job, summarise_episode  # noqa: E402
from liu_bo import run_bo_image  # noqa: E402

TEST_BASE = 100000
PROBLEMS = {   # problem -> (task, limit, grid file, start key) -- as pick_best_seed.py
    1: (1, 10.0, "eval_v4/grid_t1_L10_v4_grains.json", "best_safe"),
    2: (2, None, "eval_v4/grid_t2_v4_grains.json", "best"),
    3: (3, 10.0, "eval_v4/grid_t3_L10_v4_grains.json", "best_safe"),
}
KEYS = ["return", "image_error_nm", "tracking_nm", "px_over_share", "worst_force_over_limit",
        "image_time_s", "median_force_nN", "wrong_regime_share", "reflex_line_share", "emergencies"]


def _bo_job(args):
    task, limit, w, lines, start, lines_per_try = args
    env = ACRLEnv(task=task, seed=w, lines=lines, limit_nN=limit, start=start, reflexes=False,
                  emergency_stop=False, worlds="v4")
    env.reset(options={"world_seed": w, "sample_seed": w + 1})
    recs, log = run_bo_image(env.loop, env.sim, env.lines, task, seed=w, lines_per_try=lines_per_try,
                             force_gain=env.force_gain)
    s = summarise_episode(recs, env.limit)
    after = summarise_episode(recs[log["tuning_lines"]:], env.limit) if log["tuning_lines"] < len(recs) else None
    log.pop("history_full", None)
    return w, s, after, log


def _mean(eps):
    t = {k: float(np.mean([e[k] for e in eps])) for k in KEYS if k in eps[0]}
    t["worlds_over"] = int(sum(e["px_over_share"] > 0 for e in eps))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--ppo", default=None, help="actor.json of a trained tuner (adds a ppo row)")
    ap.add_argument("--runs", default=None, help="runs folder: use <runs>/best_t<task>/actor.json if present")
    ap.add_argument("--n-worlds", type=int, default=8)
    ap.add_argument("--lines", type=int, default=C.LINES_PER_IMAGE)
    ap.add_argument("--lines-per-try", type=int, default=2)
    ap.add_argument("--no-fixed", action="store_true", help="BO row only")
    ap.add_argument("--procs", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--out-dir", default=os.path.join(RL, "eval_v4"))
    a = ap.parse_args()
    task, limit, grid_path, start_key = PROBLEMS[a.problem]
    g = json.load(open(os.path.join(RL, grid_path)))
    fixed = g.get(start_key) or g["best"]
    worlds = [TEST_BASE + i for i in range(a.n_worlds)]
    actor = a.ppo
    if actor is None and a.runs and os.path.isfile(os.path.join(a.runs, f"best_t{task}", "actor.json")):
        actor = os.path.join(a.runs, f"best_t{task}", "actor.json")
    t0 = time.time()
    with Pool(a.procs, maxtasksperchild=1) as p:
        bo = p.map(_bo_job, [(task, limit, w, a.lines, fixed, a.lines_per_try) for w in worlds])
        rows = [] if a.no_fixed else ["fixed", "fixed+reflex"]
        if actor:
            rows.append("ppo")
        jobs = [(task, limit, w, a.lines, r, fixed, actor if r == "ppo" else None, None, None, "v4")
                for r in rows for w in worlds]
        other = p.map(_eval_job, jobs) if jobs else []
    table = {}
    for r in rows:
        table[r] = _mean([e for (rr, e) in other if rr == r])
    table["bo_liu"] = _mean([s for (_, s, _, _) in bo])
    aft = [x for (_, _, x, _) in bo if x is not None]
    if aft:
        table["bo_liu (after tuning)"] = _mean(aft)
    logs = [{"world": w, **{k: v for k, v in lg.items() if k != "history"}} for (w, _, _, lg) in bo]
    out = {"problem": a.problem, "task": task, "limit_nN": limit, "fixed_start": fixed, "worlds": worlds,
           "lines": a.lines, "ppo_actor": actor, "bo": {"method": "Liu et al. 2025 (ACS Nano 19:19659), see liu_bo.py",
           "tries_per_image": float(np.mean([l["tries"] for l in logs])),
           "tuning_lines_per_image": float(np.mean([l["tuning_lines"] for l in logs])), "per_world": logs,
           "history": {str(w): lg["history"] for (w, _, _, lg) in bo}},
           "table": table, "wall_s": time.time() - t0}
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, f"bo_t{task}.json"), "w"), indent=1, default=float)
    cols = ["return", "worlds_over", "px_over_share", "worst_force_over_limit", "image_error_nm",
            "image_time_s", "median_force_nN", "wrong_regime_share"]
    md = [f"# Problem {a.problem}: comparison with the organisers' BO method ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"Same {len(worlds)} held-out test worlds ({worlds[0]}-{worlds[-1]}), {a.lines} lines each, force limit "
          f"{limit if limit else 'task default (40 nN)'}. Fixed start {fixed}. BO: {out['bo']['tries_per_image']:.0f} tries, "
          f"{out['bo']['tuning_lines_per_image']:.0f} lines spent trying settings per image (included in the bo_liu row).",
          "", "| row | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r, t in table.items():
        md.append(f"| {r} | " + " | ".join(f"{t[c]:.4g}" for c in cols) + " |")
    open(os.path.join(a.out_dir, f"compare_t{task}.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {a.out_dir}/bo_t{task}.json and compare_t{task}.md in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
