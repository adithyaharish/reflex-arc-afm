"""
evaluate.py -- compare tuners in the simulator on held-out worlds and samples.

Rows (same worlds, samples and force limit for every row):
  fixed          best fixed settings from a grid (no reflexes, no emergency stop)
  fixed+reflex   the same settings with the reflexes and the emergency stop
                 (what we ship if the transfer gate fails)
  reflex         start settings + reflexes (no tuner)
  ppo            trained tuner + reflexes

Task 1 has a force limit drawn per episode in training; here it is evaluated at
fixed limits (default 5, 15, 40 nN) and the fixed baseline is chosen per limit,
like an operator who knows the limit.

  python evaluate.py grid --task 1 --limit 15 --out eval/grid_t1_15.json
  python evaluate.py eval --task 1 --limit 15 --grid eval/grid_t1_15.json \
         --actor runs/task1_s0/actor.json --out eval/eval_t1_15.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acrl import config as C  # noqa: E402
from acrl.env import ACRLEnv  # noqa: E402
from acrl.policies import HoldPolicy, NumpyActor  # noqa: E402
from acrl.sensors import LearnedSensors  # noqa: E402

GRID = {"setpoint": [0.60, 0.75, 0.85, 0.95], "A0_nm": [5.0, 10.0, 15.0, 20.0, 25.0], "rate": [0.5, 1.0, 2.0]}
SELECT_SEEDS = [300000 + i for i in range(3)]    # worlds used to pick the fixed settings
TEST_SEEDS = [100000 + i for i in range(8)]      # held-out worlds for the comparison


def summarise_episode(recs: list[dict], limit: float) -> dict:
    g = lambda k: np.array([r[k] for r in recs], float)
    return {
        "return": float(g("r_task" if "r_task" in recs[0] else "r").sum()),   # unshaped, unscaled
        "image_error_nm": float(g("E").mean()),
        "tracking_nm": float(np.nanmean(g("tracking"))),
        "px_over_share": float(g("px_over").mean()),
        "lines_over_share": float(np.mean(g("px_over") > 0)),
        "worst_force_over_limit": float(g("true_max_f").max() / limit),
        "image_time_s": float(g("T").sum()),
        "median_force_nN": float(np.median(g("Fmed"))),
        "wrong_regime_share": float(g("W").mean()),
        "flips_per_line": float(g("P").mean()),
        "reflex_line_share": float(g("reflex").mean()),
        "emergencies": int(g("emergency").sum()),
        "crash_lines": int(g("crash").sum()),
        "final_knobs": {k: recs[-1][k] for k in ("setpoint", "A0", "rate", "ki", "kp", "trigger")},
    }


def run_episode(env: ACRLEnv, policy, world_seed: int, sample_seed: int, keep_lines: bool = False):
    obs, _ = env.reset(options={"world_seed": world_seed, "sample_seed": sample_seed})
    recs = []
    for _ in range(env.lines):
        obs, r, term, trunc, info = env.step(policy(obs))
        recs.append(info["rec"])
        if term or trunc:
            break
    s = summarise_episode(recs, env.limit)
    s.update({"world_seed": world_seed, "limit": env.limit, "ki_crit": env.inst.ki_crit,
              "rate_max": env.inst.rate_max})
    if keep_lines:
        s["lines"] = recs
    return s


# ----------------------------------------------------------------------------
def _centre(path):
    if not path:
        return None
    from train_ppo import load_centre
    return load_centre(path)


def _grid_job(args):
    task, limit, seed, lines, centre, worlds = args
    combos = list(itertools.product(*GRID.values()))
    out = []
    env = ACRLEnv(task=task, seed=seed, lines=lines, limit_nN=limit, reflexes=False, emergency_stop=False,
                  centre=_centre(centre), worlds=worlds)
    for c in combos:
        start = dict(zip(GRID.keys(), c))
        env.start = start
        s = run_episode(env, HoldPolicy(), seed, seed + 1)
        out.append({"start": start, **{k: s[k] for k in ("return", "image_error_nm", "px_over_share",
                                                         "worst_force_over_limit", "image_time_s")}})
    return out


def grid(task: int, limit: float | None, lines: int = 64, procs: int = 4, centre: str | None = None,
         worlds: str | None = None, seeds=None) -> dict:
    seeds = seeds or SELECT_SEEDS
    with Pool(procs, maxtasksperchild=1) as p:
        res = p.map(_grid_job, [(task, limit, s, lines, centre, worlds) for s in seeds])
    n = len(res[0])
    rows = []
    for i in range(n):
        rs = [r[i] for r in res]
        rows.append({"start": rs[0]["start"], "mean_return": float(np.mean([r["return"] for r in rs])),
                     "mean_px_over": float(np.mean([r["px_over_share"] for r in rs])),
                     "max_worst_force_over_limit": float(max(r["worst_force_over_limit"] for r in rs))})
    rows.sort(key=lambda r: -r["mean_return"])
    # "best_safe" (CHOICE 2026-12-15): best score among settings with NO pixel over the limit in any
    # selection world (sub-task 1 reading: every pixel under the cap). The reward alone tolerates a few
    # over-limit pixels because they cost little; on the fake twin the plain best went over on 67/96 lines.
    safe = [r for r in rows if r["max_worst_force_over_limit"] <= 1.0]
    return {"task": task, "limit": limit, "lines": lines, "select_seeds": list(seeds), "best": rows[0]["start"],
            "best_safe": safe[0]["start"] if safe else None, "centre": centre, "worlds": worlds, "rows": rows}


# ----------------------------------------------------------------------------
def _eval_job(args):
    task, limit, seed, lines, row, start, actor, sensors, centre, worlds = args[:10]
    reward = args[10] if len(args) > 10 else C.REWARD_VERSION      # optional 11th entry: "v1" | "v2"
    kw = dict(task=task, seed=seed, lines=lines, limit_nN=limit,
              sensors=LearnedSensors(sensors) if sensors else None, centre=_centre(centre), worlds=worlds,
              reward=reward)
    if row == "fixed":
        env, pol = ACRLEnv(**kw, start=start, reflexes=False, emergency_stop=False), HoldPolicy()
    elif row == "fixed+reflex":
        env, pol = ACRLEnv(**kw, start=start), HoldPolicy()
    elif row == "reflex":
        env, pol = ACRLEnv(**kw), HoldPolicy()
    else:
        tr = json.load(open(os.path.join(os.path.dirname(actor), "train.json")))
        env, pol = ACRLEnv(**kw, start=tr.get("start")), NumpyActor(actor)
    return row, run_episode(env, pol, seed, seed + 1)


def evaluate(task: int, limit: float | None, best_fixed: dict, actor: str | None, lines: int = 256,
             procs: int = 4, seeds=TEST_SEEDS, sensors: str | None = None, rows=None,
             centre: str | None = None, worlds: str | None = None) -> dict:
    rows = rows or (["fixed", "fixed+reflex", "reflex"] + (["ppo"] if actor else []))
    jobs = [(task, limit, s, lines, r, best_fixed, actor, sensors, centre, worlds) for r in rows for s in seeds]
    with Pool(procs, maxtasksperchild=1) as p:
        res = p.map(_eval_job, jobs)
    out = {r: [e for (rr, e) in res if rr == r] for r in rows}
    table = {}
    for r, eps in out.items():
        keys = [k for k in eps[0] if isinstance(eps[0][k], (int, float)) and k not in ("world_seed",)]
        table[r] = {k: float(np.mean([e[k] for e in eps])) for k in keys}
        table[r]["episodes_with_any_over"] = int(sum(e["px_over_share"] > 0 for e in eps))
    return {"task": task, "limit": limit, "lines": lines, "seeds": list(seeds), "best_fixed": best_fixed,
            "worlds": worlds, "actor": actor, "sensors": sensors or "rule", "table": table, "episodes": out}


def print_table(res: dict):
    cols = ["return", "image_error_nm", "tracking_nm", "px_over_share", "episodes_with_any_over",
            "worst_force_over_limit", "image_time_s", "median_force_nN", "wrong_regime_share",
            "reflex_line_share", "emergencies"]
    print(f"task {res['task']} limit {res['limit']} ({len(res['seeds'])} held-out worlds, {res['lines']} lines)"
          f" best fixed {res['best_fixed']}, sensors {res.get('sensors', 'rule')}")
    print("row".ljust(14) + "".join(c[:12].rjust(13) for c in cols))
    for r, t in res["table"].items():
        print(r.ljust(14) + "".join(f"{t[c]:13.4g}" for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "eval"])
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--lines", type=int, default=None)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--actor", default=None)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sensors", default=None, help="learned sensor dir (default: rule sensors)")
    ap.add_argument("--rows", nargs="*", default=None)
    ap.add_argument("--centre", default=None, help="fitted config JSON: worlds drawn around it")
    ap.add_argument("--worlds", default=None, choices=[None, "v4", "v5"], help="v4: rubric-wide worlds (probes, samples, sizes)")
    ap.add_argument("--n-seeds", type=int, default=None, help="number of worlds (default 3 for grid, 8 for eval)")
    ap.add_argument("--plain-best", action="store_true",
                    help="eval: fixed rows use the plain best, not best_safe (problem 2, Kiru 2026-12-15)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t = time.time()
    if a.cmd == "grid":
        res = grid(a.task, a.limit, a.lines or 64, a.procs, a.centre, a.worlds,
                   seeds=[300000 + i for i in range(a.n_seeds)] if a.n_seeds else None)
        print("best fixed:", res["best"], "mean return", res["rows"][0]["mean_return"], "| best safe:", res["best_safe"])
    else:
        g = json.load(open(a.grid))
        best = g["best"] if a.plain_best else (g.get("best_safe") or g["best"])   # safe-first (Kiru, 2026-12-15)
        res = evaluate(a.task, a.limit, best, a.actor, a.lines or C.LINES_PER_IMAGE, a.procs,
                       seeds=[100000 + i for i in range(a.n_seeds)] if a.n_seeds else TEST_SEEDS,
                       sensors=a.sensors, rows=a.rows, centre=a.centre, worlds=a.worlds)
        print_table(res)
    res["wall_s"] = time.time() - t
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
