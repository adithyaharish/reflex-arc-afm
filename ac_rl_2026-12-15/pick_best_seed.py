"""
pick_best_seed.py -- after multi-seed training (e.g. the Falcon job array): choose the best
training seed for one problem and report it fairly. 2026-12-15.

Two separate sets of practice worlds, so the reported score is not inflated by picking the
best of 10 seeds on the same worlds:
  VALIDATION worlds 200000-200007  -> used only to PICK the seed (and PPO vs fixed+reflex)
  TEST worlds       100000-100007  -> the same held-out worlds as evaluate.py; used only to
                                      REPORT the chosen seed against the fixed baselines

Pick rule
  problems 1 and 3 (10 nN cap; "an image that exceeds the 10 nN cap does not count"),
  safe-first as Kiru decided on 2026-12-15:
      1. fewest validation worlds with any pixel over the limit (0 is the aim)
      2. then the smallest share of pixels over the limit
      3. then the highest mean return
  problem 2 (no cap in the rubric): the highest mean return.
Ship PPO or fixed settings? PPO is marked "use" only if, on the validation worlds, it beats
fixed+reflex on mean return without more worlds over the limit. Otherwise the scripts should
run fixed+reflex (the safe fallback).

Which policy of a run: <run>/best_ckpt/ (train_ppo's best checkpoint by the same rule on
its own worlds 400000+) when it exists, else the final policy (--ckpt final forces that).
Returns are under the current reward (config.REWARD_VERSION, v2 since 2026-12-15).

Output
  runs/best_t<task>/          copy of the chosen run (actor.json, train.json, vecnorm.pkl, model.zip)
  eval_v4/pick_t<task>.json   every number
  eval_v4/pick_t<task>.md     the tables

  python pick_best_seed.py --problem 3 --procs 16
  python pick_best_seed.py --problem 2 --procs 16
  (quick check of the script itself: --n-worlds 2 --lines 32)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from acrl import config as C  # noqa: E402
from evaluate import _eval_job  # noqa: E402

VAL_BASE, TEST_BASE = 200000, 100000

# problem -> (task, force limit for evaluation, grid file, run-folder prefix, start key)
PROBLEMS = {
    1: (1, 10.0, "eval_v4/grid_t1_L10_v4_grains.json", "v4_t1_L10_s", "best_safe"),
    2: (2, None, "eval_v4/grid_t2_v4_grains.json", "v4_t2_s", "best"),      # --plain-best (Kiru)
    3: (3, 10.0, "eval_v4/grid_t3_L10_v4_grains.json", "v4_t3_L10_s", "best_safe"),
}

# sim v5 (fitted to the twin, 2026-12-15): same problems, v5 grids and run folders
PROBLEMS_V5 = {
    1: (1, 10.0, "eval_v5/grid_t1_L10_v5.json", "v5_t1_L10_s", "best_safe"),
    2: (2, None, "eval_v5/grid_t2_v5.json", "v5_t2_s", "best"),
    3: (3, 10.0, "eval_v5/grid_t3_L10_v5.json", "v5_t3_L10_s", "best_safe"),
}


def problem_files(problem: int, sim: str = "v4"):
    return (PROBLEMS_V5 if sim == "v5" else PROBLEMS)[problem]

KEYS = ["return", "image_error_nm", "tracking_nm", "px_over_share", "worst_force_over_limit",
        "image_time_s", "median_force_nN", "wrong_regime_share", "reflex_line_share", "emergencies"]


def _mean(eps: list[dict]) -> dict:
    t = {k: float(np.mean([e[k] for e in eps])) for k in KEYS if k in eps[0]}
    t["worlds_over"] = int(sum(e["px_over_share"] > 0 for e in eps))
    t["n_worlds"] = len(eps)
    return t


def _run(jobs: list[tuple], procs: int) -> list:
    with Pool(procs, maxtasksperchild=1) as p:
        return p.map(_eval_job, jobs)


def rank_key(t: dict, capped: bool):
    if capped:
        return (t["worlds_over"], t["px_over_share"], -t["return"])
    return (-t["return"],)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--runs", default="runs", help="folder with the run folders (<prefix><seed>)")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 4)))
    ap.add_argument("--n-worlds", type=int, default=8)
    ap.add_argument("--lines", type=int, default=C.LINES_PER_IMAGE)
    ap.add_argument("--out-dir", default="eval_v4")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"],
                    help="best = <run>/best_ckpt if train_ppo kept one (default), final = the last policy")
    ap.add_argument("--sim", default="v4", help="sim version the runs were trained on (recorded in the weights file)")
    a = ap.parse_args()

    task, limit, grid_path, prefix, start_key = problem_files(a.problem, a.sim)
    wk = a.sim if a.sim in ("v4", "v5") else "v4"        # world kind of the validation/test worlds
    if a.out_dir == "eval_v4" and a.sim == "v5":
        a.out_dir = "eval_v5"
    capped = limit is not None
    g = json.load(open(os.path.join(HERE, grid_path)))
    fixed = g.get(start_key) or g["best"]
    actors = {}
    for d in sorted(glob.glob(os.path.join(a.runs, prefix + "*"))):
        m = re.fullmatch(re.escape(prefix) + r"(\d+)", os.path.basename(d))
        if not m:
            continue
        best_ckpt = os.path.join(d, "best_ckpt", "actor.json")
        if a.ckpt == "best" and os.path.isfile(best_ckpt):        # train_ppo's best checkpoint (2026-12-15)
            actors[int(m.group(1))] = best_ckpt
        elif os.path.isfile(os.path.join(d, "actor.json")):
            actors[int(m.group(1))] = os.path.join(d, "actor.json")
    if not actors:
        sys.exit(f"no finished runs {a.runs}/{prefix}<seed>/actor.json found")
    print(f"problem {a.problem} (task {task}, limit {limit}): seeds {sorted(actors)}; fixed start {fixed}")
    val = [VAL_BASE + i for i in range(a.n_worlds)]
    test = [TEST_BASE + i for i in range(a.n_worlds)]
    t0 = time.time()

    # 1. validation: every seed + the two fixed baselines
    jobs, tags = [], []
    for s, act in actors.items():
        for w in val:
            jobs.append((task, limit, w, a.lines, "ppo", fixed, act, None, None, wk)); tags.append(s)
    for row in ("fixed", "fixed+reflex"):
        for w in val:
            jobs.append((task, limit, w, a.lines, row, fixed, None, None, None, wk)); tags.append(row)
    res = _run(jobs, a.procs)
    by = {}
    for tag, (_, ep) in zip(tags, res):
        by.setdefault(tag, []).append(ep)
    val_tab = {str(k): _mean(v) for k, v in by.items()}
    seeds_ranked = sorted(actors, key=lambda s: rank_key(val_tab[str(s)], capped))
    best = seeds_ranked[0]
    bt, fr = val_tab[str(best)], val_tab["fixed+reflex"]
    use_ppo = bt["return"] > fr["return"] and (not capped or bt["worlds_over"] <= fr["worlds_over"])

    # 2. test: chosen seed + fixed baselines (report only)
    jobs = [(task, limit, w, a.lines, "ppo", fixed, actors[best], None, None, wk) for w in test]
    jobs += [(task, limit, w, a.lines, row, fixed, None, None, None, wk)
             for row in ("fixed", "fixed+reflex") for w in test]
    res = _run(jobs, a.procs)
    tb = {}
    for (row, ep) in res:
        tb.setdefault(row, []).append(ep)
    test_tab = {("ppo_seed%d" % best if r == "ppo" else r): _mean(v) for r, v in tb.items()}

    # 3. copy the chosen run, write the report
    dst = os.path.join(a.runs, f"best_t{task}")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.dirname(actors[best]), dst,
                    ignore=shutil.ignore_patterns("monitor_*.csv"))
    out = {"problem": a.problem, "task": task, "limit_nN": limit, "fixed_start": fixed,
           "validation_worlds": val, "test_worlds": test, "lines": a.lines,
           "rule": "safe-first (worlds over, share over, return)" if capped else "highest return",
           "seeds_ranked": seeds_ranked, "best_seed": best, "best_run": os.path.dirname(actors[best]),
           "copied_to": dst, "use": "ppo" if use_ppo else "fixed+reflex",
           "validation": val_tab, "test": test_tab, "wall_s": time.time() - t0}
    os.makedirs(a.out_dir, exist_ok=True)
    jp = os.path.join(a.out_dir, f"pick_t{task}.json")
    json.dump(out, open(jp, "w"), indent=1, default=float)
    # one weights file for all problems (code + weights = everything the twin run needs)
    from weights import WEIGHTS_NAME, build_weights
    wp = os.path.join(HERE, WEIGHTS_NAME)
    build_weights(HERE, a.runs, a.out_dir, wp, a.sim)
    print(f"weights file refreshed: {wp}")

    cols = ["return", "worlds_over", "px_over_share", "worst_force_over_limit", "image_error_nm",
            "image_time_s", "median_force_nN", "wrong_regime_share"]
    lines = [f"# Problem {a.problem}: seed pick ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Rule: {out['rule']}. Validation worlds {val[0]}-{val[-1]}, test worlds {test[0]}-{test[-1]}, "
             f"{a.lines} lines each. Fixed start: {fixed}.", "",
             f"**Chosen seed: {best}** (copied to `{dst}`). **Ship: {out['use']}**"
             + ("" if use_ppo else " (PPO did not beat fixed+reflex on the validation worlds)"), "",
             "## Validation (used to pick)", "", "| run | " + " | ".join(cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for s in seeds_ranked:
        t = val_tab[str(s)]
        lines.append(f"| seed {s} | " + " | ".join(f"{t[c]:.4g}" for c in cols) + " |")
    for r in ("fixed", "fixed+reflex"):
        lines.append(f"| {r} | " + " | ".join(f"{val_tab[r][c]:.4g}" for c in cols) + " |")
    lines += ["", "## Test (report only, not used for the choice)", "", "| run | " + " | ".join(cols) + " |",
              "|---" * (len(cols) + 1) + "|"]
    for r, t in test_tab.items():
        lines.append(f"| {r} | " + " | ".join(f"{t[c]:.4g}" for c in cols) + " |")
    open(os.path.join(a.out_dir, f"pick_t{task}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {jp} and pick_t{task}.md in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
