"""
weights.py -- ONE weights file for all problems (Kiru 2026-12-15: deployment = the code file +
this weights file, nothing else).

    python weights.py                         -> afm31_weights.json (next to this file)
    python weights.py --runs runs --grids eval_v5 --out afm31_weights.json

For problems 1-3 it stores what the twin run needs:
  * "use": "ppo" or "fixed+reflex" (the seed pick's decision, eval*/pick_t<task>.json),
  * "actor": the chosen PPO actor (layers + the observation normalisation that was vecnorm.pkl,
    as train_ppo.py exports it to actor.json), only when "use" is "ppo",
  * "start": the settings the actor was trained from (train.json),
  * "fixed": the grid's fixed start (best_safe for P1/P3, plain best for P2, Kiru's choice),
  * provenance (files, seed, sim version).
pick_best_seed.py refreshes this file at the end of every pick; run_scan.py (the twin run)
loads it automatically: AFM31_WEIGHTS, else ./afm31_weights.json, else the one next to the code.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os

WEIGHTS_NAME = "afm31_weights.json"
_W_HERE = os.path.dirname(os.path.abspath(__file__))
# problem -> (training task, grid file stem, grid row used as the fixed start)
WEIGHT_PROBLEMS = {1: (1, "grid_t1_L10", "best_safe"), 2: (2, "grid_t2", "best"), 3: (3, "grid_t3_L10", "best_safe")}


def _first(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def _grid_file(grids: str, stem: str):
    if not os.path.isdir(grids):
        return None
    c = sorted(f for f in os.listdir(grids) if f.startswith(stem) and f.endswith(".json"))
    return os.path.join(grids, c[-1]) if c else None


def build_weights(rl_dir: str = _W_HERE, runs: str = "runs", grids: str = "eval_v4", out: str | None = None,
                  sim_version: str = "v4") -> dict:
    """Collect every problem's decision + weights into one dict (and write it to `out`)."""
    W = {"format": "afm31-weights-1", "created_utc": _dt.datetime.utcnow().isoformat(timespec="seconds"),
         "sim": sim_version, "problems": {}}
    for prob, (task, stem, row) in WEIGHT_PROBLEMS.items():
        gdir = os.path.join(rl_dir, grids)
        pick_p = _first(os.path.join(gdir, f"pick_t{task}.json"))
        pick = json.load(open(pick_p)) if pick_p else {}
        grid_p = _grid_file(gdir, stem)
        grid = json.load(open(grid_p)) if grid_p else {}
        best = pick.get("copied_to") or os.path.join(rl_dir, runs, f"best_t{task}")
        if not os.path.isabs(best):
            best = os.path.join(rl_dir, best)
        actor_p = _first(os.path.join(best, "actor.json"))
        train_p = _first(os.path.join(best, "train.json"))
        e = {"task": task, "use": pick.get("use", "fixed+reflex"), "fixed": pick.get("fixed_start") or grid.get(row),
             "fixed_row": row, "start": json.load(open(train_p)).get("start") if train_p else None,
             "seed": pick.get("best_seed", pick.get("best")), "files": {"pick": pick_p, "grid": grid_p,
                                                                       "actor": actor_p}}
        if e["use"] == "ppo" and actor_p:
            e["actor"] = json.load(open(actor_p))
        elif e["use"] == "ppo":
            e["use"] = "fixed+reflex"
            e["note"] = "pick said ppo but no actor.json was found: fixed settings + reflexes"
        W["problems"][str(prob)] = e
    if out:
        json.dump(W, open(out, "w"), indent=1, default=float)
    return W


def find_weights(explicit: str | None = None) -> str | None:
    import sys
    return _first(explicit, os.environ.get("AFM31_WEIGHTS"), os.path.join(os.getcwd(), WEIGHTS_NAME),
                  os.path.join(os.path.dirname(os.path.abspath(sys.argv[0] or ".")), WEIGHTS_NAME),
                  os.path.join(_W_HERE, WEIGHTS_NAME))


def load_weights(path: str | None = None) -> dict | None:
    p = find_weights(path)
    return json.load(open(p)) if p else None


def weights_main(argv=None):
    ap = argparse.ArgumentParser(description="bundle all problems' tuners into one weights file")
    ap.add_argument("--rl-dir", default=_W_HERE)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--grids", default="eval_v4", help="folder with grid_*.json and pick_t*.json")
    ap.add_argument("--sim", default="v4", help="sim version the policies were trained on (v4 | v5)")
    ap.add_argument("--out", default=os.path.join(_W_HERE, WEIGHTS_NAME))
    a = ap.parse_args(argv)
    W = build_weights(a.rl_dir, a.runs, a.grids, a.out, a.sim)
    for k, e in W["problems"].items():
        print(f"problem {k}: {e['use']}  fixed {e['fixed']}  actor {'yes' if 'actor' in e else 'no'}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    weights_main()
