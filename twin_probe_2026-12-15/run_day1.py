"""
run_day1.py -- steps 1-3 of the transfer plan in one go.

    python run_day1.py --fake            # whole pipeline on the fake twin (= selftest.py)
    python run_day1.py --twin --ki 300   # on the real twin, once TwinBackend is filled in;
                                         # --ki = the twin's default I gain (native units)

Writes day1_output/: probe_results.json, fitted_config.json, match_report.json, log.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backends import SimBackend, OursUnits, TwinBackend          # noqa: E402
from probe import run_probes                                      # noqa: E402
from fit import fit_config, config_to_dict                        # noqa: E402
from match_check import match_check                               # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "day1_output") + "/"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--twin", action="store_true")
    g.add_argument("--fake", action="store_true")
    ap.add_argument("--ki", type=float, default=300.0, help="starting I gain in the backend's own units")
    a = ap.parse_args()
    if a.fake:
        import selftest
        return 0 if selftest.main() else 1
    os.makedirs(OUT, exist_ok=True)
    lines = []
    def log(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); lines.append(s)
    tw = TwinBackend()                       # raises until filled in after login
    pr = run_probes(tw, ki_native_guess=a.ki, path=OUT + "probe_results.json", log=log)
    cfg, rep = fit_config(pr, log=log)
    json.dump({"config": config_to_dict(cfg), "report": rep, "profile_nm": rep["profile_nm"]},
              open(OUT + "fitted_config.json", "w"), indent=1, default=float)
    sim = SimBackend(cfg, seed=0, repeat_row=0)
    sim.set_profile(np.asarray(rep["profile_nm"]))
    mr = match_check(OursUnits(tw, pr["gain_units"]["factor"]), sim, pr["critical_gain"]["Ki_crit"], log=log,
                     title="FITTED simulator vs TWIN")
    json.dump(mr, open(OUT + "match_report.json", "w"), indent=1, default=float)
    log(f"twin used: {tw.lines_used} lines + {tw.calls} calls")
    open(OUT + "log.txt", "w").write("\n".join(lines) + "\n")
    return 0 if mr["PASS"] else 2


if __name__ == "__main__":
    sys.exit(main())
