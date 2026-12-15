"""Follow-up: higher thresholds (u 0.5, 0.7) with small boosts, same cases as boost_test.py."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14/detach_reflex_2026-12-15")
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
import json, numpy as np
from boost_test_lib import step_case, random_case, crit
res = {"A": [], "B": [], "C": []}
combos = ((0, 0.5), (1, 0.5), (3, 0.5), (1, 0.7), (3, 0.7), (10, 0.7))
print("PART A")
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for step in (5e-9, 10e-9):
        for rate in (1.0, 4.0):
            for b, u in combos:
                r = step_case(A0, sp, step, rate, b, u); r.update(mode=name, step_nm=step*1e9, rate=rate, b=b, u=u); res["A"].append(r)
                print(f"{name:10s} step {step*1e9:3.0f} rate {rate:3.1f} b {b:4.1f} u {u:3.1f} | detached {r['detached_px']:2d}  settle {r['settle_px']:3d}  "
                      f"max h err {r['max_h_err_nm']:5.2f} nm  landing F {r['landing_F_nN']:6.1f}  up-step F {r['upstep_F_nN']:6.1f}")
print("PART B")
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for b, u in ((1, 0.5), (3, 0.5), (3, 0.7)):
        kc = crit(A0, sp, b, u); res["B"].append(dict(mode=name, b=b, u=u, Ki_crit=kc))
        print(f"{name:10s} b {b} u {u}: Ki_crit {kc:9.0f}")
print("PART C")
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for rate in (1.0, 3.0):
        for b, u in ((0, 0.5), (1, 0.5), (3, 0.5), (1, 0.7), (3, 0.7)):
            r = random_case(A0, sp, rate, b, u); r.update(mode=name, rate=rate, b=b, u=u); res["C"].append(r)
            print(f"{name:10s} rate {rate:3.1f} b {b} u {u} | tracking mean {r['track_mean_abs_nm']:5.3f} nm  maxF median {r['max_force_median_nN']:6.1f} "
                  f"p95 {r['max_force_p95_nN']:7.1f} nN  detached px/line {r['detached_px_per_line']:5.2f}")
json.dump(res, open(_CODE_ROOT + "/ac_sim_2026-12-14/detach_reflex_2026-12-15/boost_test2_out.json", "w"), indent=1)
