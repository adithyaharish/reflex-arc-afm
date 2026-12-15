"""Headroom cap: b_eff = min(b, max(0, Ki_crit / (2 Ki) - 1)), Ki_crit = 63 kHz/s (repulsive,
default loop; conservative for attractive). Keeps Ki x (1 + b) under half the critical gain,
the same gain margin 2 as the I-gain range. u = 0.6. Random samples, 8 seeds x 22 lines."""
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # folder that holds the ac_* folders
import sys
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14/detach_reflex_2026-12-15")
sys.path.insert(0, _CODE_ROOT + "/ac_sim_2026-12-14")
import json
from boost_test_lib import random_case, step_case
KC = 63109.0
res = []
for name, A0, sp in (("attractive", 5e-9, 0.95), ("repulsive", 15e-9, 0.8)):
    for rate in (0.5, 1.0, 1.5, 2.0):
        Ki = 20 * 2 * 256 * rate
        cap = max(0.0, KC / (2 * Ki) - 1)
        for b in (0.0, 1.0, 3.0):
            be = min(b, cap)
            r = random_case(A0, sp, rate, be, 0.6)
            st = step_case(A0, sp, 10e-9, rate, be, 0.6)
            r.update(mode=name, rate=rate, b_asked=b, b_eff=round(be, 2), step10_h_err_nm=st["max_h_err_nm"],
                     step10_landing_nN=st["landing_F_nN"], step10_detached=st["detached_px"])
            res.append(r)
            print(f"{name:10s} rate {rate:3.1f} Ki {Ki:6.0f} cap {cap:4.2f} b {b:3.1f}->{be:4.2f} | random: tracking {r['track_mean_abs_nm']:5.3f} nm  "
                  f"maxF median {r['max_force_median_nN']:5.1f} p95 {r['max_force_p95_nN']:6.1f} nN  detached {r['detached_px_per_line']:4.2f} px/line | "
                  f"10 nm step: h err {st['max_h_err_nm']:5.2f} nm  landing {st['landing_F_nN']:6.1f} nN  detached {st['detached_px']}")
json.dump(res, open(_CODE_ROOT + "/ac_sim_2026-12-14/detach_reflex_2026-12-15/boost_test3_out.json", "w"), indent=1)
