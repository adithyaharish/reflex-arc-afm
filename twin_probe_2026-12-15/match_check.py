"""
match_check.py -- step 3 of the transfer plan: do the twin and our fitted simulator
behave alike? Same 10 fixed settings on both, same line (repeat-row mode on the
twin; the simulator uses the twin's measured profile).

Compared per setting (median of lines 2-4, observables only), GATED:
    p95 force (nN), amplitude-error rms (nm), share of repulsive pixels
Rule (CHOICE): agree if |a - b| <= max(20 % of the larger, floor); floors 2 nN,
0.01 nm; share repulsive: |a - b| <= 0.10. PASS if at least 27 of 30 agree.
Why not max force and flip count (the first plan): in the self-test the fake twin
did not reliably match ITSELF on them (single-pixel extremes; flips are chaotic
near bistability; 27-29/30 with only the noise changed). They are reported, with
detached pixels (parachuting watch, ../ac_sim_2026-12-14/detach_reflex_2026-12-15/).
Twin cost: 10 settings x 4 lines = 40 lines + 10 engages (~3 min).
"""
from __future__ import annotations

import json

import numpy as np

from ac_mode_sim import Settings

N_PX = 256
# (A0 nm, setpoint, lines/s): nominal, harder, softer, faster, attractive, near-bistable
SETTINGS10 = [(15, 0.80, 1.0), (15, 0.60, 1.0), (15, 0.90, 1.0), (10, 0.80, 2.0), (20, 0.70, 0.5),
              (5, 0.95, 1.0), (5, 0.90, 2.0), (25, 0.50, 1.0), (15, 0.80, 3.0), (8, 0.85, 1.0)]
GATED = {"p95_force_nN": (0.20, 2.0), "amp_error_rms_nm": (0.20, 0.01), "frac_repulsive": (0.0, 0.10)}
REPORTED = ("max_force_nN", "regime_flips", "detached_px", "median_force_nN")
PASS_SHARE = 0.9


def ki_for(rate: float, ki_crit: float) -> float:
    return min(20 * 2 * N_PX * rate, 0.4 * ki_crit)      # gain per pixel 20, under 0.4 Ki_crit (CHOICE)


def run_settings(be, ki_crit: float, Kp: float = 0.1, n_lines: int = 4):
    rows = []
    for a0, sp, rate in SETTINGS10:
        s = Settings(A0=a0 * 1e-9, setpoint=sp, Ki=ki_for(rate, ki_crit), Kp=Kp, line_rate=rate)
        be.withdraw()
        be.engage(s)
        obs = [be.scan_line(s)["obs"] for _ in range(n_lines)][1:]
        m = {k: float(np.median([o[k] for o in obs])) for k in obs[0]}
        m.update(A0_nm=a0, setpoint=sp, line_rate=rate, Ki=s.Ki)
        rows.append(m)
    return rows


def compare(twin_rows, sim_rows):
    table, n_ok, n = [], 0, 0
    for t, s in zip(twin_rows, sim_rows):
        row = {"setting": f"A0 {t['A0_nm']:g} nm, sp {t['setpoint']:.2f}, {t['line_rate']:g} lines/s"}
        for k, (rel, floor) in GATED.items():
            a, b = t[k], s[k]
            ok = abs(a - b) <= max(rel * max(abs(a), abs(b)), floor)
            row[k] = (a, b, ok)
            n_ok += ok
            n += 1
        for k in REPORTED:
            row[k] = (t[k], s[k])
        table.append(row)
    return {"rows": table, "agree": n_ok, "total": n, "PASS": n_ok >= PASS_SHARE * n}


def print_report(rep, title, log=print):
    log(f"\n{title}: {rep['agree']}/{rep['total']} agree -> {'PASS' if rep['PASS'] else 'FAIL'}")
    log(f"  {'setting':34s} {'p95 F twin/sim (nN)':>21s} {'amp err twin/sim (nm)':>23s} {'repulsive twin/sim':>20s} "
        f"| {'max F':>13s} {'flips':>9s} {'detached':>9s}")
    for r in rep["rows"]:
        f, e, fr = r["p95_force_nN"], r["amp_error_rms_nm"], r["frac_repulsive"]
        mk = lambda x: " " if x[2] else "x"
        mf, fl, dt = r["max_force_nN"], r["regime_flips"], r["detached_px"]
        log(f"  {r['setting']:34s} {f[0]:8.1f} /{f[1]:7.1f} {mk(f)}   {e[0]:9.3f} /{e[1]:7.3f} {mk(e)}   "
            f"{fr[0]:8.2f} /{fr[1]:5.2f} {mk(fr)}  | {mf[0]:6.1f}/{mf[1]:6.1f} {fl[0]:4.0f}/{fl[1]:4.0f} {dt[0]:4.0f}/{dt[1]:3.0f}")


def match_check(twin_be, sim_be, ki_crit: float, log=print, title="match check"):
    tw = run_settings(twin_be, ki_crit)
    sm = run_settings(sim_be, ki_crit)
    rep = compare(tw, sm)
    print_report(rep, title, log=log)
    return rep
