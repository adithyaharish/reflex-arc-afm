"""Unit checks of the line-level controller rules (no simulator needed).
Run: python tests/test_controller.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acrl import config as C  # noqa: E402
from acrl.controller import (Instrument, Knobs, ReflexState, apply_action, arbitrate, emergency,  # noqa: E402
                             max_flips_in_window, observation, safe_knobs, RING_MIN_KI_FRAC)

INST = Instrument(ki_crit=60000.0, rate_max=3.7, quiet_ringing_nm=0.002)


def last_line(**kw):
    d = {"max_f": 10.0, "p95_f": 8.0, "median_f": 5.0, "share_over": 0.0, "amp_err_rms": 0.05, "tr_rms": 0.05,
         "mean_phase": 70.0, "share_rep": 1.0, "flips": 0, "max_flips_10": 0, "steepest": 1.0, "rough": 0.1,
         "ringing": 0.003, "detached_px": 0, "rate_eff": 1.0, "sp_eff": 0.8, "A0_eff": 15.0, "ki_eff": 10240.0,
         "kp_eff": 0.1, "limit": 40.0}
    d.update(kw)
    return d


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    assert cond, name


def main():
    k0 = Knobs.start(INST)
    check("start knobs = START (trigger clipped to trigger_hi)",
          k0.setpoint == 0.8 and k0.A0_nm == 15 and k0.rate == 1 and abs(k0.ki - 10240) < 1e-9
          and k0.trigger == min(0.8, INST.trigger_hi))
    k = apply_action(k0, np.zeros(13), INST)
    check("action 0 keeps knobs and sets start strengths",
          k.setpoint == k0.setpoint and k.rate == k0.rate and all(k.st[n] == C.STRENGTHS[n][1] for n in C.STRENGTHS))
    k = apply_action(k0, np.ones(13), INST)
    check("action +1: steps and high strengths",
          abs(k.setpoint - 0.82) < 1e-9 and abs(k.rate - 1.25) < 1e-9 and abs(k.ki - 10240 * 1.5) < 1e-6
          and k.kp == 0.30 and all(k.st[n] == C.STRENGTHS[n][2] for n in C.STRENGTHS))
    big = Knobs(0.95, 30, 3.7, 1e9, 0.3, 1.0)
    big.clip(INST)
    check("clip: Ki <= Ki_crit/2, trigger <= trigger_hi", big.ki == 30000 and big.trigger == INST.trigger_hi)

    # force reflex
    st = ReflexState()
    _, eff, f = arbitrate(k0, last_line(max_f=35.0), 2, 40.0, INST, st)
    trig = k0.trigger * 40
    check("force fires above trigger", f["force"] == 1 and st.force_on)
    check("force: speed x min(s, (trig/F)^1.2), setpoint + d",
          abs(eff.rate - min(0.5, (trig / 35.0) ** 1.2)) < 1e-9 and abs(eff.setpoint - 0.85) < 1e-9)
    _, eff2, f2 = arbitrate(k0, last_line(max_f=0.95 * trig), 2, 40.0, INST, st)
    check("force hysteresis: still on at 0.95 x trigger", f2["force"] == 1)
    _, _, f3 = arbitrate(k0, last_line(max_f=0.8 * trig), 2, 40.0, INST, st)
    check("force releases below 0.9 x trigger", f3["force"] == 0 and not st.force_on)

    # ringing reflex
    kr, _, f = arbitrate(k0, last_line(ringing=0.1, ki_eff=0.3 * INST.ki_crit), 2, 40.0, INST, ReflexState())
    check("ringing fires at high gain and cuts Ki x c", f["ringing"] == 1 and abs(kr.ki - 0.5 * k0.ki) < 1e-6)
    _, _, f = arbitrate(k0, last_line(ringing=0.1, ki_eff=0.1 * INST.ki_crit), 2, 40.0, INST, ReflexState())
    check(f"ringing ignored below Ki_crit x {RING_MIN_KI_FRAC} (poor tracking, not ringing)", f["ringing"] == 0)

    # regime reflex
    kg, _, f = arbitrate(k0, last_line(max_flips_10=4), 2, 40.0, INST, ReflexState())
    check("regime task 2: towards repulsive (A0 +1 nm, setpoint -0.01 at m=0.5,k=1)",
          f["regime"] == 1 and abs(kg.A0_nm - 16.0) < 1e-9 and abs(kg.setpoint - 0.79) < 1e-9)
    kg, _, f = arbitrate(k0, last_line(max_flips_10=4), 3, 40.0, INST, ReflexState())
    check("regime task 3: towards attractive", abs(kg.A0_nm - 14.0) < 1e-9 and abs(kg.setpoint - 0.81) < 1e-9)
    _, _, f = arbitrate(k0, last_line(max_flips_10=4, max_f=39.0), 2, 40.0, INST, ReflexState())
    check("force priority: no repulsive regime move on a force line", f["force"] == 1 and f["regime"] == 0)
    _, _, f = arbitrate(k0, last_line(max_flips_10=4, max_f=39.0), 3, 40.0, INST, ReflexState())
    check("force line still allows an attractive regime move", f["force"] == 1 and f["regime"] == 1)

    # detachment reflex
    _, eff, f = arbitrate(k0, last_line(detached_px=5), 3, 40.0, INST, ReflexState())
    check("detach: setpoint - 0.01 b", f["detach"] == 1 and abs(eff.setpoint - 0.79) < 1e-9)
    _, eff, f = arbitrate(k0, last_line(detached_px=5, max_f=39.0), 3, 40.0, INST, ReflexState())
    check("detach off while the force reflex acts", f["detach"] == 0)
    pix = Instrument(ki_crit=60000.0, rate_max=3.7, quiet_ringing_nm=0.002, pixel_reflex=True)
    _, eff, _ = arbitrate(Knobs.start(pix), last_line(), 3, 40.0, pix, ReflexState())
    check("pixel mode: boost capped by Ki_crit/(2Ki) - 1",
          abs(eff.st["_boost"] - min(1.0, max(0.0, 60000 / (2 * 10240) - 1))) < 1e-9)

    # emergency
    check("emergency at > 1.5 x limit", emergency(last_line(max_f=61.0), False, 40.0)
          and not emergency(last_line(max_f=59.0), False, 40.0) and emergency(last_line(), True, 40.0))
    ks = safe_knobs(k0, INST)
    check("safe knobs: setpoint +0.1, rate x0.5, gain per pixel kept",
          ks.setpoint == 0.9 and ks.rate == 0.5 and abs(ks.ki - 5120) < 1e-9)

    # misc
    rep = np.array([1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1], bool)
    check("flips in a 10-px window", max_flips_in_window(rep) == 4)
    o = observation(last_line(), k0, {"force": 0, "ringing": 0, "regime": 0, "detach": 0}, 40.0, 0.5)
    check("observation has 24 finite entries", o.shape == (24,) and np.all(np.isfinite(o)))

    # reward v2 (Kiru 2026-12-15): worst-pixel barrier + over-limit streak
    from acrl.loop import line_reward
    eff = k0.copy()
    fired = {"force": 0, "ringing": 0, "regime": 0, "detach": 0}

    def rw(peak, streak=0, reward="v2"):
        f = np.full(256, 2.0)
        f[0] = peak
        out = {"fmax_nN": f, "phase_deg": np.full(256, 100.0)}
        return line_reward(1, out, last_line(), eff, fired, False, 10.0, streak=streak, reward=reward)

    r1, p1 = rw(16.0, 1, "v1")
    r2, p2 = rw(16.0, 1, "v2")
    check("v2 barrier at 1.6x limit = 2.5*(0.85/0.25)^2 = 28.9", abs(p2["barrier"] - 28.9) < 1e-9
          and abs((r1 - r2) - 28.9) < 1e-9 and p1["barrier"] == 0.0)
    check("v2 barrier 0 below 0.75x limit, 2.5 at the limit",
          rw(7.0)[1]["barrier"] == 0.0 and abs(rw(10.0)[1]["barrier"] - 2.5) < 1e-9)
    check("v2 barrier capped at 3x limit (202.5)", abs(rw(1e9)[1]["barrier"] - 202.5) < 1e-9)
    check("v2 streak: line n costs n - 1, capped at 20",
          rw(16.0, 1)[1]["streak"] == 0 and rw(16.0, 5)[1]["streak"] == 4 and rw(16.0, 50)[1]["streak"] == 20)
    check("v2 crisis 3.5 only above 2x limit", rw(19.0)[1]["crisis"] == 0.0 and rw(21.0)[1]["crisis"] == 3.5
          and rw(21.0, reward="v1")[1]["crisis"] == 0.0)
    from acrl.env import squash_action
    sq = squash_action(np.array([-50.0, -1.0, 0.0, 1.0, 50.0]))
    check("logistic action: 0 -> 0, bounded, odd", sq[2] == 0.0 and np.all(np.abs(sq) <= 1.0)
          and abs(sq[1] + sq[3]) < 1e-12 and sq[4] > 0.999)
    # twin-fit rules (2026-12-15): tip-speed cap and resonance drive
    big = Instrument(ki_crit=60000.0, rate_max=3.7, quiet_ringing_nm=0.002, scan_size_m=2e-6)
    small = Instrument(ki_crit=60000.0, rate_max=3.7, quiet_ringing_nm=0.002, scan_size_m=200e-9)
    check("tip-speed cap: 2 um -> 6.2 um/s / 4 um = 1.55 lines/s; 200 nm -> lever limit 3.7",
          abs(big.rate_hi - 1.55) < 1e-9 and abs(small.rate_hi - 3.7) < 1e-9 and INST.rate_hi == 3.7)
    kb = apply_action(Knobs.start(big, {"rate": 3.0}), np.ones(13), big)
    check("knobs never exceed the tip-speed cap", kb.rate <= big.rate_hi + 1e-12
          and 2 * 2e-6 * kb.rate <= C.TIP_SPEED_MAX + 1e-15)
    check("drive at resonance (drive_drop 0)", k0.settings().drive_drop == 0.0 and C.DRIVE_T_PERCENT == 0.0)
    print("all controller checks passed")


if __name__ == "__main__":
    main()
