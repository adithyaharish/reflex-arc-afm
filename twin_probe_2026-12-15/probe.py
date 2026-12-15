"""
probe.py -- day-1 probes of the digital twin (step 1 of the transfer plan).

Runs on any Backend (backends.py). About 56 lines plus ~25 calls on the twin
(~4 min of server time at ~4 s per line, plus the calls). Everything is saved to one JSON file.

  1. tune                -> f0, Q (spring constant from info() if the twin states it)
  2. gain units          -> our Ki (1/s) per native I-gain unit, from the loop's
                            relaxation after a setpoint step (fit_relaxation_rate)
  3. critical I gain     -> raise the gain until the ringing metric jumps
                            (operator rule "raise the gain until it oscillates")
  4. reference line      -> slow, gentle scan: the line's topography (for the fit)
  5. noise               -> ringing metric and amplitude-error size at a safe gain
  6. setpoint sweep      -> force, regime, flips vs setpoint (A0 15 nm) + attractive pair
  7. approach curves     -> where the tip jumps from attractive to repulsive, at ten
                            free amplitudes 2-20 nm (1 nm steps from 4 to 10 nm),
                            bracketing the critical amplitude
                            (bistability; Garcia & San Paulo 2000; Santos et al. 2012)

All settings are in OUR units after step 2 (OursUnits wrapper).
Thresholds marked CHOICE are ours, not from a paper.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np

from backends import SimBackend, OursUnits, SERVER_S_PER_LINE
from ac_mode_sim import SimConfig, Settings, Probe, fit_relaxation_rate

N_PX = 256


def _dt_px(s: Settings, n_px: int = N_PX) -> float:
    return 1.0 / (s.line_rate * 2 * n_px)


# ----------------------------------------------------------------------------
# 2. gain units
# ----------------------------------------------------------------------------
def relaxation_rate(be, s: Settings, sp_hi=0.85, sp_lo=0.75):
    """Setpoint step between lines on the same row. Delta = (line after the step)
    - (steady line at the new setpoint) removes the topography and the offset,
    leaving the loop's own transient. Returns (rate 1/s or nan, delta_nm)."""
    hi, lo = replace(s, setpoint=sp_hi), replace(s, setpoint=sp_lo)
    be.withdraw()
    be.engage(hi)
    be.scan_line(hi)
    step = be.scan_line(lo)["height_trace_nm"]
    steady = be.scan_line(lo)["height_trace_nm"]
    d = np.asarray(step) - np.asarray(steady)
    return fit_relaxation_rate(d, _dt_px(s), 0), d


def sim_rate_per_ki(f0, Q, k, s: Settings, ki_ours: float) -> float:
    """The same protocol on our simulator (flat sample, native = our units):
    loop rate per unit Ki. About 1.0 in this simulator (dA/dz ~ 1)."""
    cfg = SimConfig(probe=Probe(f0=f0, Q=Q, k=k), n_steps=0, rough_rms=0.0, domain_frac=0.0)
    sb = SimBackend(cfg, seed=0, repeat_row=0)
    r, _ = relaxation_rate(sb, replace(s, Ki=ki_ours))
    return r / ki_ours


def measure_gain_units(be, s: Settings, ki_native_guess: float, f0, Q, k, log=print):
    """Find a native gain whose relaxation time constant is 8-40 pixels, measure its rate,
    convert with the simulator's rate per Ki. Checks linearity at 2x the gain.
    Returns dict with factor = our Ki per native unit."""
    ki = ki_native_guess
    dt = _dt_px(s)
    for attempt in range(5):
        r, d = relaxation_rate(be, replace(s, Ki=ki))
        span_px = (1.0 / r) / dt if np.isfinite(r) and r > 0 else float("nan")
        # 2026-12-15: if the transient is already over at the first pixel, the fit sees
        # only noise (found on the API path); expected start = setpoint step x A0
        d0, d_exp = abs(float(np.asarray(d)[0])), 0.1 * s.A0 * 1e9
        log(f"  gain units: native Ki {ki:.4g} -> rate {r:.4g} /s (time constant {span_px:.1f} px, "
            f"start {d0:.2f} of ~{d_exp:.2f} nm)")
        if d0 < 0.25 * d_exp:                      # settled before the first pixel: too fast
            ki /= 3
        elif not np.isfinite(r) or span_px > 40:   # too slow (or no fit): more gain   (CHOICE: 8-40 px)
            ki *= 3
        elif span_px < 8:                          # too fast to resolve well: less gain
            ki /= 3
        else:
            break
    r2, _ = relaxation_rate(be, replace(s, Ki=2 * ki))
    lin = r2 / r if r > 0 else float("nan")
    log(f"  linearity: 2x gain -> rate x{lin:.2f} (want ~2)")
    c = sim_rate_per_ki(f0, Q, k, s, ki_ours=r)    # simulator at a Ki giving a similar rate
    factor = (r / c) / ki
    log(f"  simulator rate per Ki c = {c:.3f}; our Ki per native unit = {factor:.4g}")
    return {"ki_native_used": ki, "rate_per_s": r, "linearity_2x": lin, "c_sim": c, "factor": factor}


# ----------------------------------------------------------------------------
# 3. critical gain (backend-agnostic; same procedure on twin and simulator)
# ----------------------------------------------------------------------------
def find_critical_gain(be, s: Settings, ki_start: float = 2000.0, ki_max: float = 2e6,
                       jump: float = 10.0, floor_nm: float = 0.01, n_bisect: int = 2,
                       log=None):
    """Doubling then n_bisect log-bisections. Each test: (re-)engage if the last test
    was unstable, scan 2 lines, take the ringing metric of the 2nd. Unstable when
    ringing > max(jump x lowest stable value seen, floor_nm) (same rule as
    ac_mode_sim.critical_gain). Returns Ki_crit (first unstable gain, our
    resolution ~2^(1/2^n_bisect)), or inf."""
    state = {"unstable": True, "low": float("inf"), "tests": []}

    def test(ki):
        s2 = replace(s, Ki=ki)
        if state["unstable"]:
            be.withdraw()
            be.engage(s2)
        be.scan_line(s2)
        r = be.scan_line(s2)["obs"]["ringing_nm"]
        bad = r > max(jump * state["low"], floor_nm)
        if not bad:
            state["low"] = min(state["low"], r)
        state["unstable"] = bad
        state["tests"].append((ki, r, bad))
        if log:
            log(f"    Ki {ki:9.0f}  ringing {r:.4f} nm  {'UNSTABLE' if bad else 'ok'}")
        return bad

    ki = ki_start
    if test(ki):
        return {"Ki_crit": ki, "note": "unstable at the start gain; lower ki_start", "tests": state["tests"]}
    lo = ki
    while True:
        ki *= 2
        if ki > ki_max:
            return {"Ki_crit": float("inf"), "tests": state["tests"]}
        if test(ki):
            hi = ki
            break
        lo = ki
    for _ in range(n_bisect):
        mid = math.sqrt(lo * hi)
        if test(mid):
            hi = mid
        else:
            lo = mid
    return {"Ki_crit": hi, "Ki_last_stable": lo, "tests": state["tests"]}


# ----------------------------------------------------------------------------
# 4-7
# ----------------------------------------------------------------------------
def reference_line(be, s: Settings, n_lines: int = 2):
    be.withdraw()
    be.engage(s)
    out = None
    for _ in range(n_lines):
        out = be.scan_line(s)
    h = np.asarray(out["height_trace_nm"], float)
    return {"profile_nm": (h - np.median(h)).tolist(), "obs": out["obs"]}


def noise_probe(be, s: Settings, n_lines: int = 3):
    be.withdraw()
    be.engage(s)
    obs = [be.scan_line(s)["obs"] for _ in range(n_lines)][1:]
    return {"ringing_nm": float(np.median([o["ringing_nm"] for o in obs])),
            "amp_error_rms_nm": float(np.median([o["amp_error_rms_nm"] for o in obs]))}


def setting_lines(be, s: Settings, n_lines: int = 2):
    """Engage, scan n_lines, return the median of the observable metrics of all
    but the first line (the first absorbs the engage transient)."""
    be.withdraw()
    be.engage(s)
    obs = [be.scan_line(s)["obs"] for _ in range(n_lines)]
    obs = obs[1:] if len(obs) > 1 else obs
    return {k: float(np.median([o[k] for o in obs])) for k in obs[0]}


def flip_points(curve: dict) -> dict:
    """A/A0 where the phase first goes repulsive (< 90 deg) on approach, and where
    it goes back to attractive on retract. Different values = hysteresis
    (bistable zone). NaN = no flip within the curve."""
    A0 = curve["A0_nm"]
    pa, aa = np.asarray(curve["phase_app_deg"]), np.asarray(curve["amp_app_nm"])
    pr, ar = np.asarray(curve["phase_ret_deg"]), np.asarray(curve["amp_ret_nm"])
    ia = np.flatnonzero(pa < 90.0)
    app = float(aa[ia[0]] / A0) if ia.size else float("nan")
    # retract runs from close to far: last repulsive point before it stays attractive
    ir = np.flatnonzero(pr < 90.0)
    ret = float(ar[ir[-1]] / A0) if ir.size else float("nan")
    return {"A0_nm": A0, "flip_app_ratio": app, "flip_ret_ratio": ret}


# ----------------------------------------------------------------------------
# All probes
# ----------------------------------------------------------------------------
def run_probes(be_native, ki_native_guess: float, A0=15e-9, rate=1.0, Kp=0.1,
               approach_A0s=(2e-9, 4e-9, 5e-9, 6e-9, 7e-9, 8e-9, 9e-9, 10e-9, 12e-9, 20e-9), path: str | None = None, log=print):
    res = {"backend": getattr(be_native, "name", "?")}
    res["info"] = info = be_native.info()
    log("1. tune")
    t = be_native.tune()
    res["tune"] = {"f0_Hz": t["f0_Hz"], "Q": t["Q"]}
    k = info.get("k_N_per_m", 26.0)
    log(f"   f0 {t['f0_Hz']/1e3:.2f} kHz, Q {t['Q']:.0f}, k {k} N/m {'(stated)' if 'k_N_per_m' in info else '(DEFAULT, not stated)'}")

    s0 = Settings(A0=A0, setpoint=0.8, Ki=ki_native_guess, Kp=Kp, line_rate=rate)
    log("2. gain units (setpoint step 0.85 -> 0.75)")
    gu = measure_gain_units(be_native, s0, ki_native_guess, t["f0_Hz"], t["Q"], k, log=log)
    res["gain_units"] = gu
    be = OursUnits(be_native, gu["factor"])

    log("3. critical I gain (our units)")
    s_ours = replace(s0, Ki=2000.0)
    cg = find_critical_gain(be, s_ours, ki_start=2000.0, log=log)
    res["critical_gain"] = {"Ki_crit": cg["Ki_crit"], "Ki_last_stable": cg.get("Ki_last_stable"),
                            "settings": {"A0_nm": A0 * 1e9, "setpoint": 0.8, "line_rate": rate, "Kp": Kp},
                            "tests": cg["tests"]}
    kc = cg["Ki_crit"]
    log(f"   Ki_crit ~ {kc:.0f} /s (our units)")
    ki_safe = min(20 * 2 * N_PX * rate, 0.4 * kc)          # CHOICE: gain per pixel 20, under 0.4 Ki_crit

    log("4. reference line (0.25 lines/s, gentle)")
    s_ref = Settings(A0=A0, setpoint=0.85, Ki=min(20 * 2 * N_PX * 0.25, 0.4 * kc), Kp=Kp, line_rate=0.25)
    res["reference"] = reference_line(be, s_ref)
    res["reference"]["settings"] = {"A0_nm": A0 * 1e9, "setpoint": 0.85, "Ki": s_ref.Ki, "line_rate": 0.25, "Kp": Kp}

    log("5. noise")
    s_n = replace(s0, Ki=ki_safe)
    res["noise"] = noise_probe(be, s_n)
    res["noise"]["settings"] = {"A0_nm": A0 * 1e9, "setpoint": 0.8, "Ki": ki_safe, "line_rate": rate, "Kp": Kp}
    log(f"   ringing {res['noise']['ringing_nm']:.4f} nm, amp-error rms {res['noise']['amp_error_rms_nm']:.4f} nm")

    log("6. setpoint sweep")
    sweep = []
    # A0 15 nm across setpoints, plus points near the critical amplitude (attractive /
    # bistable side), where the self-test showed the regime is hardest to match
    for a0, sp in [(A0, x) for x in (0.95, 0.9, 0.8, 0.7, 0.6, 0.5)] + [(5e-9, 0.95), (5e-9, 0.9), (7e-9, 0.9), (10e-9, 0.8)]:
        s = Settings(A0=a0, setpoint=sp, Ki=ki_safe, Kp=Kp, line_rate=rate)
        m = setting_lines(be, s, n_lines=3)
        m.update(A0_nm=a0 * 1e9, setpoint=sp, line_rate=rate, Ki=ki_safe, Kp=Kp)
        sweep.append(m)
        log(f"   A0 {a0*1e9:4.1f} sp {sp:.2f}: max F {m['max_force_nN']:6.1f} nN  repulsive {m['frac_repulsive']:.2f}  flips {m['regime_flips']:.0f}")
    res["setpoint_sweep"] = sweep

    log("7. approach curves")
    res["approach"] = []
    for a0 in approach_A0s:
        c = be.approach_curve(Settings(A0=a0, setpoint=0.8, Ki=ki_safe, Kp=Kp, line_rate=rate))
        fp = flip_points(c)
        res["approach"].append(fp)
        log(f"   A0 {a0*1e9:4.1f} nm: flips repulsive at A/A0 {fp['flip_app_ratio']:.3f} (approach), "
            f"back at {fp['flip_ret_ratio']:.3f} (retract)")

    res["budget"] = {"lines": be_native.lines_used, "calls": be_native.calls,
                     "server_min_est": be_native.lines_used * SERVER_S_PER_LINE / 60}
    log(f"budget: {be_native.lines_used} lines + {be_native.calls} calls ~ {res['budget']['server_min_est']:.1f} min server time")
    if path:
        with open(path, "w") as f:
            json.dump(res, f, indent=1, default=float)
    return res
