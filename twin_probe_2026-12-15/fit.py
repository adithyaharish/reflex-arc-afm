"""
fit.py -- step 2 of the transfer plan: fit our simulator to the twin's probe results,
then centre the training randomisation on the fitted values.

Fitted (in this order):
  f0, Q          <- tune (direct)
  k              <- info() if the twin states it, else the default (flagged)
  sample row     <- the reference line's measured topography (one material)
  R_eff          <- approach-curve flip points (grid + refine). With the default
                    material, so this is an EFFECTIVE tip radius: it also absorbs
                    the Hamaker constant (attraction ~ H R). Not a tip measurement.
  loop delay fz  <- bisection until the simulator's critical gain (same procedure,
                    same settings, same line) matches the twin's
  amp_noise      <- bisection until the simulator's ringing metric at the safe
                    gain matches the twin's
  refine         <- SimOpt-style joint refinement (Chebotar et al. 2019, arXiv 1810.05687):
                    Nelder-Mead on (R, Hamaker H, detector cycles, fz) to match ALL probe
                    data at once (setpoint-sweep force/error/regime, critical gain, flip
                    points). Needed because one number per parameter left the transient
                    forces 20-45 % off in the self-test (detector lag was not identified).
                    Uses only data already collected by probe.py (no extra twin lines).
Not fitted (stay randomised at the default ranges): sample modulus/steps/roughness
(the twin randomises these per test sample, 3.1 card), Qz, detector cycles.

Centred randomisation widths are a CHOICE (SimOpt, Chebotar et al. 2019: overly
wide ranges give conservative policies; refit later from twin runs if needed).
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np

from backends import SimBackend
from probe import find_critical_gain, noise_probe, flip_points, setting_lines
from ac_mode_sim import SimConfig, Settings, Probe, Loop

N_PX = 256


def pixel_deconvolve(profile_nm) -> np.ndarray:
    """Undo pixel averaging of the measured height. In our simulator the tip moves
    continuously and each pixel's height is the average over the pixel, which is
    the kernel [1/8, 3/4, 1/8] on the true heights; a 5 nm step then spreads over
    two pixels and the simulator under-predicts edge forces (self-test: worst
    force 75-85 vs 120 nN at 3 lines/s). Solve the tridiagonal system (ends:
    reflected). ON THE TWIN: use only if its steps also spread over 2 pixels at
    slow scan (check the reference line first); else pass deconvolve=False."""
    m = np.asarray(profile_nm, float)
    n = m.size
    a = np.full(n, 0.125); b = np.full(n, 0.75); c = np.full(n, 0.125)
    b[0] = b[-1] = 0.875                       # reflected ends: h[-1] = h[0]
    cp, dp = np.empty(n), np.empty(n)
    cp[0], dp[0] = c[0] / b[0], m[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den
        dp[i] = (m[i] - a[i] * dp[i - 1]) / den
    h = np.empty(n)
    h[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        h[i] = dp[i] - cp[i] * h[i + 1]
    return h


def _settings(d: dict, Ki: float | None = None) -> Settings:
    return Settings(A0=d["A0_nm"] * 1e-9, setpoint=d["setpoint"], Ki=Ki if Ki is not None else d["Ki"],
                    Kp=d["Kp"], line_rate=d["line_rate"])


def _sim(cfg: SimConfig, profile_nm) -> SimBackend:
    sb = SimBackend(cfg, seed=0, repeat_row=0)
    sb.set_profile(np.asarray(profile_nm))
    return sb


def _flip_cost(cfg: SimConfig, targets: list, profile_nm) -> float:
    sb = _sim(cfg, profile_nm)
    c = 0.0
    for t in targets:
        fp = flip_points(sb.approach_curve(Settings(A0=t["A0_nm"] * 1e-9, setpoint=0.8)))
        for key in ("flip_app_ratio", "flip_ret_ratio"):
            a, b = t[key], fp[key]
            if np.isnan(a) and np.isnan(b):
                continue
            if np.isnan(a) or np.isnan(b):
                c += 0.25                      # CHOICE: a missing flip costs like a 0.5 ratio miss
            else:
                c += (a - b) ** 2
    return c


def fit_radius(cfg: SimConfig, probe_res: dict, profile_nm, log=print):
    targets = probe_res["approach"]
    grid = np.geomspace(3e-9, 40e-9, 12)
    costs = []
    for R in grid:
        c = _flip_cost(replace(cfg, probe=replace(cfg.probe, R=float(R))), targets, profile_nm)
        costs.append(c)
        log(f"    R {R*1e9:5.1f} nm: flip cost {c:.4f}")
    i = int(np.argmin(costs))
    best = float(grid[i])
    # refine between the neighbours (golden-section on log R, 8 steps)
    lo = math.log(grid[max(i - 1, 0)]); hi = math.log(grid[min(i + 1, len(grid) - 1)])
    f = lambda lr: _flip_cost(replace(cfg, probe=replace(cfg.probe, R=math.exp(lr))), targets, profile_nm)
    g = (math.sqrt(5) - 1) / 2
    a, b = lo + (1 - g) * (hi - lo), lo + g * (hi - lo)
    fa, fb = f(a), f(b)
    for _ in range(8):
        if fa <= fb:
            hi, b, fb = b, a, fa
            a = lo + (1 - g) * (hi - lo); fa = f(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo); fb = f(b)
    r_ref = math.exp(a if fa <= fb else b)
    c_ref = min(fa, fb)
    if c_ref <= costs[i]:
        best = r_ref
    return best, {"grid_nm": (grid * 1e9).tolist(), "costs": costs, "best_cost": min(c_ref, costs[i])}


def fit_loop_delay(cfg: SimConfig, probe_res: dict, profile_nm, iters: int = 9, log=print):
    cg = probe_res["critical_gain"]
    target = cg["Ki_crit"]
    st = cg["settings"]
    s = Settings(A0=st["A0_nm"] * 1e-9, setpoint=st["setpoint"], Ki=2000.0, Kp=st["Kp"], line_rate=st["line_rate"])
    lo, hi = math.log(cfg.loop.fz / 30), math.log(cfg.loop.fz * 30)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c2 = replace(cfg, loop=replace(cfg.loop, enabled=True, fz=math.exp(mid)))
        kc = find_critical_gain(_sim(c2, profile_nm), s, ki_start=2000.0)["Ki_crit"]
        log(f"    fz {math.exp(mid)/1e3:7.2f} kHz -> Ki_crit {kc:8.0f} (twin {target:.0f})")
        if kc < target:
            lo = mid          # unstable too early: actuator too slow -> raise fz
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def fit_noise(cfg: SimConfig, probe_res: dict, profile_nm, iters: int = 9, log=print):
    target = probe_res["noise"]["ringing_nm"]
    s = _settings(probe_res["noise"]["settings"])
    lo, hi = math.log(0.002e-9), math.log(0.3e-9)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = noise_probe(_sim(replace(cfg, amp_noise=math.exp(mid)), profile_nm), s)["ringing_nm"]
        if r < target:
            lo = mid
        else:
            hi = mid
    val = math.exp(0.5 * (lo + hi))
    log(f"    amp_noise {val*1e9:.4f} nm (twin ringing {target:.4f} nm)")
    return val


# ----------------------------------------------------------------------------
# Joint refinement (SimOpt-style), Nelder-Mead without scipy
# ----------------------------------------------------------------------------
def nelder_mead(f, x0, step, max_evals=60, log=None):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    evals = n + 1
    while evals < max_evals:
        order = np.argsort(vals); pts = [pts[i] for i in order]; vals = [vals[i] for i in order]
        if log:
            log(f"    eval {evals:3d}: best cost {vals[0]:.3f}")
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1]); fr = f(xr); evals += 1
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1]); fe = f(xe); evals += 1
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc); evals += 1
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0]); vals[i] = f(pts[i]); evals += 1
    i = int(np.argmin(vals))
    return pts[i], vals[i]


BOUNDS = {"R": (3e-9, 40e-9), "H": (2e-20, 2e-19), "det_cycles": (1.0, 40.0), "fz": (300.0, 60e3)}


def _apply(cfg: SimConfig, x) -> SimConfig:
    lo = [math.log(BOUNDS[k][0]) for k in ("R", "H", "det_cycles", "fz")]
    hi = [math.log(BOUNDS[k][1]) for k in ("R", "H", "det_cycles", "fz")]
    R, H, dc, fz = [math.exp(min(max(v, a), b)) for v, a, b in zip(x, lo, hi)]
    m0 = replace(cfg.materials[0], H=H)
    return replace(cfg, probe=replace(cfg.probe, R=R), materials=(m0,) + tuple(cfg.materials[1:]),
                   loop=replace(cfg.loop, enabled=True, det_cycles=dc, fz=fz))


def mismatch(cfg: SimConfig, probe_res: dict, profile_nm, detail: bool = False):
    sb = _sim(cfg, profile_nm)
    terms = {"force": 0.0, "error": 0.0, "regime": 0.0, "ki_crit": 0.0, "flips": 0.0}
    L12 = math.log(1.2)
    for t in probe_res["setpoint_sweep"]:
        st = Settings(A0=t["A0_nm"] * 1e-9, setpoint=t["setpoint"], Ki=t["Ki"], Kp=t["Kp"], line_rate=t["line_rate"])
        m = setting_lines(sb, st, n_lines=3)
        terms["force"] += (math.log((m["p95_force_nN"] + 2) / (t["p95_force_nN"] + 2)) / L12) ** 2
        terms["error"] += (math.log((m["amp_error_rms_nm"] + 0.01) / (t["amp_error_rms_nm"] + 0.01)) / L12) ** 2
        terms["regime"] += ((m["frac_repulsive"] - t["frac_repulsive"]) / 0.1) ** 2
    cg = probe_res["critical_gain"]; stc = cg["settings"]
    s = Settings(A0=stc["A0_nm"] * 1e-9, setpoint=stc["setpoint"], Ki=2000.0, Kp=stc["Kp"], line_rate=stc["line_rate"])
    kc = find_critical_gain(sb, s, ki_start=2000.0, n_bisect=4)["Ki_crit"]
    terms["ki_crit"] = 3 * (math.log(kc / cg["Ki_crit"]) / L12) ** 2 if np.isfinite(kc) else 100.0
    for tg in probe_res["approach"]:
        fp = flip_points(sb.approach_curve(Settings(A0=tg["A0_nm"] * 1e-9, setpoint=0.8)))
        for key in ("flip_app_ratio", "flip_ret_ratio"):
            a, b = tg[key], fp[key]
            if np.isnan(a) and np.isnan(b):
                continue
            terms["flips"] += 25.0 if (np.isnan(a) or np.isnan(b)) else ((a - b) / 0.05) ** 2
    n = len(probe_res["setpoint_sweep"])
    total = (terms["force"] + terms["error"] + terms["regime"]) / n + terms["ki_crit"] + terms["flips"] / len(probe_res["approach"])
    return (total, terms) if detail else total


def refine(cfg: SimConfig, probe_res: dict, profile_nm, max_evals: int = 60, log=print):
    x0 = [math.log(cfg.probe.R), math.log(cfg.materials[0].H), math.log(cfg.loop.det_cycles), math.log(cfg.loop.fz)]
    c0, t0 = mismatch(cfg, probe_res, profile_nm, detail=True)
    log(f"    start cost {c0:.3f}  {({k: round(v, 2) for k, v in t0.items()})}")
    x, c = nelder_mead(lambda x: mismatch(_apply(cfg, x), probe_res, profile_nm), x0,
                       [math.log(1.5)] * 4, max_evals=max_evals, log=log)
    out = _apply(cfg, x)
    c1, t1 = mismatch(out, probe_res, profile_nm, detail=True)
    log(f"    end cost {c1:.3f}  {({k: round(v, 2) for k, v in t1.items()})}")
    return out, {"start_cost": c0, "end_cost": c1, "start_terms": t0, "end_terms": t1}


def fit_config(probe_res: dict, base: SimConfig | None = None, refine_evals: int = 80,
               deconvolve: bool = True, log=print):
    base = base or SimConfig()
    rep = {}
    t = probe_res["tune"]
    k_stated = "k_N_per_m" in probe_res["info"]
    k = probe_res["info"].get("k_N_per_m", base.probe.k)
    cfg = replace(base, probe=replace(base.probe, f0=t["f0_Hz"], Q=t["Q"], k=k),
                  materials=(base.materials[0],), domain_frac=0.0)
    rep["f0_kHz"], rep["Q"], rep["k"] = t["f0_Hz"] / 1e3, t["Q"], k
    rep["k_source"] = "twin info" if k_stated else "DEFAULT (twin did not state k)"
    prof = probe_res["reference"]["profile_nm"]
    if deconvolve:
        prof = pixel_deconvolve(prof).tolist()
    rep["profile_nm"] = prof
    rep["profile_deconvolved"] = deconvolve
    log("  fit R_eff (approach-curve flips)")
    R, rr = fit_radius(cfg, probe_res, prof, log=log)
    cfg = replace(cfg, probe=replace(cfg.probe, R=R))
    rep["R_eff_nm"], rep["R_fit"] = R * 1e9, rr
    log(f"    R_eff = {R*1e9:.2f} nm")
    log("  fit loop delay (critical gain)")
    fz = fit_loop_delay(cfg, probe_res, prof, log=log)
    cfg = replace(cfg, loop=replace(cfg.loop, enabled=True, fz=fz))
    rep["fz_kHz"] = fz / 1e3
    log("  fit noise")
    nz = fit_noise(cfg, probe_res, prof, log=log)
    cfg = replace(cfg, amp_noise=nz)
    rep["amp_noise_nm"] = nz * 1e9
    if refine_evals:
        log("  joint refinement (R, H, detector cycles, fz)")
        cfg, rr = refine(cfg, probe_res, prof, max_evals=refine_evals, log=log)
        rep["refine"] = rr
        rep["R_eff_nm"], rep["H_J"] = cfg.probe.R * 1e9, cfg.materials[0].H
        rep["det_cycles"], rep["fz_kHz"] = cfg.loop.det_cycles, cfg.loop.fz / 1e3
        log("  re-fit noise")
        nz = fit_noise(cfg, probe_res, prof, log=log)
        cfg = replace(cfg, amp_noise=nz)
        rep["amp_noise_nm"] = nz * 1e9
    rep["gain_factor_ours_per_native"] = probe_res["gain_units"]["factor"]
    return cfg, rep


def config_to_dict(cfg: SimConfig) -> dict:
    p, L = cfg.probe, cfg.loop
    return {"probe": {"f0": p.f0, "Q": p.Q, "k": p.k, "R": p.R}, "H": cfg.materials[0].H,
            "loop": {"fz": L.fz, "Qz": L.Qz, "det_cycles": L.det_cycles, "ctrl_period": L.ctrl_period},
            "amp_noise": cfg.amp_noise}


def config_from_dict(d: dict, base: SimConfig | None = None) -> SimConfig:
    base = base or SimConfig()
    m0 = replace(base.materials[0], H=d.get("H", base.materials[0].H))
    return replace(base, probe=replace(base.probe, **d["probe"]), loop=replace(base.loop, **d["loop"]),
                   amp_noise=d["amp_noise"], materials=(m0,), domain_frac=0.0)


# ----------------------------------------------------------------------------
# Centred domain randomisation (replaces ac_mode_sim.random_config for training)
# ----------------------------------------------------------------------------
WIDTHS = {  # CHOICE: +/- fractions around the fitted value (log-uniform for fz)
    "f0": 0.02, "Q": 0.15, "k": 0.15, "R": 0.30, "fz_dex": 0.1, "amp_noise": 0.30,
}


def random_config_centred(rng: np.random.Generator, fit: SimConfig, base_sample: SimConfig | None = None,
                          widths: dict = WIDTHS) -> SimConfig:
    """Instrument parameters near the fitted values; sample parameters (modulus,
    steps, roughness, domains) keep the wide default ranges, because the twin
    randomises the sample per test (3.1 card)."""
    from ac_mode_sim import random_config
    samp = random_config(rng, base_sample or SimConfig())     # sample ranges as before
    u = lambda w: rng.uniform(1 - w, 1 + w)
    p = fit.probe
    probe = replace(p, f0=p.f0 * u(widths["f0"]), Q=p.Q * u(widths["Q"]), k=p.k * u(widths["k"]),
                    R=p.R * u(widths["R"]))
    loop = replace(fit.loop, fz=fit.loop.fz * 10 ** rng.uniform(-widths["fz_dex"], widths["fz_dex"]),
                   Qz=samp.loop.Qz, det_cycles=samp.loop.det_cycles)    # not measured: keep wide
    return replace(samp, probe=probe, loop=loop, amp_noise=fit.amp_noise * u(widths["amp_noise"]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fit the simulator to probe results (probe JSON -> fitted config JSON)")
    ap.add_argument("probe_json")
    ap.add_argument("out_json")
    a = ap.parse_args()
    pr = json.load(open(a.probe_json))
    cfg, rep = fit_config(pr)
    json.dump({"config": config_to_dict(cfg), "report": rep, "profile_nm": rep["profile_nm"]},
              open(a.out_json, "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))
