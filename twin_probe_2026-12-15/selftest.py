"""
selftest.py -- the whole day-1 pipeline on a FAKE TWIN (our simulator with hidden
parameters), before we have twin access:

    probe (step 1) -> fit (step 2) -> match check (step 3), default vs fitted

The fake twin differs from our defaults in fitted parameters (f0, Q, k, R, loop
delay, noise, gain units) AND in parameters we do not fit (Hamaker constant,
Z-actuator Q, detector cycles), so the check is not trivially passed.
Limit: the fake twin has our simulator's physics; the real twin will differ in
ways no parameter fit can fix. Passing here shows the pipeline works, not that
our simulator matches the twin.

Run:  python selftest.py      (about 2-4 min on one core)
"""
from __future__ import annotations
import os as _os; _CODE_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # folder that holds the ac_* folders

import json
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, _CODE_ROOT + "/twin_probe_2026-12-15")
from backends import SimBackend, OursUnits                       # noqa: E402
from probe import run_probes                                      # noqa: E402
from fit import fit_config, config_to_dict, random_config_centred  # noqa: E402
from match_check import match_check                               # noqa: E402
from ac_mode_sim import SimConfig, Probe, Loop, Material          # noqa: E402

OUT = _CODE_ROOT + "/twin_probe_2026-12-15/selftest_output/"
HIDDEN = dict(f0=271e3, Q=390.0, k=32.0, R=14e-9, fz=3.2e3, Qz=15.0, det_cycles=8.0,
              amp_noise=0.035e-9, H=8.0e-20, gain_scale=0.4)


def fake_twin():
    h = HIDDEN
    cfg = SimConfig(probe=Probe(f0=h["f0"], Q=h["Q"], k=h["k"], R=h["R"]),
                    materials=(Material("SiO2-like", 70e9, 0.3, h["H"], 0.0),
                               Material("polymer-like", 1.2e9, 0.3, 7.1e-20, 5.0)),
                    loop=Loop(fz=h["fz"], Qz=h["Qz"], det_cycles=h["det_cycles"]),
                    amp_noise=h["amp_noise"], n_steps=2, step_height=5e-9, rough_rms=0.3e-9,
                    domain_frac=0.0)
    tw = SimBackend(cfg, seed=7, native_gain_scale=h["gain_scale"])
    tw.name = "fake twin"
    hmap = tw.sim.h
    tw.repeat_row = int(np.argmax(np.abs(np.diff(hmap, axis=1)).max(axis=1)))   # a row with a step
    return tw


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    log_lines = []
    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log_lines.append(s)
    t0 = time.time()
    tw = fake_twin()
    log(f"FAKE TWIN hidden values: {HIDDEN}; repeat row {tw.repeat_row}")
    log("\n=== STEP 1: probes (twin budget counted) ===")
    pr = run_probes(tw, ki_native_guess=300.0, path=OUT + "probe_results.json", log=log)
    budget = dict(pr["budget"])
    log("\n=== STEP 2: fit ===")
    cfg_fit, rep = fit_config(pr, log=log)
    json.dump({"config": config_to_dict(cfg_fit), "report": rep, "profile_nm": rep["profile_nm"]},
              open(OUT + "fitted_config.json", "w"), indent=1, default=float)
    h = HIDDEN
    log("\nRecovered vs hidden:")
    rows = [("f0 (kHz)", rep["f0_kHz"], h["f0"] / 1e3), ("Q", rep["Q"], h["Q"]), ("k (N/m)", rep["k"], h["k"]),
            ("gain units (ours per native)", rep["gain_factor_ours_per_native"], h["gain_scale"]),
            ("R_eff (nm) [true R; H differs]", rep["R_eff_nm"], h["R"] * 1e9),
            ("Hamaker H (1e-20 J)", rep.get("H_J", 6.4e-20) * 1e20, h["H"] * 1e20),
            ("detector cycles", rep.get("det_cycles", 5.0), h["det_cycles"]),
            ("Z resonance fz (kHz) [lumped delay]", rep["fz_kHz"], h["fz"] / 1e3),
            ("amp noise (nm)", rep["amp_noise_nm"], h["amp_noise"] * 1e9)]
    for name, got, true in rows:
        log(f"  {name:38s} fitted {got:9.4g}   hidden {true:9.4g}   ratio {got/true:5.2f}")

    log("\n=== STEP 3: match check (same 10 settings, same line) ===")
    kc = pr["critical_gain"]["Ki_crit"]
    twin_ours = OursUnits(tw, pr["gain_units"]["factor"])
    lines_before = tw.lines_used
    prof = np.asarray(rep["profile_nm"])
    default_cfg = replace(SimConfig(), materials=(SimConfig().materials[0],), domain_frac=0.0)
    sim_default = SimBackend(default_cfg, seed=0, repeat_row=0); sim_default.set_profile(prof)
    rep_def = match_check(twin_ours, sim_default, kc, log=log, title="DEFAULT simulator vs fake twin")
    budget["match_lines"] = tw.lines_used - lines_before
    sim_fit = SimBackend(cfg_fit, seed=0, repeat_row=0); sim_fit.set_profile(prof)
    rep_fit = match_check(twin_ours, sim_fit, kc, log=log, title="FITTED simulator vs fake twin")

    log("\nCentred randomisation, 3 draws:")
    rng = np.random.default_rng(0)
    for _ in range(3):
        c = random_config_centred(rng, cfg_fit)
        log(f"  f0 {c.probe.f0/1e3:7.2f} kHz  Q {c.probe.Q:5.0f}  k {c.probe.k:5.1f}  R {c.probe.R*1e9:5.1f} nm  "
            f"fz {c.loop.fz/1e3:5.2f} kHz  noise {c.amp_noise*1e9:.4f} nm  step {c.step_height*1e9:4.1f} nm")

    log(f"\nTwin budget used: probes {budget['lines']} lines + {budget['calls']} calls; match check "
        f"{budget['match_lines']} lines x 2 runs here (1 run on the real twin)")
    ok = (not rep_def["PASS"]) and rep_fit["PASS"]
    log(f"\nSELFTEST {'PASS' if ok else 'FAIL'}: default {rep_def['agree']}/{rep_def['total']} "
        f"({'pass' if rep_def['PASS'] else 'fail'}), fitted {rep_fit['agree']}/{rep_fit['total']} "
        f"({'pass' if rep_fit['PASS'] else 'fail'}); {time.time()-t0:.0f} s")
    open(OUT + "selftest_log.txt", "w").write("\n".join(log_lines) + "\n")
    json.dump({"default": rep_def, "fitted": rep_fit}, open(OUT + "match_reports.json", "w"), indent=1, default=float)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
