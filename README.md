# Challenge 3.1 code: AC-mode AFM controller (complete copy, 15 Dec 2026, update 4)

> **In this repository (pushed 15 Dec, evening):** the latest code: update 4, the ARC job scripts v2
> (`ac_rl_2026-12-15/tinker/`, `falcon/`), the BO baseline add-on (`bo_baseline_2026-12-15/`) and the
> problems 1-3 twin script (`problems_2026-12-15/p123_scan/run_scan.py`). Trained models and most results
> (`ac_rl_2026-12-15/runs/`, `eval/`, `eval_v4/`, `sensors/`) are **not in git** (see `.gitignore`); they are
> in the zip packages. The three start-settings grids (`ac_rl_2026-12-15/eval_v4/grid_*_v4_grains.json`)
> **are** in git, so training and the twin scripts work from a clone. Quick checks below that read
> `runs/` or `eval/` need the zip.

This is all the code for our Microscopy Hackathon 3 entry (Challenge 3.1), with trained models and results.
Keep the folders **side by side**: each one finds the others by its own location.

**ARC job scripts v2 (15 Dec, evening):** `ac_mode_3.1_tinker_v2.zip` and `ac_mode_3.1_falcon_v2.zip`, aligned with the team repo's ARC scripts: `train_ppo.py --device` (job default `cpu`, `DEVICE=cuda` to use the GPU), a grid job that runs only if a start-settings file is missing (a repo clone has none), and options for a venv and an array throttle. Details at the end of `ac_rl_2026-12-15/tinker/README_tinker.md` (same in `falcon/`).

**New in update 4 (15 Dec, afternoon):** job scripts for **VT ARC**: `ac_rl_2026-12-15/falcon/` (Falcon, guide `README_falcon.md`) and `ac_rl_2026-12-15/tinker/` (TinkerCliffs A100, guide `README_tinker.md`). One command (`bash falcon/submit_falcon.sh ALLOC` or `bash tinker/submit_tinker.sh ALLOC`) trains problems 3, 1 and 2 with **10 seeds each**, then `pick_best_seed.py` picks the best seed per problem on separate validation worlds and reports it on the test worlds. Problem 5 now handles the twin's flat-ended (punch) tips (real twin: 24.7 and 26.2 nm for a true 25 nm). The twin's gain units are measured (ringing starts near gain 45 on AC240, 50 on AC160; `problems_2026-12-15/twin_common.py`).

**Update 3 (15 Dec, after reading the real twin):** every script now uses the organisers' own client (`twin_api_2026-12-15/official/afm_client.py`) and the twin's real setting names and ranges; the simulator's probes and TipCheck now match the twin; start settings under 10 nN exist for problems 1 and 3; problem 5 v3 (the twin's sphere and punch tips, glitch cleaning). **Training is ready to run on your machine**: see "Train on your own machine" in `ac_rl_2026-12-15/README.md`.

**Update 2 (15 Dec, after the official rubric):** simulator v4 (three probes, all six sample types, 200 nm–2 µm frames, tip shape), the twin API layer with an offline fake twin, problem 4 (gain tuning), problem 5 (tip estimate).

## Status per rubric problem (5 points each)

| Problem | What it asks | Status | Where |
|---|---|---|---|
| 1. Height fidelity, MaxForce ≤ 10 nN | Best image under the force cap | Controller ready; safe 10 nN start found on twin-matched worlds; **train locally** (command in `ac_rl_2026-12-15/README.md`) | `ac_rl_2026-12-15/` (task 1) |
| 2. Lowest force, stay repulsive | Least MaxForce while repulsive | Best fixed settings + reflexes win in the simulator | `ac_rl_2026-12-15/` (task 2) |
| 3. Fastest attractive-mode scan ≤ 10 nN | Shortest scan time to a fidelity threshold | **Main focus.** Safe 10 nN start found (before: none); **train locally first** (command in `ac_rl_2026-12-15/README.md`); the threshold is an organiser question | `ac_rl_2026-12-15/` (task 3) |
| 4. Integral gain line by line | Low error and trace–retrace, few lines to settle | **Done**: settles in ~4 lines, as good as a hand-tuned gain | `problems_2026-12-15/p4_gain/` |
| 5. Blind tip estimate | Radius, half-angle, shape | **Main focus. v3, partly working**: sphere tips on TipCheck give the radius (real twin: 30 nm for a true 25 nm, the wider *effective* tip of gentle mode); half-angle limited by the sample; **punch tips now work** (twin: 24.7 and 26.2 nm for a true 25 nm); gratings not solved yet | `problems_2026-12-15/p5_tip/` |

## What is in it

| Folder | What it is | Start with |
|---|---|---|
| `ac_sim_2026-12-14/` | Our AC-mode AFM simulator, now **v4**: probe presets AC240 / AC160 / AC55, sample kinds (flat, sinusoidal, blazed, lamellar, stiff/soft, TipCheck, terraces), rectangular frames, tip dilation (cone or pyramid tip). v4 defaults reproduce v3.1 exactly. Checks in `v4_check_2026-12-15/`; old versions in `old/` | `python ac_mode_sim.py --selftest` |
| `twin_api_2026-12-15/` | The organisers' client (`official/afm_client.py`, from smartafm.com/static) and an offline **fake twin** with the same calls, real setting names and ranges, on our simulator. Every script runs on either with `--fake` | `README.md` |
| `twin_probe_2026-12-15/` | Day-1 twin scripts: probe the twin, fit the simulator to it, match check. `TwinBackend` is now written from the API and tested on the fake | `README.md` |
| `ac_rl_2026-12-15/` | The controller for problems 1–3: rule reflexes (force, ringing, regime, detachment) + emergency stop + PPO tuner, training, evaluation, transfer gate. Trained models in `runs/`, results in `eval/` | `README.md`, then `REPORT.md` (results) |
| `problems_2026-12-15/` | One folder per problem script: `p123_scan/` (problems 1-3 on the twin with the trained tuner or fixed settings + reflexes), `p4_gain/` (done), `p5_tip/` (v4); `twin_common.py` = shared twin steps (connect, tune, amplitude sensitivity, free amplitude, sample) | each folder's `README.md` |
| `bo_baseline_2026-12-15/` | Comparison row: the organisers' reward-driven Bayesian optimisation (Liu et al., ACS Nano 19, 19659, 2025), run next to the trained models; simulator results in `results_2026-12-15/` | `README_BO.md` |
| `requirements.txt` | Package versions used for every result | |

## Install (Python 3.13, CPU is enough)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Quick checks (each under a minute or two)

```bash
cd ac_rl_2026-12-15
python tests/test_controller.py      # 21 rule checks -> "all controller checks passed"
python evaluate.py eval --task 1 --limit 15 --lines 16 --grid eval/grid_t1_L15.json \
    --actor runs/r2_task1_s0/actor.json --rows fixed ppo --procs 4 --out /tmp/smoke.json
cd ../problems_2026-12-15/p4_gain
python run_p4.py --fake --lines 16 --out /tmp/p4.json   # problem 4 on the fake twin: gain per line
```

## The day-1 workflow on the real twin

| Step | Command (see each folder's README for details) | Output |
|---|---|---|
| 1. Set the key | `export AFM_TWIN_KEY=afm_...` (never in a file) | |
| 2. Check names | Done 15 Dec: the code uses the twin's real names. `TwinBackend(...).describe()` in `twin_probe_2026-12-15/backends.py` prints what your key sees | |
| 3. Probe, fit, match check | `cd twin_probe_2026-12-15 && python run_day1.py --twin` | `day1_output/fitted_config.json`, `probe_results.json` |
| 4. Best fixed settings in the fitted simulator | `cd ac_rl_2026-12-15 && python evaluate.py grid --task 1 --limit 15 --centre FITTED.json --out eval/grid.json` | best and best_safe (no pixel over the limit) |
| 5. Retrain the tuner around the fitted values | `python train_ppo.py --task 1 --centre FITTED.json --start-json eval/grid.json --log-std-init -1 --out runs/x` | `runs/x/actor.json` |
| 6. Transfer gate on the twin | `python gate.py --twin --probe ../twin_probe_2026-12-15/day1_output/probe_results.json --spec SPEC.json --out eval/gate_twin.json` | PASS = 0 over-limit lines and a better score than fixed settings; otherwise ship fixed settings + reflexes |
| 7. Problem 4 on the twin | `cd problems_2026-12-15/p4_gain && python run_p4.py` | gain per line, JSON |
| 8. Problem 5 on the twin | `cd problems_2026-12-15/p5_tip && python run_p5.py` (keeps the selected sample; `--profile TipCheck` to choose it) | `p5_result.json` (radius, half-angle, shape) |

Rehearsal of steps 4 to 6 on the fake twin: `bash ac_rl_2026-12-15/runs/rehearsal_fake_twin.sh` (about 10 min on 4 cores; writes `*_rehearsal` files and does not overwrite the reported results).

## Things to know

- **Twin login details:** read them from the environment variable `AFM_TWIN_KEY` at run time (and `AFM_TWIN_URL`, default https://smartafm.com). Never write them into these files: all hackathon code is published, and the rubric says to make a new key if one leaks.
- **Run scripts with `python` or `bash`**, not `./script`, if your folder does not allow running files directly.
- **Fixed decisions (Kiru, 15 Dec):** reward weights are fixed (`acrl/config.py`, including the crash cap of 10 × the limit); start and fixed settings are the grid's *best_safe*; we enter all five problems.
- **Real twin facts used (read 15 Dec through the organisers' assistant, a development aid only):** probe presets (AC240 3.43 N/m, 60.5 kHz, Q 120, tip 25 nm; AC160 26 N/m, 300 kHz, Q 450, 7 nm; AC55 85 N/m, 1.6 MHz, Q 600, 7 nm; 1 V of free amplitude = 54.5 / 39.24 / 13.08 nm), setting names and ranges (gain 0–100, setpoint and drive in volts), Amplitude data in metres, TipCheck shape, and that setpoint, gain, scan rate and drive change between held lines. Most result numbers still come from our simulator and the fake twin.
- **Twin quirk to report to the organisers:** when the setpoint changes within one image (single-image sweep), the per-line feedback error is still computed against the image's first setpoint. Our scripts compute their own error from the Amplitude channel.
- **Still to do:** train problems 3, 1, 2 (10 seeds each on ARC: `ac_rl_2026-12-15/falcon/README_falcon.md` or `tinker/README_tinker.md`); problem 5 for gratings and the gap correction; a run of every script on the real twin with the team's key; a lean submission folder with one entry script per problem.
