# P5 tip estimation — real-twin findings and open problem

> **Correction from the [measured replay](P5_final_phasefix/SIGNAL.md).** This document preserves the original investigation. The positive branch was present in all three saved references with the recorded phase sign. The 0.40 quadrature limit rejected the fits. The continuous grating estimate was 183.50 to 183.88 nm, and the 46.66 nm amplitude excursion occurred at one trace pixel. The original conclusions about missing points, pitch and sustained tracking loss are superseded. The validation command now offers an explicit option to continue image scoring after a failed reference.

**Date:** 2026-12-16
**Twin:** https://smartafm.com (real digital twin, dedicated account)
**Purpose of this document:** hand the open problem to another person/model for brainstorming.

> **Provenance note.** This is a reconstruction written by the assistant that ran the
> experiments, not a verbatim chat transcript. Every number below is copied from files on
> disk (paths given) or from terminal output captured during the session. Where something is
> inference rather than measurement, it is labelled **[inference]**.

---

## 1. Headline

**Zero scored tip-radius results have been obtained from the real twin.** Every real-twin
attempt ended in the estimator declining (`uncertain` / `withhold`), never in a wrong number.

All accuracy figures in `P5_final/RESULTS.md` (12/12 development, 160 benchmark rows) come
from synthetic generators in `checks_data.py`. The estimator fits a continuous model to images
produced by those same idealised generators. The package authors state this limitation
explicitly. It is a self-consistency check, not evidence of real-instrument accuracy.

Two independent blockers were found, both reproducible, neither yet solved:

| Blocker | Route affected | Status |
|---|---|---|
| A. No attractive branch in AC force curves | force spectroscopy | diagnosed, unsolved |
| B. Feedback cannot track grating edges at `gain=10` | image / fold | diagnosed, fix untested |

---

## 2. Packages involved

Four zips were tested in sequence. Only the last two matter for the open problem.

| Package | On disk | Verdict |
|---|---|---|
| `p5_force_spectroscopy.zip` | `/tmp/p5check/p5_force_spectroscopy` | Ran; produced physically impossible numbers on real twin |
| `p5_fold_test.zip` | `ac_mode_3.1_code/p5_fold_test` | Aborted after 3 cases; fold estimates railed at lower bound |
| `P5_final.zip` | `ac_mode_3.1_code/P5_final` | Offline: all pass. Real twin: reference always fails |
| `P5_final_phasefix.zip` | `ac_mode_3.1_code/P5_final_phasefix` | Adds `phase_sign` + `phase-check`. Real twin: still blocked |

In all four, `afm_client.py` is **byte-identical** to the official client
(`md5 f2b1c07d550f29a54f2ed32434695a1f`), verified against a fresh download from
`https://smartafm.com/static/afm_client.py`.

### 2.1 Earlier-package real-twin results (kept as evidence)

**Package 1 — `p5_force_spectroscopy_firstrun/p5_force_results/summary.txt`.**
This is the run that motivated everything else. It is what blocker A looks like with *no* QC:

```
route  group        true          est            err%   n_free  pts  note
curve  AC240_A15    spher   25  punch    16.7    -33.3   5.00    98  CALIBRATION
curve  AC240_A15    spher   10  punch    13.2     31.8   5.00    98
curve  AC240_A15    spher   50  punch    22.5    -54.9   5.00    96
curve  AC240_A15    punch   30  punch   284.6    848.6   4.43   202
curve  AC160_A11    spher   25  punch    15.2    -39.1   5.00    69
curve: blind tips 4, radius median |err| 47.0%, worst 848.6%, shape right 25%, H = 1.42e-18 J
```

Note `n_free = 5.00` (fit railed at its upper bound) on 4 of 5 tips, `H = 1.42e-18 J`
(~100x too large), and a 30 nm punch reported as 284.6 nm. The attractive window in the raw
curve was ~3 points wide. Raw curves in `p5_force_spectroscopy_firstrun/p5_force_results/curves.npz`.

**Package 2 — `p5_fold_test/p5_fold_results/`.** Aborted by the operator after 3 of 6 cases.
Console output before the abort:

```
case 0: sphere R=8.0  th=36 | fold sphere R=1.5  th=16 | oracle sphere R=1.5  (103 s)
case 1: sphere R=6.9  th=22 | fold sphere R=1.5  th=14 | oracle sphere R=8.8  (202 s)
case 2: punch  R=23.1 th=40 | fold sphere R=13.6 th=40 | oracle punch  R=19.8 (321 s)
```

`fold R = 1.5` on cases 0 and 1 is the **fit railing at its 1.5 nm lower bound** — the mirror
image of the n=5 upper-bound railing in package 1. `RESULTS.md` acknowledges this case:
"A 45 nm sphere at 1 µm and 4° previously drove the fold comparison to its 1.5 nm lower bound."
Raw images in `p5_fold_test/p5_fold_results/case0{0,1,2}.npz`.

Because this run was killed mid-flight, the restore block never executed and the account was
left on `lamellar` with a random tip. It was restored manually afterwards from
`p5_fold_test/p5_fold_results/settings_before.json`.

---

## 3. Blocker A — the force-curve route has no attractive branch

### 3.1 What the solver needs

`p5_solver.py` computes the in-phase (conservative) tip force by harmonic balance:

```
u  = fd / f0
F0 = k * A0 * hypot(1 - u^2, u/Q)
C  = k * (1 - u^2) * A - F0 * cos(phi)      # conservative, fitted
S  = F0 * sin(phi) - k * (u/Q) * A          # dissipative, must stay small
```

It then fits `C` against `-K/d^n` with `n=2` (sphere) or `n=3` (punch). It requires
`MIN_POINTS = 15` consecutive points with `C > 0` after the amplitude drops.

### 3.2 What the real twin gives

Three separate acquisitions, all AC240, free amplitude ~15 nm, `trig_ratio=0.3`,
`force_dist=30e-9`, `velocity=2e-7`:

**Run 1 — `t_percent` default (on resonance).**
Source: `P5_final/full_images_live/trial_00/`

```
fd = 60499.997 Hz,  f0 = 60500.174 Hz  ->  u = 0.99999997,  1-u^2 = 6e-8
free phase measured = 90.05 deg
C over the whole approach:  -0.4281 .. -0.3194 nN   (negative everywhere)
attractive branch length: 0 points
```

On resonance `1-u^2 -> 0`, so `C ≈ -F0·cos(phi)`, and the free phase is exactly 90°, where
`cos(phi) = 0`. The projection is numerically singular. **[inference]** this is why
`t_percent=0` is actively harmful here, despite the README calling it a deliberate choice
to "improve the usable distance range".

**Run 2 — detuned, local patch `t_percent = -3`.**
Source: `P5_final/full_images_live_detuned/trial_00/`

```
fd = 60435.896 Hz,  f0 = 60499.913 Hz  ->  u = 0.998942,  1-u^2 = 2.115e-3
free phase measured = 75.73 deg          (detune worked)
C: -0.3338 .. -0.2244 nN                 (still negative everywhere)
attractive branch length: 0 points
```

Detuning fixed the singularity but not the outcome.

**Run 3 — phasefix diagnostics on the Run 2 curve, both sign conventions.**
Reproduce with:

```bash
cd ac_mode_3.1_code/P5_final_phasefix
./.venv/bin/python - <<'EOF'
import numpy as np, json, sys; sys.path.insert(0,".")
from p5_solver import calibrate
from p5_io import lever_only
base="../P5_final/full_images_live_detuned/trial_00"
raw=dict(np.load(base+"/raw.npz")); lv=json.load(open(base+"/lever.json"))
for s in (1,-1):
    try: print(s, "OK", calibrate(raw, lever_only({**lv,"phase_sign":s}), 25.)["H_J"])
    except Exception as e: print(s, "REJECT", e, getattr(e,"diag",{}))
EOF
```

Result:

```
phase_sign = +1 : REJECT  large dissipative component or phase mismatch
phase_sign = -1 : REJECT  only 0 consecutive usable points, need 15
    c_free_median_nN:              8.538e-05     <- baseline ~0
    c_after_onset_median_nN:      -0.2875
    c_after_onset_min_nN:         -0.3743
    negative_fraction_after_onset: 1.0           <- 100% repulsive
```

### 3.3 The sign question is settled

`phase-check --live` was run against the instrument (one `tune(auto=False)` sweep, no drive
change, settings verified unchanged before/after).
Source: `P5_final_phasefix/phase_01/phase_direction.json`

```json
{
  "points_near_resonance": 64,
  "window_hz": 2017.86,
  "phase_frequency_correlation": 0.9713,
  "reason": "from tune sweep",
  "phase_sign": 1
}
```

**`phase_sign = 1`.** The convention was already correct.

> Correction on the record: the assistant had inferred `-1` from the baseline collapsing to
> `8.5e-05 nN` under that sign. The instrument contradicted that. The zero baseline was
> coincidence. The `phase-check` tool was right and the inference was wrong.

### 3.4 Conclusion for blocker A

With the sign independently confirmed correct and 100% of post-onset points repulsive, the
remaining explanation is physical: **at ~15 nm free amplitude and `trig_ratio=0.3`, the tip on
this twin transitions from free oscillation straight into repulsive tapping with no measurable
attractive regime.**

Corroborating evidence from the very first package (different codebase, same twin):
the fitted exponent railed at its upper bound `n_free = 5.000` on every sphere tip, and the
implied Hamaker constant came out `H = 1.42e-18 J` — roughly 100x any physical value. That is
the same failure wearing a different mask: the earlier code had no QC and reported the garbage,
`P5_final` has QC and declines.

### 3.5 Open questions for blocker A

1. Is an attractive regime reachable at all on this twin? Candidate knobs: much smaller free
   amplitude (`t_target` well below 0.275 V), larger `trig_ratio` (0.8+) to stop before hard
   contact, slower `velocity`, higher `sample_rate` (currently 2000 with `lpf=1000`).
2. Run 1 and Run 2 both used `force_dist=30e-9` and got ~300 approach points, of which only
   ~2–3 lay between first interaction and full tapping. Would a shorter `force_dist` with the
   same sample rate put more points in the interesting region?
3. Is the twin's AC force model simply dissipation-dominated near the surface, making the
   conservative-force inversion ill-posed by construction?

---

## 4. Blocker B — feedback cannot track grating edges

### 4.1 Setup

`validate --plan balanced` is the only plan with grating samples. The other three plans
(`quick`, `full`, `transfer`) are mostly or entirely `profile: flat`, which has no features for
the image estimator, so they cannot score the image route at all:

```
quick     blind= 4  profiles={'flat': 4}
full      blind=17  profiles={'flat': 17}
transfer  blind= 6  profiles={'flat': 2, 'lamellar': 2, 'stiff/soft': 2}
balanced  blind=24  profiles={'lamellar': 24}   <- the only usable one
```

`balanced` = 2 shapes x 3 radii (10/25/45 nm) x 2 scan sizes (1000/2000 nm) x 2 slants (0/4 deg).

### 4.2 The run

A local patch was applied so a failed force reference no longer aborts the whole experiment
(see §6). 10 of 25 trials completed before the run was stopped deliberately.
Source: `P5_final_phasefix/balanced_live_patched/`

```
Trial  1/25 reference_failed_image_only  (expected, blocker A)
Trial  2/25 uncertain  large trace/retrace disagreement
Trial  3/25 uncertain  large trace/retrace disagreement
Trial  4/25 uncertain  large trace/retrace disagreement
Trial  5/25 uncertain  large trace/retrace disagreement
Trial  6/25 uncertain  held-out profile error too high for a trapezoid
Trial  7/25 uncertain  large trace/retrace disagreement
Trial  8/25 uncertain  large trace/retrace disagreement
Trial  9/25 uncertain  large trace/retrace disagreement
Trial 10/25 uncertain  large trace/retrace disagreement
```

### 4.3 What the raw frames show

Reproduce with:

```bash
cd ac_mode_3.1_code/P5_final_phasefix/balanced_live_patched
../.venv/bin/python - <<'EOF'
import numpy as np, glob, os
for t in sorted(glob.glob("trial_0[1-9]")):
    f=os.path.join(t,"image","height.npz")
    if not os.path.exists(f): continue
    d=np.load(f); ht,hr=d["height_m"]*1e9,d["retrace_m"]*1e9
    diff=ht-hr; rms=np.sqrt((diff**2).mean()); relief=ht.max()-ht.min()
    amp=d["amplitude_m"]*1e9
    print(t, f"corr={np.corrcoef(ht.ravel(),hr.ravel())[0,1]:.4f}",
          f"med|d|={np.median(abs(diff)):.3f} p90={np.percentile(abs(diff),90):.3f}",
          f"rms/relief={rms/relief:.3f} amp={amp.min():.2f}..{amp.max():.2f}")
EOF
```

Measured:

| Trial | corr | median &#124;Δ&#124; | **p90 &#124;Δ&#124;** | relief | amplitude range |
|---|---|---|---|---|---|
| 01 | 0.9756 | 0.084 nm | **4.80 nm** | 42.4 nm | 7.25–14.35 |
| 02 | 0.9795 | 0.047 nm | **6.85 nm** | 44.3 nm | 7.23–14.19 |
| 03 | 0.9749 | 0.095 nm | **5.48 nm** | 42.3 nm | 7.15–14.55 |
| 04 | 0.9716 | 0.056 nm | **6.28 nm** | 62.8 nm | 6.51–14.85 |
| 05 | 0.9894 | 0.119 nm | 1.53 nm | 42.3 nm | 9.22–14.08 |
| 06 | 0.8301 | 0.045 nm | 0.65 nm | 44.0 nm | **6.30–46.66** |

The grating itself is resolved correctly — dominant period 200.0 nm in every frame, matching
the commanded `pitch=183.5e-9`... **[discrepancy worth checking: commanded pitch is 183.5 nm
but the measured dominant period is 200.0 nm. Not investigated. Could be the `balanced` plan
overriding pitch, or a real scale error.]**

Key reading: **median trace/retrace agreement is 0.05–0.12 nm (excellent), but p90 is 5–7 nm.**
The error is concentrated entirely at the groove sidewalls. Trial 06 shows the mechanism
directly: amplitude ran to **46.66 nm** against a ~15 nm free amplitude, i.e. the feedback loop
lost the surface completely.

### 4.4 Cause

`p5_experiment.py::measured_image` hard-codes acquisition settings:

```python
run = guard.acquire(guard.twin.image, dest, hold=False, mode="AC Mode",
                    points=n, lines=lines, aspect=f"{aspect}:1", scan_size=width,
                    scan_angle=0., scan_rate=1. if width_nm else 2., gain=10.,
                    setpoint_ac=.80*target_v, phase_offset=0.)
```

`gain=10.` is too soft for 40–60 nm deep grooves on this twin. Independent measurement in
`twin_api_2026-12-15/fake_afm_client.py` header notes, recorded against the real twin on
2026-12-15, puts the ringing onset at **gain ≈45 (AC240) / ≈50 (AC160)** on a flat sample at
16 nm free amplitude. So gain 10 sits far below the usable range.

**The QC gate is behaving correctly here.** Tip radius information lives in exactly the edge
pixels that disagree by 5–7 nm. Fitting a radius from them would produce a confident wrong
answer. Declining is right.

### 4.5 Proposed fix (NOT yet tested)

`gain: 10 -> ~25`, `scan_rate: 1.0 -> 0.5`. Then run 3–4 trials, not 24, to check whether p90
drops below the QC threshold before committing an hour.

**Caveat:** these are acquisition parameters. Changing them changes what the instrument
measures, not just how it is analysed. The value 25 is extrapolated from the fake-twin note,
not derived. The package authors should choose it.

---

## 5. What does work

Worth stating, because it is real:

- **The estimator never fabricated a number on the real twin.** Every failure produced
  `uncertain` / `withhold` with a specific reason. Contrast the first package, which reported
  a 285 nm estimate for a 30 nm tip.
- **Account safety is sound.** Settings snapshot/restore verified exact after every run,
  including after induced crashes and `KeyboardInterrupt` (tested offline against a fake twin).
- **`phase-check --live` is read-only and correct.** It caught an error in the assistant's own
  reasoning.
- **Offline suite:** 48/48 tests pass on `P5_final_phasefix`; benchmark reproduces the shipped
  `benchmark_results.csv` with identical verdicts in all 160 rows (float noise only).
- **Punch withholds are principled:** on a lamellar grating a flat end's width is confounded
  with ridge width, so radius is correctly not reported. 0 pass / 12 withheld, by design.

---

## 6. Local patches applied (both reverted)

Backups: `p5_experiment.py.orig` in each package directory.

**Patch 1 — detune.** `tune={"t_percent": 0.}` -> `-3.` in `prepare()`. Reverted.
Effect: free phase moved 90.05° -> 75.73°. Did not fix blocker A.

**Patch 2 — reference gate.** In `run_validation`, a `Reject` from `calibrate` set `ref = None`
and continued instead of aborting, so the image route could still be scored. Reverted.

```python
except Reject as exc:
    write_json(dest/"reference_failure.json", dict(reason=str(exc), diagnostics=exc.diag))
    ref = None                                    # was: raise
    row["status"] = "reference_failed_image_only"
```

Verified safe offline: `solve(raw, lever, None)` returns shape-only, `combine(image, None)`
handles it.

**This patch breaks 2 of the 48 tests, deliberately:**
`test_reference_failure_stays_visible` and
`test_unknown_direction_keeps_old_behaviour_and_explains` both assert
`run_validation(...) == 1` on reference failure; the patched version returns 2. The tests were
**left failing on purpose** — editing them would have destroyed the only independent record
that the patch changed the contract. 46/48 otherwise pass.

**Request to authors:** decouple the image route from the force reference in shipped code, so
`--images` can be scored when calibration fails. On this twin calibration can never succeed, so
as shipped the image route is unreachable via `validate`.

---

## 7. Account housekeeping

- Account restored and verified after every run. Current state:
  `AC240 / stiff/soft / sphere / 25 nm / half_angle 20°`.
- **100 server runs are currently on the account.** `validate` never deletes its own runs by
  design and the README notes server space is limited. These need clearing in the web UI.

---

## 8. Brainstorming prompts for the next model

1. **Blocker A is the deeper one.** Is there *any* `(t_target, trig_ratio, velocity,
   sample_rate, force_dist)` combination that yields ≥15 points of attractive-regime data on
   this twin? Or is the twin's near-surface response dissipation-dominated such that the
   conservative-force inversion is ill-posed regardless?
2. If the force route is genuinely dead, the image route must carry everything — which makes
   blocker B critical rather than incidental. What is the right feedback tuning for 40–60 nm
   grooves at 200 nm pitch, 3.91 nm pixels?
3. The 183.5 nm commanded vs 200.0 nm measured pitch discrepancy (§4.3) is unexplained and
   should be checked before trusting any geometry fit.
4. Is `trace/retrace rms` the right QC statistic? Median agreement is 0.05–0.12 nm while p90 is
   5–7 nm. A robust statistic might accept frames whose interiors are excellent, though that
   risks accepting exactly the edge data the radius depends on.
5. Nothing in `RESULTS.md` has been corroborated on real hardware. Treat those numbers as
   regression tests, not accuracy estimates.

---

## 9. File map

```
ac_mode_3.1_code/
  P5_HANDOFF.md                          # this document
  p5_force_spectroscopy_firstrun/        # package 1, no QC
    p5_force_results/summary.txt         #   n_free=5.00 railing, H=1.42e-18 J
    p5_force_results/curves.npz          #   raw curves, ~3-pt attractive window
  p5_fold_test/                          # package 2, aborted after 3 cases
    p5_fold_results/case0{0,1,2}.npz     #   fold railed at 1.5 nm lower bound
    p5_fold_results/settings_before.json #   used for the manual restore
  P5_final/                              # package 3
    full_images_live/trial_00/           # run 1, on-resonance, reference failed
    full_images_live_detuned/trial_00/   # run 2, t_percent=-3, reference failed
  P5_final_phasefix/                     # package 4 (current)
    phase_01/phase_direction.json        # phase_sign = 1, from instrument
    assigned_01/                         # scan --live on stiff/soft, withheld
    balanced_live_patched/               # 10 trials, patched reference gate
      trial_00/reference_failure.json
      trial_01..09/image/height.npz      # the frames behind blocker B
    p5_experiment.py.orig                # pre-patch backup (not committed)
```

### 9.1 What is NOT in this repository

- **No verbatim chat transcript exists.** This document is a reconstruction. The assistant
  that ran the experiments had no access to the conversation as raw text.
- **Operator-side reasoning is not captured** — e.g. why the package-2 run was stopped.
- **Nothing about the twin's internals.** All conclusions are black-box inferences from
  measured input/output.
- `.venv` directories, `*.zip` source archives, and regenerable `p5_demo/` output.
