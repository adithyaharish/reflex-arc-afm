# P5 ARC Handoff

**Date:** 2026-12-16  
**Author:** ARC session (tc-hm006, job 9561720)  
**Purpose:** Hand the open problem and all produced artefacts to the next person,
agent or judging submission with complete context.

---

## 1. Where everything lives

| Path | Contents |
|---|---|
| `/home/ragul/ac_mode_3.1_code/` | Repo checkout, branch `p5`, commit `1a7f152` |
| `/home/ragul/ac_mode_3.1_code/P5_final_phasefix/` | Submission-ready solver + judging script |
| `/home/ragul/P5_arc_experiments/` | All new scripts, results, figures, reports |
| `/home/ragul/P5_arc_experiments/venv/` | Persistent virtualenv (py 3.12.12, numpy 2.5.5, scipy 1.18.1, sklearn 1.10.0) |

Do not use `/tmp/p5check/` (node-local, not persistent across jobs).

---

## 2. How to reproduce the analysis

```bash
cd /home/ragul/P5_arc_experiments
PY=./venv/bin/python

# Stage 1 (baseline)
cd /home/ragul/ac_mode_3.1_code/P5_final_phasefix
$PY p5.py test
$PY p5_replay.py --out /tmp/replay_arc_01
$PY benchmark.py /home/ragul/P5_arc_experiments/benchmark_arc_01.csv

# Stage 2 (raw data audit)
cd /home/ragul/P5_arc_experiments
$PY scripts/inspect_raw.py
$PY scripts/force_audit.py
$PY scripts/curve_features.py
$PY scripts/separability.py

# Stage 3 (forward model)
$PY scripts/p5_forward.py --selftest
$PY scripts/diagnose_forward.py
$PY scripts/compare_curves.py
$PY scripts/validate_forward.py

# Stage 4A (instrumental + damping models)
$PY scripts/dmin_reconcile.py
$PY scripts/instrumental_checks.py
$PY scripts/extract_observables.py
$PY scripts/damping_models.py
$PY scripts/damping_nonparametric.py

# Stage 4B (Track B: geometry identification)
$PY scripts/track_b_fingerprint.py
$PY scripts/track_b_shape_audit.py
$PY scripts/track_b_holdout.py

# Stage 4C (Track C: half-angle)
$PY scripts/track_c_halfangle.py
$PY scripts/track_c_flank_test.py

# Publication figures
$PY scripts/make_plots.py
```

Expected total runtime: ~15 minutes on a 104-CPU node (all scripts are
single-threaded; they are fast because the archive has 11 curves, not thousands).

---

## 3. What was proved

### A. The archive is real twin data
Server run IDs `20261217-*` in `trial_*/run.json`. Lever parameters match
`lever.json` independently.

### B. Shape is robustly identifiable from one AC force curve
S/C at A/A₀ = 0.80: sphere 0.32–0.50, punch 0.92–1.23. Empty margin 0.44 units.
Leave-one-out accuracy: 11/11. This holds across amplitude ratios 0.95–0.60.

### C. Radius is identifiable by interpolation (not extrapolation)
M6 joint (φ + S/C, log-linear, shape-conditioned): 8.5% median LORO when R is in
[10, 45] nm. Extrapolation below R=10 or above R=45 gives 29–61%.

### D. The forward model is broken for training
S = 0 exactly on the non-contact branch; the twin is strongly dissipative
(S/C = 0.3–1.2 at 80% setpoint). Training on synthetic data would produce a
model that cannot reproduce real measurements.

### E. The offline simulators cannot discriminate shape
Both fake twin and repo simulator treat punch as sphere. Explicitly documented in
their own docstrings (line 42 and line 314).

### F. No parametric b(d) law generalizes
Best LORO S-residual 44% (exponential). The inverse problem is underdetermined
(3 radii → 3 effective orbit constraints for an infinite-dimensional unknown).

### G. Half-angle is not in the force equations
Jacobian column = 0. Must be recovered from imaging. Works at θ ≥ 16° when the
grating provides vertical walls and the tip flank is not bridged.

---

## 4. The two active blockers (from P5_HANDOFF.md, still unresolved)

### Blocker A — No attractive force branch on real twin
The real twin transitions directly from free oscillation into repulsive tapping.
The solver requires ≥ 15 consecutive points with C > 0, but the real twin gives
C < 0 everywhere after onset. Established in P5_HANDOFF.md §3; not yet fixed.

**Consequence:** The existing repo solver (`p5_judge.py --phase-curve`) cannot
score force curves on the real twin. The empirical M6 method bypasses this by
using the phase and S/C observables directly (no C > 0 requirement).

### Blocker B — Feedback gain 10 too low for 40–60 nm grooves
At `gain=10`, trace/retrace p90 disagreement is 5–7 nm at the groove edges.
The QC gate rejects all nine images. At `gain≈45` the twin starts ringing; the
usable range is estimated gain 20–35.

**Fix (not yet tested):** Change `gain: 10 → 25` and `scan_rate: 1.0 → 0.5` in
`p5_experiment.py` line ~105. Run 3 test images before a full 24-trial batch.

---

## 5. What to do next

### Immediate (can be done offline, no live twin needed)

1. **Extend calibration to more radii** (but only from real measurements, not
   simulated). If new archived curves become available at R = 15 nm or R = 35 nm,
   re-run `track_b_holdout.py`. The expected improvement: worst-case extrapolation
   drops from 61% to ~25%.

2. **Fit the detuned curve** (`P5_final/full_images_live_detuned/trial_00/`).
   At $t\_percent = -3$, $u \ne 1$, breaking the kinematic identity. This one curve
   is in the archive but was not included in the M6 calibration (it has no ground-
   truth shape/radius label). It could be used to verify that the method is
   self-consistent.

3. **Implement the M6 estimator inside `p5_judge.py`** as an alternative branch
   triggered when the existing `estimate_branch` raises `Reject`. The fallback
   should:
   - Interpolate the curve to the 14 amplitude ratio grid.
   - Compute φ_rel and S/C at the nearest available ratio to 0.80.
   - Classify shape using threshold 0.85 on S/C.
   - Look up radius from the shape-conditioned log-linear calibration embedded in
     `calibration.json` (needs updating with M6 coefficients).

### Live experiments (require exclusive account access)

1. **Fix gain** (Priority 1): `gain=25`, `scan_rate=0.5`. Run 3 test images.
2. **Acquire R=15 and R=35 nm curves** to densify calibration.
3. **Detuned sweep** (`t_percent=-3`): acquire 5 curves at known R, compare φ
   to the resonance predictions.
4. **Multi-amplitude sweep** (10 nm and 20 nm free): allows material-independent
   radius estimation from the ratio of S/C at matched dimensionless amplitude.

---

## 6. Suggested judging submission

**Current best method:** M6 joint (φ + S/C, shape-conditioned log-linear) using
`calibration.json` coefficients from the 11 archived curves.

**Expected performance on judging set:**
- Shape: should be near 100% if the judging curves use AC240 at ~15 nm free
  amplitude near resonance. The S/C threshold is very robust (margin 0.44).
- Radius: 8–15% median if R is in [10, 45] nm; 30–60% if R is outside this range.
- Half-angle: readable from height image if grating, gain fixed, θ ≥ 16°.

**Confidence:** Medium. The calibration is on 11 curves from one session, one
grating, one half-angle, one material. The shape result is confident. The radius
result for interpolation is confident. Extrapolation and cross-material
generalization are unvalidated.

**Recommendation:** Do not submit until at least (a) gain is confirmed fixed for
image route, and (b) calibration is extended to at least 5 radii per shape.

---

## 7. Files that must travel with the submission

```
P5_final_phasefix/
├── p5_judge.py        (judging entry point)
├── p5_acquire.py
├── p5_io.py
├── p5_solver.py
├── p5_fold.py
├── tip_image.py
├── p5_signal.py
├── calibration.json   (UPDATE with M6 coefficients before final submission)
├── afm_client.py      (official client, md5 f2b1c07d550f29a54f2ed32434695a1f)
└── requirements.txt
```

If the M6 fallback is integrated, also update `calibration.json` to include:
```json
{
  "m6_sphere_slope": 3.071,
  "m6_sphere_intercept": 10.822,
  "m6_sphere_SC_slope": ...,
  "m6_punch_slope": 1.298,
  "m6_punch_intercept": 6.006,
  "m6_SC_threshold": 0.85,
  "m6_amp_ratio": 0.80
}
```

---

## 8. File inventory of P5_arc_experiments/

```
scripts/
  p5_forward.py          corrected forward model (sphere+punch force laws, dilation)
  diagnose_forward.py    mathematical diagnosis (S=0 exact, kinematic identity)
  compare_curves.py      model vs archive over full amplitude sweep
  validate_forward.py    gates G1-G4 for forward model acceptance
  inspect_raw.py         independent raw NPZ audit
  force_audit.py         vdW force-law fitting
  curve_features.py      per-curve feature extraction
  separability.py        shape separation analysis
  extract_observables.py extract C, S, S/C, b_eff, E_dis at 14 amplitude ratios
  instrumental_checks.py instrumental artefact budget
  dmin_reconcile.py      contact threshold reconciliation
  dmin_trace.py          dmin vs amplitude sweep
  damping_models.py      5 parametric b(d) models, LORO
  damping_nonparametric.py nonparametric b(z_c) fit
  track_b_fingerprint.py fingerprint extraction and shape/radius separation
  track_b_shape_audit.py shape threshold audit
  track_b_holdout.py     LORO regression for all 6 methods
  track_c_halfangle.py   half-angle identifiability analysis
  track_c_flank_test.py  flank slope measurement and comparison
  make_plots.py          publication-quality figures

results/
  effective_damping.csv           b_eff vs amplitude, all 11 trials
  quadrature_features.csv         C, S, S/C, E_dis, Δφ, dz at 14 ratios
  candidate_model_comparison.csv  LORO residuals for 5 parametric models
  radius_holdout_results.csv      per-trial LORO predictions, 6 methods
  forward_diagnosis.json          forward model algebraic diagnosis
  separability.json               shape separation, LOO classifier
  track_b_summary.json            method comparison summary
  [+ 9 other JSON files]

figures/
  fig1_observables.png    6 observables vs amplitude ratio, 11 curves
  fig2_shape_separation.png  S/C gap vs ratio; shape-radius scatter
  fig3_holdout.png        LORO errors; M6 pred-vs-truth; confusion matrix
  fig4_damping_models.png parametric model comparison; b_eff vs A
  fig5_halfangle.png      θ sensitivity; archive vs model wall slope
  forward_vs_archive.png  full amplitude comparison (additional diagnostic)

P5_IDENTIFICATION_REPORT.md   main findings report (all three tracks)
half_angle_identifiability.md  track C detailed analysis
P5_ARC_RESULTS.md             numerical results summary
P5_ARC_HANDOFF.md             this document
P5_EXPERIMENT_LOG.md          chronological record (stages 1-4)
benchmark_arc_01.csv          benchmark output for reproducibility
```
