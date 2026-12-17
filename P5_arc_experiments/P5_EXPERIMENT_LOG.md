# P5 ARC Experiment Log

Chronological record. Every number here is copied from a file on disk or from captured
terminal output. Inferences are labelled **[inference]**.

---

## Session metadata

| Item | Value |
| --- | --- |
| Date started | 2026-12-16 |
| Cluster | Virginia Tech ARC, TinkerCliffs |
| Interactive node | `tc-hm006` (Slurm job 9561720, `normal_q`, 104 CPU, 202 GB, QOS `tc_normal_int`) |
| Slurm account | `ece6474drlspring2025` |
| Repo checkout | `/home/ragul/ac_mode_3.1_code` |
| Branch | `p5` |
| Commit at session start | `267da62` |
| Commit after fast-forward | `1a7f152` ("P5: correct the reference diagnosis and link the measured replay") |
| Parent commit | `1fe13a7` ("P5: add restricted-channel judging script and replay phase calibration") |
| Experiment directory | `/home/ragul/P5_arc_experiments` |
| Virtualenv | `/home/ragul/P5_arc_experiments/venv` (home filesystem, visible to all compute nodes) |

### Software versions

```
Python   3.12.12   (/apps/common/software/Miniforge3/25.11.0-1)
numpy    2.5.5
scipy    1.18.1
sklearn  1.10.0
pandas   3.1.2
```

The repository pins only `numpy>=1.23`, `scipy>=1.9`, `requests>=2.28`.

### Repository state handling

The checkout already existed and carried uncommitted work. `git status --porcelain`
before any action:

```
 M ac_rl_2026-12-15/run_10_seeds.sh
 M ac_rl_2026-12-15/train_ppo.py
?? P5_final/p5_demo/
?? P5_final/p5_experiment.py.orig
?? P5_final_phasefix/p5_experiment.py.orig
?? afm31_reflex_rl.py   afm31_weights.json   arc_v5_variants.sh
?? logs/   run_r1_direct.sh   run_small_actions_direct.sh   runs/v5small/
```

None of the modified tracked files are touched by `267da62..1a7f152`, so
`git merge --ff-only origin/p5` was safe and was used. No uncommitted work was lost.

### ARC scheduler inventory

| Partition | Nodes | Note |
| --- | --- | --- |
| `normal_q` | ~310 CPU nodes (`tc*` AMD, `tc-intel*` Intel/avx512) | primary target for this work |
| `preemptable_q` | same hardware | lower priority, no charge |
| `a100_normal_q` | 10 x DGX-A100, 4 x HPE-A100 | not needed, see below |
| `h200_normal_q` | 6 x `tc-xe` | not needed |

Accessible QOS include `tc_normal_base/_short/_long/_int` and `tc_preemptable_base`
on account `ece6474drlspring2025`.

**GPU decision.** The P5 workload is a large number of small, independent, SciPy-based
forward simulations and 1-D/2-D curve fits. No step has a dense linear-algebra kernel
large enough to amortise host-device transfer. GPUs are therefore **not** requested.
Parallelism is exploited with CPU Slurm job arrays instead.

---

## Stage 1 — baseline reproduction (2026-12-16)

All four commands were run on the compute node `tc-hm006`, inside
`/home/ragul/ac_mode_3.1_code/P5_final_phasefix`, with
`PY=/home/ragul/P5_arc_experiments/venv/bin/python`.

### 1.1 Test suite

```bash
$PY p5.py test
```

Result: `Ran 69 tests in 9.644s` / `OK`. Exit 0.
Log: `logs/baseline_tests.log`.

**Matches the expected 69 passing tests.**

### 1.2 Offline replay

```bash
$PY p5_replay.py --out replay_arc_01
```

Wall time 7.0 s (user 31.0 s, so it is already internally threaded). Exit 0.
Log: `logs/baseline_replay.log`.

```
image shape 9 / 9 median / mean / worst absolute % [5.258 5.401 9.132] diagnostic within 15% 9
curve shape 10 / 10 median / mean / worst absolute % [11.163 18.14  42.508] diagnostic within 15% 6
Image candidates within fold calibration range: 3 / 9
Full-data calibration, training images passing guards: 5 / 9
```

| Expected | Reproduced | Match |
| --- | --- | --- |
| Image shape 9/9 | 9/9 | yes |
| Image median abs radius error 5.258% | 5.258% | yes |
| Image worst abs radius error 9.132% | 9.132% | yes |
| Curve shape 10/10 | 10/10 | yes |
| Curve median abs radius error 11.163% | 11.163% | yes |
| Curve worst abs radius error 42.508% | 42.508% | yes |
| Full-data image calibration acceptance 5/9 | 5/9 | yes |
| Guarded paired predictions 3/9 | 3/9 | yes |

**All eight replay figures reproduce exactly.**

### 1.3 Benchmark

```bash
$PY benchmark.py /home/ragul/P5_arc_experiments/benchmark_arc_01.csv
```

Wall time 28.8 s. Exit 0. 160 data rows (161 lines incl. header). **Matches the
expected 160 rows.**

Cell-by-cell comparison against the shipped `benchmark_results.csv` (160 rows,
11 columns, 1760 cells):

```
total cell diffs 8
DIFF predicted_nm   33.36617933157697 -> 33.3654918018606      (4 rows)
DIFF abs_error_pct   0.560331114140844 ->  0.5582590094733497  (same 4 rows)
```

**Discrepancy 1 (benign).** 4 of 160 rows differ in `predicted_nm` by
`6.9e-4 nm`, a relative difference of `2.1e-5`. All 160 `predicted_shape`,
`outcome`, `route` and `reason` values are identical. Likely cause **[inference]**:
the shipped CSV was produced with an older SciPy; `scipy.optimize` termination in
the radius fit is sensitive at this level across versions (this run used
scipy 1.18.1 / numpy 2.5.5). This is float noise, not a behavioural change, and
matches the `P5_HANDOFF.md` §5 statement that the benchmark reproduces "with
identical verdicts in all 160 rows (float noise only)".

Per-set outcome counts from this run:

```
varied sphere   {'passed': 10, 'missed': 0, 'withheld': 2}
varied punch    {'passed':  0, 'missed': 0, 'withheld': 12}
stress sphere   {'passed': 12, 'missed': 0, 'withheld': 0}
stress punch    {'passed':  0, 'missed': 0, 'withheld': 12}
paired_same_H sphere        {'passed': 12, 'missed':  0, 'withheld':  0}
paired_same_H punch         {'passed': 12, 'missed':  0, 'withheld':  0}
paired_H_plus_40pct sphere  {'passed': 12, 'missed':  0, 'withheld':  0}
paired_H_plus_40pct punch   {'passed':  0, 'missed': 12, 'withheld':  0}
paired_H_bounded sphere     {'passed': 12, 'missed':  0, 'withheld':  0}
paired_H_bounded punch      {'passed':  0, 'missed':  0, 'withheld': 12}
peaks sphere {'passed': 3, 'missed': 0, 'withheld': 1}
peaks punch  {'passed': 1, 'missed': 0, 'withheld': 3}
sine sphere  {'passed': 0, 'missed': 0, 'withheld': 1}
saw sphere   {'passed': 0, 'missed': 0, 'withheld': 1}
curve_AC240 sphere {'passed': 2, 'withheld': 1}   curve_AC240 punch {'passed': 3}
curve_AC160 sphere {'passed': 2, 'withheld': 1}   curve_AC160 punch {'passed': 3}
curve_AC55  sphere {'passed': 2, 'withheld': 1}   curve_AC55  punch {'passed': 3}
```

Note for later: the flat-punch radius route is withheld in every image set
(`varied`, `stress`, `paired_H_bounded`) and is outright wrong in
`paired_H_plus_40pct` (12/12 missed). Punch only passes on curves and on the
`paired_same_H` ideal-pairing set. This is consistent with the documented claim
that on a lamellar grating a flat end's width is confounded with ridge width.

### 1.4 Single-frame signal estimator

```bash
$PY p5_signal.py balanced_live_patched/trial_03/image/height.npz \
    --probe AC240 --free-nm 15 --sp 0.8 --free-phase-deg 90 --phase-offset-deg 0
```

Exit 0, `status: experimental`:

```
shape            sphere
radius_nm        24.69531281842153
half_angle_deg   null
flank.pitch_nm           183.55715744435216
flank.candidate_deg       19.52507644037072
flank.trace_deg           19.4371796438515
flank.retrace_deg         17.35514785411874
flank.direction_agreement false  ("scan directions disagree or lack support")
signature.phase_deg      109.99098014831543
signature.stable_pixels  5198   (stable_fraction 0.6345)
signature.response         0.4087680987446538
signature.amplitude_peak_nm 14.842377105139803
```

This frame is a **25 nm sphere training example**, so 24.695 nm is an in-sample
fit, not a held-out result.

Two things to carry forward:

1. `flank.pitch_nm = 183.557`. The commanded pitch is 183.5 nm. The
   "200.0 nm measured pitch" in `P5_HANDOFF.md` §4.3 was a binning artefact of a
   coarse five-cycle FFT bin over a 1 um frame, exactly as `SIGNAL.md` states.
   **The pitch discrepancy is resolved and is not a scale error.**
2. `direction_agreement = false` with trace 19.44 deg vs retrace 17.36 deg on a
   sample whose true half-angle is 20 deg. The flank angle is *not* separating
   tip from sample here.

### 1.5 Stage 1 verdict

Baseline reproduces. 69/69 tests, 160/160 benchmark rows with identical verdicts,
and all eight replay figures exact. The only numerical discrepancy is 6.9e-4 nm on
4 benchmark rows, attributable to SciPy/numpy version drift.

**These are development/regression numbers, not independent validation accuracy.**
The image and curve replay figures were produced by a method that was designed
after inspecting the same nine-image archive, over six unique shape/radius
combinations, all at 20 deg half-angle, on one grating protocol.
---

## Stage 2 — Archive provenance, raw-data audit, simulator audit

**Scripts:** `scripts/inspect_raw.py`, `scripts/force_audit.py`,
`scripts/curve_features.py`, `scripts/separability.py`

**Findings:**

- 11 trials have paired curve + image NPZ files. Ground truth from `plan.json`.
  Archive is real SmartAFM data: `run.json` files contain server run IDs `20261217-*`.
- Independent reading of `curve.npz` (ZSensor, Amplitude, Phase, Deflection —
  no Segment, Force, MaxForce used) confirms lever parameters match `lever.json`.
- Both vdW force-law fits (sphere and punch) give log-RMS residual 0.62–0.96 on
  every curve: the existing repository force model does not match the twin.

**Shape separation (decisive):**  
Phase shift at 80% amplitude (φ₈₀) separates sphere from punch with zero overlap
at every amplitude ratio 0.95 to 0.60:

```
sphere  φ₈₀: 17.82–22.51°   (n=6)
punch   φ₈₀:  8.83–11.33°   (n=5)
gap = +6.50°  (min sphere − max punch)
```

LOO threshold classifier on φ₈₀: 11/11 correct. Within-shape radius trend:
sphere Pearson r = 0.9990 (slope 3.07°/decade ln R); punch r = 0.9042.

**Simulator audit:**  
`twin_api_2026-12-15/fake_afm_client.py` line 42–43: *"tip_shape 'punch' is treated
as 'sphere'"*. `ac_sim_2026-12-14/ac_mode_sim.py` line 314–315: *"flat punches
(not modelled)"*. Neither simulator can support shape discrimination. No synthetic
training data should be generated from these simulators.

---

## Stage 3 — Forward model diagnosis

**Scripts:** `scripts/p5_forward.py`, `scripts/diagnose_forward.py`,
`scripts/validate_forward.py`, `scripts/compare_curves.py`

**Root cause of model–archive discrepancy:**

At exact resonance ($f_d = f_0$, so $u = 1$), the harmonic balance gives the
exact identity:

```
cos(φ_rel) = A/A₀ + S·Q/(k·A₀)
```

If $S = 0$ this collapses to $\phi_{\rm rel} = \arccos(A/A_0)$ — a pure kinematic
identity. The model gives $S = 0.0$ exactly (not rounded) for all 6 shape/radius
combinations at the 80% setpoint, because:
- $d_{\rm min}$ ranges 0.349–1.707 nm, all above $a_0 = 0.165$ nm.
- Contact fraction = 0.0000 in all cases.
- $\delta = 0$ at every quadrature node ⇒ $b(d) \equiv 0$ ⇒ $S = 0$.
- The model sits on the non-contact attractive branch; only one root exists
  (not a bistability mis-selection).

This means $E^*$ and $\eta$ have zero effect on $\phi$ (they enter only through $\delta > 0$).
The model gives $\phi_{80} = 36.87°$ for every geometry; the archive requires 8–23°.

**Convention elimination (all checked):**  
u: archive 0.99999296–1.00000894 ≈ model 1.0.  
$A_0$: archive 14.963–15.010 nm ≈ model 15.0 nm.  
Free phase: archive 89.967–90.232° ≈ model 90.0°.  
Phase direction: rises on approach in both. **Not a convention or unit error.**

**What the archive requires** (inverted identity, $F_0 = k A_0 / Q = 0.429$ nN):
- Sphere: $S/C$ = 0.32–0.50, $E_{\rm dis}$ ≈ 2.0–2.5 × 10⁻¹⁸ J/cycle
- Punch: $S/C$ = 0.92–1.23, $E_{\rm dis}$ ≈ 2.9–3.0 × 10⁻¹⁸ J/cycle
- Model: $S/C = 0.000$, $E_{\rm dis} = 0$

**Conclusion:** The twin dissipates 2–3 × 10⁻¹⁸ J/cycle while the tip is 0.35–1.7 nm
from the surface (non-contact). The forward model has no such channel. Training on
synthetic data from this model would not reproduce the real-twin observables.

---

## Stage 4 — System identification (Tracks A, B, C)

**Scripts:** all `scripts/track_*.py`, `scripts/damping_*.py`,
`scripts/extract_observables.py`, `scripts/instrumental_checks.py`

### Track A: Physics-based identification

Instrumental artefact budget: finite-velocity lag accounts for ≤ 6% of the
observed 16.3° (sphere) / 27.3° (punch) phase deficit. The discrepancy is physical.

Five parametric $b(d)$ models fitted globally (LORO cross-validation):

```
A_contact    LORO S-residual  62.5%
B_exp        LORO S-residual  43.8%
C_power      LORO S-residual  60.4%
D_adhesion   LORO S-residual  63.9%
E_combined   LORO S-residual  47.9%
```

No model achieves < 44% LORO residual. The inverse problem is underdetermined
(3 radii per shape ≈ 3 effective z_c trajectories for a Fredholm integral).
**Track A does not support radius estimation.**

### Track B: Direct geometry identification

Six regression methods evaluated under strict LORO:

```
M1 φ single      shape 11/11  med 27.3%  worst 108%
M2 S/C single    shape 11/11  med 15.6%  worst  56%
M6 joint φ+S/C   shape 11/11  med 15.7%  worst  61%
   interpolation only:         med  8.5%  worst  21%
   extrapolation only:         med 29.5%  worst  61%
repo curve (in-sample):        med 11.2%  worst  43%
```

Shape: **100% correct in every method in every fold.**
Radius: M6 joint interpolation (8.5%) **approaches** the in-sample image baseline
(5.3%) on a strictly out-of-sample basis. Extrapolation degrades to 29.5%.

**Track B is the defensible current path.** Shape classification is robust.
Radius estimation works for interpolation; extrapolation requires more training radii.

### Track C: Half-angle

$\partial F / \partial \theta \equiv 0$ in both force laws. Half-angle is not
identifiable from force-curve observables alone.

Half-angle is identifiable from imaging: apparent groove-wall slope = 90° − θ for
θ ≥ 16°. Measured archive vs model: 69.67° vs 70.00° (0.33° mean, 0.03° best).
Caveat: all 11 archived trials use θ = 20°. No out-of-sample half-angle test exists.

### Open questions requiring live experiments

1. Does a higher feedback gain (25 vs 10) pass the trace/retrace QC gate?
2. Do detuned curves ($t\_percent = -3$) provide φ independent of $A/A_0$?
3. Does a multi-amplitude sweep (10 nm and 20 nm free) allow material-independent
   radius estimation?
4. How do M1/M2/M6 generalize to unseen half-angles (θ ≠ 20°)?

---