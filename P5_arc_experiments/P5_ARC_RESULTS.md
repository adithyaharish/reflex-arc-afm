# P5 ARC Results

**Date:** 2026-12-16  
**Cluster:** Virginia Tech ARC TinkerCliffs, `tc-hm006`, job 9561720 (104 CPU, 202 GB)  
**Repo commit:** `1a7f152` (branch `p5`)  
**Work directory:** `/home/ragul/P5_arc_experiments/`

---

## 1. Baseline reproduction (Section 1 in experiment log)

The `P5_final_phasefix` package at commit `1a7f152` was reproduced exactly on ARC:

| Metric | Value |
|---|---|
| Automated tests | 69 / 69 pass |
| Benchmark rows | 160 / 160, all verdicts match |
| Benchmark float discrepancy | 4 rows, ≤ 6.9×10⁻⁴ nm (SciPy version drift) |
| Image shape accuracy | 9 / 9 |
| Image radius median \|err\| | 5.258% |
| Image radius worst \|err\| | 9.132% |
| Curve shape accuracy | 10 / 10 |
| Curve radius median \|err\| | 11.163% |
| Curve radius worst \|err\| | 42.508% |
| Full-data calib pass | 5 / 9 |
| Guarded paired predictions | 3 / 9 |

**All numbers are development/in-sample. Not independent validation accuracy.**

---

## 2. Key physics findings (Stages 2–3)

### 2.1 Simulator fault (critical)

Both offline simulators are unsuitable for shape-discrimination training:

- `twin_api_2026-12-15/fake_afm_client.py` line 42: *"tip_shape 'punch' is treated
  as 'sphere'"*
- `ac_sim_2026-12-14/ac_mode_sim.py` line 314: *"flat punches (not modelled)"*

**No synthetic dataset was generated.** This was the correct decision.

### 2.2 Forward model discrepancy (mathematical diagnosis)

At resonance ($f_d = f_0$), the phase–amplitude identity is:

$$\phi_{\rm rel} = \arccos(A/A_0) + \text{correction from } S$$

The model gives $S = 0.0$ exactly because $d_{\rm min} > a_0 = 0.165$ nm at the
80% setpoint — the tip never contacts the surface on this branch. Result:
$\phi_{80} = 36.87°$ for **every** geometry (the kinematic identity $\arccos(0.80)$).

The archive requires $\phi_{80}$ = 8–23° with $S/C$ = 0.32–1.23. This is
physically inconsistent with $S = 0$ and proves the twin dissipates energy
non-contact (2–3 × 10⁻¹⁸ J/cycle).

This is not a convention, unit or calibration error (all verified identical between
model and archive: $u$, $A_0$, $k$, $Q$, free phase, phase direction).

---

## 3. Track A (physics identification) results

No velocity-damping law reproduces the archived S under leave-one-radius-out:

| Model | LORO S-residual (%) | Worst fold (%) |
|---|---|---|
| A. Contact-only | 62.5 | 89.0 |
| B. Exponential | 43.8 | 50.3 |
| C. Power-law | 60.4 | 89.0 |
| D. Adhesion hysteresis | 63.9 | 92.2 |
| E. Combined contact+exp | 47.9 | 50.4 |
| F. Nonparametric (per shape, in-sample) | 23.8 | — |

**Conclusion:** Track A fails. Inverse reconstruction is underdetermined with 3 radii
per shape. Physics-based radius inference from first principles is not currently
possible.

---

## 4. Track B (direct geometry identification) results

### 4.1 Shape classification

All six methods achieve **100% shape accuracy** under strict LORO (11/11 curves):

- Threshold on S/C at A/A₀ = 0.80: threshold 0.80–0.90 separates every fold.
- Empty margin between sphere (max S/C = 0.80) and punch (min S/C = 0.92) = **0.44**.
- Zero overlap at every tested amplitude ratio from 0.95 to 0.60.

This is the most robust finding. Shape is identifiable from a single AC force curve
using permitted observables only.

### 4.2 Radius regression — LORO results

| Method | Shape acc. | Med \|err\| | Worst | Interp. med | Extrap. med |
|---|---|---|---|---|---|
| M1: φ at a80 | 11/11 | 27.3% | 108% | 7.0% | 36.3% |
| M2: S/C at a80 | 11/11 | 15.6% | 56% | 10.8% | 40.9% |
| M3: multi-amp φ | 11/11 | 43.2% | 174% | — | — |
| M4: curve match | 11/11 | 80.0% | 150% | — | — |
| M5: ridge multi | 11/11 | 40.9% | 190% | — | — |
| **M6: joint φ+S/C** | **11/11** | **15.7%** | **61%** | **8.5%** | **29.5%** |

**M6 (interpolation regime only):** 5 trials at R=25 nm trained on R=10 and R=45:
median 8.45%, worst 21.36%.

The in-sample repo curve baseline (11.2%) is reproduced here **for reference only**.
M6 interpolation (8.45% LORO) approaches it on a strictly out-of-sample basis.

### 4.3 Per-trial M6 breakdown

| Held R | Trial | Shape | True R | Pred R | Error | Regime |
|---|---|---|---|---|---|---|
| 10 nm | trial_01 | sphere | 10 | 11.25 | 12.5% | extrap |
| 10 nm | trial_02 | punch  | 10 | 16.11 | 61.1% | extrap |
| 10 nm | trial_07 | sphere | 10 | 11.57 | 15.7% | extrap |
| 10 nm | trial_08 | punch  | 10 | 14.32 | 43.2% | extrap |
| 25 nm | trial_00 | sphere | 25 | 23.26 | 7.0% | interp |
| 25 nm | trial_03 | sphere | 25 | 22.89 | 8.5% | interp |
| 25 nm | trial_04 | punch  | 25 | 20.34 | 18.7% | interp |
| 25 nm | trial_09 | sphere | 25 | 25.03 | 0.1% | interp |
| 25 nm | trial_10 | punch  | 25 | 19.66 | 21.4% | interp |
| 45 nm | trial_05 | sphere | 45 | 48.07 | 6.8% | extrap |
| 45 nm | trial_06 | punch  | 45 | 68.29 | 51.8% | extrap |

Sphere radius is better constrained than punch. The punch radius slope in
φ vs ln(R) is 1.30 deg/decade vs 3.07 for sphere.

---

## 5. Track C (half-angle) results

| Question | Result |
|---|---|
| θ in force equations? | No. Jacobian = 0 |
| θ from force curves alone? | Impossible by construction |
| θ from imaging (grating, θ ≥ 16°)? | Yes. 90° − θ = apparent slope |
| Archive vs model agreement | 69.67° vs 70.00° (0.33° mean) |
| Generalizes to other θ? | Unvalidated (all archive = 20°) |

---

## 6. What was not done (and why)

| Task | Status | Reason |
|---|---|---|
| Large synthetic dataset generation | Not done | Simulator cannot distinguish shapes |
| Neural network training | Not done | 11 curves; too few for deep learning |
| GPU Slurm jobs | Not done | No benefit before simulator is fixed |
| Live acquisitions | Not done | Awaiting explicit authorization |
| Gain-10 → 25 patch | Not done | Not authorized; documented as Priority 1 |

---

## 7. Recommended method for the final judging submission

Based on the evidence:

**Shape:** Use S/C at A/A₀ = 0.80 with threshold 0.85 (midpoint of the empty margin
0.80–0.92). Single feature, single threshold, no model required.

**Radius:** Use M6 (joint φ + S/C, log-linear, shape-conditioned) calibrated on the
11 archived curves. Expected performance: 8.5% median for interpolation,
29.5% for extrapolation.

**Half-angle:** Use apparent groove-wall slope from height image: θ = 90° − slope.
Guard if slope > 73° (unresolved) or punch + R > 40 nm (bridging risk).

**Coverage:** This method produces estimates for every curve that reaches A/A₀ = 0.80.
No withholding for shape or radius. Half-angle is withheld if the image guard fires.

**Caveats for the judging panel:** The calibration uses 11 curves at a single θ = 20°,
three radii (10/25/45 nm) and one material (lamellar grating). Generalization to
unseen θ, unseen material, or radii far outside 10–45 nm is unvalidated.
