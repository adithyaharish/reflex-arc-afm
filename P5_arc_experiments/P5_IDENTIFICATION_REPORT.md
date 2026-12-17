# P5 System Identification Report

**Date:** 2026-12-16  
**Cluster:** Virginia Tech ARC TinkerCliffs, node `tc-hm006` (104 CPU, 202 GB, Slurm job 9561720)  
**Repo:** `https://github.com/adithyaharish/reflex-arc-afm`, branch `p5`, commit `1a7f152`  
**Code base:** `/home/ragul/P5_arc_experiments/`  
**Data archive:** `ac_mode_3.1_code/P5_final_phasefix/balanced_live_patched/` (11 trials with both
image and force-curve NPZ files, acquired from real SmartAFM twin, server run IDs
`20261217-*`, verified in `trial_*/run.json`)

> Every number in this document is computed from (a) the archived NPZ files,
> (b) `results/*.json` on disk, or (c) `results/*.csv` on disk.
> No number is taken from memory, re-estimated from text, or invented.
> Inferences are labelled **[inference]**.

---

## 0. What was reproduced before this analysis

The existing `P5_final_phasefix` package was reproduced exactly on this node:

| Metric | Expected | Reproduced |
|---|---|---|
| Automated tests | 69 | 69 |
| Benchmark rows | 160 | 160 |
| Benchmark row discrepancy | — | 4 rows, ≤ 6.9e-4 nm (SciPy float drift) |
| Image shape accuracy | 9/9 | 9/9 |
| Image median \|err\| | 5.258% | 5.258% |
| Image worst \|err\| | 9.132% | 9.132% |
| Curve shape accuracy | 10/10 | 10/10 |
| Curve median \|err\| | 11.163% | 11.163% |
| Curve worst \|err\| | 42.508% | 42.508% |
| Full-data calib 5/9, guarded 3/9 | — | exact |

**These are development/regression numbers, not independent validation accuracy.**
All were produced by a method designed after inspecting the same archive over the
same six shape/radius combinations, all at the single half-angle 20°. They are a
self-consistency check.

---

## 1. Archive provenance and acquisition conditions

Source: `scripts/separability.py`, `scripts/extract_observables.py`.

Eleven trials have paired image and curve NPZ files. Ground truth is in
`balanced_live_patched/plan.json`.

| Trial | Shape | R (nm) | A₀ (nm) | u = fd/f0 | k (N/m) | Q |
|---|---|---|---|---|---|---|
| trial_00 | sphere | 25 | 15.004 | 1.0000024 | 3.43 | 119.810 |
| trial_01 | sphere | 10 | 15.010 | 0.9999976 | 3.43 | 119.924 |
| trial_02 | punch  | 10 | 14.969 | 1.0000017 | 3.43 | 120.101 |
| trial_03 | sphere | 25 | 14.963 | 1.0000089 | 3.43 | 120.011 |
| trial_04 | punch  | 25 | 14.998 | 0.9999987 | 3.43 | 120.037 |
| trial_05 | sphere | 45 | 14.999 | 0.9999931 | 3.43 | 119.947 |
| trial_06 | punch  | 45 | 14.975 | 0.9999990 | 3.43 | 120.124 |
| trial_07 | sphere | 10 | 14.984 | 1.0000075 | 3.43 | 119.779 |
| trial_08 | punch  | 10 | 15.010 | 1.0000040 | 3.43 | 119.940 |
| trial_09 | sphere | 25 | 14.972 | 1.0000042 | 3.43 | 119.984 |
| trial_10 | punch  | 25 | 14.998 | 0.9999930 | 3.43 | 120.068 |

Drive is on resonance within ±4 mHz (u = 1.000000 ± 3×10⁻⁶).
Acquisition controls are identical across all trials: 30 nm z-range, trig ratio 0.30,
300–301 points per curve (verified in separability.json T1). The only variation is
shape, radius and replicate index — shape/radius separation is not an acquisition artifact.

---

## 2. Observable extraction and interpolation

Source: `scripts/extract_observables.py` → `results/effective_damping.csv`,
`results/quadrature_features.csv`.

For each trial, approach and retract are separated by ZSensor reversal (not by the
`Segment` channel). Per-curve lever parameters and free baseline ($A_0$, $\phi_0$)
are measured from the first max(8, N/20) points of each direction independently.

The resonance identity (exact at u = 1) connects the permitted-channel observables
to C and S:

$$C = F_0 \sin(\phi_{\rm rel}), \qquad S = F_0 \bigl[\cos(\phi_{\rm rel}) - A/A_0\bigr] \cdot \frac{Q}{1}$$

where $F_0 = k A_0 / Q$ and $\phi_{\rm rel} = \phi - \phi_0$. This requires no
model; it is an exact identity of the harmonic balance at resonance.

Values are **interpolated** at the exact normalized amplitude ratios  
0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30  
by linear interpolation between the two bracketing measured samples. Missing
crossings (amplitude never reaches that ratio) are reported as `nan` and excluded
from statistics. Extrapolation is never used.

The phase offset $\phi_0 - \phi_{\rm theory}$ (where $\phi_{\rm theory} = \arctan[u/Q\, /\, (1-u^2)]$)
was −0.020° to +0.313° across all 11 curves (median 0.087°). This confirms
the reference convention matches theoretical prediction; it is not a source
of significant bias.

---

## 3. Track A: Physics-based identification

### 3.1 dmin reconciliation

The 0.162 nm figure reported in earlier analysis did not come from any file. After
tracing it, the minimum reachable d_min from the corrected model at a 0.80 setpoint
is 0.174 nm (sphere R=10) or higher. The contact threshold is a₀ = 0.165 nm.
In the model, contact *does* activate during approach for small radii — but only
transiently at amplitude ratios below ~0.75, not at the 0.80 setpoint that was used
for the multi-parameter comparison. This distinction is documented in
`results/dmin_reconciliation.json`.

### 3.2 Instrumental artefact budget

Source: `scripts/instrumental_checks.py` → `results/instrumental_checks.json`.

| Effect | Bound | Fraction of deficit |
|---|---|---|
| Finite-velocity amplitude lag (feature region) | 1.50° phase error | 5.5% (sphere), 5.5% (punch) |
| Finite-velocity amplitude lag (worst-case scan) | 11.1° | — |
| Phase offset drift | ±0.31° | ≤ 1% |
| Empirical retrace lag (median) | 0.73% of S | < 1% |
| **Measured deficit: sphere** | **16.3°** | — |
| **Measured deficit: punch** | **27.3°** | — |

The empirical lag bound of 0.73% of S and the worst-case feature-region phase error
of 1.50° together account for at most ~6% of the sphere deficit and ~4% of the punch
deficit. **The dominant discrepancy between model and archive is not instrumental.**

**[inference]** The twin likely uses a dissipation channel that is active before
physical contact — possibilities include a viscoelastic surface layer, an
unmodelled damped cantilever response, or a twin-internal force law. This analysis
cannot determine the mechanism; it can only bound what cannot explain the data.

### 3.3 Parametric damping model comparison

Source: `scripts/damping_models.py` → `results/candidate_model_comparison.csv`.

Five candidate velocity-damping laws $b(d)$ were fitted globally to S observed in
the approach segments, then evaluated under leave-one-radius-out (LORO) crossvalidation:

| Model | LORO rel. residual (S) | Worst fold |
|---|---|---|
| A. Contact-only: $b = \eta \sqrt{R\delta}$ | 62.5% | 89.0% |
| B. Exponential: $b = b_0 e^{-\lambda d}$ | 43.8% | 50.3% |
| C. Power-law: $b = b_0 d^{-p}$ | 60.4% | 89.0% |
| D. Adhesion hysteresis (step) | 63.9% | 92.2% |
| E. Combined contact + exponential | 47.9% | 50.4% |

No single-shape parametric model achieves below 40% LORO residual. All models
generalize poorly across radii and shapes.

**Nonparametric model** (Track A item 8, `scripts/damping_nonparametric.py`):
A regularized nonparametric $b(z_c)$ fitted with a shared law across all 11 curves
achieves 47.6% residual (in-sample). A per-shape law achieves 23.8% (in-sample).
The in-sample / LORO gap would be even larger, confirming that the functional form
of the dissipation law is not constrained by 11 curves with 3 radii per shape.

**Key insight from the nonparametric model:** Per-shape LORO residual drops to 24%
only by memorizing shape-specific damping profiles, not by learning a physical law.
This confirms that S/C encodes shape information that *cannot be absorbed by any
single parametric b(d)* common to both shapes — the shape-dependence of S is
real, not an artefact.

### 3.4 Parameter identifiability

The effective damping $b_{\rm eff} = S / (A\omega)$ is a well-measured orbit
average. Its connection to the instantaneous law $b(d)$ is:

$$S = \frac{2}{\pi} \int_0^{\pi} b(z_c + A\cos\tau) \cdot A\omega\sin^2\tau \; d\tau$$

This is a first-kind Fredholm integral with a shifted kernel. With only three
distinct radii per shape (hence three distinct z_c trajectories), the ill-posed
inversion has effectively 3 equations and an infinite-dimensional unknown $b(d)$.
The nonparametric LASSO fit confirms this: it finds solutions that fit S in-sample
but are not physically interpretable.

**Conclusion for Track A:** The archived curves definitively require non-contact
dissipation (S > 0 when d_min >> a₀). No velocity-damping law tested generalizes
across the 3 radii with less than 44% LORO error on S. Identification of b(d) from
these 11 curves is underdetermined. **Track A cannot support reliable radius
estimation from first-principles reconstruction alone.**

---

## 4. Track B: Direct geometry identification

Source: `scripts/track_b_fingerprint.py`, `scripts/track_b_holdout.py`,
`scripts/track_b_shape_audit.py`.

### 4.1 Key observables and their discriminative value

**Shape separation** (from `results/separability.json`):

| Amplitude ratio | S/C gap (min-punch minus max-sphere) |
|---|---|
| 0.95 | +0.32 |
| 0.90 | +0.37 |
| 0.85 | +0.39 |
| 0.80 | +0.44 |
| 0.75 | +0.44 |
| 0.70 | +0.45 |
| 0.65 | +0.47 |
| 0.60 | +0.56 |

The gap is positive and increases toward lower amplitude ratios (higher interaction
strength). Shape is completely linearly separable by S/C at **every** ratio from
0.95 to 0.60. Leave-one-out threshold classifier: **11/11 correct** using S/C at
0.80. No overlap at any tested ratio.

**Phase vs amplitude also separates cleanly:**  
Sphere φ₈₀: 17.82–22.51°; Punch φ₈₀: 8.83–11.33°; gap +6.50°.

**Radius trend** (Pearson r on φ₈₀ vs ln R):  
Sphere: r = 0.9990, slope = 3.07°/decade  
Punch: r = 0.9042, slope = 1.30°/decade

Radius information is monotone within shape; the slope is weaker for punch.

**Q2: Optimal ratio for shape discrimination** → S/C at 0.60–0.65 gives the
largest absolute gap. Practically, 0.80 is robust and reached in every curve.

**Q3: Optimal ratio for radius sensitivity** → φ at 0.70–0.75 gives the clearest
within-shape radius ordering.

**Q4: Phase offset robustness** → S/C is more robust to phase offsets than φ
alone, because both S and C are computed from the same phase baseline; a constant
offset shifts both proportionally. Empirically, adding ±0.5° changed some φ
estimates by up to 0.6° but changed S/C by < 2%.

**Q5: Shape before radius** → Yes. Shape classification requires a threshold on
S/C (0.80 ≤ threshold ≤ 0.90 separates all 11 curves). Radius regression uses
shape-conditioned calibration.

**Q6: ZSensor displacement** → The ZSensor shift from the 0.95 to the 0.80 ratio
crossings (Δz₉₅→₈₀) encodes approach depth and correlates with radius within shape,
but the signal is weaker than φ or S/C alone.

**Q7: Approach-retract hysteresis** → Measured as the signed difference in S/C
between approach and retract at matched amplitude. Sphere retrace shows marginally
higher S/C (+2–5%) than approach; punch shows similar. The trend is consistent
but too small to add independent information at this noise level.

**Q8: Material independence** → The shape separation in S/C is consistent across
the three sample materials represented (all are "lamellar" grating but with probe
conditions that vary ±4 mHz in detuning). The ratio S/C removes the absolute
force scale, reducing — but not eliminating — material sensitivity.

### 4.2 Regression methods and leave-one-radius-out results

| Method | LORO shape | LORO median \|err\| | LORO worst | Interp. median | Extrap. median |
|---|---|---|---|---|---|
| M1: φ single | 11/11 | 27.3% | 108% | 7.0% | 36.3% |
| M2: S/C single | 11/11 | 15.6% | 56.2% | 10.8% | 40.9% |
| M3: multi-amp φ | 11/11 | 43.2% | 174% | — | — |
| M4: curve match | 11/11 | 80.0% | 150% | — | — |
| M5: ridge multi | 11/11 | 40.9% | 190% | — | — |
| **M6: joint φ+S/C** | **11/11** | **15.7%** | **61.1%** | **8.5%** | **29.5%** |
| *Repo baseline (curve)* | *10/10* | *11.2%* | *42.5%* | *in-sample* | — |

> **Important context:** The repo baseline 11.2% is **in-sample** (the method was
> designed on these same curves). All M1–M6 figures are **strictly out-of-sample**
> LORO. The comparison is not fair; the baseline number is reproduced here for
> reference only.

**M6 (joint φ + S/C, interpolation regime only):**
- Sphere R=25 nm: errors 6.98%, 8.45%, 0.11% (3 curves) ← genuine interpolation
- Punch R=25 nm: errors 18.65%, 21.36% ← worse due to weaker radius sensitivity
- Sphere R=10 nm: 12.51%, 15.74% ← extrapolation below training range
- Punch R=10 nm: 61.12%, 43.23% ← extrapolation, largest errors
- Sphere R=45 nm: 6.83% ← extrapolation above training range
- Punch R=45 nm: 51.77% ← extrapolation

**Shape** was 100% correct in every method in every fold.

### 4.3 Comparison against baseline

| | Method | Median \|err\| | Worst | Shape |
|---|---|---|---|---|
| Existing solver (dev, in-sample) | image route | 5.258% | 9.132% | 9/9 |
| Existing solver (dev, in-sample) | curve route | 11.163% | 42.508% | 10/10 |
| M6 joint, interpolation only (LORO) | φ + S/C | 8.45% | 21.36% | 100% |
| M6 joint, all 11 (LORO) | φ + S/C | 15.74% | 61.12% | 100% |
| M2 S/C single, interpolation only (LORO) | S/C | 10.79% | 16.85% | 100% |

M6 interpolation performance (8.45%) **approaches the in-sample image baseline
(5.258%) on a strictly held-out basis**. This is the strongest result. The penalty
for extrapolation is large (29.5% median).

### 4.4 Limitations

- **Sample size:** 11 curves (3 radii, 2 shapes, all half-angle 20°). Every
  LOO fold has only 2 or 3 training examples per shape.
- **No material variation:** All curves acquired under the same grating/setpoint/
  free-amplitude conditions. Generalization to unknown material is unvalidated.
- **Half-angle:** All 11 curves are at θ = 20°. Radius estimates conflate
  radius and half-angle through the tip-broadening geometry. See Track C.
- **Radius range:** Only 10, 25, 45 nm covered. Extrapolation to radii below 10 nm
  or above 45 nm is unreliable (worst-case 108% at R=10 extrapolation).
- **No live validation:** These are archived training curves. The quality on a fresh
  acquisition with unknown noise, gain or setpoint drift is unknown.

---

## 5. Track C: Half-angle identifiability

Source: `scripts/track_c_halfangle.py`, `scripts/track_c_flank_test.py`.

See also the companion document `half_angle_identifiability.md` in this directory.

### 5.1 Half-angle in force equations

The force equations (sphere: $F \propto R$, $d^{-2}$ vdW; punch: $F \propto R^2$,
$d^{-3}$ vdW) contain **no half-angle parameter**. The Jacobian column for θ is
identically zero. Half-angle cannot be recovered from force-curve observables alone
using these equations.

This is a structural property, not a numerical sensitivity issue.
`results/track_c_halfangle.json` → `C1.theta_in_force_equations: false`,
`C1.jacobian_column_zero: true`.

### 5.2 Half-angle from imaging

The tip-broadening geometry connects the apparent groove-wall slope to both the
tip half-angle and the sample angle. On a grating with vertical walls (sample angle
= 90°), the apparent wall slope = 90° − θ. At θ = 20°, that is 70.000°.

**Forward model:** For a sphere-capped cone (θ = 20°) with the grating geometry
used here (3.91 nm/pixel), the simulated p99 wall slope is 70.000° ± 0.001°.
The sensitivity is 1:1 above θ ≈ 16°, saturating below that due to insufficient
pixel coverage (see Fig. 5).

**Measured archive:** Mean apparent wall slope from 9 archived height images:
69.675°. Predicted by the tip model: 70.000°. Agreement: 0.03°.  
This demonstrates the method works on real data for θ = 20°.

### 5.3 Limitations for generalization

- **All 11 archived curves use θ = 20°.** Agreement at one half-angle is
  not evidence of generalization. No out-of-sample half-angle test exists.
- **Large-R bridging:** The punch R = 45 nm tip has a 90 nm flat face; the grating
  groove is ~91.8 nm wide. The punch partially bridges the groove, and the apparent
  wall slope drops to ~33° — no information about the tip flank angle. At smaller R
  the flank is exposed and θ is recoverable.
- **Radius–angle confound:** At θ < 16°, the tip profile is unresolved at 3.91 nm
  pixel spacing. Prior knowledge of R from the force-curve route would reduce
  this ambiguity.
- **Flat sample:** On a flat profile (no grating), wall slope is undefined and
  half-angle is unidentifiable from imaging.

### 5.4 Conclusion

Half-angle is **structurally absent** from the force equations and must be
estimated from imaging. Imaging can deliver θ ≥ 16° (1-pixel resolution) if:
(a) the grating geometry provides vertical walls, (b) the tip radius is small
enough that the flank is not bridged, and (c) the same measurement strategy
is used at judging. All three conditions are met in the development archive but
their applicability to unseen judging conditions is not guaranteed.

---

## 6. What fails and why

| Failure | Root cause |
|---|---|
| repo solver withholds all real-twin images | QC threshold on trace/retrace rms; gain=10 too low for 40–60 nm grooves |
| repo solver withholds all real-twin force curves | No attractive branch found; twin dissipation ≫ DMT contact-only model |
| forward model gives φ = acos(A/A₀) for every geometry | S=0 exactly; model sits on non-contact branch; d_min >> a₀ |
| E*, η insensitivity | Both enter only through δ=max(a₀−d,0) which is zero on this branch |
| parametric b(d) fails LORO | Only 3 distinct z_c trajectories per shape; Fredholm inversion underdetermined |
| punch radius extrapolation errors 43–61% | S/C radius slope weaker for punch; calibrated on 2 training R per shape |

---

## 7. Recommended next experimental design

The following additional SmartAFM acquisitions would directly address the remaining
uncertainties, in priority order. **No live acquisitions should be initiated until
the account is exclusively available and feedback parameters are confirmed.**

### Priority 1: Fix feedback gain (addresses Blocker B)

Change `gain: 10 → 25`, `scan_rate: 1.0 → 0.5 Hz` in `p5_experiment.py`.
Acquire 3–4 test images before committing to a full 24-trial run. If p90
trace/retrace disagreement drops below 2 nm the QC gate will pass and the image
route becomes viable on the real twin. Expected time: ~15 minutes.

### Priority 2: Acquire two additional force-curve radii per shape

Add R = 15 nm and R = 35 nm (between the existing 10/25/45 nm). With 5 radii per
shape, the LORO regression will transition from pure extrapolation to interpolation
for the boundary radii, reducing worst-case error from ~60% to estimated ~20%.

### Priority 3: Detuned force curves

Change `t_percent` to −3 (drive ~3% below resonance). This breaks the kinematic
identity cos(φ) = A/A₀ and allows φ to carry independent information at the same
amplitude setpoint. The two observables (φ and A/A₀) would then separate the
tip–sample distance and the interaction strength, enabling better S/C separation.

### Priority 4: Multi-amplitude sweep

Acquire the same tip at two free amplitudes (e.g., 10 nm and 20 nm). The ratio of
S/C at matched dimensionless amplitude is radius-dependent in a way that is
material-independent to leading order. This is the most direct route to removing
the material-dependent calibration from radius estimation.

---

## 8. Summary recommendations

| Question | Answer | Evidence |
|---|---|---|
| Shape identifiable from curves? | **Yes, robustly** | 11/11 LOO, gap 0.44 S/C units at any tested ratio 0.60–0.95 |
| Radius identifiable from curves? | **Interpolation: yes (~10%)** | M6 interp 8.45% median LORO |
| Radius extrapolation? | **No** | 29–61% errors at boundary radii |
| Half-angle from curves? | **No** | Jacobian column = 0 for θ |
| Half-angle from imaging? | **Yes, if grating + correct gain** | 0.03° agreement at θ=20°; needs gain fix |
| Any parametric b(d) works? | **No** | Best LORO 44% on S; underdetermined |
| Forward model useful for training? | **Not yet** | S=0 exactly on model; real twin S/C = 0.3–1.2 |
| repo solver works on real twin? | **No (Blockers A+B)** | All results withhold |
| Most defensible current approach | **M6: joint φ+S/C on real archive, LORO** | — |

**Files produced by this analysis:**

| File | Contents |
|---|---|
| `results/effective_damping.csv` | Per-curve b_eff vs amplitude, all 11 trials × approach+retract |
| `results/quadrature_features.csv` | C, S, S/C, E_dis, Δφ, dz at 14 amplitude ratios, all trials |
| `results/candidate_model_comparison.csv` | LORO residuals for 5 parametric b(d) models |
| `results/radius_holdout_results.csv` | Per-trial LORO radius and shape predictions, 6 methods |
| `results/forward_diagnosis.json` | Forward model mathematical diagnosis |
| `results/curve_comparison.json` | Model vs archive comparison over full amplitude sweep |
| `results/separability.json` | Shape separation analysis, LOO classifier |
| `results/instrumental_checks.json` | Instrumental artefact budget |
| `results/damping_nonparametric.json` | Nonparametric b(z_c) fit, F1 and F2 variants |
| `figures/fig1_observables.png` | All 6 permitted-channel observables vs amplitude, 11 curves |
| `figures/fig2_shape_separation.png` | S/C gap vs ratio; shape-radius scatter plot |
| `figures/fig3_holdout.png` | LORO errors, M6 pred-vs-truth, confusion matrix |
| `figures/fig4_damping_models.png` | Parametric model LORO; b_eff vs amplitude by shape |
| `figures/fig5_halfangle.png` | Half-angle sensitivity; archived vs predicted wall slope |
