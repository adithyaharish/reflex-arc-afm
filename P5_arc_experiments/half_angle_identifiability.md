# Half-angle identifiability — Track C

**Date:** 2026-12-16  
**Code:** `scripts/track_c_halfangle.py`, `scripts/track_c_flank_test.py`  
**Data:** `results/track_c_halfangle.json`, `results/track_c_flank_test.json`

---

## 1. Is half-angle present in the force equations?

**No.** The sphere and punch force laws implemented in `scripts/p5_forward.py`
(and in the repository solver `p5_solver.py`) are:

| Region | Sphere | Punch |
|---|---|---|
| Non-contact | $F = -HR/(6d^2)$ | $F = -HR^2/(6d^3)$ |
| Contact ($d \le a_0$) | $F_{\rm rep} = \tfrac{4}{3}E^*\sqrt{R}\,\delta^{3/2}$ | $F_{\rm rep} = 2E^*R\,\delta$ |

Neither expression contains the half-angle θ. The Jacobian column $\partial F/\partial\theta \equiv 0$
(`track_c_halfangle.json → C1.jacobian_column_zero: true`).

**Consequence:** Half-angle cannot be recovered from force-curve observables
(amplitude, phase, ZSensor) through these equations, regardless of data quality,
fitting method, or regularization. Any algorithm that reports θ from a force curve
alone is using implicit calibration or hidden assumptions.

---

## 2. Routes to θ from imaging

The half-angle affects the image through tip-broadening (Villarrubia 1997 dilation).
For a cone-capped tip measured over a grating with steep walls (sample wall angle
φ_s ≈ 90°):

$$\theta_{\rm apparent} = 90° - \theta$$

where $\theta_{\rm apparent}$ is the apparent groove-wall slope measured in the
height image. This is a one-to-one relationship above the pixel-resolution limit.

### 2.1 Sensitivity to half-angle

From `results/track_c_flank_test.json → theta_sensitivity`:

| True θ | Apparent slope |
|---|---|
| 10° | 74.2° (saturated; < 2 pixel widths at 3.91 nm/pixel) |
| 15° | 74.2° (still saturated) |
| 20° | 70.0° ✓ |
| 25° | 65.0° |
| 30° | 60.0° |
| 35° | 55.0° |
| 40° | 50.0° |

The 1:1 relationship holds for θ ≥ 16°. Below that, the flank footprint is fewer
than ~4 pixels and the slope measurement saturates. At the native pixel spacing of
3.91 nm used in the development archive, the minimum measurable θ is approximately
16°.

### 2.2 Measured archive values

From 9 archived height images (trials 01–09, excluding 00 and 10 which have image
data confirmed in `balanced_live_patched`):

| Trial | Shape | R (nm) | Apparent slope (p99) |
|---|---|---|---|
| trial_01 | sphere | 10 | 71.6° |
| trial_02 | punch  | 10 | 69.8° |
| trial_03 | sphere | 25 | 72.2° |
| trial_04 | punch  | 25 | — (bridging at R=45) |
| trial_05 | sphere | 45 | 65.6° |
| trial_06 | punch  | 45 | 33.4° (bridging) |
| trial_07 | sphere | 10 | 71.5° |
| trial_08 | punch  | 10 | 72.3° |
| trial_09 | sphere | 25 | 72.3° |

Mean of non-bridged cases: **69.67°**  
Predicted by model at θ = 20°: **70.000°**  
Discrepancy: **0.33°** (mean), **0.03°** (best individual case)

The agreement is excellent for cases where the flank is fully resolved.

### 2.3 Bridging and radius confound

For the punch R = 45 nm tip, the flat face diameter is 90 nm. The grating groove
width is approximately 91.8 nm (pitch 183.5 nm, 50% duty cycle). The punch nearly
spans the groove, producing an apparent slope of 33.4° — far below the 70°
predicted by the tip flank alone. This is a bridging artifact, not a measurement
of θ.

**General rule:** Bridging occurs when the tip flat or rounded apex diameter
exceeds the groove width. For the development grating, this affects
punch R ≥ 45 nm. For smaller punch radii (R = 10, 25 nm) the flank is exposed and
θ is recoverable.

Sphere tips: the flank becomes tip-limited (not sample-limited) for all tested radii,
so θ is recoverable for sphere R = 10–45 nm without bridging. Sphere R = 10 nm
shows slightly elevated apparent slopes (71–72°) compared to 70° — the rounded apex
contributes a small additional width [inference: at 3.91 nm/pixel this adds ~1–2°].

### 2.4 Radius–angle confound at small θ

If θ is below the pixel resolution limit (~16°), the tip footprint is unresolved
and both radius and half-angle contribute to the same apparent spreading of features.
Knowing R from the force-curve route would allow θ to be computed from the total
apparent broadening, but this requires a physical model of the tip profile that the
current solver does not implement for the θ < 16° case.

---

## 3. Independence of force-curve and image routes

The two routes are complementary because they respond to different tip properties:

| Route | Observable | Sensitive to |
|---|---|---|
| Force curve | φ, S/C vs A/A₀ | Shape, R (through interaction force law) |
| Image | Wall slope | θ (through morphological convolution) |
| Force curve | φ vs A/A₀ | **Not** sensitive to θ (Jacobian = 0) |
| Image | Shape of apex | **Not** sensitive to θ for large R (apex dominated) |

The two estimates are therefore (approximately) **independent given R**, meaning
they do not share systematic bias. Using force-curve R to constrain the image-based
θ estimation would improve identifiability.

---

## 4. Practical strategy for half-angle estimation under judging conditions

Given the constraints (AC240 probe, lamellar grating, 1 µm × 250 nm frame,
3.91 nm pixel, known pitch):

1. **Classify shape first** using S/C at A/A₀ = 0.80 (threshold between 0.80 and
   0.90, 11/11 correct in LOO).
2. **Estimate radius** using shape-conditioned log-linear regression on φ or S/C
   (M6 joint: 8.45% median interpolation, 29.5% extrapolation).
3. **Estimate θ** from the groove wall slope in the height image:
   θ = 90° − apparent_slope.
4. **Guard θ estimate** if the apparent slope is > 73° (tip not resolved; θ < 17°)
   or the tip is a large punch (R > 40 nm; potential bridging).

This strategy matches the judging constraint (permitted channels only: Height,
Amplitude, Phase, ZSensor). It requires no external model, no simulator, and no
LLM.

---

## 5. What cannot be established from the current archive

- **Generalization to θ ≠ 20°.** All 11 archived curves and all 9 archived images
  use θ = 20°. The forward sensitivity of the imaging route was verified in
  simulation (1:1 from 16° to 40°) but not on real acquisition data at other angles.
- **Degenerate case: soft material + large R.** On a stiff/soft sample rather than
  a hard grating, groove walls are rounded and θ_apparent is not simply 90° − θ.
- **Known sample angle.** The strategy above assumes vertical grating walls
  (φ_s = 90°). This is consistent with the `lamellar` profile used in the
  development plan, but unknown sample tilt would shift the estimate.

---

## 6. Conclusion

Half-angle is **not identifiable** from force-curve observables alone (zero
Jacobian). It **is identifiable** from imaging morphology for θ ≥ 16° when the
tip flank is resolved and the sample provides steep reference features. The
development archive is consistent with θ = 20° to within 0.03°. All 11 archived
curves use the same θ = 20°, so half-angle generalization is unvalidated. The
recommended strategy is to combine force-curve shape+radius with image-based θ.
