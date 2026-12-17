# P5 final | What the checks establish

**Recommendation.** Use raw measured images first. Use the curve option only if allowed and the calibration can reasonably transfer. Keep force settings independent of P5 until the estimator has been checked on unknown samples. An unresolved result must never be interpreted as a sharp tip or a safe force.

## Comparison on the same development images

A pass requires the correct shape and absolute radius error at most 15%. Every image stays in the denominator. The team selected this tolerance for engineering evaluation.

| Method | Passes / 12 | What was evaluated |
|---|---:|---|
| Previous P5_fixed | 6 | Original image branch without spectroscopy |
| Prior fold comparison | 7 | Independent numerical reproduction of the teammate's blind method |
| P5 final | 12 | Revised blind image estimator with held-out checks |

The two historical numbers are from the earlier offline comparison. They are not measurements from the live scripts. The benchmark bundled here reruns the final estimator. These 12 synthetic cases informed the design. They are useful regressions, not a general accuracy estimate. The 10 nm sphere at 2 µm and 4° previously yielded an incorrect 43.79 nm punch. The final output was a 9.995 nm sphere. A 45 nm sphere at 1 µm and 4° previously drove the fold comparison to its 1.5 nm lower bound. The final estimate was 44.99 nm.

## Other synthetic checks

The independent image generator performs discrete dilation of a fine periodic profile. The estimator fits a continuous model. They share idealized geometry and assume the same family of tips. The reported accuracy is specific to that setup. No measured twin files came with either original test package.

| Set | Pass | Wrong answer | Withheld radius |
|---|---:|---:|---:|
| Varied grating, sphere | 10 | 0 | 2 |
| Varied grating, punch | 0 | 0 | 12 |
| Stress grating, sphere | 12 | 0 | 0 |
| Stress grating, punch | 0 | 0 | 12 |
| Irregular point-like peaks, both shapes | 4 | 0 | 4 |
| Sine and sawtooth, one each | 0 | 0 | 2 |
| Separate ideal AC curves, three probes | 15 | 0 | 3 |

The varied set includes different groove geometries, angles, tilt and noise. It was used during development. Its two sphere withholds were 7 nm tips. The later stress set adds directional lag, blur, pixel noise and line offsets. The synthetic peak test is deliberately simple. It cannot stand in for a full TipCheck scan. The three withheld force cases were sharp spheres. Their curves did not justify a stable two-model decision near the distance cutoff.

## The same 24 stress images with an optional fallback

These rows reuse the stress images. The 12 spherical estimates came from images. Each of the 12 unresolved punch images received one synthetic curve generated for the same nominal tip. The generated force data are separate analytic fixtures, not force and height acquired from a coupled physical scan.

| Assumption | Pass / 24 | Wrong radius | Withheld radius |
|---|---:|---:|---:|
| Image alone | 12 | 0 | 12 |
| Matching effective H | 24 | 0 | 0 |
| Effective H increased 40%, unreported | 12 | 12 | 0 |
| Same change, supplied 40% bound | 12 | 0 | 12 |

The last case retains shape information. In the third case the punch radius was biased high by about 18.3%. The 40% change is an intentional stress assumption. We have no evidence that the twin uses that change. The program cannot infer a material correction from the same ambiguous measurement. Supply a bound only when justified by independent data. A bound can prevent an unsupported answer, but cannot recover the unknown radius.

## What still needs improvement

1. Test the same hidden tip across real twin samples. Freeze calibration first. Report coverage and errors separately by sample, radius and probe. Start with saved frames that need no new scan.
2. Check sharp tips and nonperiodic surfaces. The morphology branch rejects cases where peak and opening fits disagree. More representative frames are needed before adjusting these thresholds.
3. Test the acquisition code on a dedicated twin. The mocks verify the one-image, at-most-one-curve budget, failure handling, permissions flags and restoration checks. They do not verify server timing, schema differences or real changes of account ownership.
4. If the rules permit a second measurement, a known-width calibration structure or independent material reference would constrain the punch ambiguity. When neither is available, leave the radius unresolved.

## Files and scoring

`benchmark_results.csv` has 160 rows, including the same 24 stress images repeated under three separate calibration scenarios. Do not average all rows. `checks_data.py` contains the image generators and fixed seeds, `synthetic.py` the curve examples and `benchmark.py` the scorer. The estimator receives measurement arrays and scale only. A numerical candidate inside diagnostics may be rejected. Evaluate top-level outputs.

The algorithm uses the full image to initialize the dominant period and estimate noise. It fits the nonlinear edge model on one pixel subset, checks predictions and refits on disjoint pixels, using the other scan direction when available. This checks internal consistency. It does not constitute independent experimental validation.
