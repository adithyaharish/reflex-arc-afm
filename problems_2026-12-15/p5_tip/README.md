# Problem 5: blind tip estimate (v3, 15 Dec 2026)

**Task (rubric):** "Estimate the tip radius, half-angle and shape from scans of **whatever sample is selected**." **Scored on** the error against the true tip. So the judges pick the sample; the script must not rely on TipCheck alone.

**Status (v3, after reading the real twin):**

| Case | Result | Evidence |
|---|---|---|
| Sphere tip on TipCheck, fake twin | Radius within 0–20 % (AC240 25 nm → 24.9; AC160/AC55 7 nm → 5.6) | `run_p5.py --fake`, 3 probes |
| Sphere tip on TipCheck, **real twin** | Radius **30 nm for a true 25 nm** (see "effective tip" below) | 3 twin images, AC240, 2026-12-15 |
| Half-angle | Comes out as the **sample's** facet angle (~30°) whenever the tip is sharper than that (twin presets: 20°) | Twin TipCheck facets are ~30° from vertical |
| Punch tip (twin `tip_shape='punch'`) | **Works** on the real twin (2026-12-15 afternoon): punch chosen, R 24.7 nm (400 nm, 256 px) and 26.2 nm (200 nm, 128 px) for a true 25 nm | glitches removed by trace/retrace merge with column interpolation; punch radius from where the envelope stops being flat |
| Gratings, flat, stiff/soft | **Not supported yet** (the method needs high points sharper than the tip) | Simulator: radius off 35–500 % |

## Files

| File | What it does |
|---|---|
| `run_p5.py` | **The entry script** on the twin API (`--fake` runs it on our offline fake twin). Keeps the sample the judges selected (`--profile keep`, default). Writes `p5_result.json` |
| `tip_estimate.py` | numpy only. `estimate_tip(trace, dx, dy, retrace=retrace)` returns the estimated tip shape and the fitted radius, half-angle and shape |
| `eval_p5.py` | Evaluation in simulator v4 (`P5_MODE=ideal` or `scan`, `P5_SAMPLE` = tipcheck, lamellar, ...) |

## What the real twin showed (2026-12-15)

| Fact | Value | How we know |
|---|---|---|
| Tip shapes | `sphere` (sphere-capped cone) and `punch` (flat end of radius `tip_radius`, then the cone). **No pyramids** | `afm_settings_help`; a punch image fits the flat-end model best (rms 2.6 nm vs 3.8 nm for the best sphere) |
| Tilt | `tilt` (11°) acts on the lever, not on the tip geometry | The image fits an untilted tip better (rms 3.1 nm vs 4.7–5.8 nm tilted) |
| TipCheck | Dense faceted grains: ~200 apexes per µm², relief ~85 nm, facets at ~45° and ~60° from horizontal | The twin's Truth channel, 400 nm frame |
| **Effective tip in gentle mode** | The image equals the true surface dilated by a tip **~6 nm wider** than the true one (best fit R 31 nm for a true 25 nm), at setpoints 80 % and 50 % | Height vs. Truth dilated by model tips, 2 images |

The wider effective tip is expected physics: in attractive (gentle) AC mode the tip never touches; it stays a few nm above the surface, so the image is the surface traced by a slightly larger tip. Our radius is the radius of that **effective** tip.

## What `run_p5.py` does

1. Keeps the selected sample (or `--profile TipCheck`). Tunes, measures the amplitude sensitivity from an AC force curve, and sets the free amplitude to 15 nm.
2. Scans one 400 nm frame at 256 × 256 (about 1.6 nm pixels), 2 lines/s, setpoint 0.8, choosing the integral gain line by line with the problem 4 rule. That is 128 s of simulated scan time (about 7 min of twin computing time).
3. Drops the lines before the gain settled, then estimates the tip from trace and retrace together.
4. Writes radius, half-angle, shape (`sphere` or `punch`), the full estimated shape and a note on what the numbers mean.

## The method (`tip_estimate.py`, v3)

1. **Clean the image.** Trace and retrace are averaged, except where they disagree by many nm (scan glitches occur in one direction only; the lower value is kept). One-pixel spikes on flat ground are removed.
2. **Shape bound.** At a high local maximum `s` the tip touches with its apex, so for every offset `o`: `z(o) >= I(s) - I(s - o)` (Villarrubia 1997, J. Res. NIST 102:425). Safeguards: apex snap (paraboloid fit; for a flat top, the plateau centre), convexity cut along each ray, 2nd largest bound per offset.
3. **Radial envelope.** The twin's tips are axially symmetric, so the tightest bound in any direction holds in all directions: per 1-pixel ring, the largest bound.
4. **Fit.** Radius from the apex rings only (inside 0.7 R, where the sphere is the whole story for any half-angle up to 45°), with a one-sided loss. Half-angle = the bluntest cone that stays above every ring (the standard outer bound of blind reconstruction). Punch only if it explains the apex clearly better than the sphere.

## Results

| Test | Radius | Half-angle |
|---|---|---|
| Simulator, ideal images, twin-like TipCheck grains, 8 random tips 7–35 nm | median error **5 %** | median error 15° (grains limit it, as on the twin) |
| Fake twin, full `run_p5.py`: AC240 (25 nm) / AC160 (7 nm) / AC55 (7 nm) | 24.9 / 5.6 / 5.6 nm | 31–32° (true 20°) |
| Real twin, AC240 (25 nm, 20°), TipCheck, 400 nm, 256², setpoint 80 % | **30.1 nm** (effective tip ~31 nm) | 29° (sample-limited) |

## Limits (read before trusting a number)

- **Effective vs. true radius.** On the real twin the radius comes out ~5–6 nm too large in gentle mode (above). A correction (subtract the tip–sample gap measured from a force curve) is possible but not built or tested yet.
- **Half-angle is an upper bound.** It is the true value only if the sample has flanks steeper than the tip. The twin's TipCheck facets (~30° from vertical) are blunter than its preset tips (20°), so on TipCheck we report ~30°. Steep grating sidewalls (lamellar, `sidewall` 85°) would show it, but gratings are not handled yet.
- **Small tips need small pixels.** 7 nm tips at 1.6 nm pixels came out 5.6 nm. A second, smaller frame when the first radius is under ~12 nm would help (not built).
- **Punch tips (fixed 2026-12-15 afternoon).** At every grain apex the flat end gives a glitch 2–55 nm high in one scan direction, about 3 lines tall. `merge_trace_retrace` now replaces pixels where trace and retrace disagree by column interpolation from clean lines, and the punch fit takes the radius where the envelope stops being flat. Twin: 24.7 and 26.2 nm for a true 25 nm; the half-angle stays an outer bound (31-40 deg, sample-limited).
- **Other samples.** Gratings, flat and stiff/soft need the full Villarrubia refinement (edges as well as maxima), which is not built yet.

## Open questions for the organisers

- In what form should the tip be reported (radius, half-angle and shape name, or a full shape array)?
- Is the "true tip" the tip parameters (`tip_radius`, `half_angle`, `tip_shape`), or the effective tip the image shows?
