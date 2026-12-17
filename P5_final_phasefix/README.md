# P5 final | Blind AFM tip estimation

This package estimates **sphere or flat punch** and **radius in nm**. The offline estimator accepts a force curve, a measured height frame, an existing v6/v6.1 image result, or both types of evidence for the same tip. It can decline a result. No training, GPU, ARC session or SmartAFM credentials are needed for offline use.

**Use the assigned sample.** One measured image is the default. The operator estimates repeat spacing and orientation automatically. It fits folded edges on periodic structures and checks the shape against separate pixels. It compares peak and opening methods on irregular features. Strongly directional images with inadequate evidence cannot fall through to a generic radius guess. A force curve is an optional additional measurement. See `RESULTS.md` for accuracy, omissions and failure cases.

## Judging

Use [the Python judging entry](JUDGING.md) for the assigned sample. It accepts a replaceable key, keeps training separate and filters the API response before decoding curve channels. The default uses one height image. The optional `--phase-curve` workflow also checks amplitude and phase and can request one AC curve when the scan matches the calibration.

## Measured replay and experimental phase estimator

[Run the offline replay, inspect the calibration limits, or prepare the development pilot](SIGNAL.md). The phase experiment is separate from the default estimator. It uses only measured image channels and supplied acquisition conditions. Half-angle remains unresolved on arbitrary surfaces.

Replaying the archived SmartAFM references with the measured phase direction of +1 gives 96, 96 and 97 consecutive positive in-phase samples. The references fail the quadrature check. Their p90 absolute S/C exceeds 0.40. Rejections now preserve window size, force range, phase and ratio diagnostics. Keep the existing acceptance thresholds.

## Phase direction

Use the independent tune sweep to determine the phase convention. Inferring the sign from a fit can incorrectly reverse a repulsive contribution.

- `phase_sign` (optional, `1` or `-1`) can now be given in lever JSON and is stored in `curve.npz`. `1` means phase rises with drive frequency through resonance, as in `synthetic.py`. Left out, it is `1`, as before.
- `validate` reads the direction from each trial's auto-tune, writes it into that trial's `lever.json`, and saves `tune.npz` and `phase_direction.json`. If the sweep is unclear, it keeps `1` and says so. `fits.csv` has a `phase_sign` column.
- `phase-check --live` runs one tune sweep without setting the drive, checks that settings did not change, and prints the direction. Use it to fill `phase_sign` for `observe` or `scan --allow-curve`.
- When no attractive branch is found, the reason now says whether C turned negative. The result's `diagnostics` contain the free-baseline C, the C range after the amplitude drops and the drive force scale. A failed reference also writes `trial_00/reference_failure.json`.

The phase-direction check assumes the force-curve Phase channel uses the same sign as the tune sweep's phase. Tests include numerical fixtures, saved digital-twin measurements and a mock client.

## Start here

Open a terminal inside `P5_final_phasefix` and use Python 3.10 or newer. In a Python environment with the dependencies already installed, skip the install line.

```bash
python -m pip install -r requirements.txt
python p5.py test
python p5.py demo
```

On Linux or macOS, `python3` also works. The optional `bash run.sh test` wrapper uses `.venv/bin/python` when present or `python3` otherwise. It changes to the script directory. The scripts do not install packages automatically.

The offline demo writes a 10 nm spherical-tip image result and a 30 nm flat-punch result with a synthetic fallback curve under `p5_demo`. Never transfer its synthetic reference to instrument data. The program reports tip measurements. It does not change P1, P2, P3 or the force limit.

### Optional curve-only example

Run these from a fresh folder containing the package. Every output name should be new. The first command generates synthetic curves. Never use this example reference for instrument data.

```bash
python synthetic.py demo_inputs
python p5.py calibrate --curve demo_inputs/reference.npz --radius-nm 25 --out demo_ref.json
python p5.py estimate --curve demo_inputs/unknown.npz --calibration demo_ref.json --out demo_result.json
python p5.py estimate --curve demo_inputs/short.npz --calibration demo_ref.json --out demo_short.json
```

Expect a punch near 30 nm on the third command. The last deliberately short curve should give `uncertain` and exit 2. This demonstrates the decision logic under controlled assumptions. It gives no measured accuracy on SmartAFM.

## Using your measurements

**Your teammate's saved grating trials.** Analyze a case directly. The loader reads Htr, Hrt, x and y in nm, ignoring Truth and stored labels. Nonuniform coordinates or missing rows are rejected. The same command works on the measured height NPZ format below.

```bash
python p5.py estimate --height case00.npz --out result.json
```

**Existing P5 image result.** Keep your team's original `p5_result.json` from the same tip. The new program reads only the estimate, confidence and supported angle fields. A low-confidence default sphere is rejected. Prefer raw data because the program cannot refit an imported summary.

```bash
python p5.py estimate --image-result p5_result.json --out image_only.json
```

**Saved height frame.** For a fresh reconstruction, supply an NPZ with a finite 2D `height_m` array, scalar positive `dx_m`, `dy_m` pixel pitches and optional matching `retrace_m`. Both directions must be aligned to the same physical coordinates. Use measured height, never Truth. The included v6.1 reconstruction needs at least 24 rows and columns, resolvable features and sufficient relief. The direct height route reports the effective radius without subtracting a fixed 2 nm correction across all samples. A previously generated v6.1 JSON keeps its original correction.

```bash
python p5.py estimate --height frame.npz --out from_height.json
```

**Saved force curve.** Start with an independently known spherical reference, then keep its calibration fixed. Use the lever data for each acquisition. For CSV, create a lever JSON with exactly the measured values for that curve. Keys are `k` in N/m, `Q` dimensionless, `f0` resonance in Hz and `fd` actual drive in Hz, plus optional `phase_sign` (`1` or `-1`, from `phase-check` or a `validate` trial's `lever.json` on the same instrument; never chosen to make a curve fit). For illustration only, a lever driven at resonance could have `{"k":3.43,"Q":120,"f0":60500,"fd":60500}`. An off-resonance drive must use its own frequency. No tip setting belongs in this file.

```bash
python p5.py calibrate --curve known.csv --lever known_lever.json --radius-nm 25 --out reference.json
python p5.py estimate --curve unknown.csv --lever unknown_lever.json --calibration reference.json --image-result p5_result.json --out combined.json
```

Drop `--image-result p5_result.json` for a curve alone. Replace it with `--height frame.npz` for direct image processing. Only pair data from the same tip. The software cannot verify tip identity. Without a reference the curve can report shape only. Calibration fails if the reference cannot be fitted as a sphere. The validation runner writes a separate frozen reference for each experiment.

- CSV requires `ZSensor`, `Amplitude`, `Deflection`, `Phase` and `Segment`. Bare units mean metres, degrees and zero for extend, one for retract. A single approach can be explicitly marked all zero. Length suffixes in parentheses or brackets may be m, nm or um, phase may be deg or rad. Do not pass volts as displacement. The code adds signed mean deflection to the oriented lever position.
- New `curve.npz` files include these five arrays in SI lengths and degrees plus the four lever scalars, so `--lever` is optional. The previous script's packed `curves.npz` lacks the full segment and lever metadata. Re-export the original curve and lever values where available.
- The offline estimator selects the measured inputs from the supplied file. The organizer allows force curves with restricted observables. The legacy curve workflow uses Segment and can store raw columns. Use `p5_judge.py` for judging.

**Transfer uncertainty.** If you have an independently justified upper bound on the percentage change in effective H, add `--h-tolerance-pct 40` to the calibrate command, replacing 40 with your bound. The code propagates the symmetric H range into a radius interval. When it would allow more than 15% error or an out-of-range radius, the force route withholds the radius. With no bound the force result stays conditional. No single curve can tell the program the correct bound. The interval covers H variation only.

### Decision rules

| Evidence | Output |
|---|---|
| Both eligible methods agree on shape and radius within 20% of the image estimate | Image estimate marked `corroborated` |
| One eligible method, other missing or rejected | Keep the eligible result and record other diagnostics |
| Conflicting shapes or incompatible radii | `uncertain`, no forced label or radius |
| Stable curve without calibration and no eligible image | `shape_only`, radius null |
| Both methods fail | `uncertain`, reasons retained |

An estimated result exits 0, an unresolved result exits 2, and a setup or execution failure exits 1. Argument errors use argparse's exit 2. Inspect `status`, `confidence`, `shape`, `radius_nm`, `reason` and `methods` in the JSON. A measured half-angle can come from image evidence only. No tilt estimate is invented.

A grating's fitted slope angle combines wall and tip effects. The diagnostic angle should not be interpreted as a measured tip angle. Only a supported image reconstruction reports a half-angle. Use the top-level result for reporting. Candidate parameters inside diagnostics can be rejected fits.

## Live use is optional

The examples in the preceding measurement section are offline. Live acquisition uses the original client at smartafm.com. Supply the key through the `AFM_TWIN_KEY` environment variable or `--key-file` pointing to a private file outside the project. Keep the key out of code, shared archives and shell history. The tests use no real connection.

**Image-first operator.** Start one image using the assigned AC scan settings. Only the scan subgroup from the settings response is retained for geometry and change detection. The estimator receives Height trace and retrace only. The live command creates a run and never calls set, tune, stop or delete. The minimum frame is 16 by 16. Run only when permitted and the account is idle.

```bash
python p5.py scan --live --out assigned_01
```

Add `--save-ac` to preserve both directions of Amplitude and Phase alongside Height in the same frame archive. This uses no additional scan.

For development, you can permit at most one current-settings curve following an unresolved complete image. This requires a frozen reference and accurate lever values. Incomplete scans and changed scan settings veto the extra acquisition.

```bash
python p5.py scan --live --allow-curve --lever lever.json --calibration reference.json --out assigned_02
```

**Phase direction.** Only when permitted and idle, `phase-check` runs one tune sweep with `auto=False`, which does not set the drive frequency or amplitude. It saves `settings_before.json`, `tune.npz` and `phase_direction.json`, and stops with an error if settings changed. Exit 0 prints the `phase_sign` to add to `lever.json`. Exit 2 means the sweep could not tell, so leave `phase_sign` out.

```bash
python p5.py phase-check --live --out phase_01
```

**One unknown tip.** Only when permitted, `observe` starts one new force curve on the account's current setup. This creates a server run. It does not call the settings, tune, stop or delete methods. It requires accurate lever data and an idle instrument. Supply the same optional image inputs as for `estimate`. Verify that your current curve settings are appropriate before use.

```bash
python p5.py observe --live --lever unknown_lever.json --calibration reference.json --out observed_01
```

**Labelled validation only.** Never use `validate` for a judged trial. It changes the probe, sample, tip, roughness, tuning and run settings on a dedicated test account. Do not use it during someone else's session. It saves the original settings first. A status check cannot reserve a shared account or prevent all races. Use exclusive access throughout. The default initial idle wait is zero. `--max-wait-min` only extends the initial check. Missing or unfamiliar status blocks writes.

```bash
python p5.py validate --plan quick --live --dedicated-account --out quick_01
```

| Plan | Reference + blind cases | Purpose |
|---|---:|---|
| quick | 1 + 4 | Original short AC240 and AC160 check |
| full | 1 + 17 | Original 15 configurations plus three AC55 trials |
| transfer | 1 + 6 | Same nominal 30 nm sphere and punch on flat, lamellar and stiff/soft |
| balanced | 1 + 24 | 2 shapes, 3 radii, 2 scan sizes and 2 slants, all combinations |

The balanced plan always measures 256 by 32 images and curves for the 24 blind cases, for 49 runs including the reference. The three other plans use curves unless you add `--images`.

Validation intentionally targets resonance (`t_percent=0`) to improve the usable distance range in this test. The previous implicit detuning may produce an ambiguous branch. This is a design choice for validation, not a verified optimum. The optional `--images` flag replaces the stepped-setpoint experiment with a constant-setpoint 96 × 96 frame per blind case in the first three plans. It checks actual measured trace and retrace amplitudes against 80% of the free amplitude and feeds measured heights to the image estimator. Use the default curve-only plan first.

The runner keeps its server runs. It never calls delete or stop. It records run IDs, raw curve columns, normalized curves with lever data and per-case results. `fits.csv` includes every scheduled trial. `summary.json` counts usable and correct-shape predictions over **all planned blind trials**, with radius errors computed on usable trials only. The reference is excluded. Aborts keep remaining cases as `not_attempted`. A failed reference ends the experiment by default. With `--images --continue-images`, a rejected reference is recorded and image scoring continues without a force estimate. This option does not suppress acquisition or restoration errors. The run returns 2 for incomplete prediction coverage and 1 for execution or restoration failure. A zero exit code means complete execution and coverage, not perfect accuracy.

If the account becomes busy, the network fails during a change or the saved state cannot be verified, the runner may leave settings changed. It stops further writes in that case. Review `settings_before.json` against the instrument only after confirming it is idle. A `verified` restore requires a fresh readback of every saved group. There is no automatic restart or automatic deletion.

## Reproduce the offline results

Run `python benchmark.py another_run.csv` for a fresh table. The bundled `benchmark_results.csv` contains every outcome, including withholds. Some rows evaluate the same image with different curve assumptions. See `RESULTS.md` before counting results.

## Limits and code map

- `p5_fold.py` adapts the team's fold-and-fit approach. It estimates a 2D grating vector, fits period, phase, ridge width, slope, tilt, depth and radius, compares a linear edge against a spherical edge and checks stability on separate pixels. A flat end shifts the apparent ridge width. Its radius cannot be recovered from an unknown ridge width alone.
- `p5.py` is the short CLI. `p5_force_spectroscopy.py` remains available for compatibility. Tests include `test_p5_integrated.py`.

- `p5_solver.py` compares exact first harmonics of the original inverse-square and inverse-cube models. It keeps gaps above 0.2 nm during fitting and checks both models for boundary solutions. The free baseline, contiguous approach, signal range, quadrature, solver convergence, error margin and two trimmed windows all affect acceptance. Defaults include 15 usable points, a 20% fit advantage and radius stability within 20%. These are initial engineering thresholds, not guarantees or official scoring limits.
- The sphere model identifies the product of interaction strength and radius. A 20% material-related change in effective H can produce a 20% radius bias for a sphere even when the fit looks perfect. The curve result is conditional on calibration transfer. The code cannot separate these effects from a single curve. The transfer plan checks this assumption on selected samples.
- `tip_image.py` contains the team's numerical v6.1 image routine separated from acquisition. `p5_io.py` handles measured inputs. `p5_experiment.py` contains the opt-in live workflows. The estimator has no dependency on the validation labels.
- `test_p5.py` uses numerical examples and an in-memory mock instrument. The tests cover the short-window regression, conflicting evidence, unit handling, three probe classes, calibration failures, phase direction (tune reading, reversed curves, file round trips, a reversed mock twin) and account protection. They do not validate real instrument behavior, accuracy on unseen samples or live API compatibility.
