# P5 phase experiment and replay

The AC240 phase experiment runs separately from the default solver. It estimates shape and radius from settled pixels in a matched scan. The apparent wall angle is diagnostic. The reported tip half-angle remains null because the sample wall and the tip can produce the same observed slope.

## Reproduce the measured results offline

From `P5_final_phasefix`, run these with the repository dependencies installed.

```bash
python p5.py test
python p5_replay.py --out replay_01
python p5_signal.py balanced_live_patched/trial_03/image/height.npz \
    --probe AC240 --free-nm 15 --sp 0.8 --free-phase-deg 90 --phase-offset-deg 0
```

Choose a new output directory for each replay. It uses the saved measurements under this folder and the sibling `P5_final` and `p5_fold_test` directories. No server access or key is required. The optional `--previous /path/to/twin_force_topup.jsonl` reads an earlier fixed-tip calibration file for a separate sensitivity check.

The single-frame example checks the installation using a training frame. Its result is distinct from the held-out prediction. Only use the frozen calibration for a matching grating, probe, drive, phase reference, frame geometry and setpoint. The acquisition arguments are supplied by the caller. The estimator cannot verify an unknown material or instrument offset. Exit 2 means a withheld result. Diagnostic candidates must not be scored as accepted estimates.

## What the replay measures

| Analysis | Result on the saved development data |
| --- | --- |
| Three 25 nm sphere references | 96, 96 and 97 consecutive positive C points. The p90 of absolute S/C is 0.588, 0.586 and 0.590, above the 0.40 limit. |
| Nine balanced images | Eight fail the original p95 height mismatch check. One fails the held-out grating fit. |
| Continuous pitch estimate | 183.50 to 183.88 nm. The coarse five-cycle bin over 1 µm represents 200 nm. |
| Phase-based image candidates | 9/9 shape matches, median absolute radius error 5.26%, worst 9.13%. Only three candidates are within the calibration interval of their fold. |
| Curve candidates | 10/10 shape matches, median absolute radius error 11.16%, worst 42.51%. Trial 10 has a curve only. |
| Full-data calibration | 5/9 training frames pass the experimental image checks. This is in-sample coverage. |

The study uses a single grating protocol and six unique shape/radius combinations, all at 20° half-angle. The method was developed after inspecting this archive. Holding out an entire radius removes its samples for both shapes and orientations during calibration. This does not remove bias from method selection. Six image predictions extrapolate. There is no independent score for the new method.

### How to read the outputs

- `force_audit.csv` records the same branch measurements as the solver. For diagnosis only, the replay compares the two force laws even when quadrature is excessive. Both fits are poor on the references. Positive C alone cannot prove an entirely noncontact interaction.
- `image_radius_holdout.csv` uses the median of paired phase averages on aligned trace and retrace pixels. Both amplitudes must be within 0.25 nm of 12 nm, and centered height disagreement must be below 0.20 nm. At resonance the feature is `(sin(phi) - 0.80) / (-cos(phi))`, with phase in radians. A split separates the two shape families. Each family has a linear fit from that feature to log radius, giving equal weight to each geometry. The table separates fold predictions, full-data guards and simulated phase offsets. Adding 0.5° changed some radius estimates by almost 59%.
- `curve_radius_holdout.csv` uses the mean of three median S/C values at amplitude ratios from 0.60 to 0.90. `flat_transfer.csv` uses no 25 nm training examples. Two on-resonance flat references give 24.39 and 24.52 nm. The detuned reference is outside the calibration domain.
- `feedback_control.csv` fits the amplitude correction on the first 16 rows, then checks the other 16. Median p95 mismatch drops from 9.70 to 4.35 nm. The original solver still rejects all nine corrected frames.
- `flank_checks.csv` compares pooled, trace and retrace slopes on three archived fold images and 48 synthetic tests. The three target angles are reconstructed from the original default seed 7. The rounded values match the recorded log. Some apparent angles follow the sample even when scan directions agree.
- The replay writes a new `calibration.json` under the selected output directory. The frozen calibration beside the scripts stays unchanged. The old solver's sphere reference is a separate file format.

The curve feature now uses the measured ZSensor turnaround. On the ten balanced curves it reproduces the earlier Segment-based feature without reading Segment. The force audit alone retains the legacy branch detector to reproduce the original failure. The frozen image map also includes the measured median pitch. Both directions are checked before a guarded prediction is released.

## Optional live workflows

Use [the judging workflow](JUDGING.md) for the restricted channel set. The commands below are for development.

The assigned-sample command `python p5.py scan --live --save-ac --out assigned_new` records Height, Amplitude and Phase in both directions using one scan. It keeps the original estimation logic. The saved frame can be analyzed offline if it matches the calibration.

On a dedicated validation account, `validate --images --continue-images` records a failed reference and continues scoring images alone. It still collects curves. Omitting the new option preserves the default stop on failed calibration.

### Eight-image development pilot

This changes the tip, probe, sample and acquisition settings. Use only with exclusive access and sufficient server capacity. It is separate from the assigned-sample entry. The pilot uses the official client and AFM_TWIN_KEY. Only the mock has been tested.

```bash
python p5_pilot.py --live --dedicated-account --change-tip-and-sample --out pilot_new
```

The first and last 25 nm sphere controls bracket six test images with both shapes at 14, 32 and 40 nm and half-angles of 14°, 27° and 36°. The script requests eight auto-tunes and eight AC240 images without force curves. It preserves the original 1 µm, 256 × 32, 4:1 grating protocol at gain 10, 1 Hz, 0.275 V resonant tune target and 80% setpoint. The free amplitude and phase are nominal assumptions of 15 nm and 90°. It records predictions before scoring and does not delete runs.

A control phase drift above 0.1°, a missing prediction, a shape error or a radius error over 15% fails the pilot. These are proposed engineering checks. A pass does not establish half-angle accuracy or competition performance. If restoration is unverified, compare `restoration.json` and `before.json` with the idle instrument before any further changes.
