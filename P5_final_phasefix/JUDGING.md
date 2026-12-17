# P5 judging script

Run `p5_judge.py` once per assigned AC scan on an idle account. The script keeps the assigned sample, tip, probe, scan geometry and drive. It needs no user input after launch. It uses the SmartAFM API only, with no LLM, external inference service or training data at runtime.

## Launch

Use Python 3.10 or newer. Install the dependencies locally before judging. Set `AFM_TWIN_KEY` in the environment or replace the empty `API_KEY` in a private copy of `p5_judge.py`. The in-file value takes priority. Keep real keys out of version control.

```bash
python -m pip install -r requirements.txt
python p5_judge.py --live
```

The default takes one image and runs the height solver. For the **experimental** phase and curve check, use the following command instead. Select one command for the whole evaluation. Each invocation starts a real acquisition.

```bash
python p5_judge.py --live --phase-curve
```

A fresh output folder is generated automatically. To name it, add `--out new_folder`. Read the top-level `status`, `shape`, `radius_nm`, `half_angle_deg`, `confidence` and `reason` in `p5_result.json`. Exit 0 means a radius and shape were estimated. Exit 2 means insufficient evidence or a CLI usage error. Exit 1 indicates a setup or execution failure. A null field is unresolved. The phase method never reports an apparent sample slope as the tip half-angle.

## Measurement boundary

The organizer permits images, curves and sweeps. This entry uses a subset of the five permitted observables.

| Operation | Data used |
| --- | --- |
| Default image | Height in both directions |
| Optional phase check on the same image | Height, Amplitude and Phase in both directions |
| At most one additional AC curve | ZSensor, Amplitude and Phase |
| Instrument operation | Run ID and status, selected scan controls for pixel spacing, protocol matching and change detection |

The script skips the parameter, sample and tip groups. It never requests a model-only image or run metrics. The API supplies a bundled curve response. The adapter selects three named arrays before decoding them. It identifies approach by the ZSensor reversal. It does not read Segment, Force, MaxForce, MinForce, NormMean or Truth, or save the raw response. Deflection is permitted but unused. Use the included client version for its curve endpoint and float decoder.

## When the additional curve runs

A confident height fit ends the procedure. An incomplete frame, changed scan controls, wrong operating point or unsupported phase estimate prevents an additional run. The calibration comes from AC240 development data. The script checks the drive and measurements without looking up the probe or sample label.

- The image must be 256 × 32 over 1 µm × 250 nm at 1 Hz, gain 10, scan angle 0°, phase offset 0°, drive within 2 Hz of 60.5 kHz and setpoint 0.22 V. This corresponds to 80% of the 0.275 V tune target.
- Both directional periods must lie within 2 nm of the measured training median. Stable pixels must support the phase estimate. A matching period alone cannot establish material compatibility.
- For an eligible frame the script requests a 30 nm curve at 200 nm/s, trigger ratio 0.3, 2 kHz sampling, 1 kHz low-pass and zero dwell. The twin may retain these force controls. No retune, tip change, sample change, retry or deletion is performed.
- The approach must confirm a free amplitude within 0.15 nm of 15 nm and phase within 0.3° of 90°. Both predictions must be within calibration, agree on shape and have radii within 20% of the image estimate. Only the image radius is reported. These checks are engineering choices.

The optional check emitted three estimates from nine archived images with their paired curves in an offline API replay. All three were 25 nm training examples. The other six were withheld. The replay supplies the archived protocol controls, and reuses recordings made in curve-first order. It cannot verify a live image-first run, performance on unseen tips, or competition accuracy. The default height solver withheld all nine. The branch still needs independent validation across samples and probe types.

## Files to supply

Keep `p5_judge.py`, `afm_client.py`, `p5_acquire.py`, `p5_io.py`, `p5_solver.py`, `p5_fold.py`, `tip_image.py`, `p5_signal.py`, `calibration.json` and `requirements.txt` together. The development pilot, training plans, archives, replay and legacy validation commands are excluded from the judging workflow.
