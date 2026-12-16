# Simulator v5: fitted to the real AFM twin (Challenge 3.1, 2026-12-15)

Goal: the training simulator (`ac_sim_2026-12-14/ac_mode_sim.py`) should behave like the
organisers' twin before any retrain. v5 = `SimConfig(raw_phase=True, twin_geometry=True)` +
the fitted force law `TWIN_FORCE_BY_PROBE`; build it with `twin_config(params, scan)` or draw
random training worlds with `random_config_v5` (`--worlds v5` in train/evaluate).

## Data

* `data/refs/`: 18 twin runs already on the account (15 images, 3 AC240 force curves).
* `data/meas/`: the approved 12-minute set (17 force curves on AC240/AC160/AC55, tip radius
  7 and 25 nm, a 26 N/m lever, a soft sample, drive on resonance; 10 short images).
  Twin settings were restored afterwards. Settings + gzipped curve.csv only (images.h5 too big;
  re-download by run id with `afm_client`).
* `data/compare_*.txt|json`: the side-by-side tables below.

Scripts: `measure_twin.py` (the set, key from `AFM_TWIN_KEY`, restores settings),
`twin_refs.py` (summarise twin images), `compare.py` (v4 vs v5 on the same settings),
`fit_force.py` (per-probe grid), `curvefit.py` (one law for all curves).

## Before (v4) / after (v5)

| check | v4 | v5 |
|---|---|---|
| AC240 force curves, phase error (3 old curves) | 45–60° | 3–7° |
| AC240 force curves, phase error (8 new curves) | 42° | 16° |
| AC160 force curves, phase error (6 curves) | 53° | 31° |
| AC55 force curves, phase error (2 curves) | 29° | 47° (worse) |
| images: tapping (MaxForce > 5 nN) yes/no same as twin, 23 images | 12/23 | 17/23 |
| AC240 attractive TipCheck/lamellar 16 nm images, MaxForce (twin ≈ 0) | 225 nN | ≈ 0 |

## Parameter audit (twin → training sim)

| parameter | twin | sim v5 | matched | note |
|---|---|---|---|---|
| probes k, f0, Q, R | AC240 3.43/60.5k/120/25 nm; AC160 26/300k/450/7; AC55 85/1.6M/600/7 | same presets | yes | |
| amplitude per volt | 54.5 / 39.24 / 13.08 nm/V | same | yes | |
| tip radius range | 2–100 nm settable | preset 40 %, else 3–40 nm | yes | |
| half-angle | 20° (5–45 settable) | 20° half, else 10–30° | yes | |
| tip shape | sphere or punch | sphere only | no | punch not modelled |
| E_tip | 169 GPa | 169 GPa | yes | was 130 |
| tilt, tip height, lever length | 11°, 15 µm, 225/160/55 µm | not modelled | no | tilt does not change images (checked) |
| damping model | constant Q or Sader | constant Q | no | |
| drive / phase reading | raw lever phase, tune −5 % (free 71.6°) | raw phase; we tune at resonance (free 90°) | yes | phase > 90° = attractive, as scored |
| attraction + energy loss before contact | attractive branch to A/A0 0.2 | H_eff, a0, gap damping fitted (AC240) | AC240 yes; AC160/AC55 partly | see gaps |
| samples | grating 200 nm pitch, 10 nm, duty 0.5, 85° walls; TipCheck grains | same shapes; TipCheck grains | yes | |
| moduli | E_high 3 GPa, E_low 0.2, E_sample 70 | same defaults, randomised in v5 worlds | yes | |
| roughness | 0.5 nm rms, 1 nm corr | same | yes | |
| noise | 1e-13 m/√Hz | same | yes | |
| gain units | integral gain 0–100 | Ki = 1000 × gain | partly | true at AC240 16 nm sp 0.8 only |
| scan size, rate | 50 nm–4 µm, 0.1–10 Hz | 200 nm–2 µm; rate ≤ 6.2 µm/s tip speed | yes | |

## Open gaps (honest)

1. AC240 stiff/soft at 25 nm, setpoint 0.6: twin stays attractive, v5 taps 43–64 nN.
2. Gain: the sim loop goes unstable at twin gain 30 for setpoint 0.5, 54 nm, and AC55,
   where the twin is stable, so 1000 × gain holds only near the case it was measured on.
3. AC160/AC55: the twin taps lightly (1–15 nN) with a MinForce of −12…−32 nN that scales with
   f0·A0. No law in the searched family matches both curves and images. Kept: AC160 law that gets
   the image regime right (3/3); AC55 without damping, which over-predicts force (safe side).
   Problem scripts still route AC55 to a fixed rule.
