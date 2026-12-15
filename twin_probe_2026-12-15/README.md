# Day-1 twin scripts: probe → fit → match check (Challenge 3.1)

Steps 1–3 of the locked transfer plan (Kiru, 2026-12-14 10:22 PM EST). Written the night of
Dec 14 against **our simulator playing a fake twin**, because the twin API is not known yet.
Update 15 Dec: `TwinBackend` is now written from the organisers' API (problem statement v7) and tested on the offline fake twin in `../twin_api_2026-12-15/` (see its README).

## Files
| File | What it does |
|---|---|
| `backends.py` | One interface for twin and simulator. `SimBackend` (works now; can play a fake twin with hidden values), `TwinBackend` (written from the API statement; check the guessed setting names on day 1), `OursUnits` (our I-gain units ↔ the twin's), `observable_metrics` (line metrics from twin-visible data only) |
| `probe.py` | Step 1. Seven probes: tune, gain units, critical I gain, reference line, noise, setpoint sweep, approach curves. **~56 lines + ~28 calls ≈ 4 min of server time** |
| `fit.py` | Step 2. Sharpens the measured sample line, fits f0, Q, k, tip radius (effective), loop delay, noise; then a joint refinement (SimOpt-style) of R, Hamaker H, detector lag and Z resonance against all probe data (~6 min on one core). Also `random_config_centred()` for training |
| `match_check.py` | Step 3. Same 10 fixed settings on twin and fitted simulator, same line. **40 lines ≈ 3 min** |
| `selftest.py` | Whole pipeline on a fake twin with hidden values |
| `run_day1.py` | `--fake` = self-test; `--twin` = real run (key from the environment variable `AFM_TWIN_KEY`) |

## Self-test result (selftest_output/)
Fake twin = our simulator with different f0, Q, k, tip radius, loop delay, noise and gain units
(all fitted), plus a different Hamaker constant, Z-actuator Q and detector lag.

| | Match check (pass needs 27/30) |
|---|---|
| Default simulator | 12/30 — FAIL (forces ~45 % low, wrong regime near the critical amplitude) |
| Fitted simulator | **27/30 — PASS** (all 3 misses are attractive mode, A0 5 nm) |

Recovered: f0, Q, k and gain units within 1 %; loop delay ~10 %, noise ~13 %; tip radius and Hamaker
constant individually 15–18 % off but their product (what sets the attraction) within 1 %; detector
lag 22 % off. Worst single-pixel force (reported, not gated) now agrees within ~10 %, e.g. 128.8 vs
127.6 nN at 3 lines/s.

How we got there (three fixes found by the self-test):
1. One number per parameter was not enough (16/30): added a joint SimOpt-style refinement.
2. Too few probes near the critical amplitude (26/30): approach curves every 1 nm from 4 to 10 nm,
   and two setpoint-sweep points there.
3. Worst force at speed read 30–35 % low: not a parameter error but the sample line. Pixel averaging
   spreads a step over 2 pixels in the measured profile; `pixel_deconvolve()` sharpens it
   (profile error 0.081 → 0.021 nm rms). On the twin, use it only if its steps also spread over
   2 pixels at slow scan (`fit_config(..., deconvolve=False)` otherwise). Trade-off seen: the gated
   score went 29/30 → 27/30 (two more attractive-mode misses) while the worst force went from
   30–35 % low to within ~10 %. We kept it because the force cap is the safety-critical number.

**What still differs (watch on the real twin):** attractive mode (A0 5 nm). The simulator shows
more amplitude error and more detached pixels than the fake twin (0.12 vs 0.05 nm; 24 vs 4 px).
Our task-1 profile picks attractive mode in simulation, so sim-trained behaviour is least
trustworthy there.

## Design choices (marked CHOICE in code)
- Match rule: agree if within 20 % of the larger value or a floor (2 nN, 0.01 nm); share repulsive
  within 0.10; pass at 27/30. Gated metrics: p95 force, amplitude-error rms, share repulsive.
  Max force and flip counts were dropped from the gate because the fake twin did not match
  **itself** on them reliably (only the noise changed); with the new gate it matches itself 29–30/30.
- Relaxation window 8–40 px for the gain-unit test; safe gain = min(gain per pixel 20, 0.4 × critical).
- Centred randomisation widths: f0 ±2 %, Q ±15 %, k ±15 %, R ±30 %, Z resonance ±0.1 decade,
  noise ±30 %; sample ranges unchanged (the twin randomises the sample).

## Morning steps (Dec 15)
1. Log in; print `TwinBackend(...).describe()` and fix any guessed setting names in `TwinBackend.KEYS` (one line each).
   Credentials from environment variables only, never in the repository.
2. Check the four assumptions this code makes, and tell me which fail:
   - the twin can **re-scan one line** (slow-scan disable) — organiser question 4;
   - it returns **min/max force per pixel** (the card says yes), amplitude error and phase;
   - it offers an **AC-mode force curve** (amplitude and phase vs Z); if only deflection vs Z,
     the regime fit uses the setpoint sweep alone;
   - it **states the spring constant** (else k stays at our default and is flagged).
3. `python run_day1.py --twin --ki <the twin's default I gain>` → `day1_output/`.
4. Pass → train with `random_config_centred()`. Fail → read which settings disagree; attractive-mode
   failures are expected first (see above).

## Not done
- No reflexes inside the scan kernel yet (except the detachment boost); the RL wrapper is next.
- No fallback yet if the twin cannot re-scan a line: then compare statistics over consecutive lines.
