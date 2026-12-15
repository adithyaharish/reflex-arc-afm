# First test report: line-level RL controller (night of Dec 14-15, 2026)

## Summary

| Sub-task | In our simulator (8 held-out worlds) | On the fake twin (gate, 3 samples) |
|---|---|---|
| 1 best image under a force limit | **Tuner wins** at 5, 15, 40 nN: score -43 vs -64, -40 vs -59, -37 vs -39; images 1.2-1.9x faster; no more violations | **Tuner fails the gate** (2 over-limit lines, -18.7 vs -14.3). **Zero-violation fixed settings + reflexes pass** (0 violations, best score) |
| 2 stable repulsive, lowest force | **Fixed + reflexes win** (-430 vs fixed -658, tuner -495); the regime reflex halves the time in the wrong regime | not run yet |
| 3 fastest attractive | **Tuner wins**: -46 vs -64; images 1.4x faster (91 vs 128 s) | not run yet |

Two findings matter most for tomorrow:
1. **The reward tolerates a few over-limit pixels.** Under our reading of sub-task 1 ("every pixel
   under the cap"), this lets the tuner (and the plain best fixed setting) accept rare edge impacts.
   Choosing start settings "zero violations first" fixed the fixed-settings row on the fake twin.
2. **Line-level reflexes cannot stop the first impact** on a new feature: on the fake twin every
   remaining violation was in the first 1-4 lines. Pixel-level reflexes need the API to allow
   changes during a line (organiser question 8).

All numbers are from **our simulator** or the **fake twin** (our simulator with hidden
settings, `twin_probe_2026-12-15/selftest.py`). Nothing here has touched the organisers' twin.
One training seed per run; 8 held-out simulated worlds per evaluation (3 samples on the fake twin).
Score = Kiru's per-line reward summed over the image (higher is better; all are negative).

## 1. Sub-task 1 in the simulator: the tuner beats the best fixed settings

Round 2 tuner (starts from the best fixed settings, initial exploration std 0.37, 250k lines).
8 held-out worlds, 256-line images. "Over" = episodes with at least one pixel over the limit.

| Force limit | Row | Score | Over (of 8) | Image time (s) | Image error (nm) |
|---|---|---|---|---|---|
| 5 nN | best fixed | -64.5 | 1 | 256 | 0.047 |
| 5 nN | best fixed + reflexes | -65.8 | 1 | 265 | 0.043 |
| 5 nN | **tuner + reflexes** | **-43.1** | **0** | **148** | 0.048 |
| 15 nN | best fixed | -58.9 | 1 | 256 | 0.027 |
| 15 nN | best fixed + reflexes | -59.9 | 1 | 258 | 0.027 |
| 15 nN | **tuner + reflexes** | **-39.6** | **0** | **130** | 0.048 |
| 40 nN | best fixed | -39.3 | 1 | 128 | 0.039 |
| 40 nN | best fixed + reflexes | -43.7 | 1 | 133 | 0.037 |
| 40 nN | **tuner + reflexes** | **-37.3** | 1 | **104** | 0.052 |

The tuner mostly wins on speed (about 1.2-1.9x faster images) with no more violations;
its image error is a little higher (0.05 vs 0.03-0.05 nm). Round 1 (starting from an operator's
first try, sp 0.8 / A0 15 nm / 1 line/s, exploration std 1, 150k lines) lost to fixed settings
(-121 vs -59 at 15 nN), so the start settings and calmer exploration mattered.

Caveat: in our simulator the best sub-task-1 setting is attractive mode at A0 5 nm (near-zero
force). The simulator has no water layer, so check this on the twin.

## 2. Rehearsal of the twin flow on the fake twin (sub-task 1, 15 nN)

| Step | Result |
|---|---|
| Tuner trained on default randomisation | Gate FAIL: score -27.4 vs fixed -21.2; 6 over-limit lines (fixed + reflexes 3, fixed 77) |
| Fit the simulator (day-1 scripts), best fixed in the fitted simulator, retrain around the fit | Gate FAIL: score -23.2 vs fixed -19.6; 3 over-limit lines (fixed + reflexes 3, fixed 67) |
| **Best fixed chosen "zero violations first"** (sp 0.6, A0 5 nm, 0.5 lines/s) | **0 over-limit lines; score -14.4, better than every other row** |
| Tuner retrained (fitted centre) from that zero-violation start | Gate FAIL: score -18.7 vs -14.3; 2 over-limit lines vs 0. It won on 1 of 3 samples (-12.5 vs -14.0, faster, 0 over) but sped up and hit an edge on the other two |
| **Gate decision** | **Ship the zero-violation fixed settings + reflexes for sub-task 1** (the gate did its job: it stopped a tuner that is worse on this instrument) |

What the fake twin taught us:
- With reflexes, every remaining violation was in the **first 1-4 lines** (edge impacts before the
  tuner or reflexes slowed down). Extra settling lines after engage did not remove them.
- **The reward tolerates a few over-limit pixels** (45 x share of pixels): the plain best fixed
  setting went over on 67 of 96 lines and still scored well. Under our reading of sub-task 1
  ("every pixel under the force cap") that setting is unacceptable. Choosing the start settings
  "zero violations first, then best score" fixed it on the fake twin. **This is a decision for
  Kiru** (see the summary): keep the reward and choose starts safe-first, or strengthen the
  violation term.

## 3. Learned sensors vs the rule sensors (sub-task 3 results are in section 6)

24k simulated line pairs, held-out worlds.

| Sensor | Rule | Learned |
|---|---|---|
| Force: over-limit lines caught (trigger 0.74) | 79 % (6 % false alarms) | mean: 80 % (4.6 %); mean + 2 sigma band: 93 % (17 %) |
| Bistability: hit / false alarm | 71 % / 7.9 % | 75 % / 10.3 % |
| Detachment: hit / false alarm | 78 % / 12.7 % | 85 % / 10.5 % |
| Ringing | true oscillation is rare inside Ki <= Ki_crit/2 (0.5 % of lines); neither catches it | |

In closed loop (reflexes only, 8 worlds) the learned sensors fired more and **scored lower**
(task 2: -1332 vs -1104; task 1 at 5 nN: -906 vs -797), with 0 vs 1 over-limit episode for
fixed + reflexes at 5 nN. **Default stays the rule sensors**; learned sensors are an option (`--sensors`).

## 4. Problems found and fixed during the night

| Problem | Fix |
|---|---|
| Force reflex stayed on for whole images | Rate exponent 0.83 -> 0.5 (measured at realistic gains) |
| Ringing reflex fired on poor tracking and cut the gain further (vicious circle) | Counts only when Ki >= Ki_crit/4 |
| After a crash the simulator reported forces up to 1e12 nN; one such line ruined a training run | Per-pixel excess capped at 10 x (approved by Kiru 2026-12-15), observation force ratios clipped |
| Emergency stop halved Ki at the rate floor (gain per pixel ~0.8) so the tip crashed into steps | Safe settings keep the gain per pixel (floor 10) |
| Synchronous training with 4 environments stalled on slow lines | 8 environments on 4 cores |
| Simulator table builds dominated training time | numba table builder, 4x faster, results identical to rounding |

## 5. Sub-task 2 in the simulator: the reflexes do the work, the tuner does not help yet

Limit 40 nN, 8 held-out worlds, 256-line images. Round 2 tuner, 150k lines.

| Row | Score | Over (of 8) | Wrong-regime share | Median force (nN) | Image time (s) | Image error (nm) |
|---|---|---|---|---|---|---|
| best fixed (sp 0.75, A0 20 nm, 0.5 lines/s) | -658 | 0 | 0.33 | 11.5 | 512 | 0.031 |
| **best fixed + reflexes** | **-430** | 0 | **0.14** | 14.6 | 632 | 0.026 |
| operator start + reflexes | -1104 | 0 | 0.64 | 6.3 | 316 | 0.027 |
| tuner + reflexes | -495 | 3 | 0.18 | 14.4 | 629 | 0.122 |

The regime reflex is the most useful piece for sub-task 2: it cuts the time spent in the wrong
(attractive) regime from 33 % to 14 %. The tuner is better than fixed settings alone but worse
than fixed + reflexes, with 3 episodes touching the limit. Sub-task 2 trains slowly (repulsive
mode is ~3x costlier to simulate: 83 lines/s), so it got 150k lines instead of 250k.

## 6. Sub-task 3 in the simulator: the tuner wins on speed

Limit 40 nN, 8 held-out worlds, 256-line images. Round 2 tuner, 150k lines.

| Row | Score | Over (of 8) | Image time (s) | Image error (nm) | Wrong-regime share |
|---|---|---|---|---|---|
| best fixed (sp 0.85, A0 5 nm, 2 lines/s) | -64.4 | 1 | 128 | 0.039 | 0.0002 |
| best fixed + reflexes | -71.1 | 1 | 133 | 0.037 | 0.0001 |
| operator start + reflexes | -128.8 | 0 | 257 | 0.032 | 0.005 |
| **tuner + reflexes** | **-46.5** | 1 | **91** | 0.042 | 0.0001 |

## 7. Files

Runs: `runs/` (`r2_task{1,2,3}_s0` = round 2 tuners; `fk_task1_safe_s0` = fake-twin rehearsal tuner).
Evaluations: `eval/r2_eval_*.json`, grids `eval/grid_*.json` (with `best` and `best_safe`), gate
results `eval/gate_fake_*.json`, sensor comparisons `eval/sens_*.json`, `sensors/v2/report.json`.

## Limits of this evidence

- Simulator and fake twin only. The fake twin is our own simulator with hidden settings inside
  the training range, so it is an easier test than the real twin.
- One training seed per tuner; 8 evaluation worlds; differences of a few score points are within
  seed-to-seed noise we have not measured yet.
- Our simulator has no water layer; attractive mode at A0 5 nm may behave differently on the twin.
