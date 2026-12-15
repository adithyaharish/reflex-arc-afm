# BO baseline add-on: the organisers' tuning method as a comparison row (2026-12-15)

Adds the organisers' published method to the problem 1-3 comparison:
Y. Liu, R. Proksch, J. Bemis, ..., S. V. Kalinin, *Machine learning-based reward-driven tuning of
scanning probe microscopy: toward fully automated microscopy*, ACS Nano 19, 19659 (2025),
doi 10.1021/acsnano.4c18760 (preprint arXiv 2408.04055). Kiru approved this row on 2026-12-15.

**No training.** It runs after your training, next to the trained models, and does not change
anything in the training packages.

## Files

| File | What it does | You run it? |
|---|---|---|
| `README_BO.md` | this guide | read |
| `bo_tinker.sbatch` / `bo_falcon.sbatch` | ARC job: BO row for problems 3, 1, 2 with your trained models | **yes, after training** |
| `eval_bo.py` | the comparison on the 8 held-out test worlds: BO, fixed, fixed+reflex, your PPO | used by the job (or by hand) |
| `liu_bo.py` | the method: reward, Gaussian process, Expected Improvement, the line-by-line loop | no |
| `run_bo_twin.py` | the same BO on the twin (or the offline fake twin), line by line | optional |

## How to run on ARC (after the training jobs have finished)

```bash
# put this folder next to ac_rl_2026-12-15 (inside ac_mode_3.1_tinker or ac_mode_3.1_falcon):
cd ac_mode_3.1_tinker
unzip ../ac_mode_3.1_bo_addon.zip            # creates bo_baseline_2026-12-15/
sbatch --account=YOUR_ALLOCATION bo_baseline_2026-12-15/bo_tinker.sbatch     # Falcon: bo_falcon.sbatch
```

Results: `ac_rl_2026-12-15/eval_v4/compare_t3.md`, `compare_t1.md`, `compare_t2.md` (one table per
problem with every row) and `bo_t*.json` (all numbers, plus every BO try). It picks up your chosen
policy from `runs/best_t<task>/actor.json` (written by the seed-pick job) and adds it as the `ppo`
row. About 1-5 min per problem on 16 cores.

By hand, anywhere with the package: `python eval_bo.py --problem 3 --runs ../ac_rl_2026-12-15/runs`.
On the twin: `python run_bo_twin.py --fake --problem 3 --lines 96 --out bo_fake_p3.json` (offline), or
`--twin` with `AFM_TWIN_KEY` set and `--probe <day-1 probe_results.json>`.

## What the BO row is

| Part | Paper | Here |
|---|---|---|
| Tuned settings | free amplitude and setpoint only | same; scan rate and gains stay at the problem's fixed start |
| Force | not used | not used (the method has no force term) |
| Reward | trace/retrace height alignment, phase, distance (low probe position), contrast; percent; logs floored at e | same four parts; combined as a product (see "Not read exactly") |
| Optimiser | Gaussian process + Expected Improvement (BoTorch), 100 x 100 grid scaled to (0, 1), mask favouring small amplitude and large setpoint | same, written in numpy (Matern-5/2 kernel); mask (1 - 0.5 a)(0.5 + 0.5 s) |
| Budget | 10 random seed points, then ~23-30 steps, within one scan | 10 + 30 = 40 tries in one scan, 2 lines per try (1 to settle, 1 scored) = 80 of 256 lines; then the best setting for the rest |
| Ranges | e.g. 0.15-5.9 nm free amplitude, setpoint 10-90 % (their probe) | 5-30 nm (our instrument), setpoint 40-90 % (our controller's lower limit is 40 %) |

**Scoring:** the same per-line reward and summary as every other row, over the WHOLE image
(including BO's 80 trial lines, which a real scan also pays for). The row `bo_liu (after tuning)`
scores only the lines after BO has chosen, as the most favourable view of BO.

**Not read exactly:** the printed form of the paper's Eq. 1. The text we could reach was garbled
and the journal version is paywalled, so the way the four parts combine (product here) and the
exact normalisations are our reading. If you have the paper's PDF, send it and we will match Eq. 1.
**One adaptation:** the phase part counts pixels in the problem's wanted regime: repulsive for
problems 1 and 2 (as in the paper), attractive for problem 3 (otherwise BO would chase the wrong
regime by design).

## First results (simulator, 8 held-out test worlds, 256 lines, 2026-12-15)

Score = mean return per image (higher is better); in brackets: worlds (of 8) with any pixel over the force limit. PPO rows come when your trained models are in `runs/best_t*`.

| Problem | Fixed | Fixed + reflexes | BO (whole image) | BO (after tuning only) | BO median force |
|---|---|---|---|---|---|
| 3 | -2,753 (2/8) | -2,176 (1/8) | -12,611 (8/8) | -7,428 (2/8) | 25 nN |
| 1 | -2,476 (2/8) | -1,878 (1/8) | -23,892 (8/8) | -16,890 (6/8) | 588 nN |
| 2 | -13,990 (1/8) | -1,679 (1/8) | -58,939 (3/8) | -53,292 (1/8) | 585 nN |

BO loses in all three problems, mainly on force: with no force term, its 'distance' part rewards a low probe position and its phase part rewards repulsive contact, so it picks hard tapping (problem 1 median force 588 nN against a 10 nN cap). In the simulator a crashed line gives unphysical peak forces (the huge worst-force values in the tables); the score caps each pixel's excess, so it is not dominated by them. Also visible: the safe-first fixed start (picked on 3 grid worlds) still goes over 10 nN on 2 of the 8 test worlds in problems 1 and 3. Full tables: `results_2026-12-15/compare_t*.md`.
