# 3.1 RL controller (line level): tuner + four reflexes

Written overnight Dec 14-15, 2026. Design fixed with Kiru on Dec 14 (knob ranges,
observations, reflex rules, per-sub-task rewards); see `acrl/config.py`.
Results of the first runs: `REPORT.md` (summary table at the top).

## What runs where

| File | What it does |
|---|---|
| `acrl/config.py` | The fixed design: 6 knob ranges and steps, 7 reflex strengths (low, start, high), 13 actions, 24 observations, reward weights per sub-task |
| `acrl/controller.py` | Knobs, tuner action mapping, rule sensors, the reflex arbiter (force > ringing > regime > detachment), emergency stop, observation vector |
| `acrl/loop.py` | `LineLoop`: one image, line by line, on any backend (our simulator, the fake twin, the twin). Training and the twin run the same code |
| `acrl/env.py` | Gymnasium environment (1 step = 1 line) for PPO |
| `acrl/world.py` | Pool of randomised simulated instruments; Ki_crit and noise measured per world the same way as on the twin |
| `acrl/sensors.py` | Learned sensors (data generation, training, comparison with the rule sensors) |
| `acrl/policies.py` | Trained tuner as plain numpy (`actor.json`), and the hold-still policy used by the baselines |
| `train_ppo.py` | PPO training (Stable-Baselines3) for one sub-task |
| `evaluate.py` | Best fixed settings (grid) and the comparison on held-out simulated worlds |
| `gate.py` | Step 5 of the transfer plan, on the fake twin or the twin |
| `tests/test_controller.py` | 21 checks of the reflex rules |

The project folder does not allow executing files directly: run everything with `python` or `bash`.

## How one line works

1. The tuner (PPO policy) reads 24 numbers about the last line and moves the 6 knobs by
   bounded steps (setpoint ±0.02, free amplitude ±1 nm, rate x0.8-1.25, I gain x0.67-1.5;
   P gain and force-reflex trigger set directly) and sets the 7 reflex strengths.
2. The reflexes look at the last line and may override the knobs for the next line:
   - **force** (top priority): predicted max force > trigger -> speed x min(s, (trigger/F)^1.2) and setpoint + d, for the next line only;
   - **ringing**: ringing metric > 10 x quiet level (and Ki >= Ki_crit/4) -> I gain x c;
   - **regime**: >= 3 flips in any 10-pixel window -> A0 and setpoint move towards the wanted regime (task 2 repulsive, task 3 attractive, task 1 the line's majority);
   - **detachment** (lowest): >= 3 detached pixels -> setpoint - 0.01 b for the next line (off while force or ringing act).
3. The line is scanned. Then the non-learned emergency stop checks it: max force > 1.5 x limit or a crash -> safe settings.

Reflexes act once per line because the twin most likely accepts new settings only between lines (organiser question 8).
`--pixel-reflex` (simulator only) adds the in-scan detachment gain boost.

## Retrain on sim v5 (fitted to the twin, 2026-12-15 night) -- USE THIS

Sim v5 = phase read like the twin, drive on resonance, twin sample shapes, fitted attraction
and damping, tip speed capped at 6.2 um/s. Fit, numbers and the parameter audit:
`../twin_fit_2026-12-15/README.md`. v4 grids and runs do not carry over: rerun the grids.
v5 is about 2.5x slower per line than v4 (first episode also compiles numba, ~1-6 min).

    # 1. best fixed settings on v5 worlds (start points; P2 plain best, P1/P3 safe-first)
    python afm31_reflex_rl.py evaluate grid --task 1 --limit 10 --worlds v5 --procs 8 --out eval_v5/grid_t1_L10_v5.json
    python afm31_reflex_rl.py evaluate grid --task 2 --worlds v5 --procs 8 --out eval_v5/grid_t2_v5.json
    python afm31_reflex_rl.py evaluate grid --task 3 --limit 10 --worlds v5 --procs 8 --out eval_v5/grid_t3_L10_v5.json
    # 2. train (seed S; run folders must keep these names for the pick)
    python afm31_reflex_rl.py train --task 1 --worlds v5 --limit 10 --start-json eval_v5/grid_t1_L10_v5.json \
        --log-std-init -1 --steps 150000 --envs 8 --seed S --device cpu --out runs/v5_t1_L10_sS
    python afm31_reflex_rl.py train --task 2 --worlds v5 --plain-best --start-json eval_v5/grid_t2_v5.json \
        --log-std-init -1 --steps 150000 --envs 8 --seed S --device cpu --out runs/v5_t2_sS
    python afm31_reflex_rl.py train --task 3 --worlds v5 --limit 10 --start-json eval_v5/grid_t3_L10_v5.json \
        --log-std-init -1 --steps 150000 --envs 8 --seed S --device cpu --out runs/v5_t3_L10_sS
    # 3. pick the best seed per problem; also writes afm31_weights.json (all problems, ONE file)
    python afm31_reflex_rl.py pick --problem 1 --runs runs --sim v5     # then 2, 3
    # 4. on the twin: code file + weights file
    AFM_TWIN_KEY=afm_... python afm31_reflex_rl.py run --problem 1      # 1, 2, 3

## ONE FILE: afm31_reflex_rl.py + reward v2 (2026-12-15 evening, Kiru approved)

`afm31_reflex_rl.py` holds everything for training in one integrated file, like the insect
reflex-arc code: simulator, sim backend, gain probe, config + rewards, reflexes, worlds, line
loop, gym env, policies, evaluation, PPO training, best-safe checkpoint and the seed pick.
It is generated from the modules by `python tools/build_single_file.py` (same code; rebuild
after any module change; the problem scripts in problems_2026-12-15 still import `acrl`).

    python afm31_reflex_rl.py test
    python afm31_reflex_rl.py train --task 3 --worlds v4 --limit 10 \
        --start-json eval_v4/grid_t3_L10_v4_grains.json --log-std-init -1 \
        --steps 150000 --envs 8 --seed 0 --device cpu --out runs/v4_t3_L10_s0
    python afm31_reflex_rl.py pick --problem 3 --runs runs --procs 8
    python afm31_reflex_rl.py evaluate grid|eval ...

What changed (all defaults now; `--reward v1 --action-squash clip --ckpt-every 0` = old behaviour):

| item | value | where |
|---|---|---|
| worst-pixel barrier | 2.5 (max(0, worst/limit - 0.75)/0.25)^2, worst/limit capped at 3 | config.BARRIER |
| over-limit streak | 1.0 x min(n - 1, 20), n = consecutive lines over the limit | config.STREAK |
| crisis | 3.5 for a line above 2 x the limit | config.CRISIS |
| image-error shaping | 0.99 Phi(s') - Phi(s), Phi = -0.25 E; training only | config.SHAPING |
| reward scale | 0.1, then VecNormalize (running return) as before | config.REWARD_SCALE |
| policy start | action-head bias 0 = hold the grid's best fixed setting | train_ppo.pin_start |
| exploration noise | std clamped to [0.08, 1] | config.LOG_STD_RANGE |
| bounded actions | logistic-normal: a = 2 sigmoid(u) - 1 | config.ACTION_SQUASH |
| best-safe checkpoint | every 25k steps on 6 non-AC55 worlds (400000+); kept in <run>/best_ckpt; pick uses it | train_ppo.BestSafeCheckpoint |

Evaluation returns use the unshaped, unscaled reward (rec "r_task").

## Train on your own machine (twin-matched worlds, 10 nN) -- updated 2026-12-15

Claude only develops and tests the code; the team runs the training locally (Kiru, 2026-12-15).

**What changed for training.** `--worlds v4` draws practice worlds that now match the real twin
(read on 2026-12-15): the three probes with the twin's preset values (AC240 3.43 N/m, 60.5 kHz,
Q 120, tip 25 nm; AC160 26 N/m, 300 kHz, Q 450, 7 nm; AC55 85 N/m, 1.6 MHz, Q 600, 7 nm), all
six sample types, scan sizes 200 nm - 2 um, and a TipCheck rebuilt from the twin's true surface
(dense faceted grains, slopes ~45 and ~60 deg, relief ~85 nm). With the old spiky TipCheck no
setting stayed under 10 nN for problem 3; now gentle settings do (grid below), as on the twin
(AC240, TipCheck, 16 nm free amplitude, setpoint 80 %: largest force 3 nN, 97 % attractive).
`--limit 10` fixes the force limit at the rubric's 10 nN (problems 1 and 3).

**Setup** (Python 3.10+, CPU is enough): `pip install -r ../requirements.txt`

**Device** (v2, from the team repo): `train_ppo.py --device auto|cpu|cuda`. `auto` (default) puts the PPO network on a CUDA GPU when there is one; add `--device cpu` to train as every earlier result did. The simulator always runs on the CPU, so a GPU barely changes the run time.

**Order: problem 3 first, then problem 1** (Kiru's decision of 2026-12-15), then 2 if time allows.

```bash
cd ac_rl_2026-12-15
python tests/test_controller.py                      # 21 checks, a few seconds

# 1. best fixed settings = start points (already run here; rerun only if you change worlds)
python evaluate.py grid --task 3 --limit 10 --worlds v4 --out eval_v4/grid_t3_L10_v4_grains.json
python evaluate.py grid --task 1 --limit 10 --worlds v4 --out eval_v4/grid_t1_L10_v4_grains.json

# 2. train (one seed each; add seeds 1, 2 if time allows and keep the best on held-out worlds)
python train_ppo.py --task 3 --worlds v4 --limit 10 --start-json eval_v4/grid_t3_L10_v4_grains.json \
    --log-std-init -1 --steps 150000 --envs 8 --seed 0 --out runs/v4_t3_L10_s0
python train_ppo.py --task 1 --worlds v4 --limit 10 --start-json eval_v4/grid_t1_L10_v4_grains.json \
    --log-std-init -1 --steps 150000 --envs 8 --seed 0 --out runs/v4_t1_L10_s0

# 3. compare with the best fixed settings on 8 held-out worlds
python evaluate.py eval --task 3 --limit 10 --worlds v4 --grid eval_v4/grid_t3_L10_v4_grains.json \
    --actor runs/v4_t3_L10_s0/actor.json --out eval_v4/eval_t3_L10_s0.json
python evaluate.py eval --task 1 --limit 10 --worlds v4 --grid eval_v4/grid_t1_L10_v4_grains.json \
    --actor runs/v4_t1_L10_s0/actor.json --out eval_v4/eval_t1_L10_s0.json

# problem 2 (task 2: lowest force while staying repulsive). No --limit: the task's own 40 nN
# limit applies (the rubric sets no cap for problem 2). Grid already run: eval_v4/grid_t2_v4_grains.json
python evaluate.py grid --task 2 --worlds v4 --out eval_v4/grid_t2_v4_grains.json      # rerun only if worlds change
python train_ppo.py --task 2 --worlds v4 --start-json eval_v4/grid_t2_v4_grains.json --plain-best \
    --log-std-init -1 --steps 150000 --envs 8 --seed 0 --out runs/v4_t2_s0
python evaluate.py eval --task 2 --worlds v4 --grid eval_v4/grid_t2_v4_grains.json --plain-best \
    --actor runs/v4_t2_s0/actor.json --out eval_v4/eval_t2_s0.json
```

Problem 2 starts from the PLAIN best (`--plain-best`: setpoint 0.6, 25 nm, 0.5 Hz, score -178;
over 40 nN on about 1 % of pixels). Kiru chose this on 2026-12-15 for problem 2 only: the safe-first
start (0.95, 5 nm, 0.5 Hz, score -396) is likely in the attractive regime, which problem 2 penalises,
and the rubric sets no force cap for problem 2. Problems 1 and 3 keep the safe-first start.

**On VT ARC, 10 seeds per problem:** Falcon: `falcon/README_falcon.md` (`bash falcon/submit_falcon.sh ALLOC`); TinkerCliffs A100: `tinker/README_tinker.md` (`bash tinker/submit_tinker.sh ALLOC`). One command submits all 30 runs and then picks the best seed per problem with `pick_best_seed.py` (picked on validation worlds 200000-200007, reported on the test worlds 100000-100007).

**Seeds and time.** One run = one `--seed`. Suggested: 3 seeds for problem 3 (main focus), 1-2 for
problem 1, 1 for problem 2; keep the seed that scores best in `evaluate.py eval`. Give each run its own
`--seed` and `--out` (e.g. `--seed 1 --out runs/v4_t3_L10_s1`). The `--n-seeds` of `evaluate.py` is
the number of held-out practice worlds, not training seeds.

Each run writes `actor.json` (the policy, numpy-only, used by the twin scripts), `model.zip`,
`vecnorm.pkl` and `train.json` (settings and wall time) into its `--out` folder.

**Start settings found by the grid (2026-12-15, 3 worlds x 64 lines, 4 cores)**

| Problem (task) | Limit | Best safe start (setpoint, free amplitude, line rate) | Score | Grid time |
|---|---|---|---|---|
| 3 (task 3) | 10 nN | 0.95, 5 nm, 0.5 Hz (no pixel over the limit) | -64.8 | 46 s |
| 1 (task 1) | 10 nN | 0.95, 5 nm, 0.5 Hz (no pixel over the limit) | -45.3 | 41 s |
| 2 (task 2) | 40 nN | plain best 0.6, 25 nm, 0.5 Hz; best safe 0.95, 5 nm, 0.5 Hz | -178 | 43 s |

**Expected run times** (measured here on 4 CPU cores, 8 environments, 2026-12-15):

| Step | Measured | Estimate for the full run |
|---|---|---|
| Grid (60 settings x 3 worlds x 64 lines) | 41-46 s per task | about 1 min |
| Training, task 3 (`--worlds v4 --limit 10`) | 16,384 steps in 261 s (63 lines/s, including PPO updates) | **150,000 steps: about 40 min** |
| Training, task 1 | same worlds and line cost | about 40 min |
| Training, task 2 | 8,192 steps in 265 s (31 lines/s, including startup) | **150,000 steps: about 80 min** |
| `evaluate.py eval` (8 held-out worlds) | | a few minutes |

One step is one scan line, so 150,000 steps are about 590 images of 256 lines. On a machine with
8 or more cores, use `--envs 8` or `--envs 16`; the time falls roughly with the number of cores.

**Settings to keep fixed** (Kiru approved): reward weights in `acrl/config.py`, `OVER_EXCESS_CAP = 10`,
safe-first start (`best_safe`). The reward is unchanged; only the worlds and the limit changed.

## Commands (older runs)

```bash
cd ac_rl_2026-12-15          # from the package folder
python tests/test_controller.py                                   # rule checks
python train_ppo.py --task 1 --steps 150000 --envs 8 --out runs/task1_s0
python train_ppo.py --task 1 ... --centre ../twin_probe_2026-12-15/day1_output/fitted_config.json   # after the twin fit
python evaluate.py grid --task 2 --out eval/grid_t2.json          # best fixed settings
python evaluate.py eval --task 2 --grid eval/grid_t2.json --actor runs/task2_s0/actor.json --out eval/eval_t2.json
python -m acrl.sensors gen --lines 24000 --seed 1 --out sensors/data_s1.npz
python -m acrl.sensors train --data sensors/data_s1.npz --out sensors/v2
python evaluate.py grid --task 1 --limit 15 --centre FITTED.json --out eval/fk_grid.json   # best and best_safe in the fitted sim
python train_ppo.py --task 1 --centre FITTED.json --start-json eval/fk_grid.json --log-std-init -1 --out runs/x   # starts from best_safe
python gate.py --fake --spec eval/gate_spec_fk_t1_safe2.json --out eval/gate_fake.json
```

Use `--envs 8` on 4 cores: with 4 environments the synchronous steps wait for the slowest line.

## Choices made overnight (not discussed with Kiru)

| Choice | Why |
|---|---|
| Force sensor rate exponent 0.5 (was 0.83) | Measured at realistic gains (median 0.51 over 4 random worlds, Ki 10k); 0.83 was from Ki 300 and kept the force reflex on for whole images |
| Ringing rule counts only when Ki >= Ki_crit/4 | In random runs it fired on poor tracking at Ki ~ 0.01 Ki_crit and cut Ki further (a vicious circle); below Ki_crit/4 the loop cannot ring |
| One unscored settling line after engage | The first line after engage peaks at 50-250 nN in the simulator |
| Emergency safe settings keep the gain per pixel (floor 10) | Halving Ki at the rate floor drove the gain to ~0.8 per pixel and let the tip crash into steps |
| Force-reading noise in training (gain x0.9-1.1 per image, 3 % per line) | Observation-noise randomisation (Peng et al. 2018) |
| Round 2 training: start from the best fixed settings, initial policy std 0.37 | Starting from an operator's first try with std 1 lost to fixed settings (-121 vs -59) |
| **Kiru's decision (Dec 15): safe-first.** Start and fixed settings = `best_safe` (best score with no pixel over the limit in any selection world); training, evaluation and the gate use it by default | The plain best went over on 67/96 lines on the fake twin |
| Trigger range 0.60-0.74 of the limit | 1 - 2 sigma with the rule sensor's measured sigma 0.13 |
| Observation force ratios clipped at 20 | Crash forces otherwise wreck the observation normalisation |
| **Reward safeguard: per-pixel excess F/limit - 1 capped at 10 (approved by Kiru 2026-12-15)** | After a crash the simulator's force reached 1e12 nN; one such line made a training run useless. Only changes lines above 11 x the limit, which still cost >= 495 |

## Not done yet

- `TwinBackend` is written from the real API and tested on the offline fake; it still needs a run with the team's key (`AFM_TWIN_KEY`).
- Pixel-level reflexes on the twin (only if the API allows changes during a line).
- Retraining around the fitted twin values (`--centre`), after the day-1 fit.

## ARC / Slurm: 10-seed GPU run

> Note (2026-12-15): the `tinker/` and `falcon/` folders follow Kiru's decisions (problem 2 trains from the
> plain best, `--plain-best`) and end with the best-seed pick (`pick_best_seed.py`). The two scripts below
> are kept as written; their problem 2 starts from `best_safe` with `--limit 40`, so their problem 2 seeds
> are not comparable with the `tinker/`/`falcon/` runs. Their problem 1 and 3 runs are, and
> `pick_best_seed.py --runs runs/seed10` can pick from them.

This environment provides a CUDA-enabled A100 virtual environment. The repo includes two
Slurm scripts for a grid followed by 10 seeds for tasks 1, 2, and 3 (30 array jobs total):

```bash
cd ac_rl_2026-12-15
sbatch slurm_grid.sbatch
sbatch --dependency=afterok:<GRID_JOB_ID> slurm_10_seeds.sbatch
```

The array uses task index 0 for task 3, 1 for task 1, and 2 for task 2. It maps seed 0–9
onto each task and writes policies under `runs/seed10/`. Grid files are written under
`eval_v4_seed10/`. Cluster logs are written under `logs/`.

PPO has `--device auto|cpu|cuda|cuda:0`, defaulting to CUDA when available. For a quick
1,000-step GPU smoke test:

```bash
../.venv/bin/python train_ppo.py --task 3 --worlds v4 --limit 10 \
  --start-json eval_v4/grid_t3_L10_v4_grains.json --steps 1000 --envs 2 \
  --seed 0 --device cuda --out /tmp/afm_gpu_smoke
```
