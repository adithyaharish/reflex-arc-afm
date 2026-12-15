# Training problems 1-3 on TinkerCliffs (VT ARC, queue `a100_normal_q`): 10 seeds each

Same protocol as our earlier ARC job array (one Slurm job array, array index = seed, one CPU
thread per simulator process, logs in `logs/`). Written 2026-12-15; **v2** the same evening
(aligned with the team repo's ARC scripts, see "What changed in v2" at the end).

## The files in this folder (`ac_rl_2026-12-15/tinker/`)

| File | What it does | You run it? |
|---|---|---|
| `README_tinker.md` | this guide | read |
| `setup_tinker.sh` | one-time: builds the Python environment `~/envs/afm31_tinker`, runs the 21 checks and a 2-minute training test | **yes, once** |
| `submit_tinker.sh` | submits everything: 30 training jobs (problems 3, 1, 2 x seeds 0-9) and 3 best-seed picks | **yes** |
| `train_tinker.sbatch` | one training run (one problem, one seed); used by `submit_tinker.sh` | no |
| `pick_tinker.sbatch` | picks the best of the 10 seeds of one problem; used by `submit_tinker.sh` | no |
| `grid_tinker.sbatch` | **new in v2**: writes a start-settings grid file only if it is missing (a git clone of the repo has none); used by `submit_tinker.sh` | no |

## Step 1: set up once (about 15 min)

```bash
unzip ac_mode_3.1_tinker_v2.zip
cd ac_mode_3.1_tinker_v2/ac_rl_2026-12-15
interact --account=YOUR_ALLOCATION --partition=a100_normal_q --gres=gpu:1 -c 8 -t 1:00:00
bash tinker/setup_tinker.sh            # ends with "setup OK"
exit
```

(If `interact` is missing, use `salloc` with the same options.)

## Step 2: submit (one command, from the login node)

```bash
cd ac_mode_3.1_tinker_v2/ac_rl_2026-12-15
bash tinker/submit_tinker.sh YOUR_ALLOCATION
squeue -u $USER                  # watch
```

## What runs

| Problem | Force limit | Start settings | Lines per seed | Seeds | Run folders |
|---|---|---|---|---|---|
| 3 (fast attractive scan) | 10 nN | safe-first (`best_safe`) | 150,000 | 0-9 | `runs/v4_t3_L10_s0` ... `s9` |
| 1 (height fidelity) | 10 nN | safe-first (`best_safe`) | 150,000 | 0-9 | `runs/v4_t1_L10_s0` ... `s9` |
| 2 (lowest repulsive force) | task's own 40 nN | plain best (`--plain-best`, Kiru's choice) | 150,000 | 0-9 | `runs/v4_t2_s0` ... `s9` |

Each job: 8 CPU cores, 32 GB, 1 A100 GPU. Time limits: 3 h (problems 1, 3), 6 h (problem 2).

## Step 3: results

| File | What it holds |
|---|---|
| `eval_v4/pick_t3.md`, `pick_t1.md`, `pick_t2.md` | per problem: all seeds on the validation worlds, then the chosen seed vs fixed settings on the test worlds, and **Ship: ppo or fixed+reflex** |
| `eval_v4/pick_t*.json` | the same numbers in full |
| `runs/best_t3/`, `runs/best_t1/`, `runs/best_t2/` | the chosen policy (`actor.json`) that the twin scripts load |
| `runs/v4_t*_s*/` | all 30 runs |
| `logs/` | one log per job (`afm31_p3_<job>_<seed>.out`, `afm31_pick3_<job>.out`, ...) |

Please send back `eval_v4/pick_t*.md`, `eval_v4/pick_t*.json` and the three `runs/best_t*` folders.

## How the best seed is picked (`pick_best_seed.py`)

- Picked on 8 **validation** worlds (200000-200007), then reported on the 8 held-out **test**
  worlds (100000-100007), so picking 1 of 10 does not inflate the reported score.
- Problems 1 and 3 (10 nN cap): safe-first (Kiru, 2026-12-15): fewest worlds with any pixel over
  10 nN, then the smallest share over, then the highest score. Problem 2: the highest score.
- "ppo" is shipped only if it beats fixed settings + reflexes on the validation worlds without
  more worlds over the limit; otherwise the scripts run fixed settings + reflexes.

## Time and cost

| Problem | Measured here (4 cores, 8 environments) | Per seed, 150,000 lines |
|---|---|---|
| 3 and 1 | 16,384 lines in 261 s | about 40 min |
| 2 | 4,096 lines in 123 s | about 80 min |

Each job gets 8 cores, so expect the same or somewhat faster (estimate). **The GPU does not speed
this up**: the simulator runs on the CPU, and so does the small policy network by default
(`DEVICE=cuda` moves only the network to the GPU; see v2 notes). The 10 seeds run side by
side if the queue allows (per-user limit 28 A100 GPUs), so a problem should be done within
about 2-3 hours of starting. ARC bills one A100 like 100 CPU cores: about 28 job-hours of
training cost about 3,100 units (estimate; the same runs on TinkerCliffs `normal_q` without a GPU
would cost about 340).

## Optional settings (put them before `bash`)

| Variable | Default | Example |
|---|---|---|
| `SEEDS` | `0-9` | `SEEDS=0-2 bash tinker/submit_tinker.sh ALLOC` |
| `STEPS` | `150000` | `STEPS=300000 ...` (raise the time limits too) |
| `TIME_P13`, `TIME_P2` | `03:00:00`, `06:00:00` | `TIME_P2=08:00:00 ...` |
| `DEVICE` (v2) | `cpu` | `DEVICE=cuda bash tinker/submit_tinker.sh ALLOC` puts the PPO network on the A100 (the repo scripts' choice) |
| `MAX_AT_ONCE` (v2) | no limit | `MAX_AT_ONCE=5 ...` runs at most 5 seeds of a problem at a time (the repo uses `%10` over all 30) |
| `AFM_PYTHON` (v2) | the conda env | `AFM_PYTHON=$PWD/../.venv/bin/python ...` uses a venv (the repo README's `python -m venv .venv`) instead |

Keep `ENVS=8` (more environments would change the size of each PPO update). Do not change the
reward weights, `OVER_EXCESS_CAP = 10` or the start rules (fixed by decision, 2026-12-15).

## If something fails

| Symptom | Fix |
|---|---|
| `Miniforge3` not found | `module spider Miniforge`, then put that name in the `.sh` and `.sbatch` files here |
| a job ends with `TIME LIMIT` | resubmit that seed with more time: `sbatch --account=ALLOC --array=4 --time=06:00:00 tinker/train_tinker.sbatch 3` (from `ac_rl_2026-12-15`) |
| `no finished runs` in a pick log | the training jobs failed; look in `logs/afm31_p3_*` |
| training jobs stay pending with `DependencyNeverSatisfied` (v2) | the grid job failed; look in `logs/afm31_grid_*.out`, cancel the pending jobs (`scancel`) and submit again |
| the queue refuses the job | check that your allocation has access to `a100_normal_q` |

Sources (read 2026-12-15): ARC TinkerCliffs page
https://docs.arc.vt.edu/resources/compute/00tinkercliffs.html
(queues, 8 cores per GPU, per-user limits, billing weights); ARC Miniforge page
https://docs.arc.vt.edu/usage/miniforge-virtual-environments.html (`module load Miniforge3`,
`source activate`, build on the node type you run on).

## What changed in v2 (2026-12-15, evening)

A teammate's commit in the team repo (`adithyaharish/reflex-arc-afm`, "Add CUDA and ARC Slurm support
for AFM PPO training", 15 Dec 1:18 PM EST) added its own ARC scripts (`slurm_grid.sbatch`,
`slurm_10_seeds.sbatch`, `run_10_seeds.sh`) and a `--device` option. v2 takes over what helps and keeps
the rest of our protocol.

| Change | Why |
|---|---|
| `train_ppo.py` = the repo's version (`--device auto/cpu/cuda`, weights moved to the CPU before export), plus one fix: `train.json` records the device PPO really used | one `train_ppo.py` in the repo and in the zips; the export fix is needed whenever the network is on the GPU |
| The job scripts pass `--device $DEVICE`, **default `cpu`** | `cpu` is what every earlier result used, so v1 and v2 runs can be mixed; Stable-Baselines3 2.9.2 itself warns that PPO with an MLP policy "is primarily intended to run on the CPU" and that "the GPU utilization will be poor" |
| New `grid_tinker.sbatch`; `submit_tinker.sh` runs it first only if a grid file is missing | the repo's `.gitignore` leaves out `eval_v4/`, so a clone has no start settings; checked here: regenerated grids are **identical** to the shipped ones (all rows, problems 1, 2, 3) |
| Log header prints the GPU (`nvidia-smi`) and python, torch, CUDA versions | from the repo's job script; shows which node and build each run used |
| Options `DEVICE`, `MAX_AT_ONCE`, `AFM_PYTHON` | the repo's GPU use, its array throttle and its `.venv`, each as an option |

**Not taken over from the repo scripts**, on purpose:

| Repo script | Ours | Reason |
|---|---|---|
| Problem 2 starts from `best_safe` (setpoint 0.95, A0 5 nm) with `--limit 40` | `--plain-best` (setpoint 0.6, A0 25 nm) | Kiru's decision of 15 Dec, 12:40 PM: problem 2 trains from the plain best. (`--limit 40` sets the same 40 nN but changes the random draw of practice worlds.) |
| One array of 30, `%10`, all with 6 h | one array per problem, 3 h for problems 1 and 3, 6 h for 2 | each problem gets its own best-seed pick as soon as its seeds end |
| No best-seed pick | `pick_tinker.sbatch` (validation worlds pick, test worlds report) | the pick is part of our protocol |
| Fixed `/home/<user>/...` paths and a fixed allocation in the `#SBATCH` lines | relative paths; allocation as an argument | works for anyone on the team |
| No `OMP_NUM_THREADS=1` | kept | `train_ppo.py` already sets torch to 1 thread, so this is a safety belt for numpy/BLAS in the 8 simulator processes |
| Run folders `runs/seed10/v4_t*_s<seed>` | `runs/v4_t*_s<seed>` | `pick_best_seed.py` reads ours; for the repo's problem 1 and 3 runs use `PICK_ARGS="--runs runs/seed10"` (their problem 2 runs were trained from a different start, so the pick would test them from the wrong one) |

Running v1 jobs are not affected. A v2 run with the default `DEVICE=cpu` trains exactly as v1
(same command plus `--device cpu`, which was v1's fixed setting). Unzip v2 into its own folder
(`ac_mode_3.1_tinker_v2`), not over a v1 folder that has jobs running.
