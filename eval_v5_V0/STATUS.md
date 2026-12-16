# v5 variant comparison status

The first attempt (grid job 1746798; training array 1746799) completed the V0 runs only. All 10 V0 runs succeeded; the 30 history-based V1–V3 runs failed at environment reset because workers returned 24 observation values where 72 were expected. The V0-only reports in this folder are preliminary, not the full comparison.

The corrected attempt completed on 2026-12-16:

- Grid job 1748055 completed.
- All 40 training tasks in array 1748056 completed successfully.
- All eight evaluation/pick jobs 1748057–1748064 completed.
- Final reports are in `eval_v5_20261216_054417_V0/` through `eval_v5_20261216_054417_V3/`; each folder contains Problem 1 and Problem 3 JSON and Markdown reports.

Simulator: v5; training/grid force limit: 8 nN. The reports use the safe-first validation rule and also include held-out test summaries. Training model/checkpoint files and Slurm logs are intentionally not included in this GitHub results update.
