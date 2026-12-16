# Preliminary v5 variant results — V0 only

These are partial results from the first comparison batch on 2026-12-16. The V0 (base-policy) pick reports completed for Problems 1 and 3. V1–V3 training failed because history-enabled workers exposed the wrong observation shape; those reports are not included here.

The corrected comparison was resubmitted as Slurm jobs 1748055–1748064 and is still running. Do not treat these V0-only reports as the final comparison across variants.

- Simulator: v5; training/grid force limit: 8 nN.
- V0 pick reports: `pick_t1.md` and `pick_t3.md` (each includes validation and held-out test summaries).
- Training model/checkpoint files and Slurm logs are intentionally not included in this GitHub result commit.
