# Problem 1: seed pick (2026-12-15 15:52)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.95, 'A0_nm': 5.0, 'rate': 0.5}.

**Chosen seed: 4** (copied to `runs/local_seed10_progress/best_t1`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 4 | -402.6 | 3 | 0.01208 | 1.596 | 0.2696 | 222.1 | 1.877 | 0 |
| seed 9 | -278.1 | 4 | 0.004997 | 2.049 | 0.1522 | 198.2 | 1.494 | 0 |
| seed 3 | -686.7 | 4 | 0.03726 | 1.594 | 0.127 | 150.8 | 1.813 | 0 |
| seed 6 | -3484 | 4 | 0.1014 | 4.436 | 0.3149 | 313 | 2.41 | 0 |
| seed 1 | -563.5 | 5 | 0.0297 | 1.704 | 0.1142 | 128 | 1.611 | 0 |
| seed 5 | -747 | 5 | 0.0396 | 2.669 | 0.1157 | 276.8 | 1.82 | 0 |
| seed 8 | -855.3 | 5 | 0.04941 | 1.405 | 0.1905 | 198.5 | 2.428 | 0 |
| seed 7 | -1048 | 5 | 0.06418 | 1.518 | 0.1529 | 319.8 | 2.442 | 0 |
| seed 0 | -1502 | 5 | 0.1004 | 3.291 | 0.08045 | 225.2 | 2.481 | 0 |
| seed 2 | -641 | 8 | 0.02862 | 4.309 | 0.04412 | 381.2 | 2.05 | 0 |
| fixed | -2455 | 2 | 0.1253 | 0.4321 | 0.03863 | 512 | 2.941 | 0 |
| fixed+reflex | -215.1 | 2 | 0.0006008 | 0.4242 | 0.04296 | 639.5 | 1.813 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed4 | -1722 | 6 | 0.06761 | 6.645 | 0.7192 | 444.8 | 2.687 | 0 |
| fixed | -2476 | 2 | 0.07008 | 0.6147 | 0.122 | 512 | 4.905 | 0 |
| fixed+reflex | -1878 | 1 | 0.06786 | 0.5907 | 0.1074 | 647.8 | 3.571 | 0 |
