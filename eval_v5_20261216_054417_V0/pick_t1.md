# Problem 1: seed pick (2026-12-16 08:05)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.6, 'A0_nm': 25.0, 'rate': 1.0}.

**Chosen seed: 1** (copied to `runs/v5var_20261216_054417/V0/best_t1`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 1 | -82.65 | 1 | 1.717e-05 | 0.2435 | 0.06741 | 313.7 | 0.05818 | 0 |
| seed 0 | -107.7 | 1 | 1.717e-05 | 0.2407 | 0.1139 | 369.2 | 0.1737 | 0 |
| seed 2 | -130.1 | 1 | 1.717e-05 | 0.2385 | 0.2387 | 303.1 | 0.2332 | 0 |
| seed 4 | -137.9 | 2 | 0.0009041 | 0.6688 | 0.09176 | 275.6 | 0.1156 | 0 |
| seed 3 | -138.2 | 3 | 0.0005379 | 1.045 | 0.1515 | 166.5 | 0.2638 | 0 |
| fixed | -801.6 | 1 | 0.002628 | 0.2606 | 0.08898 | 256 | 0.7246 | 0 |
| fixed+reflex | -71.03 | 1 | 1.526e-05 | 0.2393 | 0.06749 | 256.2 | 0.2673 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed1 | -98.3 | 0 | 0 | 0.05107 | 0.1287 | 310 | 0.1214 | 0 |
| fixed | -91.23 | 0 | 0 | 0.03833 | 0.1422 | 256 | 0.3497 | 0 |
| fixed+reflex | -91.23 | 0 | 0 | 0.03833 | 0.1422 | 256 | 0.3497 | 0 |
