# Problem 1: seed pick (2026-12-16 08:06)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.6, 'A0_nm': 25.0, 'rate': 1.0}.

**Chosen seed: 2** (copied to `runs/v5var_20261216_054417/V1/best_t1`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 2 | -104.9 | 1 | 2.098e-05 | 0.2451 | 0.1089 | 361.7 | 0.03933 | 0 |
| seed 0 | -176.7 | 1 | 2.098e-05 | 0.2381 | 0.04106 | 821.4 | 0.1674 | 0 |
| seed 4 | -181 | 1 | 2.289e-05 | 0.2328 | 0.0699 | 797.5 | 0.1003 | 0 |
| seed 3 | -155.4 | 2 | 1.907e-05 | 0.2886 | 0.3497 | 244 | 0.008355 | 0 |
| seed 1 | -184.3 | 3 | 0.0009995 | 0.6558 | 0.05002 | 659.7 | 0.117 | 0 |
| fixed | -801.6 | 1 | 0.002628 | 0.2606 | 0.08898 | 256 | 0.7246 | 0 |
| fixed+reflex | -71.03 | 1 | 1.526e-05 | 0.2393 | 0.06749 | 256.2 | 0.2673 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed2 | -115.4 | 0 | 0 | 0.03615 | 0.1697 | 337.6 | 0.06476 | 0 |
| fixed | -91.23 | 0 | 0 | 0.03833 | 0.1422 | 256 | 0.3497 | 0 |
| fixed+reflex | -91.23 | 0 | 0 | 0.03833 | 0.1422 | 256 | 0.3497 | 0 |
