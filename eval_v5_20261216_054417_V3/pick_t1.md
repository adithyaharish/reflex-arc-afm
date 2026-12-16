# Problem 1: seed pick (2026-12-16 08:06)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.6, 'A0_nm': 25.0, 'rate': 1.0}.

**Chosen seed: 3** (copied to `runs/v5var_20261216_054417/V3/best_t1`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 3 | -194.1 | 1 | 1.144e-05 | 0.2411 | 0.4165 | 169 | -0.04209 | 0 |
| seed 4 | -183.7 | 1 | 2.861e-05 | 0.2421 | 0.05612 | 833.7 | 0.107 | 0 |
| seed 1 | -301.8 | 1 | 3.052e-05 | 0.2445 | 0.7664 | 425 | 0.2431 | 0 |
| seed 0 | -218.2 | 2 | 0.0001678 | 0.8647 | 0.3332 | 390.5 | 0.3296 | 0 |
| seed 2 | -184.6 | 2 | 0.0004959 | 0.4932 | 0.1049 | 648.5 | 0.1513 | 0 |
| fixed | -801.6 | 1 | 0.002628 | 0.2606 | 0.08898 | 256 | 0.7246 | 0 |
| fixed+reflex | -71.03 | 1 | 1.526e-05 | 0.2393 | 0.06749 | 256.2 | 0.2673 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed3 | -236.5 | 1 | 0.0004883 | 0.596 | 0.4259 | 197.9 | 0.008566 | 0 |
| fixed | -91.23 | 0 | 0 | 0.03833 | 0.1422 | 256 | 0.3497 | 0 |
| fixed+reflex | -91.23 | 0 | 0 | 0.03833 | 0.1422 | 256 | 0.3497 | 0 |
