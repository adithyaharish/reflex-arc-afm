# Problem 3: seed pick (2026-12-16 08:03)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.85, 'A0_nm': 20.0, 'rate': 2.0}.

**Chosen seed: 2** (copied to `runs/v5var_20261216_054417/V1/best_t3`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 2 | -76.32 | 0 | 0 | 0.022 | 0.2554 | 110.5 | 0.1402 | 0 |
| seed 0 | -82.97 | 0 | 0 | 0.01788 | 0.2884 | 117.8 | 0.1247 | 0 |
| seed 1 | -92.55 | 0 | 0 | 0.0133 | 0.3555 | 109.5 | 0.03621 | 0 |
| seed 3 | -198.4 | 0 | 0 | 0.03671 | 0.09395 | 418.7 | 0.2281 | 0 |
| seed 4 | -92.48 | 2 | 5.722e-05 | 0.3876 | 0.2066 | 138.6 | 0.164 | 0 |
| fixed | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |
| fixed+reflex | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed2 | -129.1 | 0 | 0 | 0.03287 | 0.6989 | 121.8 | 0.1864 | 0 |
| fixed | -102.3 | 0 | 0 | 0.01672 | 0.4361 | 128 | 0.1144 | 0 |
| fixed+reflex | -153.5 | 0 | 0 | 0.01693 | 0.827 | 128 | 0.1143 | 0 |
