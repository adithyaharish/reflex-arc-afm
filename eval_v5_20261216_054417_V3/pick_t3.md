# Problem 3: seed pick (2026-12-16 08:04)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.85, 'A0_nm': 20.0, 'rate': 2.0}.

**Chosen seed: 3** (copied to `runs/v5var_20261216_054417/V3/best_t3`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 3 | -87.15 | 0 | 0 | 0.02885 | 0.3604 | 109.4 | 0.1863 | 0 |
| seed 2 | -87.5 | 0 | 0 | 0.02689 | 0.3691 | 110.2 | 0.1626 | 0 |
| seed 4 | -176.2 | 1 | 1.907e-06 | 0.56 | 0.9365 | 119.4 | 0.08696 | 0 |
| seed 1 | -358.7 | 2 | 4.959e-05 | 0.9424 | 0.6326 | 194.1 | 0.289 | 0.0445 |
| seed 0 | -1094 | 7 | 0.005009 | 13.4 | 0.2416 | 136.7 | 0.2828 | 0.004673 |
| fixed | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |
| fixed+reflex | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed3 | -194 | 1 | 0.0001354 | 0.2068 | 1.033 | 102.5 | 0.2475 | 8.774e-05 |
| fixed | -102.3 | 0 | 0 | 0.01672 | 0.4361 | 128 | 0.1144 | 0 |
| fixed+reflex | -153.5 | 0 | 0 | 0.01693 | 0.827 | 128 | 0.1143 | 0 |
