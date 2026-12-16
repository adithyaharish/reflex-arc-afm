# Problem 3: seed pick (2026-12-16 08:03)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.85, 'A0_nm': 20.0, 'rate': 2.0}.

**Chosen seed: 0** (copied to `runs/v5var_20261216_054417/V2/best_t3`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 0 | -77.43 | 0 | 0 | 0.03253 | 0.2644 | 110.9 | 0.1829 | 0 |
| seed 1 | -115.9 | 0 | 0 | 0.0128 | 0.474 | 113.9 | -0.01438 | 0 |
| seed 2 | -135.6 | 0 | 0 | 0.01358 | 0.4686 | 194.7 | 0.09015 | 0 |
| seed 3 | -150.4 | 0 | 0 | 0.1287 | 0.626 | 182.2 | 0.2437 | 0.0002632 |
| seed 4 | -187.1 | 0 | 0 | 0.0185 | 0.08712 | 396 | 0.1237 | 0 |
| fixed | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |
| fixed+reflex | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed0 | -154.9 | 0 | 0 | 0.04289 | 1.029 | 101.4 | 0.2041 | 0 |
| fixed | -102.3 | 0 | 0 | 0.01672 | 0.4361 | 128 | 0.1144 | 0 |
| fixed+reflex | -153.5 | 0 | 0 | 0.01693 | 0.827 | 128 | 0.1143 | 0 |
