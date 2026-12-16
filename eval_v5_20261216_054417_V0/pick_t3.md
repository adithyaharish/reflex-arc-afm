# Problem 3: seed pick (2026-12-16 08:03)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.85, 'A0_nm': 20.0, 'rate': 2.0}.

**Chosen seed: 0** (copied to `runs/v5var_20261216_054417/V0/best_t3`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 0 | -77.11 | 0 | 0 | 0.02377 | 0.2232 | 120 | 0.1592 | 0 |
| seed 3 | -88.75 | 0 | 0 | 0.01847 | 0.3119 | 126.3 | 0.1432 | 0 |
| seed 1 | -102.8 | 0 | 0 | 0.01268 | 0.4126 | 130.1 | 0.01888 | 0 |
| seed 4 | -104.3 | 0 | 0 | 0.01327 | 0.3549 | 149 | 0.03086 | 0 |
| seed 2 | -195.9 | 0 | 0 | 0.01343 | 1.035 | 186.7 | 0.02723 | 0 |
| fixed | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |
| fixed+reflex | -75.43 | 0 | 0 | 0.01289 | 0.146 | 134.4 | 0.11 | 0 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed0 | -108.8 | 0 | 0 | 0.02471 | 0.389 | 149.7 | 0.1743 | 0 |
| fixed | -102.3 | 0 | 0 | 0.01672 | 0.4361 | 128 | 0.1144 | 0 |
| fixed+reflex | -153.5 | 0 | 0 | 0.01693 | 0.827 | 128 | 0.1143 | 0 |
