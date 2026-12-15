# Problem 3: seed pick (2026-12-15 15:51)

Rule: safe-first (worlds over, share over, return). Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.95, 'A0_nm': 5.0, 'rate': 0.5}.

**Chosen seed: 6** (copied to `runs/local_seed10_progress/best_t3`). **Ship: fixed+reflex** (PPO did not beat fixed+reflex on the validation worlds)

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 6 | -506.9 | 3 | 0.0006485 | 1.328 | 0.4284 | 119.4 | 1.341 | 0.1901 |
| seed 8 | -688.8 | 3 | 0.02326 | 1.513 | 0.1447 | 166.1 | 1.43 | 0.1262 |
| seed 9 | -395.5 | 4 | 0.0006351 | 2.134 | 0.3554 | 179.8 | 1.336 | 0.1206 |
| seed 2 | -1394 | 4 | 0.08056 | 1.508 | 0.1187 | 232.1 | 2.356 | 0.09564 |
| seed 1 | -397.4 | 5 | 0.0004654 | 1.93 | 0.3402 | 144.9 | 1.265 | 0.1341 |
| seed 7 | -640 | 5 | 0.01939 | 2.109 | 0.1263 | 182.9 | 1.319 | 0.126 |
| seed 3 | -1638 | 5 | 0.1009 | 1.866 | 0.07561 | 222.3 | 2.496 | 0.09144 |
| seed 0 | -2066 | 5 | 0.1292 | 1.874 | 0.07628 | 293.5 | 2.516 | 0.08434 |
| seed 4 | -510.7 | 6 | 0.006327 | 1.933 | 0.1915 | 141.2 | 1.236 | 0.1536 |
| seed 5 | -562.8 | 6 | 0.01551 | 2.699 | 0.1108 | 219.5 | 1.61 | 0.1131 |
| fixed | -2702 | 2 | 0.1253 | 0.4321 | 0.03863 | 512 | 2.941 | 0.1004 |
| fixed+reflex | -539.5 | 2 | 0.0005455 | 0.4242 | 0.04366 | 639.5 | 1.543 | 0.1192 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed6 | -1308 | 6 | 0.04988 | 1.89 | 1.651 | 338.9 | 0.4239 | 0.07076 |
| fixed | -2753 | 2 | 0.07008 | 0.6147 | 0.122 | 512 | 4.905 | 0.1222 |
| fixed+reflex | -2176 | 1 | 0.06786 | 0.5736 | 0.1099 | 632.8 | 3.57 | 0.1085 |
