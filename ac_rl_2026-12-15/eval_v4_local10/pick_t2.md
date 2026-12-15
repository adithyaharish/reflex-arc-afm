# Problem 2: seed pick (2026-12-15 15:55)

Rule: highest return. Validation worlds 200000-200007, test worlds 100000-100007, 256 lines each. Fixed start: {'setpoint': 0.6, 'A0_nm': 25.0, 'rate': 0.5}.

**Chosen seed: 7** (copied to `runs/local_seed10_progress/best_t2`). **Ship: ppo**

## Validation (used to pick)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| seed 7 | -604.1 | 2 | 0.009352 | 2.724 | 0.1535 | 661.4 | 18.39 | 0.07934 |
| seed 0 | -1044 | 6 | 0.02297 | 3.163 | 0.1138 | 302.6 | 21.84 | 0.1328 |
| seed 1 | -1051 | 5 | 0.01163 | 3.65 | 0.1203 | 446.6 | 9.629 | 0.3442 |
| seed 5 | -1095 | 5 | 0.0162 | 3.625 | 0.08577 | 420.5 | 15.6 | 0.2428 |
| seed 8 | -1137 | 5 | 0.03405 | 3.143 | 0.08471 | 627.3 | 17.38 | 0.1553 |
| seed 6 | -1670 | 5 | 0.08466 | 2.873 | 0.1004 | 315.6 | 24.46 | 0.03867 |
| seed 3 | -1925 | 4 | 0.08027 | 3.396 | 0.1842 | 490.8 | 15.96 | 0.2398 |
| seed 9 | -2500 | 5 | 0.1431 | 4.599 | 0.2552 | 296.3 | 27.35 | 0.02549 |
| seed 2 | -3141 | 5 | 0.181 | 2.848 | 0.4442 | 653.1 | 19.54 | 0.2457 |
| seed 4 | -4656 | 4 | 0.3019 | 3.274 | 0.2268 | 879.9 | 31.39 | 0.007872 |
| fixed | -1.91e+04 | 4 | 0.2502 | 2.723 | 0.02668 | 512 | 103.4 | 0.2205 |
| fixed+reflex | -2377 | 4 | 0.1257 | 2.705 | 0.02221 | 830.8 | 23.84 | 0.1362 |

## Test (report only, not used for the choice)

| run | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| ppo_seed7 | -953.5 | 2 | 0.0231 | 6.118 | 0.4524 | 388.9 | 18.54 | 0.1397 |
| fixed | -1.399e+04 | 1 | 0.125 | 5.117 | 0.1807 | 512 | 199.9 | 0.09973 |
| fixed+reflex | -1679 | 1 | 0.06838 | 5.091 | 0.1451 | 733 | 22.84 | 0.08954 |
