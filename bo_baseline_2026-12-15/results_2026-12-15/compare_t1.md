# Problem 1: comparison with the organisers' BO method (2026-12-15 18:28)

Same 8 held-out test worlds (100000-100007), 256 lines each, force limit 10.0. Fixed start {'setpoint': 0.95, 'A0_nm': 5.0, 'rate': 0.5}. BO: 40 tries, 80 lines spent trying settings per image (included in the bo_liu row).

| row | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| fixed | -2476 | 2 | 0.07008 | 0.6147 | 0.122 | 512 | 4.905 | 0 |
| fixed+reflex | -1878 | 1 | 0.06786 | 0.5907 | 0.1074 | 647.8 | 3.571 | 0 |
| bo_liu | -2.389e+04 | 8 | 0.5763 | 1.586e+10 | 0.4764 | 512 | 588.2 | 0 |
| bo_liu (after tuning) | -1.689e+04 | 6 | 0.6259 | 1.586e+10 | 0.4915 | 352 | 2976 | 0 |
