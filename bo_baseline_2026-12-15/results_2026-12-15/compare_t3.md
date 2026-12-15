# Problem 3: comparison with the organisers' BO method (2026-12-15 18:27)

Same 8 held-out test worlds (100000-100007), 256 lines each, force limit 10.0. Fixed start {'setpoint': 0.95, 'A0_nm': 5.0, 'rate': 0.5}. BO: 40 tries, 80 lines spent trying settings per image (included in the bo_liu row).

| row | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| fixed | -2753 | 2 | 0.07008 | 0.6147 | 0.122 | 512 | 4.905 | 0.1222 |
| fixed+reflex | -2176 | 1 | 0.06786 | 0.5736 | 0.1099 | 632.8 | 3.57 | 0.1085 |
| bo_liu | -1.261e+04 | 8 | 0.1675 | 5.238e+07 | 0.2821 | 512 | 24.69 | 0.2677 |
| bo_liu (after tuning) | -7428 | 2 | 0.1252 | 2.961 | 0.2358 | 352 | 5.767 | 0.1999 |
