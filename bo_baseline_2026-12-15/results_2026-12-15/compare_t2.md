# Problem 2: comparison with the organisers' BO method (2026-12-15 18:30)

Same 8 held-out test worlds (100000-100007), 256 lines each, force limit task default (40 nN). Fixed start {'setpoint': 0.6, 'A0_nm': 25.0, 'rate': 0.5}. BO: 40 tries, 80 lines spent trying settings per image (included in the bo_liu row).

| row | return | worlds_over | px_over_share | worst_force_over_limit | image_error_nm | image_time_s | median_force_nN | wrong_regime_share |
|---|---|---|---|---|---|---|---|---|
| fixed | -1.399e+04 | 1 | 0.125 | 5.117 | 0.1807 | 512 | 199.9 | 0.09973 |
| fixed+reflex | -1679 | 1 | 0.06838 | 5.091 | 0.1451 | 733 | 22.84 | 0.08954 |
| bo_liu | -5.894e+04 | 3 | 0.1245 | 1.931e+10 | 0.4675 | 512 | 585.2 | 0.1663 |
| bo_liu (after tuning) | -5.329e+04 | 1 | 0.125 | 1.931e+10 | 0.4801 | 352 | 4367 | 0.1596 |
