# Detachment reflex (4th local controller) — simulator tests, 2026-12-14/15

Added at Kiru's request (2026-12-14, 10:26 PM EST: "lets add it today").

## What was added to the simulator (ac_mode_sim.py, now v3)
- `Settings.boost` (b) and `Settings.boost_u` (u). Inside the scan kernel, at every control step:
  if the measured amplitude A_m > A_up = A_sp + u (A0 - A_sp), the PI loop sees
  e + b (A_m - A_up) instead of e. The recorded amplitude error stays the raw one.
- Source of the idea: dynamic PID, Kodera, Sakashita & Ando 2006, RSI 77:083704
  ("the parachuting period is shortened drastically").
- boost = 0 reproduces v2 bit-exactly (regress_v2_out.txt; 10 cases, max |diff| = 0.0).
  v2 backup: ../old/ac_mode_sim_v2_2026-12-14.py

## Results (boost_test*.txt)
1. Without a cap the boost is a trade-off that turns harmful at speed:
   - attractive (A0 5 nm, sp 0.95), 1 line/s, 10 nm down-step: height error 5.88 -> 1.22 nm (b 3, u 0.3),
     landing force 15 -> 23 nN;
   - same at 4 lines/s: b >= 3 raises landing force to 107-362 nN and the loop rings after landing;
   - b >= 10 lowers the critical I gain (attractive 98.6k -> 50k /s; b 30 -> 32k);
   - u = 0.1 destabilises repulsive mode at 4 lines/s (> 1000 nN).
2. Headroom cap fixes the harm: b_eff = min(b, max(0, Ki_crit / (2 Ki) - 1)),
   i.e. Ki x (1 + b) stays under half the critical gain (same gain margin 2 as the I-gain range).
   With u = 0.6 (boost_test3_out.txt):
   | mode, rate | b asked -> used | 10 nm step height error | random samples: detached px/line | force p95 |
   |---|---|---|---|---|
   | attractive 0.5 lines/s | 0 -> 0 / 1 -> 1 | 4.95 -> 1.44 nm | 0.25 -> 0.00 | 15.7 -> 18.6 nN |
   | attractive 1 line/s | 0 / 1 / 3 -> 2.08 | 5.88 -> 4.24 -> 2.69 nm | 0.25 -> 0.00 | 29.6 -> 35.2 -> 45.5 nN |
   | attractive 2 lines/s | 3 -> 0.54 | 6.70 -> 6.32 nm | 0.30 -> 0.27 | 57.5 -> 65.6 nN |
   | repulsive, any rate | any | no change | 0 -> 0 | no change |
   Random-sample mean tracking error is unchanged (detachment is rare there); the gain is at large down-steps.
3. Conclusion: a modest, local benefit (attractive mode, slow to moderate speed) at a force cost.
   That is a trade-off for the tuner and the reward, so b and u are learned, b can be 0, and the cap is fixed.

## Design adopted (proposal to Kiru, 2026-12-15)
- Fires: inside the kernel, when A_m > A_up (threshold, not a network: it must act within a pixel).
- Learned (tuner, per line): b in [0, 3] (start 1), u in [0.5, 0.8] (start 0.6).
- Fixed: headroom cap above; off while the force or ringing reflex is active (priority, to build with
  the in-kernel reflexes).
- Tuner actions 11 -> 13; observations + detached-pixel share and boost firings.
- Limits: our step is blended over one pixel; the landing force model was checked against Runge-Kutta
  only for 1-4 nm steps; no water layer. Check on the twin in the match check.
