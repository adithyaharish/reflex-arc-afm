# Reward v2 sim check (2026-12-15)

Chosen seeds (best_t1 s4, best_t3 s6, trained under v1) and fixed+reflex (sp 0.95, A0 5 nm, 0.5 l/s), 16 worlds (100000-7, 200000-7), 256 lines, 10 nN, re-scored under v1 and v2 (evaluation return = unshaped, unscaled). Non-AC55 = the 11 worlds with k < 50 N/m (AC55 runs on the fixed 1 nm rule). Tuples = (PPO return, fixed+reflex return, PPO worst force / limit).

```
t1 v1: non-AC55 mean return fixed+reflex -185, PPO -312; PPO beats fixed+reflex on 4/11 worlds; on the 7 worlds where PPO spikes over 10 nN it still wins 1
   per spike world (ppo vs fr): {100000: (-158, -111, 1.4), 100001: (-637, -385, 48968.4), 100002: (-43, -106, 2.1), 100006: (-417, -308, 1.6), 100007: (-1183, -301, 1.0), 200005: (-122, -117, 3.1), 200007: (-496, -278, 4.8)}
t1 v2: non-AC55 mean return fixed+reflex -186, PPO -520; PPO beats fixed+reflex on 3/11 worlds; on the 7 worlds where PPO spikes over 10 nN it still wins 0
   per spike world (ppo vs fr): {100000: (-326, -111, 1.4), 100001: (-995, -395, 48968.4), 100002: (-123, -106, 2.1), 100006: (-691, -308, 1.6), 100007: (-1240, -301, 1.0), 200005: (-1013, -117, 3.1), 200007: (-958, -278, 4.8)}
t3 v1: non-AC55 mean return fixed+reflex -320, PPO -389; PPO beats fixed+reflex on 5/11 worlds; on the 6 worlds where PPO spikes over 10 nN it still wins 2
   per spike world (ppo vs fr): {100000: (-349, -233, 1.5), 100001: (-827, -736, 1.5), 100003: (-174, -232, 4.5), 100007: (-637, -384, 1.2), 200005: (-262, -236, 3.2), 200007: (-245, -375, 3.7)}
t3 v2: non-AC55 mean return fixed+reflex -321, PPO -980; PPO beats fixed+reflex on 3/11 worlds; on the 6 worlds where PPO spikes over 10 nN it still wins 0
   per spike world (ppo vs fr): {100000: (-586, -233, 1.5), 100001: (-2095, -747, 1.5), 100003: (-751, -232, 4.5), 100007: (-730, -384, 1.2), 200005: (-3631, -236, 3.2), 200007: (-1041, -375, 3.7)}
```

Per line, one pixel spike at 1.6x limit: v1 cost ~0.3 (45 x (1/256 + 0.6/256)); v2 adds barrier 28.9 (+ streak, + crisis 3.5 above 2x). Speed saving for doubling 0.5 -> 1 line/s: 0.2 per line (P1), 0.45 (P3).
